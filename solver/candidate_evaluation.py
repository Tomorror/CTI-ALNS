"""Exact incremental candidate evaluation; same options, no neighborhood pruning."""
from collections import Counter,OrderedDict
from dataclasses import replace
from math import ceil
from adapter import RouteOps,Option
from evrpcp.routing import shortest_cycle
import runtime as rt

def clone(r):
    if r is None:return None
    return replace(r,path=list(r.path),core_customers=list(r.core_customers),
        non_core_customers=list(r.non_core_customers),outbound_customers=list(r.outbound_customers))

class OptimizedRouteOps(RouteOps):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.insertion_cache=OrderedDict()

    def _memo(self,kind,r,cid,cp,deadline,force_after=None):
        rt.guard(deadline)
        key=(kind,r.vehicle_id,r.lsp,r.satellite_id,r.collaboration_point_id,
            tuple(r.path),tuple(r.core_customers),tuple(r.non_core_customers),tuple(r.outbound_customers),cid,cp,force_after)
        if self.cache_entries and key in self.insertion_cache:
            self.candidates+=1;self.metrics['insertion_cache_hits']+=1
            value=self.insertion_cache.pop(key);self.insertion_cache[key]=value;return clone(value)
        self.metrics['insertion_cache_misses']+=1
        value=(super().delivery(r,cid,cp,deadline,force_after) if kind=='delivery'
            else super().outbound(r,cid,cp,deadline))
        if self.cache_entries:
            self.insertion_cache[key]=clone(value)
            while len(self.insertion_cache)>self.cache_entries:self.insertion_cache.popitem(last=False)
        return value

    def delivery(self,r,cid,cp=None,deadline=None,force_after=None):
        return self._memo('delivery',r,cid,cp,deadline,force_after)

    def outbound(self,r,cid,cp,deadline=None):return self._memo('outbound',r,cid,cp,deadline)

    def _context(self,routes):
        return {'by_vehicle':{r.vehicle_id:r for r in routes},'costs':{r.vehicle_id:self.cost(r) for r in routes},
            'loads':Counter(self.supply(routes)),'counts':Counter(r.satellite_id for r in routes),
            'cps':Counter(r.collaboration_point_id for r in routes if r.collaboration_point_id),
            'cp_companies':Counter((r.collaboration_point_id,r.lsp) for r in routes if r.collaboration_point_id)}

    def _changed_total(self,context,changes):
        loads=context['loads'].copy();counts=context['counts'].copy();cps=context['cps'].copy()
        owners=context['cp_companies'].copy();costs=context['costs'].copy()
        for vid,new in changes.items():
            old=context['by_vehicle'].get(vid)
            for r,sign in ((old,-1),(new,1)):
                if r is None:continue
                if r.vehicle_id!=vid or vid not in self.vehicles or self.vehicles[vid].lsp!=r.lsp:
                    raise ValueError('Physical vehicle mismatch')
                if r.satellite_id not in self.satellite[r.lsp]:raise ValueError('Departure owner mismatch')
                loads[r.satellite_id]+=sign*sum(self.demand[c] for c in r.core_customers+r.outbound_customers)
                counts[r.satellite_id]+=sign
                if r.collaboration_point_id:
                    cps[r.collaboration_point_id]+=sign;owners[r.collaboration_point_id,r.lsp]+=sign
            if new is None:costs.pop(vid,None)
            else:costs[vid]=self.cost(new)
        if any(load<0 or load>self.nodes[s].capacity for s,load in loads.items()):raise ValueError('Satellite capacity')
        if self.rules.enforce_satellite_vehicle_limit and any(n>ceil(self.nodes[s].capacity/self.ins.second_vehicle_capacity) for s,n in counts.items()):
            raise ValueError('Satellite fleet bound')
        for cp,n in cps.items():
            if self.rules.max_vehicles_per_cp is not None and n>self.rules.max_vehicles_per_cp:raise ValueError('CP bound')
            if n>=2 and sum(owners[cp,k]>0 for k in self.satellite)<2:raise ValueError('Same-LSP CP exchange')
        first=[]
        for k,sats in sorted(self.satellite.items()):
            active=tuple(sorted(s for s in sats if loads[s]>0))
            if not active:continue
            if sum(loads[s] for s in sats)>self.ins.first_vehicles_by_lsp(k)[0].capacity:raise ValueError('First capacity')
            key=('first',k,active)
            if key in self.cache:
                length,path=self.cache.pop(key);self.cache[key]=(length,path);self.metrics['first_cache_hits']+=1
            else:
                depot=self.ins.depots_by_lsp(k)[0].id;length,path=shortest_cycle(depot,active,self.raw_nodes)
                self.metrics['first_rebuilds']+=1
                if self.cache_entries:
                    self.cache[key]=(length,tuple(path))
                    while len(self.cache)>self.cache_entries:self.cache.popitem(last=False)
            first.append(length+self.ins.first_vehicle_fixed_cost)
        self.metrics['incremental_candidate_evaluations']+=1
        # Same summation order as replace_routes()->total(), including first cost.
        return sum(costs[vid] for vid in sorted(costs))+sum(first)

    def options(self,routes,cid,deadline,independent=False,force_after=None,receiver=None,fixed_cp=None,
                origin_satellite=None,receiver_satellite=None):
        owner=self.nodes[cid].lsp;before=self.total(routes);answer=[];context=self._context(routes)
        if receiver is None or receiver==owner:
            for r in self.fleet(routes,owner):
                if origin_satellite is not None and r.satellite_id!=origin_satellite:continue
                changed=self.delivery(r,cid,None,deadline,force_after)
                if changed is None:continue
                delta={r.vehicle_id:changed}
                try:value=self._changed_total(context,delta)
                except ValueError:continue
                answer.append(Option(value-before,delta,owner,None))
        if not independent:
            for cp in ([fixed_cp] if fixed_cp else self.cps):
                rt.guard(deadline)
                donors=[c for r in self.fleet(routes,owner)
                    if (origin_satellite is None or r.satellite_id==origin_satellite)
                    and (c:=self.outbound(r,cid,cp,deadline)) is not None]
                for company in self.satellite:
                    if company==owner or (receiver is not None and company!=receiver):continue
                    if not self.policy.permits(cid,owner,company,cp):continue
                    for r in self.fleet(routes,company):
                        if receiver_satellite is not None and r.satellite_id!=receiver_satellite:continue
                        receipt=self.delivery(r,cid,cp,deadline,force_after)
                        if receipt is None:continue
                        for donor in donors:
                            delta={donor.vehicle_id:donor,receipt.vehicle_id:receipt}
                            try:value=self._changed_total(context,delta)
                            except ValueError:continue
                            answer.append(Option(value-before,delta,company,cp))
        return sorted(answer,key=lambda o:(o.delta,o.company,o.cp or '',tuple(sorted(o.changes)),tuple(tuple(r.path) for _,r in sorted(o.changes.items()))))

