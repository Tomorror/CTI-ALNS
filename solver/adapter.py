"""Multi-satellite / first-echelon adapter for the existing route-state search.

The original reconstruction's CSN constraints are kept: two vehicles per used
CP, different LSPs, own deliveries before CP, receipts afterwards. Origin
satellites can change in repair; supply and first routes are rebuilt from tasks.
"""
from __future__ import annotations
from collections import Counter, OrderedDict
from copy import deepcopy
from dataclasses import dataclass, replace
import math
from types import SimpleNamespace

from common import Instance, Node, Vehicle
from solution_types import CustomerAssignment, FirstEchelonRoute, HeuristicSolution
from evrpcp.io import node_map
from evrpcp.routing import shortest_cycle
from evrpcp.validation import validate_solution
from model_options import ModelOptions,rules
from model_validation import validate as validate_physical
import runtime as rt


PARAMETERS = frozenset(('removal_fraction', 'initial_temperature', 'cooling_rate',
    'segment', 'reaction', 'reward_best', 'reward_improved', 'reward_accepted',
    'local_interval', 'local_seconds', 'neighbor_count', 'related_exponent', 'regret_order'))


def check_parameters(p):
    if set(p) != PARAMETERS:
        raise ValueError({'missing': sorted(PARAMETERS-set(p)), 'unknown': sorted(set(p)-PARAMETERS)})
    if not all(math.isfinite(float(v)) for v in p.values()):
        raise ValueError('Nonfinite search parameter')
    if not 0 < p['removal_fraction'] <= 1 or not 0 < p['cooling_rate'] <= 1:
        raise ValueError('Invalid removal fraction or cooling rate')
    if not 0 < p['reaction'] <= 1 or p['initial_temperature'] <= 0:
        raise ValueError('Invalid adaptive schedule')
    if any(type(p[k]) is not int or p[k] <= 0 for k in ('segment', 'local_interval')):
        raise ValueError('Invalid iteration interval')
    if p['local_seconds'] < 0 or (p['neighbor_count'],p['related_exponent'],p['regret_order']) != (5,3.,2):
        raise ValueError('Unsupported neighborhood settings')


def load_early(raw,model_options=None):
    """Only representation changes; coordinates, IDs, ownership, loads unchanged."""
    raw = deepcopy(raw)
    model_options=ModelOptions.parse(model_options)
    owners = sorted(n['lsp'] for n in raw['nodes']['depots'])
    index = {name:i+1 for i,name in enumerate(owners)}
    if len(index) != len(owners):
        raise ValueError('This reconstruction has one depot per LSP')
    if raw['costs']['distance_cost_per_unit'] != 1.:
        raise ValueError('Explicit unit distance cost required by migrated kernel')
    groups = {}
    for plural,kind in [('depots','depot'),('satellites','satellite'),
                        ('customers','customer'),('collaboration_points','collaboration_point')]:
        groups[plural] = [Node(id=n['id'],kind=kind,x=n['x'],y=n['y'],
            lsp=index.get(n.get('lsp')),demand=n.get('demand',0),capacity=n.get('capacity'),
            area=n.get('area')) for n in raw['nodes'][plural]]
    q1=raw['capacities']['first_echelon_vehicle'];q2=raw['capacities']['second_echelon_vehicle']
    f1=raw['costs']['first_echelon_vehicle_fixed_cost'];f2=raw['costs']['second_echelon_vehicle_fixed_cost']
    first=[Vehicle(f'FE_{k}',1,q1,f1,k) for k in index.values()]
    second=[]
    for k in index.values():
        number=sum(math.ceil(s.capacity/q2) for s in groups['satellites'] if s.lsp==k)
        if model_options.second_vehicles_per_lsp is not None:number=model_options.second_vehicles_per_lsp
        second.extend(Vehicle(f'SE_{k}_{j+1}',2,q2,f2,k) for j in range(number))
    return Instance(name=raw['instance_id'],lsp_count=len(index),**groups,
        first_echelon_vehicles=first,second_echelon_vehicles=second,
        first_vehicle_capacity=q1,second_vehicle_capacity=q2,
        first_vehicle_fixed_cost=f1,second_vehicle_fixed_cost=f2,
        satellite_capacity=max(s.capacity for s in groups['satellites']),
        radii=raw.get('geometry',{}).get('radii',{}),alpha=.5,beta=.3,granularities={},
        seed=raw.get('seed'),metadata={'early_instance':raw,'lsp_labels':{str(v):k for k,v in index.items()},
                                     'model_options':model_options.to_dict()})


@dataclass
class Option:
    delta: float
    changes: dict
    company: int
    cp: str|None


class Policy:
    def permits(self,cid,owner,company,cp):
        return (company==owner and cp is None) or (company!=owner and cp is not None)


class RouteOps:
    # Switch is confined to this study copy. Reference path preserves the same
    # candidate set and is used in paired checks; no research parameter changes.
    fast_insertions = True
    def __init__(self,instance,*,cache_entries=0,policy=None):
        if type(cache_entries) is not int or cache_entries < 0:
            raise ValueError('Invalid cache size')
        self.ins=instance;self.nodes=instance.node_by_id
        self.rules=rules(instance)
        self.customers=sorted(instance.customer_demand_by_id);self.demand=instance.customer_demand_by_id
        self.vehicles={v.id:v for v in instance.second_echelon_vehicles}
        # The receiver candidate generator uses these KEYS as the company set.
        self.satellite={k:tuple(s.id for s in instance.satellites_by_lsp(k))
                        for k in range(1,instance.lsp_count+1)}
        self.cps=sorted(n.id for n in instance.collaboration_points)
        self.policy=policy or Policy();self.metrics=Counter();self.candidates=0
        self.cache_entries=cache_entries;self.cache=OrderedDict()
        self.labels=list(self.nodes);self.ix={n:i for i,n in enumerate(self.labels)}
        import numpy as np
        xy=np.array([(self.nodes[n].x,self.nodes[n].y) for n in self.labels])
        self.matrix=np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=2)
        self.raw_nodes=node_map(instance.metadata['early_instance'])

    def distance(self,a,b):
        return float(self.matrix[self.ix[a],self.ix[b]])

    def cost(self,r):
        return 0. if r is None else r.distance+self.ins.second_vehicle_fixed_cost

    def supply(self,routes):
        loads=Counter()
        for r in routes:
            loads[r.satellite_id]+=sum(self.demand[c] for c in r.core_customers+r.outbound_customers)
        for sat,load in loads.items():
            if load>self.nodes[sat].capacity:
                raise ValueError('Satellite supply capacity exceeded')
        return loads

    def first_routes(self,routes):
        loads=self.supply(routes);answer=[]
        for k in sorted(self.satellite):
            sats=tuple(sorted(s for s,q in loads.items() if q and self.nodes[s].lsp==k))
            load=sum(loads[s] for s in sats)
            if not load:continue
            vehicle=self.ins.first_vehicles_by_lsp(k)[0]
            if load>vehicle.capacity:raise ValueError('First-echelon vehicle overloaded')
            key=('first',k,sats)
            if key in self.cache:
                length,path=self.cache.pop(key);self.cache[key]=(length,path);self.metrics['first_cache_hits']+=1
            else:
                depot=self.ins.depots_by_lsp(k)[0].id
                length,path=shortest_cycle(depot,sats,self.raw_nodes);path=tuple(path)
                self.metrics['first_rebuilds']+=1
                if self.cache_entries:
                    self.cache[key]=(length,path)
                    while len(self.cache)>self.cache_entries:self.cache.popitem(last=False)
            depot=self.ins.depots_by_lsp(k)[0].id
            answer.append(FirstEchelonRoute(vehicle.id,k,depot,list(sats),list(path),load,length))
        return answer

    def total(self,routes):
        first=self.first_routes(routes)
        return sum(self.cost(r) for r in routes)+sum(r.distance+self.ins.first_vehicle_fixed_cost for r in first)

    def finish(self,r,path=None,core=None,incoming=None,outgoing=None,cp='unchanged'):
        core=list(r.core_customers if core is None else core)
        incoming=list(r.non_core_customers if incoming is None else incoming)
        outgoing=list(r.outbound_customers if outgoing is None else outgoing)
        path=list(r.path if path is None else path)
        cp=r.collaboration_point_id if cp=='unchanged' else cp
        if not core and not incoming and not outgoing:return None
        if not incoming and not outgoing:
            path=[n for n in path if n!=cp];cp=None
        if r.vehicle_id not in self.vehicles or self.vehicles[r.vehicle_id].lsp!=r.lsp:
            raise ValueError('Wrong vehicle owner')
        if r.satellite_id not in self.satellite[r.lsp]:raise ValueError('Foreign departure satellite')
        if not path or path[0]!=r.satellite_id or path[-1]!=r.satellite_id:raise ValueError('Nonclosed route')
        if Counter(path[1:-1])!=Counter(core+incoming+([cp] if cp else [])):
            raise ValueError('Visit/task mismatch')
        if len(set(core+incoming+outgoing))!=len(core+incoming+outgoing):raise ValueError('Repeated parcel task')
        if any(self.nodes[c].lsp!=r.lsp for c in core+outgoing):raise ValueError('Wrong parcel owner')
        if any(self.nodes[c].lsp==r.lsp for c in incoming):raise ValueError('Own parcel marked foreign')
        if incoming or outgoing:
            if cp not in self.cps or path.count(cp)!=1:raise ValueError('Invalid CP visit')
            at=path.index(cp)
            if self.rules.own_delivery_before_cp and any(path.index(c)>at for c in core):raise ValueError('Own deliveries before CP required by active rule')
        load=sum(self.demand[c] for c in core+outgoing);pre=load;post=0
        capacity=self.vehicles[r.vehicle_id].capacity
        if load>capacity:raise ValueError('Initial vehicle overload')
        visited=False
        for n in path[1:-1]:
            if n==cp:
                load-=sum(self.demand[c] for c in outgoing)
                if load<0:raise ValueError('Unload underflow')
                load+=sum(self.demand[c] for c in incoming);post=load;visited=True
            else:
                if n in incoming and not visited:raise ValueError('Delivery before receipt')
                load-=self.demand[n]
            if not 0<=load<=capacity:raise ValueError('Segment overload or underflow')
        if load!=0:raise ValueError('Vehicle does not return empty')
        return replace(r,path=path,core_customers=sorted(core),non_core_customers=sorted(incoming),
            outbound_customers=sorted(outgoing),collaboration_point_id=cp,pre_cp_load=pre,post_cp_load=post,
            distance=sum(self.distance(a,b) for a,b in zip(path,path[1:])))

    def delivery(self,r,cid,cp=None,deadline=None,force_after=None):
        if self.fast_insertions:
            return self._delivery_fast(r,cid,cp,deadline,force_after)
        from adapter_reference import RouteOps as ReferenceRouteOps
        return ReferenceRouteOps.delivery(self,r,cid,cp,deadline,force_after)

    def _delivery_fast(self,r,cid,cp=None,deadline=None,force_after=None):
        rt.guard(deadline);self.candidates+=1
        if cid in r.served_customers+r.outbound_customers:return None
        if (cp is None)!=(self.nodes[cid].lsp==r.lsp):return None
        if cp is not None and r.collaboration_point_id not in (None,cp):return None
        try:self.finish(r)
        except ValueError:
            from adapter_reference import RouteOps as ReferenceRouteOps
            return ReferenceRouteOps.delivery(self,r,cid,cp,deadline,force_after)
        bases=[]
        if cp is not None and r.collaboration_point_id is None:
            # Under the early reconstruction's prefix rule, insert CP after own deliveries.
            for pos in range(1,len(r.path)):
                bases.append(r.path[:pos]+[cp]+r.path[pos:])
        else:bases=[r.path]
        paths=[]
        for base in bases:
            length=sum(self.distance(a,b) for a,b in zip(base,base[1:]))
            for pos in range(1,len(base)):
                rt.guard(deadline)
                if force_after is not None and base[pos-1]!=force_after:continue
                if cp is not None and pos<=base.index(cp):continue
                estimate=length-self.distance(base[pos-1],base[pos])+self.distance(base[pos-1],cid)+self.distance(cid,base[pos])
                paths.append((base[:pos]+[cid]+base[pos:],estimate))
        return self._best_inserted_route(r,paths,
            r.core_customers+([cid] if cp is None else []),
            r.non_core_customers+([cid] if cp else []),r.outbound_customers,
            cp if cp is not None else r.collaboration_point_id,deadline)

    def outbound(self,r,cid,cp,deadline=None):
        if not self.fast_insertions:
            from adapter_reference import RouteOps as ReferenceRouteOps
            return ReferenceRouteOps.outbound(self,r,cid,cp,deadline)
        rt.guard(deadline);self.candidates+=1
        if self.nodes[cid].lsp!=r.lsp or r.collaboration_point_id not in (None,cp):return None
        if cid in r.served_customers+r.outbound_customers:return None
        try:self.finish(r)
        except ValueError:
            from adapter_reference import RouteOps as ReferenceRouteOps
            return ReferenceRouteOps.outbound(self,r,cid,cp,deadline)
        path=[n for n in r.path if n!=r.collaboration_point_id];paths=[]
        length=sum(self.distance(a,b) for a,b in zip(path,path[1:]))
        for at in range(1,len(path)):
            rt.guard(deadline)
            estimate=length-self.distance(path[at-1],path[at])+self.distance(path[at-1],cp)+self.distance(cp,path[at])
            paths.append((path[:at]+[cp]+path[at:],estimate))
        return self._best_inserted_route(r,paths,r.core_customers,r.non_core_customers,
            r.outbound_customers+[cid],cp,deadline)

    def _best_inserted_route(self,r,paths,core,incoming,outgoing,cp,deadline):
        """Exact filtering on the original finite insertion paths.

        Between the start, the single CP, and the return, loads only decrease.
        Thus the initial load and the load after unloading/loading at CP are
        sufficient capacity checks once receipt precedence is satisfied. Final
        route construction still calls the original node-by-node validator.
        Distances retain the original summation order and tie-breaking.
        """
        self.metrics['insertion_requests']+=1
        tasks=core+incoming+outgoing
        if len(set(tasks))!=len(tasks):return None
        if r.vehicle_id not in self.vehicles or self.vehicles[r.vehicle_id].lsp!=r.lsp:return None
        if r.satellite_id not in self.satellite[r.lsp]:return None
        if any(self.nodes[c].lsp!=r.lsp for c in core+outgoing):return None
        if any(self.nodes[c].lsp==r.lsp for c in incoming):return None
        if (incoming or outgoing) and cp not in self.cps:return None
        capacity=self.vehicles[r.vehicle_id].capacity
        initial=sum(self.demand[c] for c in core+outgoing)
        if initial>capacity:return None
        unload=sum(self.demand[c] for c in outgoing)
        pickup=sum(self.demand[c] for c in incoming)
        core_set=set(core);best=None
        for path,estimate in paths:
            rt.guard(deadline);self.metrics['insertion_paths_checked']+=1
            # All paths insert the new task into an already checked route;
            # their visit/task multisets are therefore identical by construction.
            # Edge deltas only screen paths provably farther than the incumbent
            # at a generous floating-point error bound. Contenders retain the
            # original full distance sum, including exact float tie-breaking.
            if best is not None:
                tolerance=128*len(path)*max(1.,abs(estimate),abs(best[0][0]))*2.220446049250313e-16
                if estimate>best[0][0]+tolerance:
                    self.metrics['distance_sums_avoided']+=1
                    continue
            if cp:
                at=path.index(cp);positions={node:i for i,node in enumerate(path)}
                if any(positions[c]<=at for c in incoming):continue
                if self.rules.own_delivery_before_cp and any(positions[c]>at for c in core):continue
                delivered=sum(self.demand[c] for c in path[1:at] if c in core_set)
                after=initial-delivered-unload+pickup
                if not 0<=after<=capacity:continue
            # Exact sum, rather than an edge-delta approximation, preserves
            # equal-distance option ordering down to the existing float value.
            distance=sum(self.distance(a,b) for a,b in zip(path,path[1:]))
            key=(distance,tuple(path))
            if best is None or key<best[0]:best=(key,path)
        if best is None:return None
        rt.guard(deadline)
        self.metrics['insertion_routes_materialized']+=1
        return self.finish(r,path=best[1],core=core,incoming=incoming,outgoing=outgoing,cp=cp)

    def fleet(self,routes,company):
        answer=[r for r in routes if r.lsp==company];used={r.vehicle_id for r in routes}
        counts=Counter(r.satellite_id for r in routes)
        free=sorted((v for v in self.vehicles.values() if v.lsp==company and v.id not in used),key=lambda v:v.id)
        # Identical vehicles are symmetric: only the first unused physical vehicle is needed.
        if free:
            for sat in self.satellite[company]:
                if not self.rules.enforce_satellite_vehicle_limit or counts[sat]<math.ceil(self.nodes[sat].capacity/self.ins.second_vehicle_capacity):
                    answer.append(rt.empty_vehicle(self.ins,free[0],sat))
        return answer

    def apply(self,routes,option):return rt.replace_routes(routes,option.changes)

    def _partial_check(self,routes):
        self.supply(routes);seen=Counter(r.satellite_id for r in routes)
        if len({r.vehicle_id for r in routes})!=len(routes):raise ValueError('Vehicle reused')
        for sat,count in seen.items():
            if self.rules.enforce_satellite_vehicle_limit and count>math.ceil(self.nodes[sat].capacity/self.ins.second_vehicle_capacity):raise ValueError('Satellite vehicle count exceeded')
        cp_visits=Counter(r.collaboration_point_id for r in routes if r.collaboration_point_id)
        if self.rules.max_vehicles_per_cp is not None and any(n>self.rules.max_vehicles_per_cp for n in cp_visits.values()):raise ValueError('CP vehicle bound exceeded')
        for cp,n in cp_visits.items():
            participants=[r for r in routes if r.collaboration_point_id==cp]
            if n>=2 and len({r.lsp for r in participants})==1:raise ValueError('Same-LSP CP exchange')

    def options(self,routes,cid,deadline,independent=False,force_after=None,receiver=None,fixed_cp=None,
                origin_satellite=None,receiver_satellite=None):
        owner=self.nodes[cid].lsp;before=self.total(routes);answer=[]
        if receiver is None or receiver==owner:
            for r in self.fleet(routes,owner):
                if origin_satellite is not None and r.satellite_id!=origin_satellite:continue
                c=self.delivery(r,cid,None,deadline,force_after)
                if c is not None:
                    changed={r.vehicle_id:c};state=rt.replace_routes(routes,changed)
                    try:self._partial_check(state);value=self.total(state)
                    except ValueError:continue
                    answer.append(Option(value-before,changed,owner,None))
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
                        c=self.delivery(r,cid,cp,deadline,force_after)
                        if c is None:continue
                        for donor in donors:
                            changed={donor.vehicle_id:donor,c.vehicle_id:c};state=rt.replace_routes(routes,changed)
                            try:self._partial_check(state);value=self.total(state)
                            except ValueError:continue
                            answer.append(Option(value-before,changed,company,cp))
        return sorted(answer,key=lambda o:(o.delta,o.company,o.cp or '',tuple(sorted(o.changes)),tuple(tuple(r.path) for _,r in sorted(o.changes.items()))))

    def remove(self,routes,ids):
        ids=set(ids);answer=[]
        for r in routes:
            c=self.finish(r,path=[n for n in r.path if n not in ids],
                core=[i for i in r.core_customers if i not in ids],
                incoming=[i for i in r.non_core_customers if i not in ids],
                outgoing=[i for i in r.outbound_customers if i not in ids])
            if c is not None:answer.append(c)
        return answer

    def solution(self,routes,initial=None):
        self._partial_check(routes);assignments={};donors={}
        for r in routes:
            for c in r.outbound_customers:
                if c in donors:raise ValueError('Duplicate sender')
                donors[c]=r
        for r in routes:
            for c in r.core_customers:
                if c in assignments:raise ValueError('Duplicate service')
                assignments[c]=CustomerAssignment(c,r.satellite_id,r.satellite_id,None)
            for c in r.non_core_customers:
                if c in assignments or c not in donors:raise ValueError('Missing or duplicate parcel')
                sender=donors[c]
                if sender.collaboration_point_id!=r.collaboration_point_id:raise ValueError('Cross-CP parcel')
                assignments[c]=CustomerAssignment(c,sender.satellite_id,r.satellite_id,r.collaboration_point_id)
        if set(assignments)!=set(self.customers) or set(donors)!={c for c,a in assignments.items() if not a.is_core}:
            raise ValueError('Incomplete parcel flow')
        first=self.first_routes(routes)
        distance=sum(r.distance for r in routes)+sum(r.distance for r in first)
        fixed=len(routes)*self.ins.second_vehicle_fixed_cost+len(first)*self.ins.first_vehicle_fixed_cost
        s=HeuristicSolution(self.ins.name,assignments,first,list(routes),distance,fixed,distance+fixed,
                            len(first)*self.ins.first_vehicle_fixed_cost,distance+fixed,[])
        checked=validate_physical(self.ins,s)
        if not checked['passed']:raise ValueError(checked)
        return s


def to_early(instance,s):
    labels=instance.metadata['lsp_labels'];loads=Counter()
    for c,a in s.assignments.items():loads[a.origin_satellite_id]+=instance.node_by_id[c].demand
    first={labels[str(r.lsp)]:{'satellites':list(r.satellite_ids),'route':list(r.path),'cost':r.distance,
        'supplies':{sat:loads[sat] for sat in r.satellite_ids}} for r in s.first_echelon_routes}
    crossed=[c for c,a in s.assignments.items() if not a.is_core]
    return dict(instance_id=instance.name,scenario='CSN',method='route_ALNS',cost_convention='full_model_objective',
        first_echelon_cost=sum(r.distance for r in s.first_echelon_routes),
        second_echelon_cost=sum(r.distance for r in s.second_echelon_routes),
        fixed_vehicle_cost=s.total_fixed_cost,total_cost=s.total_cost,first_echelon_routes=first,
        second_echelon_routes=[list(r.path) for r in s.second_echelon_routes],
        second_echelon_vehicle_count=len(s.second_echelon_routes),
        collaboration_points_used=sorted({r.collaboration_point_id for r in s.second_echelon_routes if r.collaboration_point_id}),
        collaboration_customer_count=len(crossed),collaboration_customers=sorted(crossed),
        customer_plan={c:dict(origin_satellite=a.origin_satellite_id,delivery_satellite=a.clustered_satellite_id)
                       for c,a in s.assignments.items()})


def from_early(instance,result):
    ops=RouteOps(instance);plan=result['customer_plan'];answer=[];counts=Counter()
    vehicles={k:instance.second_vehicles_by_lsp(k) for k in range(1,instance.lsp_count+1)}
    for path in result['second_echelon_routes']:
        sat=path[0];k=instance.node_by_id[sat].lsp;cp=next((n for n in path if n in ops.cps),None)
        served=[c for c in path if c in ops.demand]
        own=[c for c in served if instance.node_by_id[c].lsp==k]
        incoming=[c for c in served if instance.node_by_id[c].lsp!=k]
        outgoing=[]
        if cp:
            other=next(p for p in result['second_echelon_routes'] if p is not path and cp in p)
            outgoing=[c for c in other if c in ops.demand and plan[c]['origin_satellite']==sat
                      and plan[c]['delivery_satellite']!=sat]
        v=vehicles[k][counts[k]];counts[k]+=1
        r=rt.empty_vehicle(instance,v,sat)
        answer.append(ops.finish(r,path=path,core=own,incoming=incoming,outgoing=outgoing,cp=cp))
    return ops.solution(answer)


def _legacy_audit(instance,solution):
    """Cross-check legacy validator AND explicit parcel-by-parcel load replay."""
    errors=list(validate_solution(instance.metadata['early_instance'],to_early(instance,solution)))
    ops=RouteOps(instance);loads={};visits=Counter();donors={};receipts={}
    for r in solution.second_echelon_routes:
        try:
            recomputed=ops.finish(r)
            if recomputed is None or abs(recomputed.distance-r.distance)>1e-7:errors.append('Route distance mismatch')
            if recomputed and (recomputed.pre_cp_load!=r.pre_cp_load or recomputed.post_cp_load!=r.post_cp_load):errors.append('Recorded load mismatch')
        except ValueError as e:errors.append(str(e))
        carried=set(r.core_customers+r.outbound_customers);q=ops.vehicles[r.vehicle_id].capacity
        def check_load():
            if sum(ops.demand[c] for c in carried)>q:errors.append('Independent parcel load overload')
        check_load()
        for n in r.path[1:-1]:
            if n==r.collaboration_point_id:
                for c in r.outbound_customers:
                    if c not in carried:errors.append('Parcel not carried to CP')
                    else:carried.remove(c)
                    if c in donors:errors.append('Duplicate parcel donor')
                    donors[c]=(n,r.vehicle_id,r.satellite_id)
                check_load();carried.update(r.non_core_customers)
                for c in r.non_core_customers:
                    if c in receipts:errors.append('Duplicate receipt')
                    receipts[c]=(n,r.vehicle_id,r.satellite_id)
                check_load()
            elif n in ops.demand:
                visits[n]+=1
                if n not in carried:errors.append('Delivery without parcel')
                else:carried.remove(n)
                check_load()
        if carried:errors.append('Nonempty return')
    if set(visits)!=set(ops.customers) or any(n!=1 for n in visits.values()):errors.append('Service coverage')
    if set(donors)!=set(receipts):errors.append('CP parcel mismatch')
    for c in donors.keys()&receipts.keys():
        if donors[c][0]!=receipts[c][0]:errors.append('Parcel collected at a different CP')
        a=solution.assignments[c]
        if a.origin_satellite_id!=donors[c][2] or a.clustered_satellite_id!=receipts[c][2]:errors.append('Assignment/route mismatch')
    expected_supply=Counter()
    for c,a in solution.assignments.items():expected_supply[a.origin_satellite_id]+=ops.demand[c]
    supplied=Counter()
    first_vehicles={v.id:v for v in instance.first_echelon_vehicles};used_first=set()
    for f in solution.first_echelon_routes:
        vehicle=first_vehicles.get(f.vehicle_id)
        if vehicle is None or vehicle.lsp!=f.lsp or f.vehicle_id in used_first:
            errors.append('First physical vehicle ownership/uniqueness')
        used_first.add(f.vehicle_id)
        q=sum(expected_supply[s] for s in f.satellite_ids)
        if f.load!=q or f.load>instance.first_vehicle_capacity:errors.append('First supply load mismatch')
        if any(ops.nodes[s].lsp!=f.lsp for s in f.satellite_ids):errors.append('First vehicle owner mismatch')
        for s in f.satellite_ids:supplied[s]+=expected_supply[s]
    if +supplied!=+expected_supply:errors.append('First/second supply conservation')
    try:
        ops._partial_check(solution.second_echelon_routes)
        expected=ops.total(solution.second_echelon_routes)
        if abs(expected-solution.total_cost)>1e-6:errors.append('Total cost mismatch')
    except ValueError as e:errors.append(str(e))
    return {'passed':not errors,'errors':errors,'supply':dict(expected_supply),
        'first_distance':sum(r.distance for r in solution.first_echelon_routes),
        'second_distance':sum(r.distance for r in solution.second_echelon_routes),
        'fixed_cost':solution.total_fixed_cost,'legacy_validator':True,'parcel_replay':True}


def audit(instance,solution):
    """Validate the active transport rules without calling the search evaluator."""
    return validate_physical(instance,solution)

