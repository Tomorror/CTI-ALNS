"""R7 adaptation: exact subset paths for bilateral pairs, then disjoint matching.

The exact subproblem fixes original vehicle loads and satellites, and serves
retained own orders before the CP. It is not an exact solver for the full VRP.
"""
from dataclasses import replace
from time import perf_counter
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from adapter import RouteOps,audit
import runtime as rt

def path_subsets(ops,start,ids,end,deadline,max_orders=8):
    ids=tuple(sorted(ids));n=len(ids);size=1<<n
    if n>max_orders:raise ValueError('Subset path development limit exceeded')
    dp=np.full((size,n),np.inf);previous=np.full((size,n),-1,dtype=np.int16)
    costs=np.zeros(size);last=np.full(size,-1,dtype=np.int16);costs[0]=ops.distance(start,end)
    demands=np.zeros(size,dtype=int)
    for mask in range(1,size):
        rt.guard(deadline);bit=mask&-mask;demands[mask]=demands[mask^bit]+ops.demand[ids[bit.bit_length()-1]]
        members=[i for i in range(n) if mask&(1<<i)]
        for j in members:
            before=mask^(1<<j)
            if not before:dp[mask,j]=ops.distance(start,ids[j]);continue
            value,k=min((float(dp[before,k])+ops.distance(ids[k],ids[j]),k) for k in members if k!=j)
            dp[mask,j]=value;previous[mask,j]=k
        costs[mask],last[mask]=min((float(dp[mask,j])+ops.distance(ids[j],end),j) for j in members)
    def path(mask):
        if not mask:return [start,end]
        order=[];state=mask;j=int(last[mask])
        while state:
            order.append(ids[j]);before=int(previous[state,j]);state^=1<<j;j=before
        return [start,*reversed(order),end]
    return {'ids':ids,'costs':costs,'demands':demands,'path':path}

def initialize(instance,initial,deadline,finalization_seconds=0.25):
    began=perf_counter()
    if finalization_seconds<0: raise ValueError('R7 finalization reserve must be nonnegative')
    remaining=max(0.,float(deadline)-began)
    if remaining<=0:
        return initial,{'stage':'R7_route_pair_construction','seconds':perf_counter()-began,
            'prefix_enumeration_seconds':0.,'finalization_seconds':0.,'configured_finalization_reserve_seconds':float(finalization_seconds),
            'finalization_reserve_seconds':0.,'deadline_seconds':max(0.,float(deadline)-began),
            'timely_complete':False,'audit':{'passed':False,'errors':['no R7 time remained; incumbent unchanged']},
            'all_candidate_pairs_and_cps_completed':False,'completed_pair_cp_cases':0,'planned_pair_cp_cases':0,
            'subset_tables':0,'pair_cp_records':[],'chosen_pairs':[],
            'exact_scope':'no R7 work started; original complete incumbent retained'}
    ops=RouteOps(instance,cache_entries=16384)
    effective_reserve=min(float(finalization_seconds),remaining*.25)
    enumeration_deadline=float(deadline)-effective_reserve
    if instance.lsp_count!=2:raise ValueError('This paired development constructor requires exactly two LSPs')
    if ops.rules.max_vehicles_per_cp is not None:
        raise ValueError('Independent pair matching requires the declared unconstrained multi-vehicle CP rule')
    routes=list(initial.second_echelon_routes)
    if any(r.collaboration_point_id or r.non_core_customers or r.outbound_customers for r in routes):
        raise ValueError('Route-pair construction starts from an independent solution')
    aa=sorted((r for r in routes if r.lsp==1),key=lambda r:r.vehicle_id)
    bb=sorted((r for r in routes if r.lsp==2),key=lambda r:r.vehicle_id)
    table={};best={};records=[];interrupted=False
    def get(start,ids,end):
        key=(start,tuple(sorted(ids)),end)
        if key not in table:table[key]=path_subsets(ops,start,ids,end,enumeration_deadline)
        return table[key]
    tasks=sorted((ops.distance(a.satellite_id,cp)+ops.distance(b.satellite_id,cp),cp,i,j)
                 for i,a in enumerate(aa) for j,b in enumerate(bb) for cp in ops.cps)
    for _,cp,i,j in tasks:
        a,b=aa[i],bb[j]
        try:
            rt.guard(enumeration_deadline)
            ap=get(a.satellite_id,a.core_customers,cp);az=get(cp,b.core_customers,a.satellite_id)
            bp=get(b.satellite_id,b.core_customers,cp);bz=get(cp,a.core_customers,b.satellite_id)
            af=len(ap['costs'])-1;bf=len(bp['costs'])-1;ma=np.arange(af+1);mb=np.arange(bf+1)
            matrix=(ap['costs']+bz['costs'][af^ma])[:,None]+(bp['costs'][bf^mb]+az['costs'])[None,:]
            matrix[bz['demands'][af^ma]>ops.vehicles[b.vehicle_id].capacity,:]=np.inf
            matrix[:,az['demands']>ops.vehicles[a.vehicle_id].capacity]=np.inf
            matrix[af,0]=np.inf # No transfer is represented by the unchanged routes.
            at=np.unravel_index(int(np.argmin(matrix)),matrix.shape);am,bm=map(int,at);length=float(matrix[at])
            gain=a.distance+b.distance-length
            records.append({'a':a.vehicle_id,'b':b.vehicle_id,'cp':cp,'tested_partitions':matrix.size-1,
                'best_two_route_distance':length,'gain':gain,'a_retained_mask':am,'b_to_a_mask':bm,
                'best_single_direction_gain':a.distance+b.distance-min(float(matrix[af,:].min()),float(matrix[:,0].min()))})
            if gain<=1e-6:continue
            aown=[c for k,c in enumerate(ap['ids']) if am&(1<<k)];aout=[c for c in ap['ids'] if c not in aown]
            ain=[c for k,c in enumerate(bp['ids']) if bm&(1<<k)];bown=[c for c in bp['ids'] if c not in ain]
            ar=ops.finish(a,path=ap['path'](am)+az['path'](bm)[1:],core=aown,outgoing=aout,incoming=ain,cp=cp)
            br=ops.finish(b,path=bp['path'](bf^bm)+bz['path'](af^am)[1:],core=bown,outgoing=ain,incoming=aout,cp=cp)
            if abs(ar.distance+br.distance-length)>1e-6:raise RuntimeError('Subset and route lengths differ')
            if (i,j) not in best or gain>best[i,j]['gain']+1e-6:
                best[i,j]={'gain':gain,'changes':{ar.vehicle_id:ar,br.vehicle_id:br},'cp':cp}
        except TimeoutError:interrupted=True;break
    enumeration_finished=perf_counter()
    gains=np.zeros((len(aa),len(bb)))
    for (i,j),value in best.items():gains[i,j]=value['gain']
    chosen=[];changes={}
    rows,cols=linear_sum_assignment(-gains)
    for i,j in zip(rows,cols):
        if gains[i,j]>1e-6:
            v=best[int(i),int(j)];changes.update(v['changes'])
            chosen.append({'a':aa[i].vehicle_id,'b':bb[j].vehicle_id,'cp':v['cp'],'gain':v['gain']})
    result=ops.solution(rt.replace_routes(routes,changes));checked=audit(instance,result)
    if not checked['passed']:raise RuntimeError(checked)
    if abs(initial.total_cost-result.total_cost-sum(x['gain'] for x in chosen))>1e-6:
        raise RuntimeError('Pair matching savings do not add to complete cost')
    finalized=perf_counter()
    timely_complete=finalized<=deadline and bool(checked.get('passed'))
    return result,{'stage':'R7_route_pair_construction','seconds':finalized-began,
        'prefix_enumeration_seconds':enumeration_finished-began,'finalization_seconds':finalized-enumeration_finished,
        'configured_finalization_reserve_seconds':float(finalization_seconds),'finalization_reserve_seconds':effective_reserve,'deadline_seconds':float(deadline-began),
        'timely_complete':timely_complete,'audit':checked,
        'initial_cost':initial.total_cost,'final_cost':result.total_cost,'gain':initial.total_cost-result.total_cost,
        'all_candidate_pairs_and_cps_completed':not interrupted,'completed_pair_cp_cases':len(records),
        'planned_pair_cp_cases':len(tasks),'subset_tables':len(table),'pair_cp_records':records,
        'chosen_pairs':chosen,'exact_scope':'fixed original vehicle loads, satellite, disjoint bilateral pairs; own-before-CP paths'}

