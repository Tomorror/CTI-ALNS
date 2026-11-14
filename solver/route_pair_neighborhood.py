"""Joint route-pair exchange in the current ALNS state, preserving other transfers."""
from collections import OrderedDict
from time import perf_counter
import numpy as np
from route_pair_exchange import path_subsets
import runtime as rt


def tables(ops,start,ids,end,deadline):
    if not hasattr(ops,'r7_path_cache'):ops.r7_path_cache=OrderedDict()
    key=(start,tuple(sorted(ids)),end)
    cache=ops.r7_path_cache
    if key in cache:
        value=cache.pop(key);cache[key]=value;return value
    value=path_subsets(ops,start,ids,end,deadline,max_orders=12)
    cache[key]=value
    while len(cache)>128:cache.popitem(last=False)
    return value


def post_table(ops,cp,variable,mandatory,satellite,deadline):
    t=tables(ops,cp,tuple(variable)+tuple(mandatory),satellite,deadline)
    ix={c:i for i,c in enumerate(t['ids'])}
    base=sum(1<<ix[c] for c in mandatory)
    indices=np.array([base|sum(1<<ix[c] for i,c in enumerate(variable) if m&(1<<i))
                      for m in range(1<<len(variable))],dtype=int)
    return {'costs':t['costs'][indices],'demands':t['demands'][indices],
            'path':lambda mask:t['path'](int(indices[mask]))}


def evaluate_pair(ops,routes,a,b,cp,deadline):
    """Exact own-before-CP subset repartition for two fixed original loads.

    Other vehicles' outgoing/receipt tasks remain fixed. Any transfer involving
    a third vehicle fixes this pair's CP to that transfer's existing CP.
    """
    if a.lsp==b.lsp:return None
    if not(a.core_customers or a.outbound_customers) or not(b.core_customers or b.outbound_customers):
        return None # Activated-vehicle costs are fixed in this restricted subproblem.
    donor={c:r.vehicle_id for r in routes for c in r.outbound_customers}
    receiver={c:r.vehicle_id for r in routes for c in r.non_core_customers}
    aout=[c for c in a.outbound_customers if receiver[c]!=b.vehicle_id]
    bout=[c for c in b.outbound_customers if receiver[c]!=a.vehicle_id]
    ain=[c for c in a.non_core_customers if donor[c]!=b.vehicle_id]
    bin_=[c for c in b.non_core_customers if donor[c]!=a.vehicle_id]
    if (aout or ain) and cp!=a.collaboration_point_id:return None
    if (bout or bin_) and cp!=b.collaboration_point_id:return None
    av=sorted(a.core_customers+[c for c in a.outbound_customers if c not in aout])
    bv=sorted(b.core_customers+[c for c in b.outbound_customers if c not in bout])
    ap=tables(ops,a.satellite_id,av,cp,deadline)
    bp=tables(ops,b.satellite_id,bv,cp,deadline)
    az=post_table(ops,cp,bv,ain,a.satellite_id,deadline)
    bz=post_table(ops,cp,av,bin_,b.satellite_id,deadline)
    af=len(ap['costs'])-1;bf=len(bp['costs'])-1;ma=np.arange(af+1);mb=np.arange(bf+1)
    matrix=(ap['costs']+bz['costs'][af^ma])[:,None]+(bp['costs'][bf^mb]+az['costs'])[None,:]
    matrix[bz['demands'][af^ma]>ops.vehicles[b.vehicle_id].capacity,:]=np.inf
    matrix[:,az['demands']>ops.vehicles[a.vehicle_id].capacity]=np.inf
    # Exclude no exchange between this pair; the untouched routes are fallback.
    matrix[af,0]=np.inf
    at=np.unravel_index(int(np.argmin(matrix)),matrix.shape)
    length=float(matrix[at])
    if not np.isfinite(length):return None
    am,bm=map(int,at)
    aown=[c for i,c in enumerate(av) if am&(1<<i)];a_to_b=[c for c in av if c not in aown]
    b_to_a=[c for i,c in enumerate(bv) if bm&(1<<i)];bown=[c for c in bv if c not in b_to_a]
    ar=ops.finish(a,path=ap['path'](am)+az['path'](bm)[1:],core=aown,
                  outgoing=aout+a_to_b,incoming=ain+b_to_a,cp=cp)
    br=ops.finish(b,path=bp['path'](bf^bm)+bz['path'](af^am)[1:],core=bown,
                  outgoing=bout+b_to_a,incoming=bin_+a_to_b,cp=cp)
    if abs(ar.distance+br.distance-length)>1e-6:raise RuntimeError('Joint path cost mismatch')
    if hasattr(ops,'order_refiner'):
        ar=ops.order_refiner(ops,ar,deadline);br=ops.order_refiner(ops,br,deadline)
    return {'changes':{a.vehicle_id:ar,b.vehicle_id:br},'gain':a.distance+b.distance-ar.distance-br.distance,
            'fixed_partition_order_gain':length-ar.distance-br.distance,
            'a':a.vehicle_id,'b':b.vehicle_id,'cp':cp,'external_orders_fixed':len(aout+bout+ain+bin_),
            'flexible_orders':len(av)+len(bv),'partitions':matrix.size-1}


def candidate(ops,routes,rng,deadline):
    eligible=[(a,b) for a in routes for b in routes if a.lsp<b.lsp]
    rng.shuffle(eligible);best=None;tested=0;completed=0;interrupted=False
    for a,b in eligible:
        cps=sorted(ops.cps,key=lambda cp:(ops.distance(a.satellite_id,cp)+ops.distance(b.satellite_id,cp),cp))
        for cp in cps:
            try:
                rt.guard(deadline);tested+=1
                value=evaluate_pair(ops,routes,a,b,cp,deadline);completed+=1
                if value and value['gain']>1e-6 and (best is None or value['gain']>best['gain']+1e-6):best=value
            except TimeoutError:interrupted=True;break
        if interrupted:break
    if best is None:raise ValueError('No improving complete joint route-pair candidate in this window')
    result=rt.replace_routes(routes,best['changes'])
    # Original loads and all other vehicles stay fixed; full audit is in ALNS.
    if abs(ops.total(routes)-ops.total(result)-best['gain'])>1e-6:raise RuntimeError('Joint gain/full cost mismatch')
    report={k:v for k,v in best.items() if k!='changes'}
    report.update(stage='R7_joint_route_pair_neighborhood',tested_pair_cp=tested,
                  completed_pair_cp=completed,window_interrupted=interrupted)
    return result,report

