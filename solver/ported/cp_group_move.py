"""Atomic relocation of all transferred parcels at one CP, fixed final servers."""
from collections import Counter
from time import perf_counter

from compatibility import final,route_alns,rt

reference=route_alns.reference


def groups(routes):
    result={}
    for route in routes:
        if route.non_core_customers:
            result.setdefault(route.collaboration_point_id,set()).update(route.non_core_customers)
    return {cp:tuple(sorted(ids)) for cp,ids in sorted(result.items()) if len(ids)>=2}


def fixed_receiver_options(ops,routes,cid,receiver,cp,deadline):
    """Same physical options as the existing kernel, without irrelevant CPs."""
    owner=ops.nodes[cid].lsp
    if owner==receiver or not ops.policy.permits(cid,owner,receiver,cp):return []
    used={r.vehicle_id:r for r in routes};donors=[];options=[]
    for route in ops.fleet(routes,owner):
        candidate=ops.outbound(route,cid,cp,deadline)
        if candidate is not None:
            donors.append((ops.cost(candidate)-ops.cost(used.get(route.vehicle_id)),candidate))
    donors.sort(key=lambda row:(row[0],row[1].vehicle_id))
    for route in ops.fleet(routes,receiver):
        receipt=ops.delivery(route,cid,cp,deadline)
        if receipt is None:continue
        for delta,sender in donors[:2]:
            options.append(reference.Option(delta+ops.cost(receipt)-ops.cost(used.get(route.vehicle_id)),
                {sender.vehicle_id:sender,receipt.vehicle_id:receipt},receiver,cp))
    return sorted(options,key=lambda o:(o.delta,o.company,o.cp or '',tuple(sorted(o.changes))))


def repair_fixed_cp(ops,routes,ids,servers,cp,repair_kind,rng,deadline):
    pending=list(ids);current=list(routes)
    if repair_kind==0:rng.shuffle(pending)
    while pending:
        rt.guard(deadline);choices=[]
        for cid in pending[:1] if repair_kind==0 else pending:
            opts=fixed_receiver_options(ops,current,cid,servers[cid],cp,deadline)
            if not opts:continue
            regret=opts[1].delta-opts[0].delta if len(opts)>1 else 1e12
            choices.append((-regret if repair_kind else 0.,opts[0].delta,cid,opts[0]))
        if not choices:raise ValueError('No complete fixed-server CP group repair')
        _,_,cid,chosen=min(choices,key=lambda row:row[:3])
        current=ops.apply(current,chosen);pending.remove(cid)
    return current


def candidate(ops,routes,source_cp,initial,repair_kind,rng,deadline):
    """Completed alternatives only; inputs never mutated; return best tested CP."""
    eligible=groups(routes)
    if source_cp not in eligible:raise ValueError('No multi-order transfer group at source CP')
    ids=eligible[source_cp]
    origins={cid:r.satellite_id for r in routes for cid in r.outbound_customers if cid in ids}
    servers={cid:(r.lsp,r.satellite_id,origins[cid]) for r in routes for cid in r.non_core_customers if cid in ids}
    partial=ops.remove(routes,ids)
    best=None;best_cost=float('inf');best_cp=None;stats=Counter()
    started=perf_counter()
    for cp in ops.cps:
        if cp==source_cp:continue
        if perf_counter()>=deadline:stats['interrupted_targets']+=1;break
        stats['attempted_targets']+=1
        try:
            alternative=repair_fixed_cp(ops,partial,ids,servers,cp,repair_kind,rng,deadline)
            solution=ops.solution(alternative,initial)
            checked=final.independent_audit(ops.ins,solution)
            if not checked['passed']:raise RuntimeError(checked)
            rt.guard(deadline)
            value=ops.total(alternative);stats['completed_targets']+=1
            if value<best_cost-1e-9:
                best,best_cost,best_cp=alternative,value,cp
        except ValueError:stats['infeasible_targets']+=1
        except TimeoutError:stats['interrupted_targets']+=1;break
    report=dict(source_cp=source_cp,target_cp=best_cp,orders=list(ids),fixed_servers=servers,
        statistics=dict(stats),seconds=perf_counter()-started,
        old_route_cost=ops.total(routes),candidate_route_cost=best_cost if best is not None else None)
    if best is None:raise ValueError('No completed alternative CP group candidate')
    return best,report

