"""Same-CP transfer group: keep all parcel tasks and offer route-preserving moves."""
from time import perf_counter
from adapter import RouteOps,audit
import runtime as rt

def fixed_routes_at_cp(ops,routes,source,target,deadline):
    if source==target:return list(routes)
    affected=[r for r in routes if r.collaboration_point_id==source]
    if not affected:raise ValueError('No source CP tasks')
    if any(r.collaboration_point_id==target for r in routes):
        # This case is still checked globally; no artificial CP capacity increase.
        pass
    result=[]
    for r in routes:
        rt.guard(deadline)
        if r.collaboration_point_id!=source:result.append(r);continue
        path=[n for n in r.path if n!=source];best=None
        for at in range(1,len(path)):
            rt.guard(deadline)
            try:new=ops.finish(r,path=path[:at]+[target]+path[at:],cp=target)
            except ValueError:continue
            key=(new.distance,tuple(new.path))
            if best is None or key<best[0]:best=(key,new)
        if best is None:raise ValueError('No feasible route-preserving CP position')
        result.append(best[1])
    solution=ops.solution(result);checked=audit(ops.ins,solution)
    if not checked['passed']:raise RuntimeError(checked)
    return result

def candidate(ops,routes,source,initial,repair_kind,rng,deadline):
    from compatibility import cp_group_candidate
    begin=perf_counter();best=None;best_value=float('inf');targets=[]
    # A complete cheap candidate survives if the later group repair times out.
    for target in ops.cps:
        if target==source:continue
        try:
            changed=fixed_routes_at_cp(ops,routes,source,target,deadline);value=ops.total(changed)
            targets.append({'target_cp':target,'complete':True,'cost':value})
            if value<best_value:best=changed;best_value=value
        except ValueError:targets.append({'target_cp':target,'complete':False})
        except TimeoutError:break
    repair_report=None
    try:
        if perf_counter()<deadline:
            rebuilt,repair_report=cp_group_candidate(ops,routes,source,initial,repair_kind,rng,deadline)
            value=ops.total(rebuilt)
            if value<best_value:best=rebuilt;best_value=value
    except (ValueError,TimeoutError):pass
    if best is None:raise ValueError('No complete CP group alternative')
    return best,{'source_cp':source,'seconds':perf_counter()-begin,'route_preserving_targets':targets,
        'reconstruction':repair_report,'candidate_route_cost':best_value,'old_route_cost':ops.total(routes)}

