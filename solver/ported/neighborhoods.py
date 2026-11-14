from time import perf_counter
from collections import Counter
import runtime as rt

def repair(ops,routes,pending,kind,rng,deadline,independent=False):
    current=list(routes);pending=list(pending)
    if kind==0:rng.shuffle(pending)
    while pending:
        rt.guard(deadline)
        choices=[]
        for cid in (pending[:1] if kind==0 else pending):
            options=ops.options(current,cid,deadline,independent)
            if not options:continue
            regret=options[1].delta-options[0].delta if len(options)>1 else 1e12
            choices.append((-regret if kind else 0.,options[0].delta,cid,options[0]))
        if not choices:raise ValueError('No complete route repair')
        _,_,cid,option=min(choices,key=lambda x:x[:3])
        current=ops.apply(current,option);pending.remove(cid)
    return current

def destroy(ops,routes,kind,count,rng,deadline):
    ids=ops.customers
    if kind==0:return rng.sample(ids,count)
    if kind==1:
        original=ops.total(routes);scored=[]
        for cid in ids:
            rt.guard(deadline);scored.append((original-ops.total(ops.remove(routes,[cid])),cid))
        return [cid for _,cid in sorted(scored,reverse=True)[:count]]
    seed=rng.choice(ids);remaining=sorted((c for c in ids if c!=seed),key=lambda c:ops.distance(c,seed));selected=[seed]
    while len(selected)<count:
        at=min(len(remaining)-1,int(rng.random()**3*len(remaining)));selected.append(remaining.pop(at))
    return selected

def local(ops,routes,rng,deadline,independent=False,*,commit_observer=None):
    current=list(routes);cost=ops.total(current);accepted=Counter()
    def commit(candidate,kind):
        nonlocal current,cost
        value=ops.total(candidate)
        rt.guard(deadline)
        current=candidate;cost=value;accepted[kind]+=1
        if commit_observer is not None:commit_observer(perf_counter(),kind,cost)
    try:
        if hasattr(ops,'order_refiner'):
            for r in list(current):
                changed=ops.order_refiner(ops,r,deadline)
                if changed.distance<r.distance-1e-6:
                    commit(rt.replace_routes(current,{r.vehicle_id:changed}),'exact_fixed_task_order')
            cost=ops.total(current)
        while perf_counter()<deadline:
            improved=False
            for kind in ('2-opt','relocate','neighbor_move'):
                rt.guard(deadline)
                if kind=='2-opt':
                    moves=[(r.vehicle_id,a,b) for r in current for a in range(1,len(r.path)-2) for b in range(a+1,len(r.path)-1)]
                    rng.shuffle(moves)
                    for vid,a,b in moves:
                        rt.guard(deadline);r=next(r for r in current if r.vehicle_id==vid)
                        try:changed=ops.finish(r,path=r.path[:a]+list(reversed(r.path[a:b+1]))+r.path[b+1:])
                        except ValueError:continue
                        if changed.distance<r.distance-1e-6:
                            commit(rt.replace_routes(current,{vid:changed}),kind);improved=True;break
                else:
                    ids=list(ops.customers);rng.shuffle(ids)
                    for cid in ids:
                        rt.guard(deadline);base=ops.remove(current,[cid])
                        if kind=='relocate':options=ops.options(base,cid,deadline,independent)
                        else:
                            egos=sorted((c for c in ids if c!=cid),key=lambda c:ops.distance(c,cid))[:5];rng.shuffle(egos)
                            options=[]
                            for ego in egos:options+=ops.options(base,cid,deadline,independent,force_after=ego)
                            options.sort(key=lambda o:o.delta)
                        if options and ops.total(base)+options[0].delta<cost-1e-6:
                            commit(ops.apply(base,options[0]),kind);improved=True;break
                if improved:
                    cost=ops.total(current);break
            if not improved:break
    except TimeoutError:
        pass  # Every accepted local state is already complete; keep it on timeout.
    return current,dict(accepted)

