"""Shared fixed-task route ordering under CP precedence and segment capacity."""
import numpy as np
import runtime as rt


def optimize(ops,r,deadline):
    rt.guard(deadline)
    if not hasattr(ops,'order_cache'):ops.order_cache={}
    ops.metrics['ordering_requests']+=1
    key=(r.vehicle_id,r.satellite_id,r.collaboration_point_id,tuple(sorted(r.core_customers)),
         tuple(sorted(r.non_core_customers)),tuple(sorted(r.outbound_customers)))
    if key in ops.order_cache:
        ops.metrics['ordering_cache_hits']+=1
        changed=ops.finish(r,path=ops.order_cache[key])
        return changed if changed.distance<r.distance-1e-9 else ops.finish(r)
    nodes=sorted(r.core_customers+r.non_core_customers)+([r.collaboration_point_id] if r.collaboration_point_id else [])
    n=len(nodes)
    if n>15:
        ops.metrics['ordering_over_limit']+=1;return ops.finish(r)
    if not n:return ops.finish(r)
    cp=r.collaboration_point_id;cp_bit=(1<<(n-1)) if cp else 0;full=(1<<n)-1
    demands=[ops.demand.get(c,0) for c in nodes];delivered=np.zeros(full+1,dtype=int)
    own_mask=sum(1<<i for i,c in enumerate(nodes) if c in r.core_customers)
    incoming=set(r.non_core_customers)
    initial=sum(ops.demand[c] for c in r.core_customers+r.outbound_customers)
    change=sum(ops.demand[c] for c in incoming)-sum(ops.demand[c] for c in r.outbound_customers)
    q=ops.vehicles[r.vehicle_id].capacity
    for mask in range(1,full+1):
        bit=mask&-mask;delivered[mask]=delivered[mask^bit]+demands[bit.bit_length()-1]
    dp=np.full((full+1,n),np.inf);prev=np.full((full+1,n),-1,dtype=np.int16)
    for mask in range(full):
        rt.guard(deadline)
        load=initial-int(delivered[mask])+(change if mask&cp_bit else 0)
        for j,c in enumerate(nodes):
            if mask&(1<<j):continue
            if c==cp:
                if ops.rules.own_delivery_before_cp and mask&own_mask!=own_mask:continue
                new_load=load+change
            else:
                if c in incoming and not mask&cp_bit:continue
                new_load=load-demands[j]
            if not 0<=new_load<=q:continue
            state=mask|(1<<j)
            if not mask:value=ops.distance(r.satellite_id,c);source=-1
            else:value,source=min((float(dp[mask,k])+ops.distance(nodes[k],c),k) for k in range(n) if mask&(1<<k))
            if value<dp[state,j]-1e-12:dp[state,j]=value;prev[state,j]=source
    value,j=min((float(dp[full,k])+ops.distance(nodes[k],r.satellite_id),k) for k in range(n))
    if not np.isfinite(value):raise RuntimeError('No legal ordering for a feasible route')
    order=[];mask=full
    while mask:
        order.append(nodes[j]);before=int(prev[mask,j]);mask^=1<<j;j=before
    changed=ops.finish(r,path=[r.satellite_id,*reversed(order),r.satellite_id])
    if changed.distance>r.distance+1e-6:raise RuntimeError('Exact ordering lost incumbent')
    rt.guard(deadline) # Incomplete/timed-out tables never enter the cache.
    if len(ops.order_cache)>=2048:ops.order_cache.pop(next(iter(ops.order_cache)))
    ops.order_cache[key]=tuple(changed.path);ops.metrics['ordering_completed']+=1
    if changed.distance<r.distance-1e-9:ops.metrics['ordering_improved']+=1;return changed
    return ops.finish(r)

