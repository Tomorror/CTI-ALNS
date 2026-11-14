"""Explicit compatibility bindings for copied route-level neighborhoods."""
from types import SimpleNamespace
import random

from adapter import RouteOps, Option, audit, check_parameters
import runtime as rt
from ported import neighborhoods

final=SimpleNamespace(independent_audit=audit)
route_alns=SimpleNamespace(reference=SimpleNamespace(Option=Option))
route=SimpleNamespace(final=final,rt=rt,check_parameters=check_parameters,reference=neighborhoods)
LinearCPRouteOps=RouteOps


def transfer_options(ops,routes,cid,receiver,cp,deadline):
    return ops.options(routes,cid,deadline,receiver=receiver,fixed_cp=cp)


def construct_at_cp(ops,routes,transfers,cp,deadline,order_kind=0):
    # Same simultaneous-removal / regret insertion logic as recognition_module.
    if len(dict(transfers))!=len(transfers):raise ValueError('Repeated transfer order')
    servers=dict(transfers);current=ops.remove(routes,servers);pending=sorted(servers)
    while pending:
        rt.guard(deadline);choices=[]
        for cid in pending if order_kind==0 else pending[:1]:
            options=transfer_options(ops,current,cid,servers[cid],cp,deadline)
            if options:
                regret=options[1].delta-options[0].delta if len(options)>1 else 1e12
                choices.append((-regret if order_kind==0 else 0.,options[0].delta,cid,options[0]))
        if not choices:raise ValueError('No complete joint CP construction')
        _,_,cid,opt=min(choices,key=lambda row:row[:3]);current=ops.apply(current,opt);pending.remove(cid)
    ops.solution(current)  # Global two-echelon checks, not only insertion scores.
    return current


old_module=SimpleNamespace(construct_at_cp=construct_at_cp)
from ported import cp_group_move


def _fixed(ops,routes,cid,receiver,cp,deadline):
    # Reprice actual first-echelon changes, replacing the old fixed-first delta.
    company,satellite,origin=receiver
    return ops.options(routes,cid,deadline,receiver=company,fixed_cp=cp,
        origin_satellite=origin,receiver_satellite=satellite)


cp_group_move.fixed_receiver_options=_fixed
cp_group_candidate=cp_group_move.candidate
cp_groups=cp_group_move.groups


def route_search(instance,initial,parameters,seed,deadline,*,cache_entries,group_parameters,max_iterations=None):
    from ported.alns import run_routes
    return run_routes(instance,initial,parameters,seed,deadline,
                      cache_entries=cache_entries,max_iterations=max_iterations)


base=SimpleNamespace(route_search=route_search)

