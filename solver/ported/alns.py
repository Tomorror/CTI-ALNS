from collections import Counter
from copy import deepcopy
import math,random
from time import perf_counter
from adapter import RouteOps,check_parameters,audit as _audit
from types import SimpleNamespace
from ported import neighborhoods as reference
import runtime as rt
final=SimpleNamespace(independent_audit=_audit)

def run_routes(instance, initial_solution, parameters, seed, deadline, *,
               cache_entries=0, policy=None, independent=False, max_iterations=None,
               group_mode='disabled',group_seconds=.15,optimized_evaluation=False,exact_route_ordering=False,
               observer=None):
    """Keep complete route state; deadline covers all candidate evaluation/search.

    Final independent audit belongs to the caller and must never improve routes.
    max_iterations enables deterministic fixed-work comparisons with local_seconds=0.
    """
    check_parameters(parameters)
    if group_mode not in ('disabled','repair','preserve_routes','route_pair_joint') or group_seconds<=0:
        raise ValueError('Invalid explicit group neighborhood settings')
    if max_iterations is not None and (not isinstance(max_iterations, int) or max_iterations < 0):
        raise ValueError('max_iterations must be a nonnegative integer')
    start = perf_counter()
    if optimized_evaluation:
        from candidate_evaluation import OptimizedRouteOps
        ops=OptimizedRouteOps(instance,cache_entries=cache_entries,policy=policy)
    else:ops = RouteOps(instance, cache_entries=cache_entries, policy=policy)
    if exact_route_ordering:
        from exact_route_order import optimize
        ops.order_refiner=optimize
    for cid, a in initial_solution.assignments.items():
        company = instance.node_by_id[a.clustered_satellite_id].lsp
        if not ops.policy.permits(cid, instance.node_by_id[cid].lsp, company, a.collaboration_point_id):
            raise ValueError('Initial assignment violates search policy')
    initial_check = final.independent_audit(instance, initial_solution)
    if not initial_check['passed']:
        raise ValueError(initial_check)
    if independent and any(not a.is_core for a in initial_solution.assignments.values()):
        raise ValueError('Independent search cannot start with transferred orders')
    current = list(deepcopy(initial_solution.second_echelon_routes))
    best = list(current)
    current_cost = best_cost = ops.total(current)
    constant_first_cost = 0.0  # total() includes rebuilt first echelon for every candidate.
    rng = random.Random(seed)
    temperature = parameters['initial_temperature']
    nd=3 if group_mode=='disabled' else 4
    weights_d = [1.] * nd; weights_r = [1.] * 2
    scores_d = [0.] * nd; scores_r = [0.] * 2
    counts_d = [0] * nd; counts_r = [0] * 2
    group_calls=[];group_stats=Counter()
    trace = [dict(iteration=0, elapsed=0., best_cost=best_cost + constant_first_cost, outcome='initial')]
    observed_cost=best_cost
    if observer is not None:observer(perf_counter()-start,initial_solution)
    def observe_best(complete_solution):
        nonlocal observed_cost
        if observer is not None and complete_solution.total_cost<observed_cost-1e-6:
            observer(perf_counter()-start,complete_solution)
            observed_cost=complete_solution.total_cost
    completed = attempts = failed = accepted = 0
    local_counts = Counter(); stages = Counter();local_commits=[]
    removal_count = min(len(ops.customers), max(1, math.ceil(parameters['removal_fraction'] * len(ops.customers))))
    while perf_counter() < deadline and (max_iterations is None or completed < max_iterations):
        attempts += 1
        eligible={}
        if group_mode!='disabled' and not independent:
            from compatibility import cp_groups
            eligible=({'route_pairs':[]} if group_mode=='route_pair_joint' else cp_groups(current))
        available=[0,1,2]+([3] if eligible else [])
        destroy = rng.choices(available, weights=[weights_d[k] for k in available])[0]
        repair = rng.choices(range(2), weights=weights_r)[0]
        reward = 0.; outcome = 'rejected';ids=[]
        try:
            if destroy==3:
                from compatibility import cp_group_candidate
                from cp_group_preserve import candidate as preserve_candidate
                source=rng.choice(sorted(eligible));ids=list(eligible[source]);phase=perf_counter()
                group_stats['attempted']+=1
                try:
                    function=cp_group_candidate if group_mode=='repair' else preserve_candidate
                    try:
                        if group_mode=='route_pair_joint':
                            from route_pair_neighborhood import candidate as joint_candidate
                            candidate,report=joint_candidate(ops,current,rng,min(deadline,phase+group_seconds))
                        else:candidate,report=function(ops,current,source,initial_solution,repair,rng,min(deadline,phase+group_seconds))
                    except TimeoutError:
                        if perf_counter()>=deadline:raise
                        raise ValueError('Bounded CP group call timed out')
                    group_calls.append({'iteration':completed+1,**report});group_stats['complete']+=1
                finally:stages['group_seconds']+=perf_counter()-phase
            else:
                phase = perf_counter()
                try:
                    ids = reference.destroy(ops, current, destroy, removal_count, rng, deadline)
                    partial = ops.remove(current, ids)
                finally:
                    stages['destroy_seconds'] += perf_counter() - phase
                phase = perf_counter()
                try:
                    candidate = reference.repair(ops, partial, ids, repair, rng, deadline, independent)
                finally:
                    stages['repair_seconds'] += perf_counter() - phase
            rt.guard(deadline)
            phase = perf_counter()
            solution = ops.solution(candidate, initial_solution)
            checked = final.independent_audit(instance, solution)
            stages['candidate_audit_seconds'] += perf_counter() - phase
            if not checked['passed']:
                raise RuntimeError(checked)
            rt.guard(deadline)  # Do not accept a candidate whose audit overran.
            value = ops.total(candidate); delta = value - current_cost
            rt.guard(deadline)
            if delta <= 0 or rng.random() < math.exp(-delta / max(temperature, 1e-12)):
                accepted += 1; current = candidate; current_cost = value
                if destroy==3:group_stats['accepted']+=1
                reward = parameters['reward_accepted']; outcome = 'accepted'
                if delta < -1e-6:
                    reward = parameters['reward_improved']; outcome = 'improved_current'
                if value < best_cost - 1e-6:
                    if destroy==3:
                        group_stats['new_best']+=1;group_stats['immediate_best_gain']+=best_cost-value
                    best = candidate; best_cost = value
                    reward = parameters['reward_best']; outcome = 'best'
                    observe_best(solution)
        except ValueError:
            failed += 1; reward = -2.; outcome = 'infeasible_repair'
        except TimeoutError:
            break
        completed += 1
        scores_d[destroy] += reward; counts_d[destroy] += 1
        if destroy!=3:scores_r[repair] += reward;counts_r[repair] += 1
        if completed % parameters['segment'] == 0:
            for weights, scores, counts in ((weights_d, scores_d, counts_d), (weights_r, scores_r, counts_r)):
                for i in range(len(weights)):
                    if counts[i]:
                        weights[i] = max(.05, (1 - parameters['reaction']) * weights[i]
                                         + parameters['reaction'] * max(0, scores[i] / counts[i]))
                    scores[i] = 0.; counts[i] = 0
        if parameters['local_seconds'] > 0 and completed % parameters['local_interval'] == 0:
            phase = perf_counter()
            local_end = min(deadline, phase + parameters['local_seconds'])
            candidate, moves = reference.local(ops, current, rng, local_end, independent,
                commit_observer=lambda at,kind,cost:local_commits.append(dict(
                    iteration=completed,elapsed=at-start,local_deadline=local_end-start,kind=kind,cost=cost)))
            stages['local_seconds'] += perf_counter() - phase
            # local() returns its last complete commit even when its local window fills.
            # Only the total method deadline controls whether its full audit may be submitted.
            if perf_counter()>=deadline:
                trace.append(dict(iteration=completed,elapsed=perf_counter()-start,
                    best_cost=best_cost,outcome='local_total_deadline_discarded'))
                break
            phase = perf_counter()
            local_solution=ops.solution(candidate,initial_solution)
            checked = final.independent_audit(instance, local_solution)
            local_cost=ops.total(candidate)
            stages['candidate_audit_seconds'] += perf_counter() - phase
            if not checked['passed']:
                raise RuntimeError(checked)
            if perf_counter()>=deadline:
                trace.append(dict(iteration=completed,elapsed=perf_counter()-start,
                    best_cost=best_cost,outcome='local_audit_over_total_deadline'))
                break
            current = candidate; current_cost = local_cost; local_counts.update(moves)
            if current_cost < best_cost - 1e-6:
                best = current; best_cost = current_cost; outcome = 'local_best'
                observe_best(local_solution)
        temperature *= parameters['cooling_rate']
        trace.append(dict(iteration=completed, elapsed=perf_counter() - start,
                          best_cost=best_cost + constant_first_cost,
                          current_cost=current_cost + constant_first_cost,
                          temperature=temperature, outcome=outcome,
                          destroy=destroy, repair=repair, removed=len(ids)))
    solution = ops.solution(best, initial_solution)
    if solution.total_cost > initial_solution.total_cost + 1e-6:
        raise RuntimeError('Lost incumbent')
    return solution, dict(completed_iterations=completed, attempted_iterations=attempts,
        failed_candidates=failed, accepted=accepted, elapsed=perf_counter() - start,
        termination=('iteration_limit' if max_iterations is not None and completed >= max_iterations else 'time_limit'),
        initial_cost=initial_solution.total_cost, best_cost=solution.total_cost,
        actual_removal_count=removal_count, insertion_vehicle_evaluations=ops.candidates,
        local_acceptances=dict(local_counts), local_commits=local_commits, stage_seconds=dict(stages),
        insertion_metrics=dict(ops.metrics), cache_entries=cache_entries, trace=trace,
        group_mode=group_mode,group_seconds=group_seconds,group_statistics=dict(group_stats),group_calls=group_calls,
        optimized_evaluation=optimized_evaluation,exact_route_ordering=exact_route_ordering)

