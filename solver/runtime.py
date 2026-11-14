"""Small process-local route operations; no imports from old workspaces."""
from dataclasses import replace
from time import perf_counter
from solution_types import SecondEchelonRoute


def guard(deadline):
    if deadline is not None and perf_counter() >= deadline:
        raise TimeoutError('Search deadline reached')


def empty_vehicle(instance, vehicle, satellite):
    return SecondEchelonRoute(vehicle.id, vehicle.lsp, satellite, None,
                              [], [], [], [satellite, satellite], 0, 0, 0.)


def replace_routes(routes, changes):
    current = {r.vehicle_id: r for r in routes}
    for vid, route in changes.items():
        if route is None:
            current.pop(vid, None)
        else:
            current[vid] = route
    return [current[k] for k in sorted(current)]

