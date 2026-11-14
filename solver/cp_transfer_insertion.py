"""CP transfer options shared by greedy and regret-2 repair."""

from adapter import Option
from candidate_evaluation import OptimizedRouteOps
import runtime as rt


def append_transfer_options(ops, routes, cid, deadline, force_after, receiver,
                            fixed_cp, origin_satellite, receiver_satellite,
                            owner, before, context, answer):
    """Append paired route changes using the caller's cost context."""
    for cp in ([fixed_cp] if fixed_cp else ops.cps):
        rt.guard(deadline)
        donors = [
            candidate for route in ops.fleet(routes, owner)
            if (origin_satellite is None or route.satellite_id == origin_satellite)
            and (candidate := ops.outbound(route, cid, cp, deadline)) is not None
        ]
        for company in ops.satellite:
            if company == owner or (receiver is not None and company != receiver):
                continue
            if not ops.policy.permits(cid, owner, company, cp):
                continue
            for route in ops.fleet(routes, company):
                if receiver_satellite is not None and route.satellite_id != receiver_satellite:
                    continue
                receipt = ops.delivery(route, cid, cp, deadline, force_after)
                if receipt is None:
                    continue
                for donor in donors:
                    changes = {donor.vehicle_id: donor, receipt.vehicle_id: receipt}
                    try:
                        value = ops._changed_total(context, changes)
                    except ValueError:
                        continue
                    answer.append(Option(value - before, changes, company, cp))


class TransferInsertionRouteOps(OptimizedRouteOps):
    def options(self, routes, cid, deadline, independent=False, force_after=None,
                receiver=None, fixed_cp=None, origin_satellite=None, receiver_satellite=None):
        owner = self.nodes[cid].lsp
        before = self.total(routes)
        context = self._context(routes)
        answer = []
        if receiver is None or receiver == owner:
            for route in self.fleet(routes, owner):
                if origin_satellite is not None and route.satellite_id != origin_satellite:
                    continue
                changed = self.delivery(route, cid, None, deadline, force_after)
                if changed is None:
                    continue
                changes = {route.vehicle_id: changed}
                try:
                    value = self._changed_total(context, changes)
                except ValueError:
                    continue
                answer.append(Option(value - before, changes, owner, None))
        if not independent:
            append_transfer_options(
                self, routes, cid, deadline, force_after, receiver, fixed_cp,
                origin_satellite, receiver_satellite, owner, before, context, answer,
            )
        return sorted(answer, key=lambda o: (
            o.delta, o.company, o.cp or '', tuple(sorted(o.changes)),
            tuple(tuple(route.path) for _, route in sorted(o.changes.items())),
        ))
