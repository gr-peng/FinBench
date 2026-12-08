"""Check catalogue migration bounds by enumerating compatible quote worlds."""

import argparse
import json
from collections import Counter
from functools import cache
from itertools import product

from financial_choice_branch_history import VERSIONS
from financial_choice_branch_transfer import OUT as PRIOR
from financial_choice_catalog_shocks import OUT, SHOCKS, change, republish, selected_offer
from financial_choice_proof import UNKNOWN
from financial_choice_route_transfer_panel import holdout
from sqlite_financial_contract_transfer import billing


class Worlds:
    def __init__(self, snapshot):
        self.roles = {r: i for i, r in enumerate(snapshot.quote.required)}
        self.worlds = tuple(product(*((0, 1) if bit == UNKNOWN else (bit,) for bit in snapshot.state)))
        self.all = (1 << len(self.worlds)) - 1
        smallest = []
        for world in self.worlds:
            prices = snapshot.quote.prices(world)
            smallest.append({a for a in snapshot.actions if prices[a] == min(prices.values())})

        @cache
        def support(roles):
            positions = tuple(self.roles[r] for r in sorted(roles))
            cells = {}
            for i, (world, actions) in enumerate(zip(self.worlds, smallest, strict=True)):
                key = tuple(world[j] for j in positions)
                mask, common = cells.get(key, (0, actions))
                cells[key] = mask | (1 << i), common & actions
            return sum(mask for mask, common in cells.values() if common)

        @cache
        def true(role):
            return sum(1 << i for i, world in enumerate(self.worlds) if world[self.roles[role]])

        self.support, self.true = support, true

    def check_plan(self, catalogue, policy, cap, *, must_observe=frozenset()):
        """Return the exact coverage mask and across-world purchase cost."""
        lookup = {p.name: p for p in catalogue}
        before = self.support(frozenset())
        if "fixed" in policy:
            orders = tuple(lookup[name] for name in policy["fixed"])
            if not orders:
                if must_observe:
                    raise ValueError("The policy never paid for a required observation")
                return before, 0
            first, *rest = orders
            guard, low, high = None, (rest[0] if rest else None), (rest[0] if rest else None)
        else:
            first, guard = lookup[policy["first"]], policy["condition"]
            if guard not in first.roles:
                raise ValueError("Policy selected an unpaid observation as a guard")
            low = lookup[policy["no"]] if policy["no"] is not None else None
            high = lookup[policy["yes"]] if policy["yes"] is not None else None
        if any(p == first or first.fee + (p.fee if p else 0) > cap for p in (low, high)):
            raise ValueError("Policy used an unauthorized fee or paid twice for a product")
        paid = self.support(frozenset(first.roles)) if must_observe <= set(first.roles) else 0
        yes = self.true(guard) if guard is not None else 0
        total = first.fee * (len(self.worlds) if must_observe else (self.all & ~before).bit_count())
        covered = 0
        for selected, mask in ((low, self.all ^ yes), (high, yes)):
            scope = frozenset(first.roles)
            if selected is not None:
                scope |= frozenset(selected.roles)
                total += selected.fee * (mask & ~paid).bit_count()
            if not must_observe <= scope:
                raise ValueError("A continuation never paid for all required observations")
            covered |= self.support(scope) & mask
        return covered, total

    def possible(self, catalogue, cap, protected):
        """Compare all affordable one/two-order policies and contingent continuations."""
        if not protected & ~self.support(frozenset()):
            return True
        for first in catalogue:
            if first.fee > cap:
                continue
            first_scope = frozenset(first.roles)
            suffixes = [self.support(first_scope)]
            suffixes.extend(self.support(first_scope | frozenset(second.roles)) for second in catalogue
                            if second != first and first.fee + second.fee <= cap)
            if any(not protected & ~after for after in suffixes):
                return True
            for guard in first_scope:
                yes = self.true(guard)
                left, right = protected & yes, protected & ~yes
                if any(not left & ~after for after in suffixes) and any(not right & ~after for after in suffixes):
                    return True
        return False


def verify():
    source = billing.load(PRIOR)["layout_results"]
    data = billing.load(OUT)["layouts"]
    total = Counter()
    for snapshot in holdout():
        table = Worlds(snapshot)
        cap = min(snapshot.caps)
        versions = source[snapshot.name]["arms"]
        protected = 0
        for name in ("fixed", *VERSIONS):
            mask, _ = table.check_plan(snapshot.offers, versions[name]["plan"], cap)
            protected |= mask
        target = selected_offer(versions["complete"]["plan"], snapshot.offers)
        for shape in SHOCKS:
            recorded = data[snapshot.name][shape]
            changed = change(snapshot, target, shape)
            prefix = f"{snapshot.name} {shape}"
            if protected.bit_count() != recorded["protected"]:
                raise ValueError(f"{prefix} history count disagrees with ordinary quote-price enumeration")
            gap = protected & ~table.support(frozenset(r for p in changed for r in p.roles))
            if gap.bit_count() != recorded["information_loss"]:
                raise ValueError(f"{prefix} misclassified unavailable evidence")
            possible = table.possible(changed, cap, protected)
            if possible != (recorded["guarded"] is not None):
                raise ValueError(f"{prefix} misclassified same-limit feasibility")
            delta = recorded["additional_limit"]
            if delta is not None:
                if not table.possible(changed, cap + delta, protected) or table.possible(changed, cap + delta - 1, protected):
                    raise ValueError(f"{prefix} exceeded the minimum additional limit")
            elif not possible and not gap and table.possible(changed, sum(p.fee for p in changed), protected):
                raise ValueError(f"{prefix} mislabeled a bounded-budget failure")
            for arm, terms, limit in (("guarded", changed, cap), ("unguarded", changed, cap),
                                      ("top_up", changed, cap + (delta or 0)),
                                      ("republished", republish(snapshot.offers, changed), cap)):
                found = recorded[arm]
                if found is None:
                    continue
                mask, cost = table.check_plan(terms, found["policy"], limit)
                lost = (protected & ~mask).bit_count()
                if (mask.bit_count(), cost) != (found["coverage"], found["fee"]) or lost != (
                    recorded["unguarded_lost"] if arm == "unguarded" else 0
                ):
                    raise ValueError(f"{prefix} disagreed with the recorded {arm} certificate")
            total[shape] += len(table.worlds)
    return total


def verify_native():
    from financial_choice_branch_native import ARMS, TRACES, terminal_snapshot
    from financial_choice_catalog_shocks_native import OUT as NATIVE, read_policy
    from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
    from financial_choice_route_transfer_native import panel

    signed = billing.load(NATIVE.with_name(f"{NATIVE.stem}_diagnostics_traces.json"))
    archive = {(r["episode"], r["arm"]): r["modes"][RETRY_MENU_BUNDLE_MINIMUM] for r in billing.load(TRACES)
               if r["arm"] != "heuristic"}
    by_case = {r["episode"]: r["modes"][RETRY_MENU_BUNDLE_MINIMUM]["chain"][-1] for r in signed}
    totals = Counter()
    for case in panel(terminal_evidence=True):
        incumbent = archive[case.name, "adaptive_all"]
        snapshot = terminal_snapshot(case, incumbent)
        table = Worlds(snapshot)
        cap = min(snapshot.caps)
        protected = 0
        for arm in ("fixed", *ARMS):
            policy = read_policy(archive[case.name, arm])
            coverage, _ = table.check_plan(snapshot.offers, policy, cap)
            protected |= coverage
        target = selected_offer(read_policy(incumbent), snapshot.offers)
        for shape in SHOCKS:
            name = f"{case.name}-{shape.replace('_', '-')}"
            record = by_case[name]
            trace = record["bundle_symbolic"]
            migration = trace["migration"]
            catalogue = change(snapshot, target, shape)
            possible = table.possible(catalogue, cap, protected)
            if (migration["status"] == "certified") != possible:
                raise ValueError(f"{name} signed an incorrect feasibility finding")
            if possible:
                covered, _ = table.check_plan(catalogue, migration["policy"], cap)
                if protected & ~covered or covered.bit_count() != trace["covered"]:
                    raise ValueError(f"{name} signed a policy with a mismatched certificate")
            else:
                diagnosis = migration["diagnosis"]
                support = table.support(frozenset(role for offer in catalogue for role in offer.roles))
                missing = (protected & ~support).bit_count()
                if missing:
                    expected_barrier = "evidence"
                elif table.possible(catalogue, sum(offer.fee for offer in catalogue), protected):
                    expected_barrier = "budget"
                else:
                    expected_barrier = "policy_class"
                if diagnosis["barrier"] != expected_barrier or diagnosis["missing_worlds"] != missing:
                    raise ValueError(f"{name} signed the wrong repair classification")
                if expected_barrier == "budget":
                    delta = diagnosis["additional_limit"]
                    repaired, _ = table.check_plan(catalogue, diagnosis["candidate"], cap + delta)
                    if protected & ~repaired or table.possible(catalogue, cap + delta - 1, protected):
                        raise ValueError(f"{name} signed an invalid minimum repair quote")
                if record["purchases"]:
                    raise ValueError(f"{name} paid for an unauthorized repair")
                totals[expected_barrier] += 1
            totals["cases"] += 1
            totals["worlds"] += len(table.worlds)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify_native() if args.native else verify()))
