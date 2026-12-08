"""Buy signed semantic observations only against the current verification wallet."""

import json
from dataclasses import dataclass

from financial_choice_catalog_migration import migrate, validate_role_bridge
from financial_choice_semantic_proof_archive import reaches_bound
from financial_choice_semantic_tree import SemanticTree, certify_unqueried, semantic_tree
from finch_release_revalidation import encoding
from finch_symbolic_exposure import DiagramCapacity


@dataclass(frozen=True)
class SemanticProbe:
    name: str
    fee: int
    answers: dict

    def possible(self, answer, candidates=None):
        names = self.answers if candidates is None else candidates
        return tuple(name for name in names if answer in self.answers[name])


class SemanticPurchase:
    def __init__(self, source, current, offer, actual):
        required = {"bridges", "probes", "policy"}
        options = ("proof_screen", "proof_archive", "proof_transport", "proof_dominance")
        if (not isinstance(offer, dict) or not required <= offer.keys() <= required | {"max_queries", "proof_history", *options}
                or not isinstance(offer["bridges"], dict) or len(offer["bridges"]) < 2
                or any(type(name) is not str or not name for name in offer["bridges"])
                or offer["policy"] not in ("union", "always", "adaptive", "greedy")
                or any(option in offer and (type(offer[option]) is not bool
                       or "max_queries" not in offer or offer["policy"] != "adaptive") for option in options)
                or (offer.get("proof_transport", False) and not offer.get("proof_archive", False))
                or (offer.get("proof_dominance", False) and not offer.get("proof_transport", False))
                or not isinstance(offer["probes"], dict) or not offer["probes"]):
            raise ValueError("Invalid semantic verification authority")
        self.bridges = {name: validate_role_bridge(source, current, bridge) for name, bridge in offer["bridges"].items()}
        self.policy = offer["policy"]
        self.proof_screen = offer.get("proof_screen", False)
        self.proof_archive = offer.get("proof_archive", False)
        self.proof_transport = offer.get("proof_transport", False)
        self.proof_dominance = offer.get("proof_dominance", False)
        self.proof_history = offer.get("proof_history")
        if "proof_history" in offer:
            history = self.proof_history
            if (not self.proof_dominance or not isinstance(history, dict)
                    or not {"count", "bytes", "policy", "forward"} <= history.keys() <= {
                        "count", "bytes", "policy", "forward", "resolved_bytes"
                    }
                    or any(type(history[key]) is not int or history[key] <= 0 for key in ("count", "bytes"))
                    or ("resolved_bytes" in history
                        and (type(history["resolved_bytes"]) is not int or history["resolved_bytes"] <= 0))
                    or history["policy"] not in ("scan", "match") or type(history["forward"]) is not bool):
                raise ValueError("Invalid signed semantic proof history limits")
        self.multistep = "max_queries" in offer
        self.max_queries = offer.get("max_queries", 1)
        if type(self.max_queries) is not int or not 1 <= self.max_queries <= len(offer["probes"]):
            raise ValueError("The query horizon must fit the signed probe set")
        if type(actual) is str:
            bridge, observed = actual, {}
        elif isinstance(actual, dict) and actual.keys() == {"bridge", "answers"}:
            bridge, observed = actual["bridge"], actual["answers"]
        else:
            raise ValueError("Invalid semantic witness")
        if (type(bridge) is not str or bridge not in self.bridges or not isinstance(observed, dict)
                or observed.keys() - offer["probes"].keys()):
            raise ValueError("The semantic witness must match a signed hypothesis and probe set")
        self.probes = {}
        self._answers = {}
        for name, probe in offer["probes"].items():
            if (type(name) is not str or not name or not isinstance(probe, dict) or probe.keys() != {"fee", "answers"}
                    or type(probe["fee"]) is not int or not 0 < probe["fee"]
                    or not isinstance(probe["answers"], dict) or probe["answers"].keys() != self.bridges.keys()):
                raise ValueError("The semantic quote must name both outcomes and a signed positive price")
            answers = {}
            for candidate, raw in probe["answers"].items():
                values = (raw,) if type(raw) is bool else raw
                if (not isinstance(values, (list, tuple)) or not values
                        or any(type(answer) is not bool for answer in values) or len(set(values)) != len(values)
                        or len(values) > 1 and not self.multistep):
                    raise ValueError("Semantic responses must use signed Boolean outcomes")
                answers[candidate] = frozenset(values)
            if set().union(*answers.values()) != {False, True}:
                raise ValueError("The semantic quote must cover both answers")
            allowed = answers[bridge]
            answer = observed.get(name, next(iter(allowed)) if len(allowed) == 1 else None)
            if type(answer) is not bool or answer not in allowed:
                raise ValueError("An observed semantic response must be possible under the declared witness")
            self._answers[name] = answer
            self.probes[name] = SemanticProbe(name, probe["fee"], answers)

    def initialize(self, db):
        db.execute("""
            CREATE TABLE semantic_observations (
                attempt TEXT REFERENCES jobs(attempt), probe TEXT NOT NULL,
                catalog INTEGER NOT NULL, fee INTEGER NOT NULL CHECK(fee > 0),
                answer INTEGER NOT NULL CHECK(answer IN (0,1)), PRIMARY KEY (attempt, probe)
            )
        """)
        if self.proof_archive:
            db.execute("CREATE TABLE semantic_proofs (attempt TEXT PRIMARY KEY REFERENCES jobs(attempt), body BLOB NOT NULL)")

    def receipt(self, db, attempt):
        if not self.proof_archive:
            return None
        row = db.execute("SELECT body FROM semantic_proofs WHERE attempt=?", (attempt,)).fetchone()
        return None if row is None else json.loads(row[0])

    def store_receipt(self, db, attempt, receipt):
        db.execute("INSERT INTO semantic_proofs VALUES (?,?)", (attempt, encoding(receipt)))

    def cash_spent(self, db):
        return db.execute("SELECT coalesce(sum(fee),0) FROM semantic_observations").fetchone()[0]

    def charges(self, db, attempt):
        return [(probe, lease, fee, bool(answer)) for probe, lease, fee, answer in db.execute(
            "SELECT probe,catalog,fee,answer FROM semantic_observations WHERE attempt=? ORDER BY rowid", (attempt,)
        )]

    def buy(self, db, attempt, lease, budget, probe):
        budget.advance(probe.fee)
        answer = self._answers[probe.name]
        db.execute("INSERT INTO semantic_observations VALUES (?,?,?,?,?)", (attempt, probe.name, lease, probe.fee, answer))
        return answer

    def plan(self, db, attempt, lease, budget, planner, products, caps, rates, roots, *, allow_screen=True, prior=None,
             archive_lookup=None):
        all_bridges = tuple(self.bridges)
        spent = self.charges(db, attempt)
        checked = 0
        cached = {}
        upper_by_limit = {}
        planning_runs = 0
        rejected_by_scope = 0

        def solve(names, balance, floor=None):
            nonlocal checked, planning_runs, rejected_by_scope
            protected = 0
            for name in names:
                protected = planner.diagram.unite(protected, roots[name])
            key = protected, balance, floor
            if key not in cached:
                limit = min(balance)
                if limit not in upper_by_limit:
                    roles = frozenset(role for offer in products if offer.fee <= limit for role in offer.roles)
                    upper_by_limit[limit] = planner.diagram.negate(planner.support(roles))
                if planner.diagram.intersect(protected, upper_by_limit[limit]):
                    rejected_by_scope += 1
                    cached[key] = protected, (), None
                else:
                    reference, plan, count = migrate(planner, products, balance, rates, protected, coverage_floor=floor)
                    checked += count
                    planning_runs += 1
                    cached[key] = protected, reference, plan
            return cached[key]

        def result(solution, used, answer=None):
            return (*solution, checked, {"decision": used, "answer": answer, "planning_runs": planning_runs,
                                        "rejected_by_scope": rejected_by_scope})

        if self.multistep:
            return self.plan_queries(db, attempt, lease, budget, caps, planner.worlds, spent, solve, result,
                                     screen=self.proof_screen and allow_screen, prior=prior, archive_lookup=archive_lookup)

        if spent:
            name, _, _, answer = spent[0]
            return result(solve(self.probes[name].possible(answer), caps), name, answer)

        probes = sorted((p for p in self.probes.values() if p.fee <= caps[0]), key=lambda p: (p.fee, p.name))
        if self.policy == "always":
            if not probes:
                return result((None, (), None), "unaffordable")
            probe = probes[0]
            answer = self.buy(db, attempt, lease, budget, probe)
            balance = budget.cash_remaining, *caps[1:]
            return result(solve(probe.possible(answer), balance), probe.name, answer)

        direct = solve(all_bridges, caps)
        if self.policy == "union":
            return result(direct, "union")
        incumbent = direct[-1]
        quality = (-1, 0) if incumbent is None else (incumbent.coverage, -incumbent.cost)
        selected = None
        for probe in probes:
            balance = caps[0] - probe.fee, *caps[1:]
            try:
                low = solve(probe.possible(False), balance)
                if low[-1] is None:
                    continue
                branches = {False: low, True: solve(probe.possible(True), balance)}
            except DiagramCapacity:
                break  # Keep the best already certified plan without paying for an unproved successor.
            plans = [row[-1] for row in branches.values()]
            if any(plan is None for plan in plans):
                continue
            score = (min(p.coverage for p in plans), -max(p.cost for p in plans) - probe.fee * planner.worlds)
            if score > quality:
                quality = score
                selected = probe, branches
        if selected is None:
            return result(direct, "union")
        probe, branches = selected
        answer = self.buy(db, attempt, lease, budget, probe)
        return result(branches[answer], probe.name, answer)

    def plan_queries(self, db, attempt, lease, budget, caps, world_count, spent, solve, result, *, screen=False, prior=None,
                     archive_lookup=None):
        names = tuple(self.bridges)
        used = set()
        for name, _, _, answer in spent:
            names = self.probes[name].possible(answer, names)
            used.add(name)
        if not names or len(used) > self.max_queries:
            raise ValueError("The stored semantic observations exceed the authorized candidate or query set")
        path = []
        cash = caps[0]

        def terminal(candidates, remaining, floor=None):
            if floor is not None:
                best = solve(candidates, (remaining, *caps[1:]))
                if best[-1] is None or best[-1].coverage <= floor:
                    return best if best[-1] is not None and best[-1].coverage == floor else (best[0], (), None)
            return solve(candidates, (remaining, *caps[1:]), floor)

        target, nodes, screen_decision, accepted = None, 0, None, False
        if self.policy in ("adaptive", "greedy"):
            depth = self.max_queries - len(used)
            if self.policy == "greedy":
                depth = min(1, depth)
            if archive_lookup is not None:
                direct = terminal(names, cash)
                prior = archive_lookup(direct[-1])
                accepted = prior is not None
            elif prior is not None:
                direct = terminal(names, cash)
                accepted = reaches_bound(direct[-1], prior[1])
            if screen and not accepted:
                available = {name: probe for name, probe in self.probes.items() if name not in used}
                proved, direct = certify_unqueried(available, names, cash, depth, world_count, terminal)
                screen_decision = "certified" if proved else "search"
            if accepted or screen_decision == "certified":
                leaf = direct[-1]
                tree = None if leaf is None else SemanticTree(leaf.coverage, leaf.cost, None, None, direct)
            else:
                tree, nodes = semantic_tree(self.probes, names, used, cash, depth, world_count, terminal)
            if tree is not None:
                if self.policy == "adaptive":
                    target = {"coverage": tree.coverage, "cost": tree.cost}
                while tree.probe is not None:
                    probe = self.probes[tree.probe]
                    answer = self.buy(db, attempt, lease, budget, probe)
                    path.append((probe.name, probe.fee, answer))
                    names = probe.possible(answer, names)
                    tree = tree.branches[answer]
                    if self.policy == "greedy":
                        used.add(probe.name)
                        left = self.max_queries - len(used)
                        if left:
                            try:
                                alternative, additional = semantic_tree(self.probes, names, used, budget.cash_remaining,
                                                                       1, world_count, terminal)
                            except DiagramCapacity:
                                break
                            if alternative is not None:
                                tree = alternative
                                nodes += additional
                solution = tree.solution
            else:
                solution = solve(names, caps)
        else:
            if self.policy == "always":
                for probe in sorted(self.probes.values(), key=lambda p: (p.fee, p.name)):
                    if len(names) == 1 or len(used) == self.max_queries or probe.fee > budget.cash_remaining:
                        break
                    if probe.name in used:
                        continue
                    answer = self.buy(db, attempt, lease, budget, probe)
                    path.append((probe.name, probe.fee, answer))
                    names = probe.possible(answer, names)
                    used.add(probe.name)
            solution = solve(names, (budget.cash_remaining, *caps[1:]))
        report = result(solution, path[-1][0] if path else "union", path[-1][2] if path else None)
        report[-1].update(path=path, remaining_candidates=names, worst_case=target, search_states=nodes)
        if screen_decision is not None:
            report[-1]["proof_screen"] = screen_decision
        if prior is not None:
            report[-1].update(proof_reuse="reused" if accepted else "inconclusive", proof_origin=prior[0])
        return report
