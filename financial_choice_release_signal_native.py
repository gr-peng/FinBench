"""Choose the least costly release disclosure that preserves certified settlements."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_catalog_shocks import republish
from financial_choice_client import Wire
from financial_choice_proof import UNKNOWN
from financial_choice_release_option_native import Layout, audit_release_case, layouts, prepare_release_case, settle_release_case
from financial_choice_reservation_ledger import SIGNAL_OFFER, SIGNAL_RECEIPT
from financial_choice_reservation_shared_budget import semantic_menu
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment

OFFLINE = ROOT / "financial_choice_release_signal_offline_native.json"
NATIVE = ROOT / "financial_choice_release_signal_native.json"
JOINT = ROOT / "financial_choice_release_signal_joint_native.json"
CARRY = ROOT / "financial_choice_release_signal_carry_native.json"
PREMIUM = 2
MODES = ("unread", "full", "one", "exact", "scope", "feedback")


@dataclass(frozen=True)
class Signal:
    name: str
    fee: int
    labels: tuple[str, ...]

    def partition(self, branches):
        groups = defaultdict(list)
        for branch in branches:
            groups[self.labels[branch]].append(branch)
        return tuple((label, tuple(group)) for label, group in sorted(groups.items()))


SIGNALS = (
    Signal("affected", 1, ("a", "a", "b", "b")),
    Signal("full", 2, ("a-withdrawn", "a-rebuilt", "b-withdrawn", "b-rebuilt")),
    Signal("rebuild", 1, ("withdrawn", "rebuilt", "withdrawn", "rebuilt")),
)
JOINT_SIGNALS = (
    Signal("change-kind", 1, ("withdrawn", "withdrawn", "repriced", "repriced")),
    Signal("full", 3, ("a-withdrawn", "b-withdrawn", "a-repriced", "b-repriced")),
    Signal("notice-family", 1, ("legacy", "parallel", "parallel", "legacy")),
)


@dataclass(frozen=True)
class Decision:
    settled: int
    cost: int
    reads: int
    hold: int | None
    signal: str | None = None
    next: tuple = ()

    @property
    def score(self):
        return self.settled, -self.cost, -self.reads


def choose(feasible, cash, hypotheses, signals, *, limit=None, premium=PREMIUM):
    """Optimize completed branches, then aggregate advance cash and read count."""
    choices = tuple((signal, tuple(signal.partition(hypotheses))) for signal in signals)

    @cache
    def visit(remaining, available, balance, depth):
        stop = (Decision(sum(feasible(i, hold, balance) for i in remaining), len(remaining) * hold_cost, 0, hold)
                for hold, hold_cost in enumerate((0, premium, premium)) if hold_cost <= balance)
        best = max(stop, key=lambda plan: plan.score)
        if depth == 0:
            return best
        for index in available:
            signal, groups = choices[index]
            if signal.fee > balance:
                continue
            split = tuple((label, tuple(i for i in group if i in remaining)) for label, group in groups)
            split = tuple((label, group) for label, group in split if group)
            if len(split) < 2:
                continue
            pending = tuple(j for j in available if j != index)
            children = tuple((label, visit(group, pending, balance - signal.fee, depth - 1)) for label, group in split)
            plans = [decision for _, decision in children]
            plan = Decision(sum(p.settled for p in plans), sum(p.cost for p in plans) + len(remaining) * signal.fee,
                            sum(p.reads for p in plans) + len(remaining), None, signal.name, children)
            if plan.score > best.score:
                best = plan
        return best

    return visit(tuple(hypotheses), tuple(range(len(choices))), cash, len(choices) if limit is None else limit)


def menus(layout, *, full):
    initial = layout.snapshot.offers if full else layout.old
    result = []
    for retired in layout.old:
        reduced = tuple(p for p in initial if p != retired)
        result.extend((reduced, republish((retired,), reduced)))
    return initial, tuple(result)


def joint_menus(layout):
    return (*tuple(tuple(p for p in layout.old if p != retired) for retired in layout.old),
            *tuple(tuple(replace(p, fee=p.fee + 2) if p == repriced else p for p in layout.old)
                   for repriced in layout.old))


@dataclass
class ProofMemory:
    layout: Layout
    infeasible_through: dict = field(default_factory=dict)
    feasible_from: dict = field(default_factory=dict)


class Proofs:
    """Keep bounds on terminal feasibility for each public menu and residual cash."""

    def __init__(self, layout, menus, *, premium=PREMIUM, memory=None):
        self.layout = layout
        self.handles = ((), (layout.old[0],), (layout.old[1],))
        self.unknown = frozenset(r for r, bit in zip(layout.snapshot.quote.required, layout.snapshot.state, strict=True)
                                 if bit == UNKNOWN)
        self.needed = {r for p in layout.old for r in p.roles} & self.unknown
        self.terms = tuple(tuple(republish(held, menu) for held in self.handles) for menu in menus)
        self.canonical = tuple(tuple(semantic_menu(item, self.unknown, layout.price) for item in row)
                               for row in self.terms)
        self.premium = premium
        self.memory = ProofMemory(layout) if memory is None else memory
        if self.memory.layout is not layout:
            raise ValueError("Proof memory belongs to another historical obligation and paid prefix")
        self.evaluated = {}
        self.verifications = []
        self.proved_optimal = False

    def residual(self, hold, cash):
        return min(self.layout.price, cash - (self.premium if hold else 0))

    def scope(self, branch, hold, cash):
        cap = self.residual(hold, cash)
        goods = self.terms[branch][hold]
        return any(sum(p.fee for p in orders) <= cap and self.needed <= {r for p in orders for r in p.roles}
                   for n in (1, 2) for orders in combinations(goods, n))

    def truth(self, branch, hold, cash):
        cap = self.residual(hold, cash)
        return cap >= 0 and self.layout.worlds.possible(self.terms[branch][hold], cap, self.layout.required)

    def exact(self, branch, hold, cash):
        cap = self.residual(hold, cash)
        if cap < 0:
            return False
        key = self.canonical[branch][hold], cap
        if key not in self.evaluated:
            self.evaluated[key] = self.truth(branch, hold, cash)
        return self.evaluated[key]

    def bounds(self, branch, hold, cash):
        cap = self.residual(hold, cash)
        key = self.canonical[branch][hold]
        optimistic = (cap >= min((fee for _, fee in key), default=self.layout.price + 1)
                      and cap > self.memory.infeasible_through.get(key, -1))
        certified = cap >= self.memory.feasible_from.get(key, self.layout.price + 1) or self.scope(branch, hold, cash)
        return certified, optimistic

    def verify(self, branch, hold, cash):
        outcome = self.exact(branch, hold, cash)
        cap, key = self.residual(hold, cash), self.canonical[branch][hold]
        if outcome:
            self.memory.feasible_from[key] = min(cap, self.memory.feasible_from.get(key, cap))
        else:
            self.memory.infeasible_through[key] = max(cap, self.memory.infeasible_through.get(key, cap))
        self.verifications.append((branch, hold, cap, bool(outcome)))


def trace(plan, cash, branch, signals):
    spent, readings = 0, []
    by_name = {signal.name: signal for signal in signals}
    while plan.signal is not None:
        option = by_name[plan.signal]
        label = option.labels[branch]
        readings.append((option.name, label, option.fee))
        spent += option.fee
        plan = dict(plan.next)[label]
    return plan.hold, cash - spent, readings


def guided(proofs, cash, signals, *, budget=4):
    hypotheses = tuple(range(len(proofs.terms)))
    low = lambda i, h, c: proofs.bounds(i, h, c)[0]
    high = lambda i, h, c: proofs.bounds(i, h, c)[1]
    for _ in range(budget):
        conservative = choose(low, cash, hypotheses, signals, premium=proofs.premium)
        optimistic = choose(high, cash, hypotheses, signals, premium=proofs.premium)
        if conservative.score == optimistic.score:
            proofs.proved_optimal = True
            return conservative
        unknown = defaultdict(list)
        for branch in hypotheses:
            hold, balance, _ = trace(optimistic, cash, branch, signals)
            if high(branch, hold, balance) and not low(branch, hold, balance):
                key = proofs.canonical[branch][hold], proofs.residual(hold, balance)
                unknown[key].append((branch, hold, balance))
        if not unknown:
            raise ValueError("An optimistic policy had no unresolved evidence")
        # One verifier result can settle several possible releases that have the same terms.
        target = max(unknown.values(), key=len)[0]
        proofs.verify(*target)
    conservative = choose(low, cash, hypotheses, signals, premium=proofs.premium)
    proofs.proved_optimal = conservative.score == choose(high, cash, hypotheses, signals, premium=proofs.premium).score
    return conservative


def policy(layout, revised, cash, mode, *, signals=SIGNALS, memory=None):
    evidence = Proofs(layout, revised, memory=memory)
    branches = tuple(range(len(revised)))
    if mode in ("feedback", "carry"):
        plan = guided(evidence, cash, signals)
    else:
        allowed = tuple(s for s in signals if s.name == "full") if mode == "full" else (() if mode == "unread" else signals)
        plan = choose(evidence.scope if mode == "scope" else evidence.exact, cash, branches, allowed,
                      limit=1 if mode == "one" else None)
    return plan, evidence


def offline(cases):
    totals, learning = defaultdict(Counter), defaultdict(Counter)
    histories = {layout.case.name: ProofMemory(layout) for layout in cases}
    modes = (*MODES, "carry")
    for layout, full, extra in product(cases, (False, True), (3, 4)):
        _, revised = menus(layout, full=full)
        group = f"{'full' if full else 'minimal'}/cash-{extra}"
        cash = layout.price + extra
        for method in modes:
            memory = histories[layout.case.name] if method == "carry" else None
            model, evidence = policy(layout, revised, cash, method, memory=memory)
            learning[group, method].update(layouts=1, verifications=len(evidence.verifications),
                                          exact_checks=len(evidence.evaluated), certified=model.settled,
                                          proved_optimal=evidence.proved_optimal)
            for branch in range(len(revised)):
                hold, remaining, readings = trace(model, cash, branch, SIGNALS)
                totals[group, method].update(branches=1, settled=evidence.truth(branch, hold, remaining),
                                             checked=len(readings), fee=cash - remaining,
                                             premiums=PREMIUM * bool(hold), full_reads=sum(name == "full" for name, _, _ in readings))
    return {group: {method: {"results": totals[group, method], "proofs": learning[group, method]} for method in modes}
            for group, _ in totals}


def run_signal_path(harness, decisions, offers, signals):
    expected = {s.name: s for s in signals}
    readings = []
    while decisions.signal is not None:
        signal = expected[decisions.signal]
        offer = offers[signal.name]
        receipt = harness.scoped("read_catalogue_release_signal", name=signal.name, offer=offer)["receipt"]
        if (receipt[0][:3] != [SIGNAL_RECEIPT, commitment(offer), signal.name]
                or receipt[0][-1] != signal.fee or receipt[0][3] not in dict(decisions.next)):
            raise ValueError("An acquired release signal did not match the current decision cell")
        label = receipt[0][3]
        readings.append((signal.name, label, signal.fee))
        decisions = dict(decisions.next)[label]
    return decisions.hold, readings


def execute(wire, layout, revised, cash, full, branch, method, model, evidence, *, signals=SIGNALS):
    identity = f"{layout.case.name}-{int(full)}-{cash}-{branch}-{method}"
    menu = {s.name: {"fee": s.fee, "labels": s.labels} for s in signals}
    h, episode, manifest = prepare_release_case(wire, identity, layout, revised, cash, branch, PREMIUM, 1,
                                                full=full, signals=menu)
    offers = {body[4]: (body, tag) for body, tag in h.scoped("catalogue_release_signal_offers")["offers"]}
    if set(offers) != set(menu) or any(
        offers[s.name][0][0] != SIGNAL_OFFER or offers[s.name][0][-5:] !=
        [list(manifest), s.name, list(s.labels), s.fee, episode.ceiling] for s in signals
    ):
        raise ValueError("The quoted signal prices or partitions differ from the advertised scenarios")
    hold, readings = run_signal_path(h, model, offers, signals)
    names = (layout.old[hold - 1].name,) if hold else ()
    fee = sum(price for _, _, price in readings)
    premium = PREMIUM * len(names)
    result, business = settle_release_case(h, episode, names, fee + premium)
    path = wire.root / f"{identity}.db"
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        paid = db.execute("SELECT name,label,fee FROM catalogue_release_signal_reads ORDER BY rowid").fetchall()
    if paid != readings or any(next(s for s in signals if s.name == name).labels[branch] != label
                               for name, label, _ in paid):
        raise ValueError("Release signal debits or answers disagree with the physical catalogue branch")
    settled = audit_release_case(h, episode, layout, result, business, manifest, branch, names, PREMIUM, fee + premium,
                                 evidence.truth(branch, hold, cash - fee))
    return {"settled": settled, "checked": len(readings), "fee": fee, "premiums": premium, "business_fee": business,
            "total_fee": fee + premium + business, "full_reads": sum(s == "full" for s, _, _ in readings)}


def signed_replay(root, order, cases, *, joint=False, carry=False):
    public = provision(root)
    totals, rows, feedback = defaultdict(Counter), {}, {}
    conditions = ((False, 4), (False, 5)) if joint else tuple(product((False, True), (3, 4)))
    signals = JOINT_SIGNALS if joint else SIGNALS
    modes = ("carry",) if carry else MODES
    for i, layout in enumerate(cases):
        memory = ProofMemory(layout) if carry else None
        for variant, (full, extra) in enumerate(conditions):
            revised = joint_menus(layout) if joint else menus(layout, full=full)[1]
            cash = layout.price + extra
            dialect = order[(i + variant) % len(order)]
            group = f"{'joint' if joint else 'full' if full else 'minimal'}/cash-{extra}"
            with Wire(root, f"release-signal-{i}-{variant}-{dialect}", dialect, public, response_timeout=60) as wire:
                for method in modes:
                    model, evidence = policy(layout, revised, cash, method, signals=signals, memory=memory)
                    if method in ("feedback", "carry"):
                        feedback[f"{layout.case.name}/{group}"] = evidence.verifications
                    for branch in range(len(revised)):
                        outcome = execute(wire, layout, revised, cash, full, branch, method, model, evidence, signals=signals)
                        rows[f"{layout.case.name}/{group}/{branch}/{method}"] = outcome
                        totals[group, method].update(branches=1, **outcome)
    return {"cases": [item.case.name for item in cases], "feedback": feedback, "branches": rows,
            "groups": {group: {method: totals[group, method] for method in modes} for group, _ in totals}}


def native(all_cases, *, joint=False, carry=False):
    count = Counter()
    selected = []
    for layout in all_cases:
        if count[layout.case.group] < 1:
            selected.append(layout)
            count[layout.case.group] += 1
    dialects = tuple(DIALECTS)
    with TemporaryDirectory(prefix="release-signals-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(signed_replay, Path(scratch) / order[0], order, selected, joint=joint, carry=carry)
                for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("Partial disclosure execution depended on the signed interface")
    return first


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    option = parser.add_mutually_exclusive_group()
    option.add_argument("--native", action="store_true")
    option.add_argument("--joint", action="store_true")
    option.add_argument("--carry", action="store_true")
    args = parser.parse_args()
    cases = tuple(layouts())
    data = native(cases, joint=args.joint, carry=args.carry) if args.native or args.joint or args.carry else offline(cases)
    save_or_check(CARRY if args.carry else JOINT if args.joint else NATIVE if args.native else OFFLINE, data, args.record)
    print(json.dumps(data.get("groups", data)))
