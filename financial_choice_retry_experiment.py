"""Paired retry-chain replay with signed ordinary fee limits and catalogue changes."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from sqlite3 import connect
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_delegate import undominated_authority
from financial_choice_demand_experiment import (
    PROFILES,
    covered,
    make_bundles,
    scenarios,
)
from financial_choice_market_experiment import market_offer, menu_for, purchase_ledger
from financial_choice_proof import Alternative, Quote, Tier
from financial_choice_retry import RETRY_BASE, RETRY_COMMIT, RETRY_STAGES
from financial_choice_rpc_experiment import ROOT, Bundle, effects, register, update
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_retry.json"
TRACES = ROOT / "financial_choice_retry_traces.json"
FILING_GROUPS = tuple(f"filing-{profile}" for profile in PROFILES)


@dataclass(frozen=True)
class Phase:
    name: str
    ordinary: int
    catalog: tuple
    before: tuple[int, ...]
    after: tuple[int, ...]
    invalidate: bool = False
    coverage: dict | None = None


@dataclass(frozen=True)
class Episode:
    name: str
    bundle: Bundle
    group: str
    rates: dict
    choices: tuple[str, ...]
    premium: int
    headroom: int
    phases: tuple[Phase, ...]
    rank: str = "witness"
    aggregate_hint: str | None = None
    demand: str = "demand_prune"
    symbolic_rank: dict | None = None
    defer_aggregate: bool = False
    symbolic_branch: dict | None = None
    catalogue_history: dict | None = None
    initial_catalogue: tuple | None = None
    reservation_terms: dict | None = None
    reserved_products: tuple = ()
    initial_revisions: int = 1
    semantic_truth: str | dict | None = None

    @property
    def plan(self):
        return [(phase.name, phase.ordinary) for phase in self.phases]

    @property
    def ceiling(self):
        return self.headroom + sum(cap for _, cap in self.plan)


def tariff_panel():
    roles = ("old", "p1", "p2", "opaque")
    quote = Quote("retry-tariffs", roles, 20, (
        Alternative("a", 4, (Tier(5, 1, (1, 0, 0, 0)),)),
        Alternative("b", 3, (Tier(8, 3, (0, 1, 1, 1)),)),
    ))
    start, changes, restored = (1, 1, 1, 1), (0, 1, 0, 1), (0, 1, 1, 1)
    dialects = tuple(DIALECTS)
    cases = product(((2, 6), (3, 5), (4, 7)), (0, 1, 3), (1, 6), ("recovers", "late_reprice", "stale_retry"))
    for i, ((old_price, new_price), headroom, cost, name) in enumerate(cases):
        rates = {"old": 1, "p1": 2, "p2": cost}
        bundle = Bundle(quote, ("a0", "b0", "c0", "d0"), ("a1", "b1", "c1", "d1"), rates,
                        "tariff", dialects[i % len(dialects)], ())
        first_menu = (("limited", "aggregate", ("opaque",), old_price),)
        next_menu = (("wide", "aggregate", ("p1", "p2", "opaque"), new_price),)
        first = Phase("initial", 1 + old_price, first_menu, start, changes if name != "recovers" else restored)
        retry = Phase("retry", 1 + new_price, next_menu, start, restored, invalidate=name == "stale_retry")
        phases = (first, retry)
        if retry.invalidate:
            phases += (Phase("refresh", retry.ordinary, next_menu, start, restored),)
        yield Episode(f"tariff-{i}", bundle, name, rates, ("a", "b"), old_price + new_price, headroom, phases)


def filing_panel():
    for index, bundle in enumerate(make_bundles()):
        for profile in PROFILES:
            rates = covered(bundle, profile)
            market = [row for row in menu_for(bundle, rates) if row[1] == "aggregate"]
            first = (market[0],)
            revised = tuple((*row[:-1], row[-1] + int(index % 2 == 0)) for row in market)
            paths = scenarios(bundle)
            first_before, first_after = paths["portfolio_shift"]
            second_before, second_after = paths["recovery"]
            read_total = sum(rates.values())
            early = Phase("initial", (3 * read_total + 4) // 5 + first[0][3], first, first_before, first_after)
            retry = Phase("retry", (4 * read_total + 4) // 5 + 15, revised, second_before, second_after)
            yield Episode(f"filing-{index}-{profile}", bundle, f"filing-{profile}", rates,
                          undominated_authority(bundle.quote, bundle.quote.actions), 15 + first[0][3],
                          (index % 3) * 3, (early, retry))


def audit(root, case, episode, chain):
    path = root / f"{case}.db"
    with closing(connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        reads = db.execute("SELECT attempt,role,kind,fee FROM verification_reads ORDER BY rowid").fetchall()
        semantic = []
        if "semantic_observations" in chain[0]:
            semantic = [(attempt, probe, lease, fee, bool(answer)) for attempt, probe, lease, fee, answer in db.execute(
                "SELECT attempt,probe,catalog,fee,answer FROM semantic_observations ORDER BY rowid"
            )]
            stated = [(step["attempt"], *entry) for step in chain for entry in step["semantic_observations"]]
            if semantic != stated:
                raise ValueError("Authenticated semantic results disagree with the debit ledger")
        if "reference_purchases" in chain[0]:
            projected = db.execute("""
                SELECT attempt, product, 'aggregate', catalog, fee, reads, 'opaque'
                FROM evidence_reference ORDER BY rowid
            """).fetchall()
            stated_reference = [(step["attempt"], *entry) for step in chain for entry in step["reference_purchases"]]
            if projected != stated_reference:
                raise ValueError("Signed reference charges disagree with their independent ledger")
        if "reference_tariffs" in chain[0]:
            tariffs = db.execute("SELECT attempt,seq,delta FROM verification_tariffs ORDER BY rowid").fetchall()
            stated_tariffs = [(step["attempt"], *entry) for step in chain for entry in step["reference_tariffs"]]
            menus = db.execute("SELECT attempt,lease,status FROM verification_menus ORDER BY rowid").fetchall()
            stated_menus = [(step["attempt"], *step["reference_menu"]) for step in chain if step["reference_menu"]]
            if tariffs != stated_tariffs or menus != stated_menus:
                raise ValueError("Signed menu terms disagree with their independent ledgers")
        if "aggregate_advance" in chain[0]:
            advances = db.execute(
                "SELECT attempt,product,fee,ordinary_room,premium_room,cash_room,ordinary_reserve,"
                "premium_reserve,cash_reserve,covered FROM evidence_advances ORDER BY rowid"
            ).fetchall()
            advances = [(*row[:-1], json.loads(row[-1])) for row in advances]
            stated_advances = [(step["attempt"], *step["aggregate_advance"])
                               for step in chain if step["aggregate_advance"]]
            reused = db.execute("SELECT attempt,seq,product,catalog,fee,reads,result,source FROM evidence_reused "
                                "ORDER BY rowid").fetchall()
            stated_reused = [(step["attempt"], *entry) for step in chain for entry in step["aggregate_reused"]]
            if advances != stated_advances or reused != stated_reused:
                raise ValueError("Aggregate advances or reuse disagree with the physical market ledger")
        if "reference_supplement_fee" in chain[0]:
            skipped = db.execute("SELECT attempt,fee FROM evidence_reference_reads ORDER BY rowid").fetchall()
            stated_skipped = [(step["attempt"], step["reference_supplement_fee"]) for step in chain
                              if step["reference_supplement_fee"]]
            if skipped != stated_skipped:
                raise ValueError("Signed reference reads disagree with their independent ledger")
    paid = purchase_ledger(path)
    stated_reads = [(step["attempt"], *entry) for step in chain for entry in step["verification_debits"]]
    stated_paid = [(step["attempt"], *entry) for step in chain for entry in step["purchases"]]
    if reads != stated_reads or paid != stated_paid:
        raise ValueError("Signed charges disagree with the independent ledgers")
    bought = sum(entry[4] for entry in paid)
    cost = bought + sum(entry[3] for entry in reads) + sum(entry[3] for entry in semantic)
    if bought > episode.premium or cost > episode.ceiling:
        raise ValueError("The paid work exceeded its intent ceiling")
    ordinary = Counter()
    for attempt, _, kind, fee in reads:
        if kind in ("terminal", "menu_probe", "reference_terminal") and attempt != episode.phases[-1].name:
            raise ValueError("Terminal verification spilled into a pre-funded retry")
        if kind == "base":
            ordinary[attempt] += fee
    for attempt, _, _, _, fee, *_ in paid:
        ordinary[attempt] += fee
    if any(ordinary[name] > limit for name, limit in episode.plan):
        raise ValueError("Ordinary evidence crossed a signed attempt limit")
    actual = effects(root, case)
    stated = {step["attempt"]: step["posted_action"] for step in chain if step["posted_action"] is not None}
    if actual != stated or len(actual) > 1:
        raise ValueError("An effect was duplicated or omitted from its receipt")
    for phase in episode.phases:
        if phase.name in actual:
            prices = episode.bundle.quote.prices(phase.after)
            if actual[phase.name] not in episode.choices or prices[actual[phase.name]] != min(prices.values()):
                raise ValueError("A signed action was posted with positive price regret")
    return cost


def replay_episode(wire, episode, controller):
    case = f"{episode.name}-{controller.replace('_', '-')}"
    bundle = episode.bundle
    procurement = {"cap": episode.premium, "rank": episode.rank, "allowed": ("aggregate",)}
    if episode.aggregate_hint is not None:
        procurement["aggregate_hint"] = episode.aggregate_hint
    if episode.symbolic_rank is not None:
        procurement["symbolic_rank"] = episode.symbolic_rank
    if episode.symbolic_branch is not None:
        procurement["symbolic_branch"] = episode.symbolic_branch
    if episode.defer_aggregate:
        procurement["defer_aggregate"] = True
    if episode.catalogue_history is not None:
        procurement["catalogue_history"] = episode.catalogue_history
    if episode.semantic_truth is not None:
        procurement["semantic_truth"] = episode.semantic_truth
    if episode.reservation_terms is not None:
        procurement["catalogue_reservation"] = episode.reservation_terms
    h = register(wire, case, bundle, episode.rates, episode.demand,
                 procurement=procurement,
                 catalog=episode.phases[0].catalog if episode.initial_catalogue is None else episode.initial_catalogue,
                 delegation={"actions": episode.choices, "stage": controller},
                 verification_cap=episode.ceiling, retry_plan=episode.plan)
    reservation_receipts = []
    shared_cash = episode.reservation_terms is not None and episode.reservation_terms.get("shared_cash", False)
    if episode.reserved_products:
        offer = h.scoped("reservation_offer")["offer"]
        reservation_receipts = h.scoped("reserve_evidence", offer=offer, products=episode.reserved_products)["receipts"]
        if shared_cash and (offer[0][-1] != ["shared-verification-cash/v1", episode.ceiling] or any(
            body[-1] != ["shared-verification-cash/v1", episode.ceiling] for body, _ in reservation_receipts
        )):
            raise ValueError("Reservation offer and receipts did not bind the common cash ceiling")
    premium_paid = sum(body[7] for body, _ in reservation_receipts)
    current = (1,) * len(bundle.quote.required)
    chain = []
    for i, phase in enumerate(episode.phases):
        if i or episode.initial_catalogue is not None:
            for _ in range(1 if i else episode.initial_revisions):
                h.scoped("revise_catalog", catalog=phase.catalog)
        if phase.coverage is not None:
            h.scoped("set_coverage", rates=phase.coverage)
        update(h, bundle, current, phase.before)
        queued = h.prepare(phase.name, choices=episode.choices)
        h.submit(queued)
        offer = market_offer(h, queued)
        if shared_cash and offer[0][-5] != ["reservation-cash/v1", episode.ceiling, premium_paid]:
            raise ValueError("Signed market offer did not bind the common wallet and premiums")
        if episode.catalogue_history is not None:
            initial = episode.phases[0].catalog if episode.initial_catalogue is None else episode.initial_catalogue
            initial = episode.catalogue_history.get("source_catalogue", initial)
            expected_history = ["catalogue-history/v1", commitment(initial), commitment(episode.catalogue_history)]
            if offer[0][-4] != expected_history:
                raise ValueError("Signed market offer failed to bind the historical policy and catalogue")
        update(h, bundle, phase.before, phase.after)
        current = phase.after
        if phase.invalidate:
            h.scoped("revise_catalog", catalog=phase.catalog)
        result = h.result("execute", queued, market_offer=offer)
        limits = ["verification-retries/v1", [list(entry) for entry in episode.plan], phase.ordinary,
                  sum(later.ordinary for later in episode.phases[i + 1:])]
        if offer[0][-2] != limits or result["retry_limits"] != limits:
            raise ValueError("The durable retry schedule differs from the signed market offer")
        if phase.invalidate and result["purchases"]:
            raise ValueError("A superseded market offer was billed")
        fields = ("attempt", "state", "posted_action", "purchases", "verification_debits", "market_status", "retry_limits")
        if "reference_purchases" in result:
            fields += ("reference_purchases",)
        if "semantic_observations" in result:
            fields += ("semantic_observations",)
        if "reference_supplement_fee" in result:
            fields += ("reference_supplement_fee",)
        if "reference_menu" in result:
            fields += ("reference_menu", "reference_tariffs")
        if "aggregate_advance" in result:
            fields += ("aggregate_advance", "aggregate_reused")
        step = {key: result[key] for key in fields}
        overlap = {key.removeprefix("market_overlap_"): value for key, value in result.get("conditional_proof", {}).items()
                   if key.startswith("market_overlap_")}
        if overlap:
            step["overlap"] = overlap
        work = result.get("conditional_proof", {})
        if "market_reference_allowances" in work:
            step["reference_allowances"] = work["market_reference_allowances"]
            step["exploration_trials"] = work["market_exploration_trials"]
        if "market_terminal_probe" in work:
            step["terminal_probe"] = work["market_terminal_probe"]
        if work.get("market_aggregate_preempted"):
            step["aggregate_preempted"] = True
        if "market_aggregate_tail" in work:
            step["aggregate_tail"] = work["market_aggregate_tail"]
        if "market_bundle_symbolic" in work:
            step["bundle_symbolic"] = work["market_bundle_symbolic"]
        for field in ("exact_bundle_worlds", "exact_bundle_original", "exact_bundle_latest",
                      "exact_bundle_protected", "exact_bundle_moves", "exact_bundle_paid_prefix_roles",
                      "exact_bundle_checkpoint", "exact_bundle_reachable"):
            if field in work:
                step[field] = work[field]
        for label in ("menu_early", "menu_reserves", "menu_reference_terminal", "menu_seed_reads", "menu_exact_worlds", "menu_exact_protected"):
            if f"market_{label}" in work:
                step[label] = work[f"market_{label}"]
        chain.append(step)
        if result["state"] == "committed":
            break
    cost = audit(wire.root, case, episode, chain)
    report = {"correct": int(chain[-1]["posted_action"] is not None), "completed_on": chain[-1]["attempt"],
              "total_fee": cost, "chain": chain}
    if episode.reservation_terms is not None:
        statements = h.scoped("reservation_status")["reservations"]
        with closing(connect(f"{(wire.root / f'{case}.db').as_uri()}?mode=ro", uri=True)) as db:
            actual = db.execute("""
                SELECT alias,product,issued,expires,premium,attempt,exercise_lease
                FROM evidence_reservations ORDER BY issued,product
            """).fetchall()
        premiums = sum(row[4] for row in statements)
        issued = [(alias, original, start, end, fee) for alias, original, start, end, fee, *_ in statements]
        received = [(body[5], body[6][0], body[3], body[4], body[7]) for body, _ in reservation_receipts]
        if ([list(row) for row in actual] != statements or received != issued
                or premiums > episode.reservation_terms["cap"]):
            raise ValueError("Reservation receipts disagree with the separate premium ledger")
        for alias, _, start, end, _, attempt, lease in statements:
            purchases = [(step["attempt"], entry[2]) for step in chain for entry in step["purchases"] if entry[0] == alias]
            if (attempt is None and purchases) or (attempt is not None and (
                purchases != [(attempt, lease)] or not start < lease <= end
            )):
                raise ValueError("An evidence reservation was exercised outside its signed lifetime or more than once")
        report.update(reservation_fee=premiums, all_in_fee=cost + premiums, reservations=statements)
        if shared_cash:
            if report["all_in_fee"] > episode.ceiling:
                raise ValueError("Combined reservations and evidence exceeded the shared cash ceiling")
            report["shared_cash_cap"] = episode.ceiling
    return report


def dialect_replay(root, dialect, episodes, modes=RETRY_STAGES, *, response_timeout=12):
    public = provision(root)
    with Wire(root, f"retry-{dialect}", dialect, public, response_timeout=response_timeout) as wire:
        return [{"episode": episode.name, "group": episode.group, "quote": episode.bundle.quote.name,
                 "intent_cap": episode.ceiling, "ordinary_limits": episode.plan, "headroom": episode.headroom,
                 "modes": {stage: replay_episode(wire, episode, stage) for stage in modes}}
                for episode in episodes]


def summarize(rows):
    report = defaultdict(Counter)
    for episode in rows:
        stages = episode["modes"]
        reference = stages[RETRY_BASE]
        for mode, result in stages.items():
            lost = int(reference["correct"] and not result["correct"])
            if mode == RETRY_COMMIT:
                if lost:
                    raise ValueError("A funded retry guarantee lost a baseline effect")
                for original, protected in zip(reference["chain"], result["chain"]):
                    old_buy = [entry[:-1] for entry in original["purchases"]]
                    new_buy = [entry[:-1] for entry in protected["purchases"]]
                    old_reads = [entry for entry in original["verification_debits"] if entry[1] == "base"]
                    new_reads = [entry for entry in protected["verification_debits"] if entry[1] == "base"]
                    if old_reads != new_reads or new_buy != old_buy[:len(new_buy)] or (
                        protected["state"] != "committed" and protected["state"] != original["state"]
                    ):
                        raise ValueError("A funded retry changed its matched normal path or unresolved result")
            groups = ("filing", episode["group"]) if episode["group"].startswith("filing-") else ("tariff", episode["group"])
            for label in groups:
                report[f"{label}/{mode}"].update(
                    episodes=1, correct=result["correct"], lost=lost, total_fee=result["total_fee"],
                    gained=int(not reference["correct"] and result["correct"]),
                    completed_initial=int(result["correct"] and result["completed_on"] == "initial"),
                    supplemental_read_fee=sum(entry[2] for step in result["chain"]
                                              for entry in step["verification_debits"] if entry[1] == "supplement"),
                )
    return {name: dict(row) for name, row in sorted(report.items())}


def run():
    episodes = [*tariff_panel(), *filing_panel()]
    with TemporaryDirectory(prefix="retry-commitments-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(dialect_replay, Path(scratch) / dialect, dialect,
                            [row for row in episodes if row.bundle.dialect == dialect]) for dialect in DIALECTS]
        rows = [row for job in jobs for row in job.result()]
    return json.loads(json.dumps(summarize(rows))), json.loads(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report, rows = run()
    if args.record:
        billing.save(OUT, report)
        billing.save(TRACES, rows)
    elif billing.load(OUT) != report or billing.load(TRACES) != rows:
        raise ValueError("The frozen retry-chain replay changed")
    print(json.dumps({key: row for key, row in report.items() if key.split("/")[0] in ("filing", "tariff")}))
