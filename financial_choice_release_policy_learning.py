"""Learn when to buy a release disclosure from signed, post-release evidence."""

import argparse
import sqlite3
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_market import Product
from financial_choice_release_availability import expanded_variants
from financial_choice_release_frontier import LocalProof, encode, filing_layouts, priced_reply
from financial_choice_release_option_native import audit_release_case, layouts, prepare_release_case, settle_release_case
from financial_choice_release_signal_native import PREMIUM, Proofs, menus
from financial_choice_reservation_ledger import SIGNAL_OFFER, SIGNAL_RECEIPT
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment

OUT = ROOT / "financial_choice_release_policy_learning.json"
FILINGS = ROOT / "financial_choice_release_policy_learning_filings.json"
NATIVE = ROOT / "financial_choice_release_policy_learning_native.json"
NATIVE_LONG = ROOT / "financial_choice_release_policy_learning_native_long.json"
STRESS = ROOT / "financial_choice_release_policy_learning_stress.json"
PAIRED = ROOT / "financial_choice_release_policy_learning_paired.json"
UNAVAILABLE = PREMIUM + 1
BUY = 3
ABSTAIN = 4
VALUE = 6
WINDOW = 20
CALIBRATION = 16
MODES = ("announced", "never", "always", "wallet", "membership", "separate", "cumulative", "shared", "oracle")
NATIVE_MODES = ("announced", "wallet", "membership", "shared")
WALLETS = ((2, 1), (3, 1), (4, 2), (4, 1), (3, 2), (2, 2))
LISTED = dict(zip((f"listed-{i}" for i in range(4)), (1, 4, 1, 4), strict=True))
ACTIONABLE = {"unlisted-alias": 4, "unlisted-alias-b": 4, "unlisted-repriced": 2}
HARMLESS = {"unlisted-reissued": 7, "unlisted-combined": 2, "unlisted-withdrawn": 1}
PROFILES = {
    "omission_shift": ((10, ACTIONABLE), (65, ACTIONABLE), (10, ACTIONABLE)),
    "meaning_shift": ((55, ACTIONABLE), (55, HARMLESS), (55, ACTIONABLE)),
    "reverse_shift": ((55, HARMLESS), (55, ACTIONABLE), (55, HARMLESS)),
    "stationary": ((30, ACTIONABLE),) * 3,
}


@dataclass(frozen=True)
class Wallet:
    cash: int
    fee: int
    value: int = VALUE


@dataclass(frozen=True)
class Outcome:
    hold: int
    settled: bool
    advance: int
    read: bool = False

    def utility(self, wallet):
        return wallet.value * self.settled - self.advance


def availability(layout, actual):
    """Minimum extra cash for each hold given the audited catalogue and historical proof."""
    proof = Proofs(layout, (actual,))
    return tuple(next((extra for extra in range(PREMIUM + 1) if proof.truth(0, hold, layout.price + extra)), UNAVAILABLE)
                 for hold in range(3))


def afford(signature, cash):
    return tuple(threshold != UNAVAILABLE and threshold <= cash for threshold in signature)


def take(signature, wallet, action):
    if action == ABSTAIN:
        return Outcome(0, False, 0)
    if action != BUY:
        return Outcome(action, afford(signature, wallet.cash)[action], PREMIUM * bool(action))
    feasible = afford(signature, wallet.cash - wallet.fee)
    hold = next((i for i, works in enumerate(feasible) if works), 0)
    return Outcome(hold, feasible[hold], wallet.fee + PREMIUM * bool(hold), True)


@cache
def utility_vector(signature, wallet):
    return tuple(take(signature, wallet, action).utility(wallet) for action in range(4))


def mean_values(counts, wallet):
    total = sum(counts.values())
    rows = tuple((n, utility_vector(signature, wallet)) for signature, n in counts.items())
    return tuple(sum(n * row[i] for n, row in rows) / total for i in range(4))


def best(values):
    return max(range(len(values)), key=lambda i: (values[i], -i))


class Learner:
    def __init__(self, announced):
        self.announced = Counter(announced)
        self.recent = deque(maxlen=WINDOW)
        self.by_wallet = defaultdict(lambda: deque(maxlen=WINDOW))
        self.all_signatures = Counter()
        self.calibration = (Counter(), Counter())
        self.observations = 0

    def update(self, wallet, signature, omitted):
        self.recent.append((signature, omitted))
        self.by_wallet[wallet].append(signature)
        self.all_signatures[signature] += 1
        if self.observations < CALIBRATION:
            self.calibration[omitted][signature] += 1
        self.observations += 1

    def decide(self, mode, wallet):
        listed = mean_values(self.announced, wallet)
        if mode == "announced":
            return best(listed)
        if mode == "never":
            return best(listed[:BUY])
        if mode == "always":
            return BUY
        if mode == "wallet":
            return BUY if wallet.cash >= PREMIUM + wallet.fee else best(listed[:BUY])
        if mode == "membership":
            if not self.recent:
                return best(listed)
            known, unknown = self.calibration
            p = sum(omitted for _, omitted in self.recent) / len(self.recent)
            in_set = mean_values(known or self.announced, wallet)
            out_set = mean_values(unknown or self.announced, wallet)
            return best(tuple((1 - p) * a + p * b for a, b in zip(in_set, out_set, strict=True)))
        if mode == "separate":
            samples = Counter(self.by_wallet[wallet])
        elif mode == "cumulative":
            samples = self.all_signatures
        elif mode in ("shared", "guarded"):
            samples = Counter(signature for signature, _ in self.recent)
        else:
            raise ValueError("Unknown release policy")
        estimates = mean_values(samples or self.announced, wallet)
        preferred = best(estimates)
        if mode == "guarded":
            prior = best(listed)
            if estimates[preferred] - estimates[prior] < 0.5:
                return prior
        return preferred


def weights(profile, segment):
    omitted, kinds = PROFILES[profile][segment]
    return {**{name: (100 - omitted) * n for name, n in LISTED.items()},
            **{name: omitted * n for name, n in kinds.items()}}


def tape(layout, profile, seed, length):
    draws = Random(f"release-{layout.case.name}-{profile}-{seed}")
    wallets = Random(f"wallet-{layout.case.name}-{seed}")
    # Finance terms vary independently of the release. Use complete wallet blocks in each segment.
    for segment in range(3):
        probabilities = weights(profile, segment)
        turns = draws.choices(tuple(probabilities), weights=tuple(probabilities.values()), k=length)
        terms = list(WALLETS) * (length // len(WALLETS))
        wallets.shuffle(terms)
        yield from ((segment, Wallet(*money), tag) for money, tag in zip(terms, turns, strict=True))


def count_case(total, outcome, wallet, truth, expected_gap):
    total.update(cases=1, settled=outcome.settled, advance=outcome.advance, reads=outcome.read,
                 utility=outcome.utility(wallet), available_settlements=any(afford(truth, wallet.cash)),
                 expected_regret=expected_gap, expected_regret_positive=expected_gap > 0,
                 ability_lost_to_fee=outcome.read and any(afford(truth, wallet.cash))
                 and not any(afford(truth, wallet.cash - wallet.fee)))


def offline(cases, *, seeds=4, length=60, value=VALUE, modes=MODES, delay=0):
    scores = defaultdict(Counter)
    for layout in cases:
        _, announced = menus(layout, full=False)
        scenarios = {tag: (branch, actual) for tag, branch, actual, _ in expanded_variants(layout, announced)}
        signatures = {tag: availability(layout, actual) for tag, (_, actual) in scenarios.items()}
        public = tuple(signatures[tag] for tag in LISTED)
        for profile, seed in product(PROFILES, range(seeds)):
            learner = Learner(public)
            pending = deque()
            for turn, (segment, wallet, tag) in enumerate(tape(layout, profile, seed, length)):
                wallet = Wallet(wallet.cash, wallet.fee, value)
                distribution = Counter()
                for release, mass in weights(profile, segment).items():
                    distribution[signatures[release]] += mass
                expected = mean_values(distribution, wallet)
                decisions = {mode: best(expected) if mode == "oracle" else learner.decide(mode, wallet) for mode in modes}
                truth = signatures[tag]
                omitted = scenarios[tag][0] is None
                for mode, action in decisions.items():
                    # The learner only sees prior publications. The oracle knows the generating distribution.
                    result = take(truth, wallet, action)
                    gap = round(max(expected) - expected[action], 10)
                    count_case(scores[profile, segment, mode], result, wallet, truth, gap)
                    if turn % length < WINDOW:
                        count_case(scores[profile, f"start-{segment}", mode], result, wallet, truth, gap)
                pending.append((wallet, truth, omitted))
                if len(pending) > delay:
                    learner.update(*pending.popleft())
    for row in scores.values():
        row["expected_regret"] = round(row["expected_regret"], 6)
    return {"layouts": len(cases), "seeds": seeds, "length": length, "value": value,
            "summary": {f"{profile}/{segment}/{mode}": row for (profile, segment, mode), row in scores.items()}}


def stress(cases):
    # Balance the computational sensitivity panel across families. Decision rules are unchanged.
    by_family = defaultdict(list)
    for layout in cases:
        by_family[layout.case.group].append(layout)
    selected = tuple(layout for family in by_family.values() for layout in family[::3])
    modes = ("announced", "wallet", "membership", "shared", "guarded", "oracle")
    settings = {(VALUE, lag) for lag in (0, 4, 12)} | {(gain, 0) for gain in (4, 10)}
    return {"cases": [layout.case.name for layout in selected], "runs": {
        f"value-{value}/delay-{delay}": offline(selected, seeds=2, value=value, modes=modes, delay=delay)
        for value, delay in sorted(settings)}}


def paired(cases):
    modes = ("announced", "membership", "shared", "guarded")
    predictions = {layout.case.name: offline((layout,), modes=modes)["summary"] for layout in cases}
    random = Random(742913)
    indices = [random.choices(tuple(predictions), k=len(cases)) for _ in range(1000)]
    comparisons = {}
    for profile in PROFILES:
        comparisons[profile] = {}
        for candidate, baseline in (("shared", "announced"), ("shared", "membership"), ("guarded", "shared"),
                                    ("guarded", "announced")):
            differences = {}
            for key, scores in predictions.items():
                segment_pairs = [tuple(scores[f"{profile}/{i}/{m}"] for m in (candidate, baseline)) for i in range(3)]
                difference = sum(a["expected_regret"] - b["expected_regret"] for a, b in segment_pairs)
                exposure = sum(scores[f"{profile}/{i}/{candidate}"]["cases"] for i in range(3))
                differences[key] = difference / exposure
            distribution = sorted(sum(differences[key] for key in sample) / len(sample) for sample in indices)
            comparisons[profile][f"{candidate}-minus-{baseline}"] = {
                "mean": round(sum(differences.values()) / len(differences), 6),
                "interval": [round(distribution[i], 6) for i in (25, 974)],
                "better_layouts": sum(n < 0 for n in differences.values()),
                "worse_layouts": sum(n > 0 for n in differences.values()),
            }
    return {"layouts": len(cases), "replicates": len(indices), "comparisons": comparisons}


def buy_projection(h, offer, manifest, episode, announcements, wallet):
    mode = "priced_scopes"
    if offer[0][0] != SIGNAL_OFFER or offer[0][-5:] != [list(manifest), mode, list(announcements), wallet.fee, episode.ceiling]:
        raise ValueError("Invalid signed projection offer")
    receipt = h.scoped("read_catalogue_release_signal", name=mode, offer=offer)["receipt"][0]
    if receipt[:3] != [SIGNAL_RECEIPT, commitment(offer), mode] or receipt[-1] != wallet.fee:
        raise ValueError("Invalid signed projection receipt")
    return receipt[3]


def execute(wire, layout, context, turn, scenario, wallet, action, *, on_publication=None, select_hold=None):
    mode = "priced_scopes"
    _, branch, actual = scenario
    cash = layout.price + wallet.cash
    _, announced = menus(layout, full=False)
    announcements = tuple(priced_reply(layout, terms) for terms in announced)
    projected = priced_reply(layout, actual)
    query = {mode: {"fee": wallet.fee, "labels": announcements}}
    outside = (actual, {mode: projected}) if branch is None else None
    identity = f"{layout.case.name}-{turn}-{context}"
    h, episode, manifest = prepare_release_case(wire, identity, layout, announced, cash, branch, PREMIUM, 1,
                                                 full=False, signals=query, outside=outside)
    paid = action == BUY
    reply = None
    if paid:
        offer, = h.scoped("catalogue_release_signal_offers")["offers"]
        reply = buy_projection(h, offer, manifest, episode, announcements, wallet)
        alternatives = LocalProof(layout).assess(mode, reply, cash - wallet.fee)
        if select_hold is None:
            hold = next((i for i, works in enumerate(alternatives) if works), 0)
        else:
            hold = select_hold(layout, reply, wallet.cash - wallet.fee, alternatives)
            if (type(hold) is not int or not 0 <= hold < 3
                    or (not alternatives[hold] if any(alternatives) else hold != 0)):
                raise ValueError("The chosen reservation did not preserve the signed feasibility result")
    else:
        hold = 0 if action == ABSTAIN else action
    names = (layout.old[hold - 1].name,) if hold else ()
    advance = wallet.fee * paid + PREMIUM * bool(hold)
    if action == ABSTAIN:
        h.scoped("revise_catalog", catalog=episode.phases[0].catalog)
        result, business = None, 0
    else:
        result, business = settle_release_case(h, episode, names, advance)
    publication = h.scoped("catalogue_publication")
    actual_digest = commitment(tuple(term.body for term in actual))
    if publication["epoch"] != 1 or publication["digest"] != commitment(publication["catalogue"]) or publication["digest"] != actual_digest:
        raise ValueError("Learning requires the authoritative actual publication")
    authenticated = tuple(Product(name, kind, tuple(roles), fee) for name, kind, roles, fee in publication["catalogue"])
    truth = availability(layout, authenticated)
    outcome = take(truth, wallet, action)
    if paid and select_hold is not None:
        if afford(truth, wallet.cash - wallet.fee)[hold] != outcome.settled:
            raise ValueError("The reservation changed whether the published case could settle")
        outcome = Outcome(hold, outcome.settled, wallet.fee + PREMIUM * bool(hold), True)
    if (hold, advance, reply) != (outcome.hold, outcome.advance, projected if paid else None):
        raise ValueError("A paid decision disagreed with independently reconciled publication")
    with closing(sqlite3.connect(f"{(wire.root / (identity + '.db')).as_uri()}?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT name,label,fee FROM catalogue_release_signal_reads ORDER BY rowid").fetchall()
        if action == ABSTAIN:
            recorded = db.execute("""SELECT (SELECT COUNT(*) FROM verification_reads),
                                             (SELECT COUNT(*) FROM evidence_spend),
                                             (SELECT COUNT(*) FROM evidence_reservations),
                                             (SELECT COUNT(*) FROM effects),
                                             (SELECT COUNT(*) FROM jobs)""").fetchone()
            if any(recorded):
                raise ValueError("An abstention posted an effect, created a job, or spent money")
    if rows != ([(mode, projected, wallet.fee)] if paid else []):
        raise ValueError("Release learning used an observation not present in its signed wallet")
    settled = 0 if result is None else audit_release_case(
        h, episode, layout, result, business, (actual_digest,), 0, names, PREMIUM, advance, outcome.settled)
    omitted = publication["digest"] not in manifest
    if on_publication is not None:
        on_publication(authenticated, truth, omitted)
    return outcome, truth, omitted, settled, business + advance


def replay(root, dialects, cases, *, long=False):
    totals, rows = defaultdict(Counter), {}
    public = provision(root)
    profile, segment_length = "meaning_shift", 48 if long else 18
    modes = ("announced", "shared", "guarded") if long else NATIVE_MODES
    for i, layout in enumerate(cases):
        _, announced = menus(layout, full=False)
        scenarios = {tag: (tag, branch, actual) for tag, branch, actual, _ in expanded_variants(layout, announced)}
        learners = {mode: Learner(tuple(availability(layout, item) for item in announced)) for mode in modes}
        with Wire(root, f"policy-{i}-{dialects[i % len(dialects)]}", dialects[i % len(dialects)], public,
                  response_timeout=60) as wire:
            for t, (segment, wallet, tag) in enumerate(tape(layout, profile, 0, segment_length)):
                for mode, learner in learners.items():
                    action = learner.decide(mode, wallet)
                    outcome, truth, omitted, settled, fee = execute(wire, layout, mode, t, scenarios[tag], wallet, action)
                    learner.update(wallet, truth, omitted)
                    rows[f"{layout.case.name}/{t}/{mode}"] = {"release": tag, "action": action, "settled": settled,
                                                                "advance": outcome.advance, "fee": fee, "truth": truth}
                    total = totals[segment, mode]
                    total.update(cases=1, settled=settled, fee=fee, reads=outcome.read, advance=outcome.advance,
                                 utility=outcome.utility(wallet))
                    if long:
                        total.update(net_after_all_fees=wallet.value * settled - fee)
    return {"cases": [layout.case.name for layout in cases], "profile": profile, "length": segment_length, "rows": rows,
            "summary": {f"{segment}/{mode}": score for (segment, mode), score in totals.items()}}


def native(cases, *, long=False):
    selected = {}
    for layout in cases:
        selected.setdefault(layout.case.group, layout)
    dialects = tuple(DIALECTS)
    with TemporaryDirectory(prefix="signed-release-policy-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(replay, Path(scratch) / order[0], order, tuple(selected.values()), long=long)
                for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("The same signed releases produced interface-dependent learning")
    return first


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--native", action="store_true")
    modes.add_argument("--native-long", action="store_true")
    modes.add_argument("--filings", action="store_true")
    modes.add_argument("--stress", action="store_true")
    modes.add_argument("--paired", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.filings:
        cases = tuple(filing_layouts())
        report, out = offline(cases), FILINGS
        report["provenance"] = {layout.case.name: layout.case.bundle.provenance for layout in cases}
    else:
        cases = tuple(layouts())
        if args.native or args.native_long:
            report, out = native(cases, long=args.native_long), NATIVE_LONG if args.native_long else NATIVE
        elif args.stress:
            report, out = stress(cases), STRESS
        elif args.paired:
            report, out = paired(cases), PAIRED
        else:
            report, out = offline(cases), OUT
    save_or_check(out, report, args.record)
    print(encode(report.get("summary", report.get("comparisons", tuple(report.get("runs", {}))))))
