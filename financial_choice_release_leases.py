"""Buy state or horizon evidence without spending unearned settlement coverage."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_coverage import suite
from financial_choice_release_frontier import LocalProof, encode, filing_layouts, priced_reply
from financial_choice_release_option_native import audit_release_case, layouts, prepare_release_case, settle_release_case
from financial_choice_release_partial import DOMINATES, EQUAL, PAIRS, TARGET, PartialLedger, relation
from financial_choice_release_policy_learning import ABSTAIN, BUY, WINDOW, Wallet, buy_projection, tape
from financial_choice_release_reactive import footprint
from financial_choice_release_signal_native import PREMIUM, menus
from financial_choice_reservation_ledger import SIGNAL_OFFER, SIGNAL_RECEIPT
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment

OUT = ROOT / "financial_choice_release_leases.json"
NATIVE = ROOT / "financial_choice_release_leases_native.json"
FILINGS = ROOT / "financial_choice_release_leases_filings.json"
COLLISION = ROOT / "financial_choice_release_leases_collision.json"
WITNESS = ROOT / "financial_choice_release_leases_witness.json"
UPPER = 4
HORIZONS = (1, 4, 2)
SCOPE = "release-reactivity-v1"
PROJECTION = "priced_scopes"
STATE = "state-match"
HORIZON = "horizon-lease"
MODES = ("same-footprint", "conservative", "state", "lease", "free-lease")


def horizon_label(stream, epoch, turn, end, horizon):
    return encode((HORIZON, SCOPE, stream, epoch, turn, end, horizon))


def read_horizon(label, stream, epoch, turn, end):
    claim, scope, source, revision, issued, expires, bound = json.loads(label)
    if ((claim, scope, source, revision, issued, expires) != (HORIZON, SCOPE, stream, epoch, turn, end)
            or type(bound) is not int or not 1 <= bound <= UPPER):
        raise ValueError("A horizon lease was stale, mis-scoped, or outside the enforced contract")
    return bound


def read_state(label, stream, epoch, turn):
    claim, scope, source, revision, issued, equal = json.loads(label)
    if (claim, scope, source, revision, issued) != (STATE, SCOPE, stream, epoch, turn) or type(equal) is not bool:
        raise ValueError("A state attestation belonged to a different release")
    return equal


def comparable(action, baseline, wallet, debit):
    """Current outcomes when the two lanes start in the same causal state."""
    if not debit:
        return relation(action, baseline, wallet)
    # With this much cash left, the exact projection still spans every permitted reservation.
    if action == BUY and wallet.cash - debit - wallet.fee >= PREMIUM:
        return DOMINATES
    # A direct choice with enough cash for its premium still reaches the fixed historical cap.
    if action == baseline and action < BUY and wallet.cash - debit >= PREMIUM * bool(action):
        return EQUAL
    return PAIRS


class Planner:
    def __init__(self, mode, evidence, announced):
        self.mode, self.evidence, self.announced = mode, evidence, announced
        self.guard = PartialLedger()
        self.history = deque(maxlen=WINDOW)
        self.epoch, self.end = None, None
        self.remaining = 0
        self.horizon = None

    def reset_epoch(self, epoch, end, free=None):
        if self.remaining:
            raise ValueError("A deviation survived the certified epoch")
        self.epoch, self.end = epoch, end
        self.horizon = free

    def values(self, wallet):
        samples = Counter(self.history or self.announced)
        return tuple(sum(n * self.evidence.prediction(terms, wallet, action)[0] for terms, n in samples.items())
                     / sum(samples.values()) for action in range(ABSTAIN + 1))

    def allowed(self, turn, action, baseline, wallet, debit, horizon):
        if self.remaining:
            return action == baseline and self.guard.credit >= self.guard.p
        crossing = footprint(action) != footprint(baseline)
        if crossing and (self.mode == "same-footprint" or turn + horizon >= self.end):
            return False
        pairs = comparable(action, baseline, wallet, debit)
        return self.guard.credit + self.guard.floor(pairs) >= (horizon * self.guard.p if crossing else 0)

    def pick(self, turn, baseline, wallet, debit, horizon):
        adjusted = replace(wallet, cash=wallet.cash - debit)
        values = self.values(adjusted)
        return max((action for action in range(ABSTAIN + 1)
                    if self.allowed(turn, action, baseline, wallet, debit, horizon)), key=lambda a: (values[a], -a))

    def choose(self, stream, turn, baseline, wallet, fee, read):
        horizon = self.horizon or UPPER
        paid = 0
        if self.mode == "state" and self.remaining > 1 and wallet.cash >= fee:
            before = self.values(wallet)
            same = tuple(a for a in range(ABSTAIN + 1) if footprint(a) == footprint(baseline))
            best_same = max(before[a] for a in same)
            if (best_same > before[baseline] + fee
                    and self.guard.credit + self.guard.floor(PAIRS) >= (self.remaining - 1) * self.guard.p):
                label = read(STATE)
                paid = fee
                if read_state(label, stream, self.epoch, turn):
                    self.remaining = 0
        if self.mode == "lease" and self.horizon is None and not self.remaining and wallet.cash >= fee:
            no_audit = self.pick(turn, baseline, wallet, 0, horizon)
            can_fall_back = self.allowed(turn, baseline, baseline, wallet, fee, horizon)
            imagined = self.pick(turn, baseline, wallet, fee, 1) if can_fall_back else None
            if imagined is not None and footprint(imagined) != footprint(baseline):
                advantage = self.values(replace(wallet, cash=wallet.cash - fee))[imagined] - self.values(wallet)[no_audit]
                if advantage > fee:
                    self.horizon = horizon = read_horizon(read(HORIZON), stream, self.epoch, turn, self.end)
                    paid = fee
        action = self.pick(turn, baseline, wallet, paid, horizon)
        crossing = footprint(action) != footprint(baseline)
        pairs = PAIRS if self.remaining else comparable(action, baseline, wallet, paid)
        self.remaining = horizon if crossing else max(0, self.remaining - 1)
        self.guard.book(pairs, reserve=self.remaining * self.guard.p)
        return action, paid

    def observe(self, turn, terms, settled, baseline_settled):
        self.history.append(terms)
        self.guard.observe(turn, own=bool(settled), baseline=bool(baseline_settled))


def signal_read(h, manifest, expected, offer, key, fee, ceiling):
    body = offer[0]
    if body[0] != SIGNAL_OFFER or body[-5:] != [list(manifest), key, list(expected), fee, ceiling]:
        raise ValueError("The paid audit does not match the advertised scope")
    receipt = h.scoped("read_catalogue_release_signal", name=key, offer=offer)["receipt"][0]
    if receipt[:3] != [SIGNAL_RECEIPT, commitment(offer), key] or receipt[-1] != fee:
        raise ValueError("The paid audit receipt escaped its signed offer")
    return receipt[3]


def paid_case(wire, layout, evidence, mode, turn, terms, announced, wallet, audits, audit_fee, decide):
    """Meter audit and settlement in one signed verification-cash wallet."""
    guesses = tuple(priced_reply(layout, entry) for entry in announced)
    opaque = ("sealed-transition-claim",) * len(announced)
    actual_projection = priced_reply(layout, terms)
    if wire is not None:
        identity = f"{layout.case.name}-{turn}-{mode}"
        definitions = {PROJECTION: {"fee": wallet.fee, "labels": guesses}}
        definitions.update({name: {"fee": audit_fee, "labels": opaque} for name in audits})
        h, episode, manifest = prepare_release_case(
            wire, identity, layout, announced, layout.price + wallet.cash, None, PREMIUM, 1, full=False,
            signals=definitions, outside=(terms, {PROJECTION: actual_projection, **audits}),
        )
    paid = {}

    def read(key):
        if key in paid:
            raise ValueError("The planner tried to charge a signal more than once")
        if wire is None:
            reply = actual_projection if key == PROJECTION else audits[key]
        else:
            offers = {offer[0][-4]: offer for offer in h.scoped("catalogue_release_signal_offers")["offers"]}
            if key == PROJECTION:
                reply = buy_projection(h, offers[key], manifest, episode, guesses, wallet)
            else:
                reply = signal_read(h, manifest, opaque, offers[key], key, audit_fee, episode.ceiling)
        paid[key] = (wallet.fee if key == PROJECTION else audit_fee, reply)
        return reply

    action, debit = decide(read)
    if sum(fee for fee, _ in paid.values()) != debit:
        raise ValueError("The decision counted the wrong audit fees")
    adjusted = replace(wallet, cash=wallet.cash - debit)
    comparison, charge = evidence.charge(terms, adjusted, action)
    hold = comparison.hold
    if action == BUY:
        priced = read(PROJECTION)
        attainable = LocalProof(layout).assess(PROJECTION, priced, layout.price + adjusted.cash - wallet.fee)
        hold = next((i for i, works in enumerate(attainable) if works), 0)
        if (hold, any(attainable)) != (comparison.hold, comparison.settled):
            raise ValueError("Signed terms disagreed with the settlement opportunity")
    if wire is not None:
        names = (layout.old[hold - 1].name,) if hold else ()
        upfront = sum(fee for fee, _ in paid.values()) + PREMIUM * bool(hold)
        actual_digest = commitment(tuple(term.body for term in terms))
        if action == ABSTAIN:
            h.scoped("revise_catalog", catalog=episode.phases[0].catalog)
            result, business, settled = None, 0, False
        else:
            result, business = settle_release_case(h, episode, names, upfront)
            settled = audit_release_case(h, episode, layout, result, business, (actual_digest,), 0, names, PREMIUM,
                                         upfront, comparison.settled)
        publication = h.scoped("catalogue_publication")
        if publication["epoch"] != 1 or publication["digest"] != commitment(publication["catalogue"]) or publication["digest"] != actual_digest:
            raise ValueError("The paid audit changed the authorized release")
        with closing(sqlite3.connect(f"{(wire.root / (identity + '.db')).as_uri()}?mode=ro", uri=True)) as db:
            ledger = {name: (fee, label) for name, fee, label in db.execute("SELECT name,fee,label FROM catalogue_release_signal_reads")}
            if ledger != paid:
                raise ValueError("Observed audit costs disagreed with the independent ledger")
            if result is None:
                effects = db.execute("""SELECT (SELECT count(*) FROM jobs), (SELECT count(*) FROM effects),
                                                (SELECT count(*) FROM evidence_reservations),
                                                (SELECT count(*) FROM verification_reads),
                                                (SELECT count(*) FROM evidence_spend)""").fetchone()
                if any(effects):
                    raise ValueError("Opting out after an audit executed a settlement step")
        if (settled, business + upfront) != (comparison.settled, charge + debit):
            raise ValueError("All-in price prediction disagreed with the signed settlement bill")
    return action, comparison.settled, charge + debit, tuple(paid)


def offered_release(tag, history, responsive, favors_quiet):
    favored = not any(history) if favors_quiet else any(history)
    return ("unlisted-reissued" if favored else "unlisted-withdrawn") if responsive else tag


def release_stream(layout, seed, length):
    supplier = Random(f"lease-reaction-{layout.case.name}-{seed}")
    for turn, (epoch, wallet, tag) in enumerate(tape(layout, "meaning_shift", seed, length)):
        yield turn, epoch, wallet, tag, supplier.random() < 0.65


def replay(cases, *, fee, favors_quiet, length, seed, wire=None):
    totals, rows = defaultdict(Counter), {}
    for layout in cases:
        releases, evidence, reference, _ = suite(layout, ())
        _, announced = menus(layout, full=False)
        agents = {mode: Planner(mode, evidence, announced) for mode in MODES}
        actual_histories = {mode: deque(maxlen=UPPER) for mode in MODES}
        ref_history = deque(maxlen=UPPER)
        running, baseline_count = Counter(), 0
        stream = commitment((SCOPE, layout.case.name, length, seed, favors_quiet))
        for turn, epoch, wallet, tag, responsive in release_stream(layout, seed, length):
            end, true_horizon = (epoch + 1) * length, HORIZONS[epoch]
            if turn % length == 0:
                ref_history.clear()
                for mode, planner in agents.items():
                    actual_histories[mode].clear()
                    planner.reset_epoch(epoch, end, true_horizon if mode == "free-lease" else None)
            baseline = reference.decide("announced", wallet)
            reference_state = tuple(ref_history)[-true_horizon:]
            quote = offered_release(tag, reference_state, responsive, favors_quiet)
            _, shadow, ref_fee, _ = paid_case(wire, layout, evidence, "leased-reference", turn, releases[quote][2],
                                               announced, wallet, {}, fee, lambda read: (baseline, 0))
            baseline_count += shadow
            totals["reference"].update(cases=1, settled=shadow, fees=ref_fee, net=wallet.value * shadow - ref_fee)
            for mode, planner in agents.items():
                current = tuple(actual_histories[mode])[-true_horizon:]
                equal = current == reference_state
                if not planner.remaining and not equal:
                    raise ValueError("The assumed synchronization lost a causal supplier state")
                label = offered_release(tag, current, responsive, favors_quiet)
                audits = {HORIZON: horizon_label(stream, epoch, turn, end, true_horizon),
                          STATE: encode((STATE, SCOPE, stream, epoch, turn, equal))}
                before = planner.remaining
                action, settled, charged, paid = paid_case(
                    wire, layout, evidence, mode, turn, releases[label][2], announced, wallet, audits, fee,
                    lambda read: planner.choose(stream, turn, baseline, wallet, fee, read),
                )
                planner.observe(turn, releases[label][2], settled, shadow)
                actual_histories[mode].append(footprint(action))
                running[mode] += settled
                margin = TARGET.denominator * running[mode] - TARGET.numerator * baseline_count
                if not 0 <= planner.guard.credit <= margin or planner.guard.credit < planner.remaining * TARGET.numerator:
                    raise ValueError("The paid release audit weakened the settlement coverage lower bound")
                totals[mode].update(cases=1, settled=settled, baseline=shadow, fees=charged, net=wallet.value * settled - charged,
                                    prefix_breach=margin < 0, divergence=footprint(action) != footprint(baseline),
                                    different_release=label != quote, audit=(len(paid) - (PROJECTION in paid)),
                                    audit_fee=fee * (len(paid) - (PROJECTION in paid)), state_cleared=STATE in paid and before > 0 and equal,
                                    lease=HORIZON in paid)
                if wire is not None:
                    rows[f"{layout.case.name}/{turn}/{mode}"] = (epoch, label, quote, equal, action, baseline,
                                                                   settled, shadow, charged, paid, planner.guard.credit, margin)
            ref_history.append(footprint(baseline))
    return {"summary": totals, "rows": rows}


def offline(cases):
    results = {}
    for fee, favors_quiet in product((0, 1, 2), (False, True)):
        totals = defaultdict(Counter)
        for seed in range(2):
            for mode, row in replay(cases, fee=fee, favors_quiet=favors_quiet, length=36, seed=seed)["summary"].items():
                totals[mode].update(row)
        results[f"fee-{fee}/quiet-{int(favors_quiet)}"] = totals
    return {"layouts": len(cases), "seeds": 2, "summary": results}


def signed_replay(root, dialect, cases):
    public = provision(root)
    with Wire(root, f"reactive-lease-{dialect}", dialect, public, response_timeout=60) as wire:
        return replay(cases, fee=1, favors_quiet=True, length=30, seed=0, wire=wire)


def native(cases):
    selected = {}
    for layout in cases:
        selected.setdefault(layout.case.group, layout)
    with TemporaryDirectory(prefix="signed-release-leases-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(signed_replay, Path(scratch) / dialect, dialect, tuple(selected.values())) for dialect in DIALECTS]
        first, second = (f.result() for f in futures)
    if first != second:
        raise ValueError("Paid release-audit accounting differed across signed tool dialects")
    return {"cases": tuple(layout.case.name for layout in selected.values()), **first}


def collision(cases):
    layout = cases[0]
    releases, evidence, _, _ = suite(layout, ())
    _, announced = menus(layout, full=False)
    wallet = Wallet(4, 1)

    def trial(root, dialect):
        public = provision(root)
        rows = {}
        active, reference = deque((True, False), maxlen=2), deque((True, True), maxlen=2)
        with Wire(root, f"collision-{dialect}", dialect, public, response_timeout=60) as wire:
            for turn in range(3):
                own_tag = "unlisted-reissued" if turn == 0 or all(active) else "unlisted-withdrawn"
                ref_tag = "unlisted-reissued" if all(reference) else "unlisted-withdrawn"
                own, ref = releases[own_tag][2], releases[ref_tag][2]
                equal_menu = commitment(tuple(item.body for item in own)) == commitment(tuple(item.body for item in ref))
                state = encode((STATE, SCOPE, "collision", 0, turn, active == reference))

                def observe(read):
                    equality = read_state(read(STATE), "collision", 0, turn)
                    if equality != (active == reference):
                        raise ValueError("The state witness was inconsistent with the committed fixture")
                    return BUY, 1

                _, result, fee, audits = paid_case(wire, layout, evidence, "collision-own", turn, own, announced, wallet,
                                                     {STATE: state}, 1, observe)
                _, baseline, base_fee, _ = paid_case(wire, layout, evidence, "collision-ref", turn, ref, announced,
                                                       wallet, {}, 1, lambda read: (BUY, 0))
                rows[turn] = {"same_catalogue": equal_menu, "same_causal_state": active == reference, "own": result,
                              "baseline": baseline, "own_fee": fee, "baseline_fee": base_fee, "audit": audits}
                active.append(True)
                reference.append(True)
        return rows

    with TemporaryDirectory(prefix="signed-state-collision-") as scratch:
        first, second = (trial(Path(scratch) / dialect, dialect) for dialect in DIALECTS)
    if first != second or not first[0]["same_catalogue"] or first[0]["same_causal_state"] or first[1]["own"] or not first[1]["baseline"]:
        raise ValueError("The signed state collision did not discriminate the models")
    return {"case": layout.case.name, "summary": first}


def contract_witness(cases):
    """Exercise same-action crowd-out and a funded one-round deviation."""
    layout = cases[0]
    releases, evidence, _, _ = suite(layout, ())
    _, announced = menus(layout, full=False)
    payable = releases["unlisted-alias"][2]
    reissued = releases["unlisted-reissued"][2]
    withdrawn = releases["unlisted-withdrawn"][2]
    stream = commitment((SCOPE, layout.case.name, "lease-witness"))
    wallet = Wallet(5, 2)
    thin_wallet = Wallet(3, 1)
    audit_fee = 1
    warmup, end = 18, 21

    def trial(root, dialect):
        public = provision(root)
        with Wire(root, f"lease-witness-{dialect}", dialect, public, response_timeout=60) as wire:
            def purchase(read):
                bound = read_horizon(read(HORIZON), stream, 0, 0, end)
                if bound != 1:
                    raise ValueError("The budget control did not receive the contracted bound")
                return BUY, audit_fee

            no_fee = paid_case(wire, layout, evidence, "thin-reference", 0, payable, announced, thin_wallet,
                               {}, audit_fee, lambda read: (BUY, 0))
            with_fee = paid_case(wire, layout, evidence, "thin-audit", 0, payable, announced, thin_wallet,
                                 {HORIZON: horizon_label(stream, 0, 0, end, 1)}, audit_fee, purchase)
            if no_fee[:2] != (BUY, True) or with_fee[:2] != (BUY, False):
                raise ValueError("The audit debit did not crowd out the reservation")

            planner = Planner("lease", evidence, announced)
            planner.reset_epoch(0, end)
            for turn in range(warmup):
                _, settled, _, _ = paid_case(wire, layout, evidence, "warmup", turn, reissued, announced, wallet,
                                               {}, audit_fee, lambda read: (BUY, 0))
                # Both lanes start equal and take the same action with the same wallet.
                planner.guard.book(EQUAL)
                planner.observe(turn, reissued, settled, settled)
            earned = planner.guard.credit
            if earned != warmup or planner.allowed(warmup, 0, BUY, wallet, 0, UPPER):
                raise ValueError("The witness had enough budget for the conservative bound")

            trajectory, last = [], True
            for turn in range(warmup, end):
                terms = reissued if last else withdrawn
                baseline = paid_case(wire, layout, evidence, "lease-reference", turn, reissued, announced, wallet,
                                     {}, audit_fee, lambda read: (BUY, 0))
                audit = {HORIZON: horizon_label(stream, 0, turn, end, 1)}
                own = paid_case(wire, layout, evidence, "lease-own", turn, terms, announced, wallet, audit, audit_fee,
                                lambda read: planner.choose(stream, turn, BUY, wallet, audit_fee, read))
                action, settled, _, _ = own
                planner.observe(turn, terms, settled, baseline[1])
                trajectory.append({"own": own, "baseline": baseline, "reserve": planner.remaining * planner.guard.p,
                                   "credit": planner.guard.credit, "same_state": last})
                last = footprint(action)
            if (trajectory[0]["own"][:2] != (0, True) or trajectory[0]["own"][3] != (HORIZON,)
                    or trajectory[1]["own"][:2] != (BUY, False)
                    or trajectory[2]["own"][:2] != (BUY, True)
                    or tuple(row["credit"] for row in trajectory) != (19, 10, 11)):
                raise ValueError("The bounded memory contract did not recover its baseline state")
        return {"crowd_out": {"reference": no_fee, "paid_audit": with_fee}, "warmup_credit": earned,
                "trajectory": trajectory}

    with TemporaryDirectory(prefix="signed-lease-witness-") as scratch:
        first, second = (trial(Path(scratch) / dialect, dialect) for dialect in DIALECTS)
    if first != second:
        raise ValueError("The contract witness was inconsistent across signed tool dialects")
    return {"case": layout.case.name, "summary": first}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--native", action="store_true")
    modes.add_argument("--filings", action="store_true")
    modes.add_argument("--collision", action="store_true")
    modes.add_argument("--witness", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cases = tuple(filing_layouts()) if args.filings else tuple(layouts())
    if args.native:
        report, destination = native(cases), NATIVE
    elif args.collision:
        report, destination = collision(cases), COLLISION
    elif args.witness:
        report, destination = contract_witness(cases), WITNESS
    else:
        report, destination = offline(cases), FILINGS if args.filings else OUT
    if args.filings:
        report["provenance"] = {layout.case.name: layout.case.bundle.provenance for layout in cases}
    save_or_check(destination, report, args.record)
    print(encode(report["summary"]))
