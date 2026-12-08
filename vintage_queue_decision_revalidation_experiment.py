"""Measure receipt revalidation under binding posted and margin-stress credit schedules."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json

import numpy as np

import vintage_queue_decision_revalidation as learner

reopen, capsule = learner.reopen, learner.capsule
baseline, bench, study = reopen.baseline, reopen.bench, reopen.study
learning = baseline.learning
NAME = "vintage_queue_decision_revalidation"
PROTOCOL = bench.PROTOCOL.with_name(f"{NAME}_protocol.json")
REPORT = bench.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = bench.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = bench.SEAL.with_name(f"{NAME}_sha256.json")


def hashes():
    paths = (PROTOCOL, reopen.SEAL, REPORT, TRACE, bench.ROOT / f"{NAME}.py",
             bench.ROOT / f"{NAME}_experiment.py")
    return {str(path.relative_to(bench.ROOT)): bench.files.sha(path.read_bytes()) for path in paths}


@dataclass(frozen=True)
class Menu:
    key: str
    source: str
    group: str
    margins: np.ndarray
    realized: float | None


def offer_prefix(fixture, tariff, escrow, theta):
    contract = dict(visibility="internal", delay=0, fee=escrow)
    session = fixture.session(contract, tariff, (fixture.index, tariff, "credit", escrow))
    pair = fixture.planner.pair
    while not session.done:
        obs = session.observe()
        fallback, task = learning.cal.first_paid(session, obs)
        candidate = learning.candidate(session, obs, task, theta) if task is not None else None
        if candidate is not None:
            offer = candidate[2]
            job, support, _, before, after = baseline.feedback.selected_states(session, task, offer, False)
            vectors = np.asarray([baseline.vector(pair, job, w) for w in support])
            if len(set(vectors[:, -1])) == 2 and before is not None and after is not None:
                target = next(a for a in obs["actions"] if a["id"] == fallback)
                return session, job, support, target, offer, vectors, [before[w] - after[w] for w in support]
        session.step(fallback)
    return None


def invoice(prefix, actual):
    session, job, support, target, offer, vectors, gross = prefix
    pair = session.planner.pair
    world = tuple(actual[job])
    position = next(i for i, w in enumerate(support) if pair.worlds[job][w] == world)
    observed = learning.paired.run_paired(session, target, offer)
    if not observed["matched"]:
        raise ValueError("Credit settlement loses the matched lawful shadow")
    result = observed["saving"] * session.clock
    if abs(result + offer["fee"] - gross[position]) > 1e-8:
        raise ValueError("Legal-path support disagrees with the paired invoice")
    return result, int(vectors[position, -1])


def panels(protocol, plans, original, chain, tariffs, theta, grid, *, score):
    menu = {"posted": [], "margin_fixed": [], "margin_stress": []}
    stress, fixed = protocol["margin_stress"], protocol["margin_fixed"]
    z = int(np.abs(grid).argmin())
    for plan in plans:
        with study.open_fixture(plan, original, chain, tariffs) as fixture:
            group = study.prior.cal.workflow(fixture.scope[2], fixture.scope[3])
            for tariff in tariffs:
                escrows = set(stress["escrows"]) | {fixed["escrow"]} | {r["escrow"] for r in protocol["posted"]}
                prefixes = {}
                invoices = {}

                def prefix(escrow):
                    if escrow not in prefixes:
                        prefixes[escrow] = offer_prefix(fixture, tariff, escrow, theta)
                    return prefixes[escrow]

                def register(family, escrow, amount, refund, curves, offset):
                    if not 0 <= refund <= escrow - amount:
                        raise ValueError("Stress credit altered the legal escrow")
                    realized = None
                    if score:
                        if escrow not in invoices:
                            invoices[escrow] = invoice(prefix(escrow), plan[2].batches[plan[3]].worlds)
                        original_bill, marked = invoices[escrow]
                        realized = original_bill + refund + amount * marked
                    key = f"{fixture.index}/{tariff}/{escrow}/{offset}"
                    menu[family].append(Menu(key, fixture.scope[0], group, curves + refund, realized))

                for quote in (*protocol["posted"], fixed):
                    escrow, conditional = quote["escrow"], quote["conditional_credit"]
                    initial = prefix(escrow)
                    if initial is None:
                        continue
                    vectors, gross = initial[-2:]
                    curves = learner.menu_margins(vectors, gross, escrow, conditional, theta, grid)
                    for offset in quote.get("margin_ticks", (None,)):
                        refund = 0. if offset is None else float(offset - curves[z])
                        if 0 <= refund <= escrow - conditional:
                            family = "posted" if offset is None else "margin_fixed"
                            register(family, escrow, conditional, refund, curves, offset)

                for escrow in sorted(escrows):
                    initial = prefix(escrow)
                    if initial is None:
                        continue
                    vectors, gross = initial[-2:]
                    mu = learner.menu_margins(vectors, gross, 0, 0, theta, grid)[z]
                    prob = learner.menu_margins(vectors, np.zeros(len(vectors)), 0, 1, theta, grid)[z]
                    adjustments = []
                    for offset in stress["margin_ticks"]:
                        ceiling = min(stress["max_conditional_credit"], (escrow - mu + offset) / prob,
                                      (mu - offset) / (1 - prob))
                        if ceiling <= 1e-9:
                            break
                        conditional = ceiling / 2
                        curves = learner.menu_margins(vectors, gross, escrow, conditional, theta, grid)
                        refund = float(offset - curves[z])
                        adjustments.append((conditional, refund, curves, offset))
                    if len(adjustments) == len(stress["margin_ticks"]):
                        for row in adjustments:
                            register("margin_stress", escrow, *row)
                        break
    return menu


def sum_rows(menus, choose, regret):
    by_source, traces = {}, {}
    for row, take, loss in zip(menus, choose, regret, strict=True):
        assert row.realized is not None
        gain = row.realized if take else 0.
        for source in {row.source, "total"}:
            by_source.setdefault(source, Counter()).update(
                menus=1, claims=int(take), profitable=int(take and row.realized > 0),
                loss_claims=int(take and row.realized < 0), gross_ticks=gain,
                factual_regret=max(0., row.realized) - gain, model_regret=float(loss),
                )
        traces[row.key] = dict(claim=int(take), net_ticks=gain, paired_ticks=row.realized)
    return by_source, traces


def learn(protocol, theta, grid, early, late, trusted, recovered, pending):
    observed, ambiguous = learner.train_data(recovered, pending, theta)
    penalties = protocol["position_penalty"]
    early_vectors = np.stack([row.margins for row in early])
    group_sizes = Counter(row.group for row in early)
    weights = np.array([1 / (group_sizes[row.group] * len(group_sizes)) for row in early])
    risk = learner.board(early_vectors, weights)
    late_vectors = np.stack([row.margins for row in late])
    grad = {key: row.scale * (row.possible[-1] - row.possible[0]) / row.observed
            for key, row in ambiguous.items()}
    methods = {name: budgets for name, budgets in (
        ("decision", protocol["read_budgets"]), ("gradient_width", protocol["read_budgets"]),
        ("fixed_shuffle", protocol["read_budgets"]), ("all_ambiguous", [len(pending)]),
        ("no_read", [0]), ("frozen", [0]), ("fitted_point", [0]))}
    score, traces = {}, {}

    def evaluate(fit, method, route):
        endpoints = fit.endpoints
        z = int(np.abs(grid).argmin())
        exact = int(fit.point.argmin())
        if method == "frozen":
            endpoints = (z, z)
        elif method == "fitted_point":
            endpoints = (exact, exact)
        elif method == "all_ambiguous" and endpoints != (exact, exact):
            raise ValueError("Audited archive did not recover the exact optimal coefficient")
        chosen, losses = learner.summarise_decisions(late_vectors, endpoints)
        summary, records = sum_rows(late, chosen, losses)
        fee = len(route) * protocol["read_ticks"]
        summary["total"]["post_audit_ticks"] = summary["total"]["gross_ticks"] - fee
        name = f"{method}/{len(route)}"
        score[name] = dict(bounds=grid[list(fit.endpoints)].tolist(), decisions=grid[list(endpoints)].tolist(),
                           reference_regret=float(risk[fit.endpoints]), read_ticks=fee, by_source=summary)
        traces[name] = dict(reads=list(route), menus=records)

    for method, budgets in methods.items():
        fit = learner.Fit(grid, penalties, observed, ambiguous)
        archive = learner.Archive(trusted, pending, max(budgets))
        if not max(budgets):
            evaluate(fit, method, [])
            continue
        order = sorted(pending, key=lambda key: (-grad[key], key))
        if method == "fixed_shuffle":
            order.sort(key=lambda key: capsule.commitment(["registered-permutation", key]))
        for count in range(1, max(budgets) + 1):
            if method == "decision":
                key = min(fit.remaining, key=lambda item: (float(np.max(risk[fit.branches(item)])),
                                                           -grad[item], item))
            else:
                key = order[count - 1]
            revealed = archive.read(key)
            public = pending[key]
            realized = learner.masses(public.receipt, public.public_before, theta, ambiguous[key].scale,
                                      revealed)
            fit.admit(key, realized.loss(fit.rates, realized.possible[0]))
            if count in budgets:
                evaluate(fit, method, archive.seen)
    return score, traces


def measure(protocol):
    if reopen.hashes() != bench.files.load(reopen.SEAL):
        raise ValueError("Baseline evidence archive changed")
    cfg = bench.files.load(study.PROTOCOL)
    original, chain, tariffs, plans = study.catalogue()
    boundary = tuple(bench.files.load(study.ancestor.REPORT)["boundary"])
    early = [p for p in plans if study.control.period(p[1][2]) < boundary]
    late = [p for p in plans if study.control.period(p[1][2]) >= boundary]
    prior = bench.files.load(baseline.REPORT)
    width = protocol["historical_bill_width"]
    theta = np.asarray(prior["fits"][str(width)]["coarse"])
    grid_cfg = protocol["coefficient_grid"]
    grid = np.linspace(grid_cfg["min"], grid_cfg["max"], grid_cfg["count"])
    rows = reopen.collect(cfg, early, original, chain, tariffs, width=width)
    trusted, recovered, pending = reopen.admit_training(rows)
    reference = panels(protocol, early, original, chain, tariffs, theta, grid, score=False)
    held = panels(protocol, late, original, chain, tariffs, theta, grid, score=True)
    report, traces = {}, {}
    for family in reference:
        out, runs = {}, {}
        if reference[family] and held[family]:
            out, runs = learn(protocol, theta, grid, reference[family], held[family], trusted, recovered, pending)
        report[family] = dict(development=len(reference[family]), holdout=len(held[family]), results=out)
        traces[family] = runs
    return dict(report=report, ambiguous=len(pending), recoverable=len(recovered), boundary=boundary), traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if not args.record and hashes() != bench.files.load(SEAL):
        raise ValueError("The registered regret experiment changed")
    result, traces = json.loads(json.dumps(measure(bench.files.load(PROTOCOL))))
    if args.record:
        bench.record(REPORT, result)
        bench.record(TRACE, traces)
        bench.record(SEAL, hashes())
    elif (result, traces) != (bench.files.load(REPORT), bench.files.load(TRACE)):
        raise ValueError("Decision-targeted revalidation did not reproduce")
    print(json.dumps({name: dict(development=row["development"], holdout=row["holdout"])
                      for name, row in result["report"].items()}, indent=2))
