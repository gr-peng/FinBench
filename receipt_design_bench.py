"""Freeze old-evidence writers, then replay actual disclosures and their matched alternative histories."""

import argparse
import itertools
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import quantlib_calendar_data as files
import rank_companyfacts as sec
import rank_evidence_bounds as previous
import rank_observer_transfer as ranked
import rank_transfer_data as data
import receipt_writer_agent as agent
from native_route_bench import OUT as RESULTS
from receipt_rank import Feed, old_order

FROZEN = RESULTS / "receipt_anchor_policies.json"
OUT = RESULTS / "receipt_design_benchmark.json"
TAGS = (
    "InventoryNet",
    "AccountsReceivableNetCurrent",
    "PropertyPlantAndEquipmentNet",
    "LongTermDebtNoncurrent",
)
BUDGETS = (1, 2, 4)
TEMPLATES = ("first", "last", "middle", "quarter", "three_quarters", *range(-4, 5))


def _position(template, m, k):
    if isinstance(template, int):
        return k + template
    return {
        "first": 1,
        "last": m,
        "middle": (m + 1) // 2,
        "quarter": (m + 3) // 4,
        "three_quarters": (3 * m + 3) // 4,
    }[template]


@lru_cache(maxsize=100000)
def positions(kind, m, k, b, template=()):
    if b == 0 or m == 0:
        return ()
    if kind == "full":
        return tuple(range(1, m + 1))
    if kind == "adjacent":
        candidates = sorted(range(1, m + 1), key=lambda j: (abs(2 * j - 2 * k + 1), j))
    elif kind == "even":
        candidates = [((m + 1) * i + (b + 1) // 2) // (b + 1) for i in range(1, b + 1)]
    elif kind == "random":
        candidates = random.Random(f"receipt/positions/{m}/{k}/{b}").sample(
            range(1, m + 1), min(m, b)
        )
    elif kind == "top":
        candidates = list(range(1, b + 1))
    elif kind == "template":
        candidates = [_position(t, m, k) for t in template]
    else:
        raise ValueError(f"Unknown writer {kind}")
    # Invalid or colliding public positions are filled deterministically, preserving equal payload sizes.
    selected = dict.fromkeys(
        j for j in itertools.chain(candidates, range(1, m + 1)) if 1 <= j <= m
    )
    return tuple(sorted(itertools.islice(selected, min(b, m))))


@dataclass
class CalibrationCase:
    m: int
    rank: int
    required: int
    initial: tuple
    intervals: tuple

    def resolved(self, selected):
        lo, hi = self.initial
        for j in selected:
            left, right = self.intervals[j - 1]
            lo, hi = max(lo, left), min(hi, right)
        return not lo <= self.required <= hi or lo == hi


def freeze():
    from gdp_vintage import VintageArchive

    cases, all_requests = [], 0
    for w in data.windows(VintageArchive(), 2013, 2018):
        edits = w.changes()
        for k in agent.RANKS:
            p = data.request(w, k, False)
            feed = Feed.derive(edits, len(w.before), p)
            all_requests += 1
            if feed.decide(()) is not None:
                continue
            values = old_order(w.before, p["pivot"])
            cases.append(
                CalibrationCase(
                    len(values),
                    k,
                    feed.target - feed.new_ahead,
                    feed.initial_interval(),
                    tuple(feed.anchor_interval(i, v) for i, v in enumerate(values, 1)),
                )
            )

    def evaluate(template):
        return sum(
            case.resolved(
                positions("template", case.m, case.rank, len(template), tuple(template))
            )
            for case in cases
        )

    greedy = []
    choices = {}
    for b in range(1, max(BUDGETS) + 1):
        scores = [(evaluate(greedy + [t]), t) for t in TEMPLATES if t not in greedy]
        best = max(s for s, _ in scores)
        greedy.append(next(t for s, t in scores if s == best))
        if b not in BUDGETS:
            continue
        candidates = [(evaluate(t), t) for t in itertools.combinations(TEMPLATES, b)]
        top = max(s for s, _ in candidates)
        choices[str(b)] = {
            "greedy": list(greedy),
            "joint": list(next(t for s, t in candidates if s == top)),
            "greedy_resolved": evaluate(greedy),
            "joint_resolved": top,
            "joint_ties": sum(s == top for s, _ in candidates),
        }
    files.save(
        FROZEN,
        {
            "policies": choices,
            "n_id_only": all_requests,
            "ambiguous_at_zero": len(cases),
            "templates": TEMPLATES,
            "protocol_sha256": files.sha(agent.PROTOCOL.read_bytes()),
        },
    )
    print(
        "Calibrated old-evidence writers", all_requests, len(cases), choices, flush=True
    )


def repertoire(fitted, m, k, amount):
    ans = {"empty": (), "full": positions("full", m, k, m) if not amount else ()}
    for b in BUDGETS:
        for kind in ("adjacent", "even", "random", "top", "greedy", "joint"):
            template = (
                tuple(fitted[str(b)][kind]) if kind in ("joint", "greedy") else ()
            )
            option = "template" if template else kind
            ans[f"{kind}/{b}"] = (
                positions(option, m, k, b, template) if not amount else ()
            )
    return ans


def evaluate(windows, policies, programs, pair_audit=True):
    totals, metrics = defaultdict(Counter), defaultdict(lambda: defaultdict(Counter))
    pairs, collisions = defaultdict(Counter), []
    releases = set()
    tag_days = Counter()
    baseline_by_day = defaultdict(Counter)
    changed_rows = 0
    for w in windows:
        edits = w.changes()
        changed_rows += len(edits)
        releases.add(w.release)
        tag_days[w.precision] += 1
        run = agent.Runner(w)
        oracle = ranked.Evidence(w)
        try:
            for k in agent.RANKS:
                if k > len(w.before):
                    continue
                pivot = data.winner(w.before, k)
                ordered = old_order(w.before, pivot)
                for amount in (False, True):
                    p = data.request(w, k, amount)
                    feed = Feed.derive(edits, len(w.before), p)
                    bare = feed.decide(())
                    direct = data.correct(w, p)
                    verified, _, _, error = oracle.query(
                        ranked.FIXED["indexed_range"], p
                    )
                    if (
                        error
                        or verified is not direct
                        or previous.bounds_from_feed(edits, len(w.before), p)[0]
                        is not bare
                    ):
                        raise ValueError(
                            "Independent sorting, indexed query or no-receipt reader disagreed"
                        )

                    def tally(name, action, words, bad=False):
                        delivered = verified if action is None else action
                        row = {
                            "n": 1,
                            "old_words": words,
                            "zero_ambiguous": bare is None,
                            "second_reads": action is None,
                            "resolved_previously_ambiguous": bare is None
                            and action is not None,
                            "extra_reads_on_previously_decidable": bare is not None
                            and action is None,
                            "unsafe_reuse": delivered and not direct,
                            "unnecessary_refresh": not delivered and direct,
                            "correct_after_read": delivered is direct,
                            "program_errors": bad,
                        }
                        totals[name].update(row)
                        metrics[w.precision][name].update(row)
                        if name in (
                            "empty",
                            "adjacent/2",
                            "joint/2",
                            "flash/initial",
                            "flash/paired",
                        ):
                            baseline_by_day[w.release].update(
                                {name: int(action is None)}
                            )

                    rules = repertoire(policies, len(ordered), k, amount)
                    memo = {}
                    for name, selected in rules.items():
                        if selected not in memo:
                            memo[selected] = feed.decide(
                                (j, ordered[j - 1]) for j in selected
                            )
                        act = memo[selected]
                        if act is not None and act is not direct:
                            raise ValueError(
                                f"Unsound receipt on {w.key()} {k} {selected}"
                            )
                        if name == "full" and act is None:
                            raise ValueError(
                                "Full sorted rival cutoffs did not determine the result"
                            )
                        tally(name, act, len(selected))
                    tally("always_reread", None, 0)
                    seen = {}
                    for name, program in programs.items():
                        key = (program["write_sql"], program["read_sql"])
                        if key not in seen:
                            seen[key] = run.execute(program, p, len(w.before))
                        words, act, error = seen[key]
                        tally(
                            "flash/" + name,
                            act,
                            sum(v is not None for v in words) if words else 0,
                            error is not None,
                        )
                    if bare is not None or not pair_audit:
                        continue
                    alternative = agent.alternate(w, p)
                    if alternative is None or data.visible_key(
                        w, p
                    ) != data.visible_key(alternative, p):
                        raise ValueError(
                            "Missing byte-identical visible feed for an ambiguous receipt"
                        )
                    other = data.correct(alternative, p)
                    if direct is other:
                        raise ValueError(
                            "Counterfactual did not reverse the real decision"
                        )
                    second = agent.Runner(alternative)
                    other_order = old_order(alternative.before, pivot)
                    audit = {
                        "window": w.key(),
                        "rank": k,
                        "feed_hash": data.visible_key(w, p),
                        "real_keep": direct,
                        "model": {},
                    }
                    try:
                        for name, selected in rules.items():
                            same = all(
                                ordered[j - 1] == other_order[j - 1] for j in selected
                            )
                            pairs[name].update(
                                n=1, identical_receipts=same, separated=not same
                            )
                            if same and memo[selected] is not None:
                                raise ValueError(
                                    "A certified decision separated two identical receipts"
                                )
                        repeat = {}
                        for name, program in programs.items():
                            key = (program["write_sql"], program["read_sql"])
                            if key not in repeat:
                                repeat[key] = second.execute(program, p, len(w.before))
                            words, act, err = seen[key]
                            twin, ans, err2 = repeat[key]
                            valid = not (err or err2)
                            same = valid and words == twin
                            if same and act is not ans:
                                raise ValueError(
                                    "Identical receipt and feed gave different SQL decisions"
                                )
                            pairs["flash/" + name].update(
                                n=1,
                                valid=valid,
                                identical_receipts=same,
                                separated=valid and not same,
                                asserted_despite_collision=same and act is not None,
                                both_without_read_correct=valid
                                and act is direct
                                and ans is other,
                            )
                            audit["model"][name] = {
                                "real_words": words,
                                "other_words": twin,
                                "real_action": act,
                                "other_action": ans,
                            }
                        collisions.append(audit)
                    finally:
                        second.close()
        finally:
            oracle.close()
            run.close()
    return {
        "methods": totals,
        "by_metric": metrics,
        "pair_controls": pairs,
        "pair_records": collisions,
        "release_days": len(releases),
        "by_release_rereads": baseline_by_day,
        "tag_days": tag_days,
        "changed_rows_across_windows": changed_rows,
    }


def run():
    from gdp_vintage import VintageArchive
    import rank_world_robustness as stress

    fitted, editors = files.load(FROZEN), files.load(agent.FROZEN)
    protocol_hash = files.sha(agent.PROTOCOL.read_bytes())
    if (
        fitted["protocol_sha256"] != protocol_hash
        or editors["protocol_sha256"] != protocol_hash
    ):
        raise ValueError("Freeze the old-evidence writers on the same protocol")
    days, sources, raw = sec.extract(TAGS)

    def cohort(windows, pairs=True):
        return evaluate(windows, fitted["policies"], editors["programs"], pairs)

    result = {
        "sec": cohort(sec.replay(days, min_size=8)),
        "gdp_reanalysis": cohort(data.windows(VintageArchive(), 2020, 2026)),
        "synthetic_stress": cohort(stress.stress(), False),
        "sources": sources,
        "raw_sec_records": raw,
        "tags": TAGS,
        "fixed_sha256": files.sha(FROZEN.read_bytes()),
        "flash_sha256": files.sha(agent.FROZEN.read_bytes()),
    }
    files.save(OUT, result)
    for name in ("sec", "gdp_reanalysis", "synthetic_stress"):
        group = result[name]
        print(
            name,
            group["release_days"],
            {
                m: (
                    v["n"],
                    v["second_reads"],
                    v["unsafe_reuse"],
                    v["unnecessary_refresh"],
                )
                for m, v in group["methods"].items()
                if m
                in ("empty", "full", "adjacent/1", "adjacent/2", "joint/2", "joint/4")
                or m.startswith("flash/")
            },
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    flags = parser.parse_args()
    freeze() if flags.freeze else run()
