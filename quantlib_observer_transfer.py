"""Compile an observation policy from another tool's experience and test it on QuantLib."""

import argparse
import ast
import calendar
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import lru_cache

import quantlib_calendar_data as data
from native_route_bench import OUT as RESULTS
from notice_scope_evolution import decode

RESPONSES = RESULTS / "quantlib_observer_responses.jsonl"
FROZEN = RESULTS / "quantlib_observer_policies.json"
OUT = RESULTS / "quantlib_observer_transfer.json"
SOURCE_TRACES = (
    "0cf1a1ce3a43880eeff484e5afb43544eb23b7fa5334e91f69e820e99d1b8873",
    "9dc2ad9c929c47f719cae59caef16bcb12e9b32edddfb90c6e2ab45e0015d169",
)
CONVENTIONS = tuple(data.SPEC["conventions"])
ARMS = ("interface", "source_experience", "target_incident", "source_and_target")
FUNCTIONS = {"abs": abs, "min": min, "max": max}
ALLOWED_AST = (
    ast.Expression,
    ast.List,
    ast.Tuple,
    ast.Load,
    ast.Name,
    ast.Constant,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.UnaryOp,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.IfExp,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Gt,
    ast.GtE,
    ast.Lt,
    ast.LtE,
    ast.Call,
)


def prior_examples():
    path = RESULTS / "paired_observer_responses.jsonl"
    result = {}
    for line in path.open():
        row = json.loads(line)
        if row["key"] in SOURCE_TRACES:
            content = json.loads(row["prompt"].splitlines()[1])
            title = row["prompt"].split("reused (", 1)[1].split(")", 1)[0]
            slots = set(content["calibration"][0]["observed"])
            result[row["key"]] = {
                "source": title,
                "observations": {k: content["catalog"][k] for k in sorted(slots)},
                "native_development": content["calibration"],
            }
    return [result[k] for k in SOURCE_TRACES]


def source_note(bank):
    prompt = (
        "You maintain a reusable agent harness. These are development traces from two real tools. "
        "Write a short transferable lesson on how to select runtime observations before trusting "
        "a cached result. The next tool is unknown. No code and no tool-specific field names. "
        "Return JSON with a single field lesson, at most 85 words.\n"
        + json.dumps(prior_examples())
    )
    response = bank.get(prompt)
    note = decode(response).get("lesson")
    if not isinstance(note, str) or not note.strip() or len(note.split()) > 110:
        raise ValueError("Unusable source experience")
    return {"text": note, "key": response["key"], "usage": response["usage"]}


@lru_cache(maxsize=512)
def expression(raw):
    if not isinstance(raw, str) or len(raw) > 950:
        raise ValueError("Expected a bounded expression string")
    tree = ast.parse(raw.strip(), mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > 180 or any(not isinstance(n, ALLOWED_AST) for n in nodes):
        raise ValueError("Unsupported footprint expression")
    for n in nodes:
        if isinstance(n, ast.Name) and n.id not in {
            "x",
            "y",
            "s",
            "m",
            "e",
            *FUNCTIONS,
        }:
            raise ValueError(f"Unknown footprint variable {n.id}")
        if isinstance(n, ast.Constant) and (
            type(n.value) is not int or abs(n.value) > 100
        ):
            raise ValueError("Expected a small integer literal")
        if isinstance(n, ast.Call) and (
            not isinstance(n.func, ast.Name)
            or n.func.id not in FUNCTIONS
            or n.keywords
            or not 1 <= len(n.args) <= 4
        ):
            raise ValueError("Unsupported arithmetic operation")
    return compile(tree, "<date-footprint>", "eval")


@lru_cache(maxsize=4096)
def boundaries(x):
    d = date.fromordinal(x)
    s = x - d.day + 1
    return s, s + 14, s + calendar.monthrange(d.year, d.month)[1] - 1


@lru_cache(maxsize=30000)
def days_for(raw, x, y):
    s, m, e = boundaries(x)
    result = eval(
        expression(raw),
        {"__builtins__": {}, **FUNCTIONS},
        {"x": x, "y": y, "s": s, "m": m, "e": e},
    )
    if not isinstance(result, (list, tuple)) or len(result) > 8:
        raise ValueError("Expected up to eight closed date intervals")
    days = set()
    for pair in result:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(type(i) is not int or abs(i - x) > 45 for i in pair)
        ):
            raise ValueError("Date interval outside the observation interface")
        first, last = sorted(pair)
        days.update(range(first, last + 1))
    return tuple(sorted(days))


def validate(form, api):
    if (
        not isinstance(form, dict)
        or form.get("probe") not in api
        or form["probe"] not in data.PROBES
    ):
        raise ValueError("Select one unary public Boolean API")
    rules = form.get("rules")
    if not isinstance(rules, dict) or set(rules) != set(CONVENTIONS):
        raise ValueError("Supply one expression for each convention")
    for rule in rules.values():
        expression(rule)
        for x, y in ((738901, 738901), (738901, 738904), (738901, 738899)):
            days_for(rule, x, y)
    return {"probe": form["probe"], "rules": rules}


def diagnostic(dev):
    row = dev["trace"]
    x = row["x"]
    return {
        "market": dev["calendar"],
        "convention": "Nearest",
        "request_date": date.fromordinal(x).isoformat(),
        "old_native_result": date.fromordinal(
            x + row["before"]["answers"]["Nearest"]
        ).isoformat(),
        "intervening_operation": "removeHoliday on "
        + date.fromordinal(row["edit"]).isoformat(),
        "new_native_result": date.fromordinal(
            x + row["after"]["answers"]["Nearest"]
        ).isoformat(),
    }


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank
    from textwrap import dedent

    dev = data.load(data.DEV)
    upstream = data.SOURCE.read_text()
    code = upstream[
        upstream.index("Date Calendar::adjust") : upstream.index(
            "Date Calendar::advance"
        )
    ].strip()
    bank = FlashBank(
        Campus(FLASH) if live else None,
        cache_path=RESPONSES,
        label="quantlib_observer_transfer",
        ordinary_limit=510,
    )
    note = source_note(bank)
    task = dedent("""
        You are editing the persistent observation policy for a new financial tool, QuantLib Calendar.adjust.
        A client has a previously accepted native result. Select a public unary Boolean calendar API to
        query on specific dates when the old result is computed. If its value on any selected date
        differs after a library update, refresh; otherwise reuse. Find every changed output and avoid
        redundant refreshes and reads. Future calendar and date queries are unknown.
        Return JSON only, with probe (the exact API name) and rules (one Python expression string per
        convention). Each expression returns a list of inclusive integer day intervals; reversed endpoints
        are normalized. x is the requested calendar day, y the old returned calendar day, s/m/e are the
        first/fifteenth/last day of the month of x. Use +, -, comparisons, and/or/not, abs/min/max and
        Python inline conditionals. No loops. Empty list selects no dates. For example [(x-1,x)] is
        two adjacent dates. Each selected date must be within 45 days of x. The policy is evaluated before
        recomputing the target. You may not call adjust. Infer a rule for each exact convention name.
        """).strip()
    task += (
        "\nConventions: "
        + json.dumps(CONVENTIONS)
        + "\nPublic Calendar API: "
        + json.dumps(dev["api"])
    )
    task += "\nOriginal implementation:\n" + code

    def submit(name):
        p = task
        if name in ("source_experience", "source_and_target"):
            p += "\nPreviously stored experience from other tools:\n" + note["text"]
        if name in ("target_incident", "source_and_target"):
            p += "\nOne observed target incident:\n" + json.dumps(diagnostic(dev))
        attempts = []
        for attempt in range(2):
            response = bank.get(p)
            proposed = decode(response)
            try:
                policy, error = validate(proposed, dev["api"]), None
            except (ValueError, SyntaxError, TypeError) as exc:
                policy, error = None, str(exc)
            attempts.append(
                {
                    "key": response["key"],
                    "usage": response["usage"],
                    "proposal": proposed,
                    "error": error,
                }
            )
            if policy is not None:
                break
            if not attempt:
                p += (
                    "\nPrevious output:\n"
                    + str(response["text"])
                    + "\nSyntax check: "
                    + error
                    + ". Return valid JSON."
                )
        return name, {"policy": policy, "attempts": attempts}

    with ThreadPoolExecutor(max_workers=3) as pool:
        policies = dict(pool.map(submit, ARMS))
    data.save(
        FROZEN,
        {
            "policies": policies,
            "source_note": note,
            "source_traces": SOURCE_TRACES,
            "protocol_sha256": data.sha((data.ROOT / "protocol.json").read_bytes()),
            "source_sha256": data.sha(data.SOURCE.read_bytes()),
            "development_sha256": data.sha(data.DEV.read_bytes()),
        },
    )
    print(
        "Frozen",
        {
            n: (len(v["attempts"]), v["policy"]["probe"] if v["policy"] else None)
            for n, v in policies.items()
        },
        flush=True,
    )


def exact(x, y, c):
    if c == "Unadjusted":
        return ()
    s, m, e = boundaries(x)
    left, right = sorted((x, y))
    if c in ("ModifiedFollowing", "HalfMonthModifiedFollowing") and y < x:
        right = m if c == "HalfMonthModifiedFollowing" and x <= m else e
    elif c == "ModifiedPreceding" and y > x:
        left = s
    elif c == "Nearest" and y != x:
        delta = abs(y - x)
        left, right = x - delta + int(y > x), x + delta
    return range(left, right + 1)


def old_trace(x, c, bitstring, offset):
    queries = []

    def is_closed(i):
        if not 0 <= i - offset < len(bitstring):
            raise ValueError("Native trace leaves frozen range")
        queries.append(i)
        return bitstring[i - offset] == "0"

    def walk(i, step):
        while is_closed(i):
            i += step
        return i

    if c == "Unadjusted":
        y = x
    elif c == "Nearest":
        hi = lo = x
        while is_closed(hi) and is_closed(lo):
            hi, lo = hi + 1, lo - 1
        y = lo if is_closed(hi) else hi
    elif c in ("Following", "ModifiedFollowing", "HalfMonthModifiedFollowing"):
        y = walk(x, 1)
        s, m, e = boundaries(x)
        if c != "Following" and (
            y > e or (c == "HalfMonthModifiedFollowing" and x <= m < y)
        ):
            y = walk(x, -1)
    else:
        y = walk(x, -1)
        if c == "ModifiedPreceding" and y < boundaries(x)[0]:
            y = walk(x, 1)
    return y, tuple(sorted(set(queries))), len(queries)


def releases(panel):
    for a, b in zip(data.SPEC["releases"], data.SPEC["releases"][1:]):
        before, after = panel[a], panel[b]
        for market in data.SPEC["markets"]:
            old, new = before["markets"][market], after["markets"][market]
            yield (
                f"{a}->{b}",
                market,
                before["offset"],
                old["observed"],
                new["observed"],
                (
                    (x, c, x + old["answers"][c][i], x + new["answers"][c][i])
                    for i, x in enumerate(range(before["first"], before["last"] + 1))
                    for c in CONVENTIONS
                ),
            )


def changes(rows):
    for row in rows:
        old, new, x = row["before"], row["after"], row["x"]
        yield (
            "single_day_toggle",
            row["market"],
            row["offset"],
            old["observed"],
            new["observed"],
            [(x, c, x + old["answers"][c], x + new["answers"][c]) for c in CONVENTIONS],
        )


def tally(panels, policies):
    totals = defaultdict(Counter)
    by_market, by_convention = (
        defaultdict(lambda: defaultdict(Counter)),
        defaultdict(lambda: defaultdict(Counter)),
    )
    impacts = defaultdict(Counter)
    examples = defaultdict(list)
    events, bootstrap = [], Counter()
    for transition, market, offset, old, new, queries in panels:
        deltas = {
            name: {
                i + offset for i, (u, v) in enumerate(zip(a, b, strict=True)) if u != v
            }
            for name in old
            if name in new
            for a, b in [(old[name], new[name])]
        }
        if transition != "single_day_toggle":
            events.append(
                {
                    "market": market,
                    "transition": transition,
                    "boundary": offset,
                    "days": len(old["isBusinessDay"]),
                    "changed_business_days": [
                        date.fromordinal(k).isoformat()
                        for k in sorted(deltas["isBusinessDay"])
                    ],
                }
            )
        bootstrap["native_previous_and_current_business_day_reads_if_shared"] += (
            2 * len(old["isBusinessDay"])
        )
        for x, c, y, z in queries:
            true = y != z
            _y, traced, invocations = old_trace(x, c, old["isBusinessDay"], offset)
            _z, _, new_calls = old_trace(x, c, new["isBusinessDay"], offset)
            if (_y, _z) != (y, z):
                raise ValueError(f"Source trace differs from native {market} {x} {c}")
            bootstrap["native_target_replays"] += 1
            bootstrap["old_primitive_calls_in_trace"] += invocations
            bootstrap["new_primitive_calls_in_trace"] += new_calls
            fixed = {
                "reuse_all": (),
                "endpoints": tuple({x, y}),
                "interval": range(min(x, y), max(x, y) + 1),
                "symmetric": range(x - abs(x - y), x + abs(x - y) + 1),
                "old_trace": traced,
                "exact_support": exact(x, y, c),
            }
            methods = {
                k: (bool(deltas["isBusinessDay"].intersection(days)), len(days), False)
                for k, days in fixed.items()
            }
            methods["refresh_all"] = (True, 0, False)
            for name, spec in policies.items():
                try:
                    if spec["policy"] is None:
                        raise ValueError("no frozen program")
                    probe, rules = spec["policy"]["probe"], spec["policy"]["rules"]
                    days = days_for(rules[c], x, y)
                    if probe not in deltas or (
                        days
                        and (days[0] < offset or days[-1] >= offset + len(old[probe]))
                    ):
                        raise ValueError("unavailable observation")
                    methods[name] = (
                        bool(deltas[probe].intersection(days)),
                        len(days),
                        False,
                    )
                except (ValueError, TypeError, IndexError, ArithmeticError):
                    methods[name] = (True, 0, True)
            for name, (refresh, reads, fallback) in methods.items():
                counters = {
                    "n": 1,
                    "changed": true,
                    "unsafe_reuse": true and not refresh,
                    "unnecessary_refresh": not true and refresh,
                    "safe_reuse": not true and not refresh,
                    "correct": true == refresh,
                    "receipt_observations": reads,
                    "fallback_refresh": fallback,
                    "refreshes": refresh,
                }
                totals[name].update(counters)
                by_convention[c][name].update(counters)
                by_market[transition + "/" + market][name].update(counters)
                if refresh != true and len(examples[name]) < 4:
                    examples[name].append(
                        {
                            "market": market,
                            "transition": transition,
                            "convention": c,
                            "x": date.fromordinal(x).isoformat(),
                            "old": date.fromordinal(y).isoformat(),
                            "new": date.fromordinal(z).isoformat(),
                            "refresh": refresh,
                        }
                    )
            for parent, child in (
                ("endpoints", "interface"),
                ("interface", "source_experience"),
                ("interface", "target_incident"),
                ("source_experience", "source_and_target"),
                ("target_incident", "source_and_target"),
            ):
                a, b = methods[parent][0], methods[child][0]
                impacts[parent + "->" + child].update(
                    n=1,
                    decisions_changed=a != b,
                    gains=a != true and b == true,
                    regressions=a == true and b != true,
                )
    return {
        "methods": totals,
        "by_convention": by_convention,
        "by_market": by_market,
        "paired_impact": impacts,
        "examples": examples,
        "native_updates": events,
        "reference_reads": bootstrap,
    }


def run():
    record = data.load(FROZEN)
    if (
        record["protocol_sha256"]
        != data.sha((data.ROOT / "protocol.json").read_bytes())
        or record["development_sha256"] != data.sha(data.DEV.read_bytes())
        or record["source_sha256"] != data.sha(data.SOURCE.read_bytes())
    ):
        raise ValueError("Frozen source, protocol or seed changed")
    natural = tally(releases(data.load(data.PANEL)), record["policies"])
    controlled = tally(changes(data.load(data.MUTATIONS)), record["policies"])
    data.save(
        OUT,
        {
            "natural": natural,
            "controlled": controlled,
            "policies_sha256": data.sha(FROZEN.read_bytes()),
            "release_panel_sha256": data.sha(data.PANEL.read_bytes()),
            "mutations_sha256": data.sha(data.MUTATIONS.read_bytes()),
        },
    )
    print(
        {
            k: {
                m: (v["n"], v["changed"], v["unsafe_reuse"], v["unnecessary_refresh"])
                for m, v in panel["methods"].items()
            }
            for k, panel in (("natural", natural), ("controlled", controlled))
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.live_campus)
    else:
        run()
