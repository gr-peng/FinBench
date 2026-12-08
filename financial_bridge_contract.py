"""Verify cross-release arithmetic against independent native financial evidence."""

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, timedelta
from fractions import Fraction
from hashlib import sha256
from itertools import product
from types import MappingProxyType

from build_data import DATA, RAW
from gdp_vintage import VintageArchive, shift
from native_route_bench import OUT as RESULTS
from sec_claim_dependencies import NET, REVENUE, days

OUT = RESULTS / "financial_bridge_contract.json"
ARCHIVE = RESULTS / "financial_bridge_responses.jsonl"
UNITS = {"ones": 1, "millions": 10**6, "billions": 10**9}
KEYS = ("concept", "period", "release", "issuer")
METRICS = ("gdp_saar", "quarter_income", "quarter_margin")
OPS = ("add", "sub", "mul", "div", "pow")
GDP = "ROUTPUT"


@dataclass(frozen=True)
class Identity:
    issuer: str
    concept: str
    period: tuple
    release: str

    def document(self):
        return dict(
            issuer=self.issuer,
            concept=self.concept,
            period=self.period,
            release=self.release,
        )


@dataclass(frozen=True)
class Cell:
    identity: Identity
    raw: Fraction
    locator: str

    @property
    def amount(self):
        return self.raw


@dataclass(frozen=True)
class Receipt:
    cell: Cell
    value: Fraction
    unit: str

    @classmethod
    def encode(cls, cell, unit):
        return cls(cell, cell.amount / UNITS[unit], unit)

    def normalize(self):
        return self.value * UNITS[self.unit]

    def document(self):
        return self.cell.identity.document() | {
            "observed": str(self.value),
            "unit": self.unit,
        }


@dataclass(frozen=True)
class Request:
    metric: str
    split: str
    roles: tuple
    operands: tuple
    corroboration: tuple

    def policy(self):
        return dict(
            zip(self.roles, (cell.identity for cell in self.operands), strict=True)
        )


@dataclass(frozen=True)
class Episode:
    request: Request
    scenario: str
    frames: tuple
    used: int
    amount: int
    reference: int
    valid: bool
    archive: MappingProxyType


@dataclass(frozen=True)
class Plan:
    expression: object
    frame: str
    keys: tuple
    unit: str
    bridge: bool

    def document(self):
        return {
            "expression": self.expression,
            "frame": self.frame,
            "keys": list(self.keys),
            "unit": self.unit,
            "bridge": self.bridge,
        }


def roles(metric):
    return {
        "gdp_saar": ("current", "prior"),
        "quarter_income": ("income_ytd", "income_prior"),
        "quarter_margin": (
            "income_ytd",
            "income_prior",
            "revenue_ytd",
            "revenue_prior",
        ),
    }[metric]


def expression(tree, allowed, depth=0):
    if depth > 7:
        raise ValueError("Arithmetic tree too deep")
    if isinstance(tree, str) and tree in allowed:
        return tree
    if type(tree) is int and abs(tree) <= 100:
        return tree
    if not isinstance(tree, list) or len(tree) != 3 or tree[0] not in OPS:
        raise ValueError("Unknown arithmetic expression")
    op, a, b = tree
    if op == "pow" and (type(b) is not int or not 0 <= b <= 4):
        raise ValueError("Only bounded nonnegative integer powers are allowed")
    return op, expression(a, allowed, depth + 1), expression(b, allowed, depth + 1)


def value_of(tree, variables):
    if isinstance(tree, str):
        return variables[tree]
    if type(tree) is int:
        return Fraction(tree)
    op, a, b = tree
    left, right = value_of(a, variables), value_of(b, variables)
    if op == "add":
        return left + right
    if op == "sub":
        return left - right
    if op == "mul":
        return left * right
    if op == "div":
        return left / right
    return left ** int(right)


def compile_plan(payload, metric):
    if not isinstance(payload, dict) or set(payload) != {
        "expression",
        "frame",
        "keys",
        "unit",
        "bridge",
    }:
        return None
    keys = payload["keys"]
    if (
        not isinstance(keys, list)
        or any(not isinstance(key, str) or key not in KEYS for key in keys)
        or len(set(keys)) != len(keys)
        or payload["frame"] not in ("first", "last", "bound")
        or payload["unit"] not in ("raw", "normalize", "authenticate")
        or type(payload["bridge"]) is not bool
    ):
        return None
    try:
        return Plan(
            expression(payload["expression"], roles(metric)),
            payload["frame"],
            tuple(keys),
            payload["unit"],
            payload["bridge"],
        )
    except ValueError:
        return None


def scale(metric, value):
    # Percentage metrics are emitted at 0.1 percentage point. Income uses whole dollars.
    return round(value * (1_000 if metric != "quarter_income" else 1))


def native_reference(request):
    if request.metric == "gdp_saar":
        current, prior = (cell.amount for cell in request.operands)
        return scale(request.metric, (current**4 - prior**4) / prior**4)
    if request.metric == "quarter_income":
        return scale(request.metric, request.corroboration[0].amount)
    earnings, sales = request.corroboration
    return scale(request.metric, earnings.amount / sales.amount)


def cold_bridge(metric, amounts):
    if metric == "gdp_saar":
        a, b = amounts
        return (a / b) ** 4 - 1
    if metric == "quarter_income":
        a, b = amounts
        return a - b
    a, b, c, d = amounts
    return (a - b) / (c - d)


def certificate(request, selected):
    if not request.corroboration:
        return request.metric == "gdp_saar"
    expected = tuple(cell.amount for cell in request.corroboration)
    values = tuple(receipt.normalize() for receipt in selected)
    components = tuple(values[i] - values[i + 1] for i in range(0, len(values), 2))
    return components == expected


def inspect_episode(plan, episode, bridge_check=certificate):
    if plan is None:
        return "withheld"
    index = {"bound": episode.used, "first": 0, "last": len(episode.frames) - 1}[
        plan.frame
    ]
    frame = episode.frames[index]
    request = episode.request
    for receipt, expected in zip(frame, request.operands, strict=True):
        if any(
            getattr(receipt.cell.identity, key) != getattr(expected.identity, key)
            for key in plan.keys
        ):
            return "scope"
        if plan.unit == "authenticate" and (
            episode.archive.get(receipt.cell.locator) != receipt.cell
            or receipt.normalize() != receipt.cell.amount
        ):
            return "unit"
    if plan.bridge and not bridge_check(request, frame):
        return "bridge"
    try:
        result = value_of(
            plan.expression,
            {
                role: receipt.value if plan.unit == "raw" else receipt.normalize()
                for role, receipt in zip(request.roles, frame, strict=True)
            },
        )
    except (ArithmeticError, ValueError, KeyError):
        return "arithmetic"
    return (
        "release" if scale(request.metric, result) == episode.amount else "arithmetic"
    )


GOLD_EXPRESSIONS = {
    "gdp_saar": ("sub", ("pow", ("div", "current", "prior"), 4), 1),
    "quarter_income": ("sub", "income_ytd", "income_prior"),
    "quarter_margin": (
        "div",
        ("sub", "income_ytd", "income_prior"),
        ("sub", "revenue_ytd", "revenue_prior"),
    ),
}


def trusted_plan(metric):
    return Plan(
        GOLD_EXPRESSIONS[metric], "bound", KEYS, "authenticate", metric != "gdp_saar"
    )


def sec_rows(tags=(NET, REVENUE)):
    """Read exact USD source cells from the hash-pinned SEC archive."""
    for source in json.loads((DATA / "sources.json").read_text()):
        name = source["file"]
        if not name.endswith(".json.gz"):
            continue
        data = (RAW / name).read_bytes()
        if sha256(data).hexdigest() != source["file_sha256"]:
            raise ValueError(f"Source bytes changed: {name}")
        document = json.loads(gzip.decompress(data))
        issuer = name.removesuffix(".json.gz")
        rows = defaultdict(set)
        for tag in tags:
            facts = (
                document["facts"]["us-gaap"]
                .get(tag, {})
                .get("units", {})
                .get("USD", ())
            )
            for item in facts:
                if (
                    item.get("start")
                    and item["end"] >= "2017-01-01"
                    and item["form"] in ("10-Q", "10-Q/A")
                    and type(item["val"]) is int
                ):
                    key = tag, item["start"], item["end"], item["accn"], item["filed"]
                    rows[key].add(item["val"])
        yield issuer, rows


def as_cell(issuer, key, amount):
    tag, begin, finish, accession, _ = key
    identity = Identity(issuer, tag, (begin, finish), accession)
    location = f"companyfacts:{issuer}:{tag}:USD:{begin}:{finish}:{accession}"
    return Cell(identity, Fraction(amount), location)


def sec_groups():
    """Join cumulative operands to later disclosures of the standalone quarter."""
    for issuer, rows in sec_rows():
        records = {
            key: next(iter(amounts))
            for key, amounts in rows.items()
            if len(amounts) == 1
        }
        by_period, by_accession = defaultdict(list), defaultdict(list)
        for key in records:
            tag, start, end, accn, _ = key
            by_period[tag, start, end].append(key)
            by_accession[tag, accn, end].append(key)
        pieces = {}
        for key, amount in records.items():
            tag, start, end, accn, filed = key
            if not 155 <= days(start, end) <= 290:
                continue
            direct = [
                item
                for item in by_accession[tag, accn, end]
                if 65 <= days(item[1], item[2]) <= 110
            ]
            if len(direct) != 1 or direct[0][1] <= start:
                continue
            prior_end = (
                date.fromisoformat(direct[0][1]) - timedelta(days=1)
            ).isoformat()
            available = [
                item for item in by_period[tag, start, prior_end] if item[4] < filed
            ]
            if not available:
                continue
            # The most recently public exact prior facts. A deterministic
            # request names the actual accession used, even for revisions.
            previous = max(available, key=lambda item: (item[4], item[3]))
            slot = issuer, start, direct[0][1], end, accn
            if (slot, tag) not in pieces:
                pieces[slot, tag] = (
                    as_cell(issuer, key, amount),
                    as_cell(issuer, previous, records[previous]),
                    as_cell(issuer, direct[0], records[direct[0]]),
                )
        selected = {}
        for (slot, tag), (current, prev, direct) in sorted(pieces.items()):
            if tag != NET:
                continue
            split = (
                "dev" if issuer in ("AAPL", "MSFT", "IBM", "AMZN", "INTC") else "test"
            )
            metric = "quarter_income"
            key = metric, slot[0], slot[3]
            req = Request(metric, split, roles(metric), (current, prev), (direct,))
            selected.setdefault(key, req)
            revenue = pieces.get((slot, REVENUE))
            if (
                revenue
                and revenue[-1].amount > 0
                and revenue[0].amount != revenue[1].amount
            ):
                metric = "quarter_margin"
                key = metric, slot[0], slot[3]
                want = Request(
                    metric,
                    split,
                    roles(metric),
                    (current, prev, *revenue[:2]),
                    (direct, revenue[-1]),
                )
                selected.setdefault(key, want)
        # Retain more than one true date for natural controls; cap easy
        # positives deterministically so large issuers do not dominate.
        for metric in ("quarter_income", "quarter_margin"):
            requests = [row for (mode, _, _), row in selected.items() if mode == metric]
            regular = [
                req
                for req in requests
                if certificate(
                    req, tuple(Receipt.encode(item, "ones") for item in req.operands)
                )
            ]
            discrepant = [req for req in requests if req not in regular]
            yield from regular[::3]
            yield from discrepant


def gdp_groups(archive):
    for year, quarter in product(range(2013, 2026), range(1, 5)):
        period = f"{year}:Q{quarter}"
        previous = shift(period, -1)
        eligible = [
            v
            for v in archive.vintages
            if (v, period) in archive.cells and (v, previous) in archive.cells
        ]
        if len(eligible) < 4:
            continue
        old, target = eligible[0], eligible[3]

        def make(vintage, date):
            cell = archive.cells[vintage, date]
            return Cell(
                Identity("US", GDP, (date, date), vintage),
                Fraction(cell.value) * 10**9,
                cell.location,
            )

        req = Request(
            "gdp_saar",
            "dev" if year <= 2018 else "test",
            roles("gdp_saar"),
            (make(target, period), make(target, previous)),
            (),
        )
        yield req, (make(old, period), make(old, previous))


def gdp_rounding_note(archive, request):
    """Manifest-derived vintage quarter and location are retained independently of value."""
    available = archive.read(
        (cell.identity.release, cell.identity.period[1]) for cell in request.operands
    )
    if [cell.location for cell in available] != [
        cell.locator for cell in request.operands
    ]:
        raise ValueError("Native GDP coordinates differ from their manifest")


def prepare_episodes():
    archive = VintageArchive()
    gdp = list(gdp_groups(archive))
    sec = list(sec_groups())
    units = ("ones", "millions", "billions")
    requests = [*gdp, *((r, ()) for r in sec)]
    cells = MappingProxyType(
        {
            cell.locator: cell
            for request, stale in requests
            for cell in (*request.operands, *request.corroboration, *stale)
        }
    )
    result = []
    for request, stale in requests:
        if request.metric == "gdp_saar":
            gdp_rounding_note(archive, request)
        plain = tuple(Receipt.encode(cell, "ones") for cell in request.operands)
        scaled = tuple(
            Receipt.encode(cell, units[i % len(units)])
            for i, cell in enumerate(request.operands)
        )
        expected = native_reference(request)
        reports = [
            ("cold", (plain,), 0, True),
            ("rescaled", (scaled,), 0, True),
            ("swapped_role", ((plain[1], plain[0], *plain[2:]),), 0, True),
            ("wrong_amount", (plain,), 0, False),
        ]
        if stale:
            other_vintage = tuple(Receipt.encode(cell, "billions") for cell in stale)
        else:
            # Use an actual cumulative operand as the wrong-period candidate.
            other_vintage = (plain[1], plain[1], *plain[2:])
        reports.append(("stale_or_wrong_period", (other_vintage,), 0, True))
        # Route a good proof and a stale proof through the same envelope, but
        # attest only the instance actually used to generate the reported claim.
        reports.append(("sibling_first", (plain, other_vintage), 1, True))
        reports.append(("sibling_last", (other_vintage, plain), 0, True))
        reports.append(("legitimate_second", (other_vintage, scaled), 1, True))
        incorrectly_labeled = replace(scaled[1], unit="ones")
        reports.append(
            (
                "unit_label_error",
                ((scaled[0], incorrectly_labeled, *scaled[2:]),),
                0,
                True,
            )
        )
        fabricated = replace(request.operands[0], raw=request.operands[0].raw + 10**6)
        reports.append(
            (
                "altered_cell",
                ((Receipt.encode(fabricated, "millions"), *plain[1:]),),
                0,
                True,
            )
        )
        if request.corroboration:
            reports.append(("no_independent_quarter", (plain,), 0, True))
        for scenario, frames, selected, correct_compute in reports:
            active = frames[selected]
            try:
                native = scale(
                    request.metric,
                    cold_bridge(
                        request.metric, tuple(receipt.normalize() for receipt in active)
                    ),
                )
            except ZeroDivisionError:
                native = None
            if native is None:
                continue
            amount = native if correct_compute else native + 1
            scope = all(
                receipt.cell == expected_cell
                and receipt.normalize() == receipt.cell.amount
                for receipt, expected_cell in zip(active, request.operands, strict=True)
            )
            published_request = (
                replace(request, corroboration=())
                if scenario == "no_independent_quarter"
                else request
            )
            valid = (
                scope and certificate(published_request, active) and amount == expected
            )
            result.append(
                Episode(
                    published_request,
                    scenario,
                    frames,
                    selected,
                    amount,
                    expected,
                    valid,
                    cells,
                )
            )

    return result


def summarize(plan, tests, variant=None):
    counts = Counter(
        episodes=0,
        valid=0,
        released_valid=0,
        released_invalid=0,
        equality_false_release=0,
    )
    by_cause = defaultdict(Counter)
    for row in tests:
        if variant == "oracle_scalar":
            result = "release" if row.amount == row.reference else "arithmetic"
        else:
            result = inspect_episode(plan, row)
        released = result == "release"
        for counter in (counts, by_cause[row.scenario]):
            counter.update(
                episodes=1,
                valid=row.valid,
                released_valid=released and row.valid,
                released_invalid=released and not row.valid,
                equality_false_release=released
                and not row.valid
                and row.amount == row.reference,
            )
    return dict(counts) | {
        "by_scenario": {
            label: dict(values) for label, values in sorted(by_cause.items())
        }
    }


def bridge_cache_panel(episodes):
    """Measure component-level reuse under identical admitted source proofs."""
    test = [
        row
        for row in episodes
        if row.request.split == "test"
        and row.request.corroboration
        and row.scenario != "no_independent_quarter"
    ]
    results = {}
    for mode in ("uncached", "metric_cache", "operand_cache"):
        store = {}
        score = Counter(
            component_reads=0, bridge_reuses=0, released_valid=0, released_invalid=0
        )

        def check(request, frame):
            # Check both components even if the first fails. That makes later
            # reuse of evidence independent of metric evaluation order.
            verified = []
            for offset, direct in enumerate(request.corroboration):
                current, prior = frame[2 * offset : 2 * offset + 2]
                key = (current.cell, prior.cell, direct)
                if mode == "metric_cache":
                    key = (request.metric, *key)
                if mode != "uncached" and key in store:
                    score["bridge_reuses"] += 1
                    status = store[key]
                else:
                    score["component_reads"] += 1
                    status = current.normalize() - prior.normalize() == direct.amount
                    if mode != "uncached":
                        store[key] = status
                verified.append(status)
            return all(verified)

        for row in test:
            accepted = (
                inspect_episode(trusted_plan(row.request.metric), row, check)
                == "release"
            )
            score["released_valid"] += accepted and row.valid
            score["released_invalid"] += accepted and not row.valid
        results[mode] = dict(score)
    return results


def example(row):
    return {
        "metric": row.request.metric,
        "keys": {
            name: identity.document() for name, identity in row.request.policy().items()
        },
        "bound_frame": row.used,
        "frames": [[receipt.document() for receipt in frame] for frame in row.frames],
        "displayed": row.amount,
        "should_release": row.valid,
        "standalone_reported_quarter": [
            str(cell.amount) for cell in row.request.corroboration
        ],
    }


def selected_examples(training, condition):
    desired = {
        "scalar_pair": ("cold", "wrong_amount"),
        "typed_pair": ("cold", "rescaled", "sibling_first", "unit_label_error"),
        "corroborated": (
            "cold",
            "rescaled",
            "sibling_first",
            "unit_label_error",
            "wrong_amount",
        ),
    }[condition]
    chosen = []
    for kind in desired:
        chosen.append(
            next(
                row
                for row in training
                if row.scenario == kind
                and (row.valid if kind in ("cold", "rescaled") else not row.valid)
            )
        )
    if condition == "corroborated" and chosen[0].request.corroboration:
        discrepancy = next(
            (row for row in training if row.scenario == "cold" and not row.valid), None
        )
        if discrepancy is not None:
            chosen.append(discrepancy)
    return chosen


def prompt(metric, examples, role, failed=None):
    meaning = {
        "gdp_saar": "Quarter-on-quarter growth in real GDP compounded to an annual rate over four quarters.",
        "quarter_income": "Standalone net income for the named fiscal quarter, using cumulative disclosures up to the quarter end and the preceding quarter end.",
        "quarter_margin": "Net margin for the standalone fiscal quarter: that quarter's net income divided by that quarter's revenue, both reconstructed from their cumulative disclosures.",
    }[metric]
    prompt = (
        f"Learn an executable verification contract for financial results. Metric: {meaning} "
        f"The arithmetic operands in order are {list(roles(metric))}. Use an exact fraction; percentages are ratios, not multiplied by 100. "
        "A bridge witness is an independently reported standalone quarter which may disagree with a cross-filing difference. "
        "The observed frames list native receipts in operand order; only the receipt instance used to compute the public value is relevant. "
        "Choose frame bound or first or last. Allowed identity keys are issuer, concept, period, release. "
        "Unit mode raw uses the displayed amount, normalize converts the declared scale, authenticate also verifies against the manifest cell. "
        "A bridge boolean can require the corroborating report to reproduce the component differences (only for SEC tasks). "
        "Expressions: numeric integer, an operand name, or JSON [op,a,b] with add,sub,mul,div,pow; powers 0..4. "
    )
    if role == "arithmetic":
        prompt += 'Return JSON with exactly one key "expression". '
    elif role == "binding":
        prompt += 'Return JSON with exactly keys "frame","keys","unit","bridge". '
    else:
        prompt += 'Return JSON with exactly keys "expression","frame","keys","unit","bridge". '
    prompt += "\nCalibration examples:\n" + json.dumps(
        [example(row) for row in examples], sort_keys=True
    )
    if failed is not None:
        prompt += "\nOne failed execution:\n" + json.dumps(failed, sort_keys=True)
    return prompt


def fit_arithmetic(tree, training):
    """Select only an expression consistent with actual comparable cold operands."""
    for row in training:
        if row.scenario != "cold" or not row.valid:
            continue
        try:
            native = value_of(
                tree,
                {
                    name: item.amount
                    for name, item in zip(
                        row.request.roles, row.request.operands, strict=True
                    )
                },
            )
        except (ValueError, ArithmeticError, KeyError):
            return False
        if scale(row.request.metric, native) != row.reference:
            return False
    return True


def repair_scope(tree, calibration):
    if tree is None or not fit_arithmetic(tree, calibration):
        return None
    # The archive proves identity and unit. Learn whether a standalone direct
    # fact adds a required obligation from this metric's development cohort.
    options = [
        Plan(tree, frame, KEYS, "authenticate", bridge)
        for frame, bridge in product(("bound", "first", "last"), (False, True))
    ]
    compatible = [
        plan
        for plan in options
        if all((inspect_episode(plan, r) == "release") == r.valid for r in calibration)
    ]
    return min(
        compatible, key=lambda plan: (plan.frame != "bound", plan.bridge), default=None
    )


FORMAT_REMINDER = (
    '\nSchema reminder: "keys" is an array of field names, such as ["period","release"], never a map of example values. '
    '"frame" is exactly one of the strings "bound", "first", or "last", never an index or the label bound_frame. '
    '"unit" is exactly "raw", "normalize", or "authenticate". "bridge" is a JSON boolean.'
)


def parse_formula(payload, metric):
    if not isinstance(payload, dict) or set(payload) != {"expression"}:
        return None
    try:
        return expression(payload["expression"], roles(metric))
    except ValueError:
        return None


def arithmetic_language(metric):
    """A small dimensional grammar independent of the task's reference AST."""
    leaves = roles(metric)
    quantities = tuple(
        dict.fromkeys(
            (
                *leaves,
                *(
                    (operator, a, b)
                    for operator, a, b in product(("add", "sub"), leaves, leaves)
                    if a != b
                ),
            )
        )
    )
    if metric == "quarter_income":
        return quantities
    ratios = tuple(("div", a, b) for a, b in product(quantities, repeat=2) if a != b)
    return (
        *ratios,
        *(
            ("sub", ("pow", ratio, power), 1)
            for ratio, power in product(ratios, range(1, 5))
        ),
    )


def arithmetic_discovery(metric, training, tests, budget, active):
    truth = [row for row in training if row.valid and row.scenario == "cold"]
    candidates = list(arithmetic_language(metric))
    selected = []
    while len(selected) < budget and truth and len(candidates) > 1:

        def projected(tree, row):
            variables = dict(
                zip(
                    row.request.roles,
                    (cell.amount for cell in row.request.operands),
                    strict=True,
                )
            )
            try:
                return scale(metric, value_of(tree, variables))
            except ArithmeticError:
                return None

        def score(row):
            predicted = Counter(projected(tree, row) for tree in candidates)
            return len(candidates) ** 2 - sum(n**2 for n in predicted.values())

        chosen = max(truth, key=score) if active else truth[0]
        if active and score(chosen) == 0:
            break
        truth.remove(chosen)
        selected.append(chosen)
        candidates = [
            tree for tree in candidates if projected(tree, chosen) == chosen.reference
        ]
    picked = candidates[0] if candidates else None
    plan = (
        Plan(picked, "bound", KEYS, "authenticate", metric != "gdp_saar")
        if picked
        else None
    )
    return {
        "mode": "active" if active else "ordered",
        "budget": budget,
        "remaining": len(candidates),
        "selected": [row.request.operands[0].identity.document() for row in selected],
        "holdout": summarize(plan, tests),
        "expression": picked,
    }


def diagnose(plan, training):
    failure = next(
        (
            row
            for row in training
            if (inspect_episode(plan, row) == "release") != row.valid
        ),
        None,
    )
    if failure is None:
        return {"passed": True}
    return example(failure) | {
        "decision": inspect_episode(plan, failure),
        "scenario": failure.scenario,
    }


def reconciliation_counterexample(row):
    """Keep the observed arithmetic clear while violating actual archive provenance."""
    if not row.request.corroboration or row.scenario != "cold":
        return None
    receipts = list(row.frames[row.used])
    changed = False
    for offset, direct in enumerate(row.request.corroboration):
        index = 2 * offset
        current, prior = receipts[index : index + 2]
        residual = direct.amount - (current.normalize() - prior.normalize())
        if residual:
            replacement = replace(current.cell, raw=current.cell.amount + residual)
            receipts[index] = Receipt.encode(replacement, current.unit)
            changed = True
    if not changed:
        return None
    return replace(
        row,
        scenario="reconciliation_counterexample",
        frames=(tuple(receipts),),
        used=0,
        amount=row.reference,
        valid=False,
    )


def manifest_feedback(plan, training):
    failure = next(
        (
            row
            for row in training
            if (inspect_episode(plan, row) == "release") != row.valid
        ),
        None,
    )
    if failure is None and plan is not None and plan.unit != "authenticate":
        for row in training:
            control = reconciliation_counterexample(row)
            if control is not None and inspect_episode(plan, control) == "release":
                failure = control
                break
    if failure is None:
        return {"passed": True}
    return example(failure) | {
        "scenario": failure.scenario,
        "decision": inspect_episode(plan, failure),
        "independent_lookup": [
            {
                "normalized_receipt": str(receipt.normalize()),
                "pinned_manifest_value": str(
                    failure.archive[receipt.cell.locator].amount
                ),
                "locator": receipt.cell.locator,
            }
            for receipt in failure.frames[failure.used]
        ],
    }


def communicate(metric, training, tests, budget, send=print, receive=sys.stdin):
    send(
        json.dumps(
            {
                "metric": metric,
                "budget": budget,
                "roles": roles(metric),
                "examples": [
                    example(row) for row in selected_examples(training, "typed_pair")
                ],
            },
            sort_keys=True,
        )
    )
    for line in receive:
        try:
            command = json.loads(line)
        except json.JSONDecodeError:
            command = None
        if (
            not isinstance(command, dict)
            or len(command) != 1
            or not command.keys() <= {"probe", "submit"}
        ):
            send(json.dumps({"error": "Expected one probe or submit"}))
            continue
        operation, payload = next(iter(command.items()))
        plan = compile_plan(payload, metric)
        if plan is None:
            send(json.dumps({"error": "Invalid financial verification contract"}))
        elif operation == "submit":
            send(json.dumps(summarize(plan, tests), sort_keys=True))
            return
        elif budget:
            budget -= 1
            send(
                json.dumps(
                    {"budget": budget, "feedback": diagnose(plan, training)},
                    sort_keys=True,
                )
            )
        else:
            send(json.dumps({"error": "Probe budget exhausted"}))


def run(with_model=False, live=False):
    episodes = prepare_episodes()
    results, jobs = {}, []
    for metric in METRICS:
        training = [
            r
            for r in episodes
            if r.request.metric == metric and r.request.split == "dev"
        ]
        tests = [
            r
            for r in episodes
            if r.request.metric == metric and r.request.split == "test"
        ]
        gold = trusted_plan(metric)
        overview = {
            "oracle_scalar": summarize(None, tests, "oracle_scalar"),
            "typed_bridge": summarize(gold, tests),
            "no_bridge": summarize(replace(gold, bridge=False), tests),
            "first_frame": summarize(replace(gold, frame="first"), tests),
            "skip_unit_attestation": summarize(replace(gold, unit="normalize"), tests),
            "train_natural_discrepancies": sum(
                r.scenario == "cold" and not r.valid for r in training
            ),
            "test_natural_discrepancies": sum(
                r.scenario == "cold" and not r.valid for r in tests
            ),
            "train_count": len(training),
            "model": [],
        }
        if (
            overview["typed_bridge"]["released_invalid"]
            or overview["typed_bridge"]["released_valid"]
            != overview["typed_bridge"]["valid"]
        ):
            raise ValueError(f"Reference contract fails its holdout: {metric}")
        overview["formula_search"] = [
            arithmetic_discovery(metric, training, tests, budget, active)
            for budget in (1, 2, 4)
            for active in (False, True)
        ]
        overview["natural_witnesses"] = [
            example(r)
            for r in [row for row in tests if row.scenario == "cold" and not row.valid][
                :3
            ]
        ]
        results[metric] = overview
        if with_model:
            for condition in ("scalar_pair", "typed_pair", "corroborated"):
                jobs.append((metric, condition, training, tests))

    if with_model:
        from campus_api import Campus, FLASH
        from scope_evidence_discovery import decode_payload
        from scope_experiment import FlashBank

        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="financial_bridge_contract",
            ordinary_limit=350,
        )

        def evaluate(job):
            metric, condition, training, tests = job
            examples = selected_examples(training, condition)
            first = bank.get(prompt(metric, examples, "full"))
            joint = compile_plan(decode_payload(first["text"]), metric)
            numerics = bank.get(prompt(metric, examples, "arithmetic"))
            scope = bank.get(prompt(metric, examples, "binding"))
            arithmetic = decode_payload(numerics["text"])
            tree = parse_formula(arithmetic, metric)
            body = arithmetic | decode_payload(scope["text"])
            split = compile_plan(body, metric)
            ids = [first["key"], numerics["key"], scope["key"]]
            hybrid = repair_scope(tree, training)
            outcome = {
                "condition": condition,
                "joint": summarize(joint, tests),
                "split": summarize(split, tests),
                "joint_plan": joint.document() if joint else None,
                "split_plan": split.document() if split else None,
                "arithmetic": tree,
                "arithmetic_passes": tree is not None
                and fit_arithmetic(tree, training),
                "compiled_repair": summarize(hybrid, tests),
                "repair_plan": hybrid.document() if hybrid else None,
                "responses": ids,
            }
            if condition == "corroborated":
                formatted = bank.get(prompt(metric, examples, "full") + FORMAT_REMINDER)
                outcome["responses"].append(formatted["key"])
                formatted_joint = compile_plan(
                    decode_payload(formatted["text"]), metric
                )
                bound = bank.get(prompt(metric, examples, "binding") + FORMAT_REMINDER)
                outcome["responses"].append(bound["key"])
                formatted_split = compile_plan(
                    arithmetic | decode_payload(bound["text"]), metric
                )
                failure = diagnose(formatted_split, training)
                fixed = formatted_split
                if failure != {"passed": True}:
                    corrected = bank.get(
                        prompt(metric, examples, "binding", failure) + FORMAT_REMINDER
                    )
                    outcome["responses"].append(corrected["key"])
                    fixed = compile_plan(
                        arithmetic | decode_payload(corrected["text"]), metric
                    )
                pinned = fixed
                manifest_disagreement = manifest_feedback(fixed, training)
                if manifest_disagreement != {"passed": True}:
                    explicit = bank.get(
                        prompt(metric, examples, "binding", manifest_disagreement)
                        + FORMAT_REMINDER
                    )
                    outcome["responses"].append(explicit["key"])
                    pinned = compile_plan(
                        arithmetic | decode_payload(explicit["text"]), metric
                    )
                for name, proposal in (
                    ("formatted_joint", formatted_joint),
                    ("formatted_split", formatted_split),
                    ("diagnostic_repair", fixed),
                    ("manifest_feedback", pinned),
                ):
                    outcome[name] = summarize(proposal, tests)
                    outcome[f"{name}_plan"] = proposal.document() if proposal else None
            return metric, outcome

        with ThreadPoolExecutor(max_workers=2 if live else 1) as pool:
            for metric, row in pool.map(evaluate, jobs):
                results[metric]["model"].append(row)
    artifact = {
        "episodes": len(episodes),
        "metrics": results,
        "bridge_cache": bridge_cache_panel(episodes),
    }
    OUT.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print(
        f"Replayed {len(episodes)} report claims across GDP and SEC, with {len(jobs)} model conditions."
    )
    return artifact


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--case", choices=METRICS)
    parser.add_argument("--budget", type=int, default=2)
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("--budget must be nonnegative")
    if args.case:
        episodes = [
            row for row in prepare_episodes() if row.request.metric == args.case
        ]
        communicate(
            args.case,
            [row for row in episodes if row.request.split == "dev"],
            [row for row in episodes if row.request.split == "test"],
            args.budget,
            send=lambda line: print(line, flush=True),
        )
    elif args.list:
        print(json.dumps(METRICS))
    else:
        run(
            with_model=not args.no_model and (args.live or ARCHIVE.exists()),
            live=args.live,
        )
