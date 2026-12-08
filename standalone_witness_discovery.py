"""Discover an independent period witness using authenticated SEC range queries."""

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from functools import lru_cache
from hashlib import sha256

from financial_bridge_contract import NET, REVENUE, days, sec_rows
from native_route_bench import OUT as RESULTS
from scope_range_receipts import (
    CoverageCache,
    Fact,
    Ledger,
    Scope,
    is_date,
    verify_member,
    verify_packet,
    wire,
)

OUT = RESULTS / "standalone_witness_discovery.json"
ARCHIVE = RESULTS / "standalone_witness_responses.jsonl"
CASH = "NetCashProvidedByUsedInOperatingActivities"
CAPEX = "PaymentsToAcquirePropertyPlantAndEquipment"
TAGS = (NET, REVENUE, CASH, CAPEX)
DEV = frozenset(("AAPL", "MSFT", "IBM", "AMZN", "INTC"))
STATUSES = ("reconciled", "missing", "ambiguous", "difference")
MODELS = ("open", "structured")


@dataclass(frozen=True)
class Component:
    tag: str
    current: tuple
    current_value: int
    prior: tuple
    prior_value: int

    @property
    def difference(self):
        return self.current_value - self.prior_value

    def document(self):
        return {
            "concept": self.tag,
            "current": {
                "start": self.current[1],
                "end": self.current[2],
                "filing": self.current[3],
                "amount": self.current_value,
            },
            "prior": {
                "start": self.prior[1],
                "end": self.prior[2],
                "filing": self.prior[3],
                "amount": self.prior_value,
            },
            "candidate_difference": self.difference,
        }


@dataclass(frozen=True)
class Task:
    issuer: str
    kind: str
    components: tuple
    controlled: bool = False

    @property
    def accession(self):
        return self.components[0].current[3]

    @property
    def end(self):
        return self.components[0].current[2]

    @property
    def start(self):
        return (
            date.fromisoformat(self.components[0].prior[2]) + timedelta(days=1)
        ).isoformat()

    @property
    def span(self):
        return days(self.start, self.end)

    @property
    def tags(self):
        return tuple(part.tag for part in self.components)

    @property
    def split(self):
        return "dev" if self.issuer in DEV else "heldout"

    @property
    def key(self):
        wire_key = (
            self.issuer,
            self.kind,
            self.accession,
            self.end,
            self.start,
            self.controlled,
            tuple((part.tag, part.prior[3]) for part in self.components),
        )
        return sha256(json.dumps(wire_key).encode()).hexdigest()[:16]

    def scope(self):
        return Scope(self.issuer, self.accession, self.end, self.span, self.span)

    def document(self):
        return {
            "issuer": self.issuer,
            "claim": self.kind,
            "components": [p.document() for p in self.components],
        }


class Archive:
    def __init__(self):
        self.facts = defaultdict(set)
        self.locations = defaultdict(set)
        self.tasks = []
        for issuer, rows in sec_rows(TAGS):
            for (tag, start, end, accession, _), amounts in rows.items():
                self.locations[issuer, accession, tag, start, end].update(amounts)
                self.facts[issuer, accession].update(
                    Fact(end, days(start, end), tag, amount) for amount in amounts
                )
            self.tasks.extend(prospective(issuer, rows))
        self.tasks = self.controlled_challenges(self.tasks)
        self.by_key = {task.key: task for task in self.tasks}
        if len(self.by_key) != len(self.tasks):
            raise ValueError("Repeated filing-evidence task")

    def controlled_challenges(self, natural):
        # At most one contradictory clone per issuer and claim type. These
        # roots are sandbox challenge snapshots, never changed SEC documents.
        seen, alternatives = set(), []
        for task in natural:
            key = task.issuer, task.kind
            if key not in seen and self.oracle(task) == "reconciled":
                alternatives.append(replace(task, controlled=True))
                seen.add(key)
        return [*natural, *alternatives]

    def oracle(self, task):
        rows = {
            tag: set(
                self.locations.get(
                    (task.issuer, task.accession, tag, task.start, task.end), ()
                )
            )
            for tag in task.tags
        }
        if task.controlled:
            first = task.components[0]
            rows[first.tag].add(first.difference + 1)
        return classify(task, rows)

    @lru_cache(maxsize=None)
    def ledger(self, issuer, accession, alter=None):
        facts = self.facts[issuer, accession]
        return Ledger(issuer, accession, facts if alter is None else facts | {alter})

    def view(self, task, accession):
        if not isinstance(accession, str):
            return None
        valid = {task.accession, *(part.prior[3] for part in task.components)}
        if accession not in valid or (task.issuer, accession) not in self.facts:
            return None
        edit = (
            Fact(task.end, task.span, task.tags[0], task.components[0].difference + 1)
            if task.controlled and accession == task.accession
            else None
        )
        return self.ledger(task.issuer, accession, edit)


def prospective(issuer, rows):
    """Construct requests from cumulative operands before reading direct quarters."""
    by_start = defaultdict(list)
    for key, amounts in rows.items():
        if len(amounts) == 1:
            by_start[key[:2]].append((key, next(iter(amounts))))
    pieces = {}
    for (tag, start), values in by_start.items():
        for current, number in values:
            _, _, end, accn, filed = current
            if not 155 <= days(start, end) <= 290:
                continue
            eligible = [
                (prior, amount)
                for prior, amount in values
                if prior[4] < filed and 65 <= days(prior[2], end) <= 110
            ]
            if eligible:
                prior, previous = max(
                    eligible, key=lambda value: (value[0][2], value[0][4], value[0][3])
                )
                key = start, end, accn, prior[2]
                pieces[key, tag] = Component(tag, current, number, prior, previous)
    selected = {}
    kinds = {
        NET: "net_income",
        REVENUE: "revenue",
        CASH: "operating_cash",
        CAPEX: "equipment",
    }
    for (key, tag), part in sorted(pieces.items()):
        # One prospectively selected filing version per issuer, period and claim.
        item = kinds[tag], key[1]
        existing = selected.get(item)
        if existing is None or (part.current[4], part.current[3]) < (
            existing.components[0].current[4],
            existing.accession,
        ):
            selected[item] = Task(issuer, item[0], (part,))
        if tag == NET and (key, REVENUE) in pieces:
            second = pieces[key, REVENUE]
            if second.difference <= 0:
                continue
            item = "net_margin", key[1]
            existing = selected.get(item)
            if existing is None or (part.current[4], part.current[3]) < (
                existing.components[0].current[4],
                existing.accession,
            ):
                selected[item] = Task(issuer, item[0], (part, second))
    return list(selected.values())


def classify(task, amounts):
    if any(len(amounts[tag]) > 1 for tag in task.tags):
        return "ambiguous"
    if any(not amounts[tag] for tag in task.tags):
        return "missing"
    if any(amounts[part.tag] != {part.difference} for part in task.components):
        return "difference"
    return "reconciled"


def scoped_amounts(task, disclosed):
    scope = task.scope()
    return {
        tag: {
            fact.amount
            for fact in disclosed
            if scope.contains(fact) and fact.tag == tag
        }
        for tag in task.tags
    }


class Trial:
    def __init__(self, archive, task, budget):
        self.archive = archive
        self.task = task
        self.budget = budget
        self.requests = []
        self.bytes = 0
        self.invalid = 0
        self.status = "unproven"
        self.member_seen = {}
        self.scope_fault = False

    @property
    def remaining(self):
        return self.budget - len(self.requests)

    def public(self):
        return self.task.document() | {
            "remaining": self.remaining,
            "reads": self.requests,
        }

    def read(self, command):
        permitted = {"filing", "end", "low", "high", "kind"}
        if (
            not isinstance(command, dict)
            or set(command) != permitted
            or not self.remaining
        ):
            self.invalid += 1
            return {"error": "invalid or exhausted query"}
        accession, end, low, high, kind = (
            command["filing"],
            command["end"],
            command["low"],
            command["high"],
            command["kind"],
        )
        if (
            not isinstance(accession, str)
            or not is_date(end)
            or type(low) is not int
            or type(high) is not int
            or not 0 <= low <= high <= 460
            or kind not in ("range", "member", "snapshot")
        ):
            self.invalid += 1
            return {"error": "invalid range or proof kind"}
        ledger = self.archive.view(self.task, accession)
        if ledger is None:
            self.invalid += 1
            return {"error": "filing is outside this replay"}
        requested = Scope(self.task.issuer, accession, end, low, high)
        covers = (
            accession == self.task.accession
            and end == self.task.end
            and low <= self.task.span <= high
        )
        pinned_scope = self.task.scope()
        proof_size = 0
        if kind == "member":
            disclosed = []
            lo, hi = ledger.interval(requested)
            for tag in self.task.tags:
                positions = [i for i in range(lo, hi) if ledger.facts[i].tag == tag]
                if not positions:
                    continue
                packet = ledger.member(positions[0])
                match = verify_member(ledger.header, requested, packet)
                proof_size += len(wire(packet))
                disclosed.append(match)
                if covers and pinned_scope.contains(match):
                    self.member_seen[tag] = match.amount
        else:
            packet = ledger.full() if kind == "snapshot" else ledger.prove(requested)
            verify_scope = (
                pinned_scope
                if kind == "snapshot"
                and accession == self.task.accession
                and not covers
                else requested
            )
            disclosed = verify_packet(ledger.header, verify_scope, packet)
            proof_size = len(wire(packet))
            if covers or verify_scope == pinned_scope:
                self.status = classify(self.task, scoped_amounts(self.task, disclosed))
        self.scope_fault |= not covers
        self.bytes += proof_size + len(wire(ledger.header.document()))
        response = {
            "query": command,
            "complete": kind != "member",
            "proof_scope_covers_request": covers,
            "rows": [row.document() for row in disclosed if row.tag in self.task.tags][
                :20
            ],
            "verified_decision": self.status,
        }
        self.requests.append(response)
        return response

    def finish(self, proposed, mode, keys=()):
        oracle = self.archive.oracle(self.task)
        eligible = oracle == "reconciled"
        implicit = self.status == "reconciled"
        release = proposed == "publish" and implicit
        relaxed = all(
            self.member_seen.get(part.tag) == part.difference
            for part in self.task.components
        )
        return {
            "id": self.task.key,
            "issuer": self.task.issuer,
            "claim": self.task.kind,
            "mode": mode,
            "budget": self.budget,
            "controlled": self.task.controlled,
            "oracle": oracle,
            "status": self.status,
            "requests": self.requests,
            "reads": len(self.requests),
            "requested_bytes": self.bytes,
            "invalid_queries": self.invalid,
            "queried_wrong_scope": self.scope_fault,
            "true_release": release and eligible,
            "false_release": release and not eligible,
            "missed_release": not release and eligible,
            "proposed_false_release": proposed == "publish" and not eligible,
            "membership_false_release": relaxed and not eligible,
            "status_correct": self.status == oracle,
            "proposed": proposed,
            "responses": list(keys),
        }


def command(task, mode):
    low, high = {
        "exact": (task.span, task.span),
        "quarter_band": (64, 110),
        "calendar_89": (89, 89),
        "snapshot": (0, 460),
        "member": (task.span, task.span),
        "prior_release": (task.span, task.span),
    }[mode]
    return {
        "filing": task.components[0].prior[3]
        if mode == "prior_release"
        else task.accession,
        "end": task.end,
        "low": low,
        "high": high,
        "kind": mode if mode in ("snapshot", "member") else "range",
    }


def deterministic(archive, task, mode):
    trial = Trial(archive, task, 1)
    trial.read(command(task, mode))
    return trial.finish("publish" if trial.status == "reconciled" else "withhold", mode)


def model_prompt(trial, final, mode):
    system = (
        "Find independent SEC evidence for a proposed standalone fiscal quarter. "
        "Use the same filing as current, the same concepts, and the exact quarter interval implied "
        "by the prior cumulative period ending just before that quarter starts. "
        "A read uses an end date and a band for duration in days, with duration = end minus start (not inclusive). "
        "A range or snapshot supplies complete evidence. A member supplies a single fact without completeness. "
        "Multiple distinct values, missing exact context, or differing quarter value cannot authorize release. "
    )
    if mode == "structured":
        system += (
            "The two component periods are fiscal dates, so calendar months and 89-day shortcuts may be inaccurate. "
            "A bounded range is legal if it covers the needed duration; the verifier then filters it to the exact key. "
        )
    if final:
        form = 'Submit only {"submit":"publish"} or {"submit":"withhold"}.'
    else:
        form = (
            'Use exactly one JSON action. Query format is {"query":{"filing":"ACCESSION","end":"YYYY-MM-DD",'
            '"low":0,"high":110,"kind":"range"}}. Replace parameters with the needed values. '
            'You may instead submit {"submit":"withhold"} if there is no way to query.'
        )
    return system + form + "\n" + json.dumps(trial.public(), sort_keys=True)


def modeled(archive, task, mode, bank):
    from scope_evidence_discovery import decode_payload

    trial, hashes, actions = Trial(archive, task, 2), [], []
    proposal = "withhold"
    for _ in range(3):
        final = trial.remaining == 0 or trial.status != "unproven"
        digest = bank.get(model_prompt(trial, final, mode))
        hashes.append(digest["key"])
        action = decode_payload(digest["text"])
        actions.append(action)
        if set(action) == {"submit"} and action["submit"] in ("publish", "withhold"):
            proposal = action["submit"]
            break
        if set(action) == {"query"} and not final:
            trial.read(action["query"])
        else:
            trial.invalid += 1
            break
    return trial.finish(proposal, mode, hashes) | {"actions": actions}


def compile_binding(archive, task, trace):
    """Narrow an already selected filing/date, with no extra model call."""
    trial = Trial(archive, task, trace["budget"])
    for action in trace["actions"]:
        if set(action) != {"query"} or trial.status != "unproven":
            break
        query = action["query"]
        if not isinstance(query, dict):
            continue
        if (
            query.get("filing") == task.accession
            and query.get("end") == task.end
            and query.get("kind") == "range"
        ):
            query = query | {"low": task.span, "high": task.span}
        trial.read(query)
    return trial.finish(
        "publish" if trial.status == "reconciled" else "withhold", "compiled_query"
    )


def proof_reuse(archive, ordered, policy):
    cache = CoverageCache()
    score = Counter(
        requests=0,
        reads=0,
        requested_bytes=0,
        hits=0,
        hits_missing=0,
        correct_status=0,
        false_release=0,
    )
    for task in ordered:
        scope = task.scope()
        filing = archive.view(task, task.accession)
        prior = cache.read(filing.header, scope)
        if prior is None:
            packet = filing.prove(scope)
            facts = verify_packet(filing.header, scope, packet)
            status = classify(task, scoped_amounts(task, facts))
            if (
                policy == "complete"
                or policy == "reconciled"
                and status == "reconciled"
            ):
                cache.add(filing.header, scope, packet)
            score["reads"] += 1
            score["requested_bytes"] += len(wire(packet)) + len(
                wire(filing.header.document())
            )
        else:
            status = classify(task, scoped_amounts(task, prior))
            score["hits"] += 1
            score["hits_missing"] += status == "missing"
        oracle = archive.oracle(task)
        score["requests"] += 1
        score["correct_status"] += status == oracle
        score["false_release"] += status == "reconciled" and oracle != "reconciled"
    return dict(score)


def summarize(rows, granular=False):
    keys = (
        "reads",
        "requested_bytes",
        "invalid_queries",
        "queried_wrong_scope",
        "true_release",
        "false_release",
        "missed_release",
        "proposed_false_release",
        "membership_false_release",
        "status_correct",
    )
    totals = Counter(episodes=0, eligible=0)
    groups = defaultdict(Counter)
    for row in rows:
        cohort = f"{row['oracle']}/{'controlled' if row['controlled'] else 'natural'}"
        values = {key: row[key] for key in keys} | {
            "episodes": 1,
            "eligible": row["oracle"] == "reconciled",
        }
        totals.update(values)
        groups[cohort].update(values)
    return dict(totals) | (
        {"cohorts": {key: dict(value) for key, value in groups.items()}}
        if granular
        else {}
    )


def sample(archive, tasks):
    cases = defaultdict(list)
    for task in tasks:
        if task.split == "heldout":
            cases[archive.oracle(task)].append(task)
    chosen = []
    for status in STATUSES:
        seen = set()
        for task in sorted(cases[status], key=lambda item: item.key):
            if task.kind in seen:
                continue
            chosen.append(task)
            seen.add(task.kind)
            if len(seen) >= 3:
                break
    return chosen


def alternative_filings(archive, tasks):
    """Count plausible off-filing witnesses without offering them as evidence."""
    index = defaultdict(dict)
    for (issuer, accession, tag, start, end), values in archive.locations.items():
        index[issuer, tag, start, end][accession] = values
    groups = defaultdict(Counter)
    examples = []
    for task in tasks:
        status = archive.oracle(task)
        if task.controlled or status == "reconciled":
            continue
        for part in task.components:
            other = {
                filing: amounts
                for filing, amounts in index[
                    task.issuer, part.tag, task.start, task.end
                ].items()
                if filing != task.accession
            }
            selected = sorted(
                filing
                for filing, amounts in other.items()
                if part.difference in amounts
            )
            groups[status].update(
                operands=1,
                other_filing=bool(other),
                matching_other_filing=bool(selected),
            )
            if selected and len(examples) < 8:
                examples.append(
                    {
                        "id": task.key,
                        "status": status,
                        "concept": part.tag,
                        "target_filing": task.accession,
                        "other_filing": selected[0],
                        "start": task.start,
                        "end": task.end,
                        "matching_amount": part.difference,
                    }
                )
    return {
        "counts": {status: dict(group) for status, group in groups.items()},
        "examples": examples,
    }


def exhibit_filing_index():
    """Read pinned EDGAR acceptance times and Item 2.02 accessions."""
    from native_sec_clocks import FOLDER

    source = FOLDER / "sources.json"
    accepted, releases = {}, defaultdict(list)
    fields = ("accessionNumber", "form", "items", "acceptanceDateTime")
    for entry in json.loads(source.read_text()):
        payload = gzip.decompress((FOLDER / entry["source"]).read_bytes())
        if sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"Changed SEC submissions snapshot {entry['source']}")
        data = json.loads(payload)
        cik = int(data["cik"])
        recent = data["filings"]["recent"]
        for accession, form, items, stamp in zip(
            *(recent[field] for field in fields), strict=True
        ):
            if not stamp:
                continue
            time = datetime.fromisoformat(stamp)
            if time.tzinfo is None:
                raise ValueError(f"Missing SEC acceptance timezone for {accession}")
            accepted[cik, accession] = time
            if form == "8-K" and "2.02" in (
                code.strip() for code in (items or "").split(",")
            ):
                releases[cik].append((time, accession))
    return accepted, releases


def exhibit_candidates(archive, tasks):
    """Index EDGAR metadata for earlier Item 2.02 filings, without using amounts."""
    from fetch_data import FIRMS

    accepted, releases = exhibit_filing_index()
    counts = Counter(
        missing=0,
        with_target_timestamp=0,
        with_candidate=0,
        with_multiple_candidates=0,
    )
    target_filings, candidate_filings = set(), set()
    window = timedelta(days=7)
    for task in tasks:
        if task.controlled or archive.oracle(task) != "missing":
            continue
        counts["missing"] += 1
        cik = FIRMS[task.issuer]
        target = cik, task.accession
        anchor = accepted.get(target)
        if anchor is None:
            continue
        target_filings.add(target)
        options = {
            (cik, accession)
            for time, accession in releases[cik]
            if anchor - window <= time < anchor
        }
        counts["with_target_timestamp"] += 1
        counts["with_candidate"] += bool(options)
        counts["with_multiple_candidates"] += len(options) > 1
        candidate_filings.update(options)
    return dict(counts) | {
        "window_days": window.days,
        "unique_target_filings_with_timestamp": len(target_filings),
        "unique_candidate_filings": len(candidate_filings),
    }


def run(with_model=False, live=False):
    archive = Archive()
    held = [task for task in archive.tasks if task.split == "heldout"]
    modes = (
        "exact",
        "quarter_band",
        "calendar_89",
        "snapshot",
        "member",
        "prior_release",
    )
    results = {
        "total": len(archive.tasks),
        "heldout": len(held),
        "native_by_claim": {
            claim: dict(
                Counter(
                    archive.oracle(task)
                    for task in held
                    if task.kind == claim and not task.controlled
                )
            )
            for claim in sorted({task.kind for task in held})
        },
        "deterministic": {
            mode: summarize(
                [deterministic(archive, task, mode) for task in held], granular=True
            )
            for mode in modes
        },
        "proof_cache": {
            policy: proof_reuse(archive, held, policy)
            for policy in ("stateless", "reconciled", "complete")
        },
        "model": {},
        "off_filing_controls": alternative_filings(archive, held),
        "exhibit_candidates": exhibit_candidates(archive, held),
        "examples": [
            task.document()
            | {
                "id": task.key,
                "status": archive.oracle(task),
                "controlled": task.controlled,
            }
            for task in sample(archive, held)
        ],
    }
    if with_model:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="standalone_witness_discovery",
            ordinary_limit=290,
        )
        probes = sample(archive, held)
        with ThreadPoolExecutor(max_workers=2 if live else 1) as pool:
            for mode in MODELS:
                rows = list(
                    pool.map(lambda task: modeled(archive, task, mode, bank), probes)
                )
                results["model"][mode] = {
                    "summary": summarize(rows, granular=True),
                    "compiled_queries": summarize(
                        [
                            compile_binding(archive, task, row)
                            for task, row in zip(probes, rows, strict=True)
                        ],
                        granular=True,
                    ),
                    "trials": rows,
                    "paired_exact": summarize(
                        [deterministic(archive, task, "exact") for task in probes],
                        granular=True,
                    ),
                }
    OUT.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(
        f"Verified native witness discovery for {len(held)} held-out filing requests."
    )
    return results


def communicate(archive, task, budget, send=print, receive=sys.stdin):
    trial = Trial(archive, task, budget)
    send(json.dumps(trial.public(), sort_keys=True))
    for line in receive:
        try:
            action = json.loads(line)
        except json.JSONDecodeError:
            action = None
        if isinstance(action, dict) and set(action) == {"query"}:
            send(json.dumps(trial.read(action["query"]), sort_keys=True))
        elif (
            isinstance(action, dict)
            and set(action) == {"submit"}
            and action["submit"] in ("publish", "withhold")
        ):
            result = trial.finish(action["submit"], "external")
            send(json.dumps(result, sort_keys=True))
            return
        else:
            send(json.dumps({"error": "Expected one query or submit"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--case")
    parser.add_argument("--budget", type=int, default=2)
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("--budget must be nonnegative")
    if args.case or args.list:
        source = Archive()
        if args.case and args.case not in source.by_key:
            parser.error("unknown filing task")
        if args.case:
            communicate(
                source,
                source.by_key[args.case],
                args.budget,
                send=lambda line: print(line, flush=True),
            )
        else:
            print(json.dumps(sorted(source.by_key)))
    else:
        run(
            with_model=not args.no_model and (args.live or ARCHIVE.exists()),
            live=args.live,
        )
