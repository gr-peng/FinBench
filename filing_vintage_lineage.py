"""Resolve original and current financial evidence from dated EDGAR disclosure events."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import PurePosixPath
from urllib.parse import urljoin, urlparse

from lxml import html

from build_data import DATA
from native_route_bench import OUT as RESULTS
from sec_html_index import Exhibit, digest

SOURCE = DATA / "filing_lineage"
OUT = RESULTS / "filing_vintage_lineage.json"
RESPONSES = RESULTS / "filing_vintage_lineage_responses.jsonl"

PERIODIC = {"10-K", "10-Q"}
KINDS = ("recast", "correction", "nonreliance", "administrative", "controls_only", "other")
MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
DATE = re.compile(rf"\b({MONTH})\s+(\d{{1,2}})\s*,\s*(20\d{{2}})\b", re.I)
MONTHS = {
    m: i for i, m in enumerate(
        "january february march april may june july august september october november december".split(), 1
    )
}
PART_III = re.compile(r"\b(?:Part\s+III\s+of\s+(?:the\s+)?(?:Original\s+)?Form\s+10-K|Items?\s+10\s+through\s+14\s+of\s+Part\s+III)\b", re.I)
NO_RELIANCE = re.compile(r"should\s+no\s+longer\s+be\s+relied\s+upon", re.I)
FINANCIAL_RELIANCE = re.compile(r"financial statements.{0,160}can still be relied upon", re.I)
FINANCIALS = re.compile(r"\bfinancial statements\b", re.I)
RECAST = re.compile(r"\brecast\s+(?:certain\s+)?(?:financial|prior period financial|the affected portions)", re.I)
CORRECTED = re.compile(r"\b(?:restated|restatement of)\s+(?:previously issued |condensed |consolidated )*financial statements\b", re.I)
AUDIT_RECAST = re.compile(r"\bexcept for the retrospective adjustments for discontinued operations\b", re.I)
EX99 = re.compile(r"\b(?:ex(?:hibit)?[\s-]*)?99\.1\b", re.I)


@dataclass(frozen=True)
class Filing:
    accession: str
    cik: int
    form: str
    filing_date: str
    period: str
    accepted: datetime
    items: tuple[str, ...]
    primary: str


@dataclass(frozen=True)
class Span:
    sha256: str
    start: int
    end: int
    text: str


class Document:
    def __init__(self, record, folder):
        self.name = record["filename"]
        self.url = record["sec_url"]
        self.raw = gzip.decompress((folder / record["file"]).read_bytes())
        self.source = digest(self.raw)
        if self.source != record["sha256"]:
            raise ValueError(f"Source digest changed for {self.url}")
        root = html.fromstring(self.raw, parser=html.HTMLParser(encoding="utf-8", no_network=True))
        self.tree = root
        nodes = root.xpath(
            "//body//text()[not(ancestor::script or ancestor::style or "
            "ancestor::*[name()='ix:hidden' or name()='ix:header'])]"
        )
        self.body = " ".join(" ".join(nodes).split())
        links = []
        for anchor in root.xpath("//a[@href]"):
            text = " ".join(anchor.text_content().split())
            row = anchor.xpath("ancestor::tr[1]")
            if row:
                cells = row[0].xpath("./td[1]|./th[1]")
                if cells:
                    text = " ".join(cells[0].text_content().replace("\u200b", " ").split()) + " " + text
            links.append((text, anchor.get("href")))
        self.links = tuple(links)

    def span(self, start, end):
        return Span(self.source, start, end, self.body[start:end])

    def verify(self, span):
        return (
            span.sha256 == self.source
            and 0 <= span.start < span.end <= len(self.body)
            and span.text == self.body[span.start:span.end]
        )


@dataclass(frozen=True)
class Event:
    notice: str
    predecessor: str
    kind: str
    payload: str | None
    evidence: Span
    link: str | None = None
    payload_evidence: Span | None = None


@dataclass(frozen=True)
class Request:
    id: str
    anchor: str
    cutoff: datetime
    pinned: bool
    hidden_payload: str | None
    expected: str | None
    reason: str
    stratum: str


@dataclass(frozen=True)
class Decision:
    document: str | None
    reason: str


def load(folder=SOURCE):
    manifest = (folder / "sources.json").read_bytes()
    raw = json.loads(manifest)
    filings = {}
    for item in raw["filings"].values():
        accession = item["accessionNumber"].replace("-", "")
        filings[accession] = Filing(
            accession, item["cik"], item["form"], item["filingDate"], item["reportDate"],
            datetime.fromisoformat(item["acceptanceDateTime"]),
            tuple(item["items"].split(",")) if item["items"] else (),
            item["primaryDocument"],
        )
    docs = {
        record["sec_url"]: Document(record, folder) for record in raw["documents"].values()
    }
    return filings, docs, raw, digest(manifest)


def archive_url(filing):
    return f"https://www.sec.gov/Archives/edgar/data/{filing.cik}/{filing.accession}/{filing.primary}"


def mention_dates(text):
    for match in DATE.finditer(text):
        try:
            value = date(int(match[3]), MONTHS[match[1].lower()], int(match[2])).isoformat()
        except ValueError:
            continue
        yield value, match.start(), match.end()


def zone(doc, form):
    if form.endswith("/A"):
        marker = re.search(r"\bexplanatory note\b", doc.body[:24000], re.I)
        if marker:
            return doc.span(marker.start(), min(marker.start() + 4600, len(doc.body)))
        return doc.span(0, min(6500, len(doc.body)))
    markers = (
        r"\bItem\s+4\.02\s*\.?\s+Non.Reliance",
        r"\bNon.Reliance on Previously Issued Internal Control Reports\b",
        r"\bItem\s+8\.01\s*\.?\s+[A-Z]",
    )
    for pattern in markers:
        marker = re.search(pattern, doc.body[:25000], re.I)
        if marker:
            return doc.span(marker.start(), min(marker.start() + 7000, len(doc.body)))
    return doc.span(0, min(8500, len(doc.body)))


def formal_reference(body, anchor, *, require_filed):
    forms = tuple(re.finditer(rf"\bForm\s+{re.escape(anchor.form)}\b(?!/A)", body, re.I))
    dates = tuple(mention_dates(body))
    periods = [end for value, start, end in dates if value == anchor.period
               and re.search(r"\bended\s*$", body[max(0, start - 25):start], re.I)]
    pairs = [(form.start(), end) for form in forms for end in periods
             if abs(form.start() - end) < 180]
    if not pairs:
        return False
    if not require_filed:
        return True
    return any(
        value == anchor.filing_date
        and any(0 < start - max(form, end) < 340 for form, end in pairs)
        and re.search(r"\bfiled\b", body[max(0, start - 110):start], re.I)
        for value, start, _ in dates
    )


def nonreliance_scope(body, anchor):
    trigger = NO_RELIANCE.search(body)
    if not trigger:
        return False
    before = body[:trigger.start()]
    # When the notice lists periods collectively, the period evidence precedes
    # the reliance verb. Do not read dates out of subsequent prose.
    return FINANCIALS.search(before) is not None and any(
        value == anchor.period and re.search(r"\bended\s*$", before[max(0, start - 25):start], re.I)
        for value, start, _ in mention_dates(before)
    )


def exhibit_link(doc):
    matches = set()
    home = urlparse(doc.url)
    for text, href in doc.links:
        if not EX99.search(text) or not href:
            continue
        dest = urlparse(urljoin(doc.url, href))
        if (
            dest.scheme == "https" and dest.netloc == home.netloc
            and not dest.query and not dest.fragment
            and PurePosixPath(dest.path).parent == PurePosixPath(home.path).parent
            and dest.path.lower().endswith((".htm", ".html"))
            and dest.path != home.path
        ):
            matches.add(dest.geturl())
    return next(iter(matches)) if len(matches) == 1 else None


def payload_matches(doc, anchor):
    lead = doc.span(0, min(12000, len(doc.body)))
    if RECAST.search(lead.text) and formal_reference(lead.text, anchor, require_filed=True):
        return lead
    # The accompanying auditor's report can identify a retrospective exhibit
    # whose body begins directly with the substituted sections.
    for hit in AUDIT_RECAST.finditer(doc.body):
        proof = doc.span(max(0, hit.start() - 110), min(hit.end() + 240, len(doc.body)))
        if any(value == anchor.filing_date for value, _, _ in mention_dates(proof.text)):
            if any(value == anchor.period for value, _, _ in mention_dates(doc.body)):
                return proof
    return None


def event_for(filing, anchor, docs, *, scope_check=True, verify_exhibit=True):
    if filing.cik != anchor.cik or filing.accepted <= anchor.accepted:
        return None
    url = archive_url(filing)
    doc = docs[url]
    proof = zone(doc, filing.form)
    if not doc.verify(proof):
        raise ValueError("Unverifiable disclosure text")
    body = proof.text
    kind, payload, link, payload_proof = None, None, None, None
    if filing.form == "8-K":
        if FINANCIAL_RELIANCE.search(body) and formal_reference(body, anchor, require_filed=True):
            kind = "controls_only"
            if not scope_check:
                kind = "nonreliance"
        elif "4.02" in filing.items and nonreliance_scope(body, anchor):
            kind = "nonreliance"
        elif RECAST.search(body) and formal_reference(body, anchor, require_filed=True):
            kind, link = "recast", exhibit_link(doc)
            if link in docs and docs[link].url == link:
                payload_proof = payload_matches(docs[link], anchor) if verify_exhibit else None
                if not verify_exhibit or (payload_proof and docs[link].verify(payload_proof)):
                    payload = link
    elif filing.form == anchor.form + "/A" and filing.period == anchor.period:
        if PART_III.search(body) and formal_reference(body, anchor, require_filed=False) and re.search(
            r"\b(?:solely\s+to\s+include|does\s+not\s+include\s+any\s+financial\s+statements|"
            r"does\s+not\s+amend\s+any\s+other\s+information)\b", body, re.I
        ):
            kind = "administrative" if scope_check else "correction"
            payload = None if scope_check else url
        elif CORRECTED.search(body) and formal_reference(body, anchor, require_filed=True):
            kind, payload = "correction", url
    return Event(filing.accession, anchor.accession, kind, payload, proof, link, payload_proof) if kind else None


def build(filings, docs, **options):
    graph = defaultdict(list)
    for anchor in filings.values():
        if anchor.form not in PERIODIC:
            continue
        for filing in sorted(filings.values(), key=lambda x: (x.accepted, x.accession)):
            if edge := event_for(filing, anchor, docs, **options):
                graph[anchor.accession].append(edge)
    return graph


def visible(filings, req):
    return sorted(
        (f for f in filings.values() if f.cik == filings[req.anchor].cik and f.accepted <= req.cutoff),
        key=lambda f: (f.accepted, f.accession),
    )


def resolve(req, filings, docs, graph, policy="verified"):
    anchor = filings[req.anchor]
    if anchor.accepted > req.cutoff:
        return Decision(None, "before_filing")
    original = archive_url(anchor)
    if req.pinned or policy == "original_only":
        return Decision(original, "original")
    if policy in {"newest_form", "newest_document"}:
        arrivals = [f for f in visible(filings, req) if f.accepted > anchor.accepted]
        if policy == "newest_form":
            arrivals = [f for f in arrivals if f.form == anchor.form + "/A" and f.period == anchor.period]
        if not arrivals:
            return Decision(original, "original")
        url = archive_url(arrivals[-1])
        exhibit = exhibit_link(docs[url]) if policy == "newest_document" else None
        return Decision(exhibit if exhibit in docs and exhibit != req.hidden_payload else url, "latest")

    decision = Decision(original, "original")
    reliance_withdrawn = False
    for edge in graph.get(req.anchor, ()):
        accepted = filings[edge.notice].accepted
        if accepted > req.cutoff and policy != "ignore_acceptance":
            continue
        if edge.kind == "nonreliance":
            reliance_withdrawn = True
            decision = Decision(None, "nonreliance")
        elif edge.kind in {"recast", "correction"}:
            if reliance_withdrawn and edge.kind == "recast":
                continue
            if edge.payload is None or edge.payload == req.hidden_payload:
                if policy != "fallback_old":
                    decision = Decision(None, "payload_unavailable")
            else:
                reliance_withdrawn = False
                decision = Decision(edge.payload, edge.kind)
    return decision


def dated_requests(raw):
    f = raw["filings"]
    d = raw["documents"]
    reference = json.loads((SOURCE / "gold.json").read_text())
    for case in reference["queries"]:
        key, anchor, when, seconds, pinned, hidden, expected, reason, stratum = case
        accession = f[anchor]["accessionNumber"].replace("-", "")
        cutoff = datetime.fromisoformat(f[when]["acceptanceDateTime"]) + timedelta(seconds=seconds)
        yield Request(key, accession, cutoff, pinned, d[hidden]["sec_url"] if hidden else None,
                      d[expected]["sec_url"] if expected else None, reason, stratum)


def source_amounts(docs, graph, raw):
    from fcf_observer_discovery import certified, facts

    entries = raw["documents"]
    base = entries["helix_base"]["sec_url"]
    accession = entries["helix_base"]["accession"]
    edge = next((e for e in graph[accession] if e.kind == "recast"), None)
    if edge is None or edge.payload is None or edge.payload not in docs:
        return {}
    series = {}
    for url, kind in ((base, "original"), (edge.payload, "recast")):
        doc = Exhibit(docs[url].raw, include_text=True, include_table_context=True)
        if doc.source != docs[url].source:
            raise ValueError("FCF source proof was not bound to the chosen document")
        series[url] = {
            r["period"]: r
            for r in facts(doc, kind)
            if r["scope"] == "total" and r["months"] == "12" and certified(doc, r)
        }
    return series


CASHFLOW_CONCEPTS = (
    "us-gaap:NetCashProvidedByUsedInOperatingActivities",
    "us-gaap:PaymentsToAcquirePropertyPlantAndEquipment",
)


def filing_cashflow(doc, filing):
    """Read dimensionless USD facts for the fiscal year-to-date context."""
    contexts = set()
    target = f"{filing.period[:4]}-01-01", filing.period
    for node in doc.tree.xpath("//*[name()='xbrli:context']"):
        identifier = node.xpath("string(.//*[name()='xbrli:identifier'])")
        starts = node.xpath(".//*[name()='xbrli:startdate']/text()")
        ends = node.xpath(".//*[name()='xbrli:enddate']/text()")
        dimensions = node.xpath(".//*[name()='xbrldi:explicitmember' or name()='xbrldi:typedmember']")
        if (
            identifier.isdecimal() and int(identifier) == filing.cik and not dimensions
            and tuple(starts + ends) == target
        ):
            contexts.add(node.get("id"))
    usd_units = {
        node.get("id")
        for node in doc.tree.xpath("//*[name()='xbrli:unit']")
        if node.xpath(".//*[name()='xbrli:measure']/text()") == ["iso4217:USD"]
    }
    operands = {}
    for concept in CASHFLOW_CONCEPTS:
        hits = []
        for node in doc.tree.xpath("//*[name()='ix:nonfraction' and @name=$concept]", concept=concept):
            if node.get("contextref") not in contexts or node.get("unitref") not in usd_units:
                continue
            value = node.text_content().strip().replace(",", "")
            if not re.fullmatch(r"\d+(?:\.\d+)?", value) or node.get("scale", "0") not in {"0", "3", "6"}:
                continue
            sign = -1 if node.get("sign") == "-" else 1
            amount = Decimal(value) * sign * 10 ** int(node.get("scale", "0"))
            hits.append(
                {"sha256": doc.source, "element": node.get("id"), "context": node.get("contextref"),
                 "period": target, "amount_usd": str(amount)}
            )
        if not hits or len({h["amount_usd"] for h in hits}) != 1:
            return None
        operands[concept] = hits
    ocf, capex = (Decimal(operands[name][0]["amount_usd"]) for name in CASHFLOW_CONCEPTS)
    return {"amount": str(ocf - capex), "operands": operands}


def numeric_cases(filings, docs, graph, raw):
    testcases = []
    for left, right in (("helix_base", "helix_notice"), ("core_base", "core_correction")):
        a = raw["documents"][left]["accession"]
        b = raw["documents"][right]["accession"]
        before = archive_url(filings[a])
        change = next(e for e in graph[a] if e.notice == b)
        after = change.payload
        if left == "helix_base":
            series = source_amounts(docs, graph, raw)
            quantities = (
                (p, series[before][p], series[after][p])
                for p in sorted(series[before].keys() & series[after].keys())
            )
        else:
            quantities = [
                (filings[a].period, filing_cashflow(docs[before], filings[a]),
                 filing_cashflow(docs[after], filings[b]))
            ]
        for period, old, new in quantities:
            if old is None or new is None:
                continue
            testcases.append({
                "id": f"{left}_{period}", "anchor": a, "change": b, "before": before, "after": after,
                "period": period, "kind": change.kind, "equal_amount": old["amount"] == new["amount"],
                "old": old, "new": new,
            })
    return testcases


def model_label(bank, notice, anchor, proof=None):
    def header(f):
        return {"accession": f.accession, "form": f.form, "period": f.period,
                "filing_date": f.filing_date, "items": f.items}

    prompt = (
        "Classify the impact of the candidate disclosure on the target periodic filing's "
        "financial statement evidence. Select one type. 'recast' means a retrospective "
        "presentation with published financial evidence. 'correction' means replacement "
        "financial statements correcting prior errors. 'nonreliance' means financial "
        "statements withdrawn without replacement supplied by this document. "
        "'administrative' means a limited amendment such as Part III. 'controls_only' "
        "means withdrawal of reliance on internal controls while prior financial statements "
        "remain usable. 'other' means no supported relation or insufficient evidence. "
        "Return JSON only with kind and, if text is supplied, a verbatim contiguous quote "
        "of up to 20 words that most directly supports the classification. "
        + json.dumps(
            {"candidate": header(notice), "target": header(anchor),
             **({"candidate_text": proof.text} if proof else {})},
            ensure_ascii=False, sort_keys=True,
        )
    )
    row = bank.get(prompt)
    text = (row["text"] or "").strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = {}
    value = value if isinstance(value, dict) else {}
    kind = value.get("kind")
    quote = value.get("quote")
    return {
        "kind": kind if kind in KINDS else "other",
        "quote": quote if isinstance(quote, str) else None,
        "quote_present": bool(proof and isinstance(quote, str) and quote and quote in proof.text),
        "response": row["key"],
    }


def evaluate_numeric(cases, policies, filings, docs, graph):
    rows = []
    for case in cases:
        for pinned in (False, True):
            cut = filings[case["change"]].accepted
            expected = case["before"] if pinned else case["after"]
            req = Request(case["id"], case["anchor"], cut, pinned, None, expected,
                          "original" if pinned else case["kind"], "equal_amount")
            results = {}
            for policy in policies:
                got = resolve(req, filings, docs, graph, policy)
                candidate = {case["before"]: case["old"], case["after"]: case["new"]}.get(got.document)
                reference = case["old"] if pinned else case["new"]
                results[policy] = {
                    "amount_correct": candidate is not None and candidate["amount"] == reference["amount"],
                    "source_correct": got.document == expected,
                    "decision": asdict(got),
                }
            rows.append({"id": case["id"], "pinned": pinned, "variants": results})
    return rows


def replay(filings, docs, raw, graph, blind_graph, model_graphs):
    policies = (
        "original_only", "newest_form", "newest_document", "ignore_acceptance",
        "fallback_old", "skip_scope", "verified", *model_graphs,
    )
    rows = []
    for query in dated_requests(raw):
        scored = {}
        for policy in policies:
            active = blind_graph if policy == "skip_scope" else model_graphs.get(policy, graph)
            result = resolve(query, filings, docs, active, policy)
            exact = result.document == query.expected
            scored[policy] = {
                **asdict(result),
                "document_correct": exact,
                "decision_correct": exact and result.reason == query.reason,
                "wrong_release": bool(result.document and not exact),
            }
        rows.append({
            "id": query.id, "stratum": query.stratum, "cutoff": query.cutoff.isoformat(),
            "expected": {"document": query.expected, "reason": query.reason}, "variants": scored,
        })
    totals = {}
    for policy in policies:
        counts = defaultdict(Counter)
        for row in rows:
            scores = row["variants"][policy]
            for group in ("all", row["stratum"]):
                counts[group].update({"n": 1, **{
                    k: scores[k] for k in ("document_correct", "decision_correct", "wrong_release")
                }})
        totals[policy] = counts
    return rows, totals


def run(with_model=False, live=False):
    filings, docs, raw, manifest_hash = load()
    reference = json.loads((SOURCE / "gold.json").read_text())
    graph = build(filings, docs)
    events = {(e.notice, e.predecessor): e for edges in graph.values() for e in edges}
    model_graphs = {}
    bank = None
    if with_model:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        bank = FlashBank(Campus(FLASH) if live else None, cache_path=RESPONSES,
                         label="filing_vintage_lineage", ordinary_limit=145)
        model_graphs = {name: defaultdict(list) for name in ("model_metadata", "model_excerpt")}
    event_rows = []
    for name, (base, kind, payload) in reference["events"].items():
        aid = raw["documents"][base]["accession"]
        nid = raw["documents"][name]["accession"]
        actual = events.get((nid, aid))
        want_url = raw["documents"][payload]["sec_url"] if payload else None
        match = actual is None if kind == "other" else (
            actual is not None and (actual.predecessor, actual.kind, actual.payload) == (aid, kind, want_url)
        )
        details = {}
        if bank:
            notice, anchor = filings[nid], filings[aid]
            proof = zone(docs[archive_url(notice)], notice.form)
            for variant in model_graphs:
                selected = model_label(bank, notice, anchor, proof if variant == "model_excerpt" else None)
                label = selected["kind"]
                # The model baselines get the same linked-exhibit inventory. Their
                # event semantics are determined solely by their type prediction.
                link = exhibit_link(docs[archive_url(notice)]) if label == "recast" else None
                ref = link if link in docs else archive_url(notice) if label == "correction" else None
                edge = Event(nid, aid, label, ref, proof, link)
                model_graphs[variant][aid].append(edge)
                details[variant] = {**selected, "correct": label == kind}
        event_rows.append({"id": name, "expected": kind, "edge_correct": match,
                           "compiled": asdict(actual) if actual else None, "model": details})
    for variant in model_graphs.values():
        for edges in variant.values():
            edges.sort(key=lambda edge: (filings[edge.notice].accepted, edge.notice))
    blind = build(filings, docs, scope_check=False)
    rows, totals = replay(filings, docs, raw, graph, blind, model_graphs)
    amounts = numeric_cases(filings, docs, graph, raw)
    amount_rows = evaluate_numeric(amounts, ("original_only", "newest_form", "newest_document", "verified"),
                                   filings, docs, graph)
    model_totals = {
        v: {
            "correct": sum(row["model"][v]["correct"] for row in event_rows),
            "quote_present": sum(row["model"][v]["quote_present"] for row in event_rows),
        } for v in model_graphs
    }
    output = {
        "filings": len(filings), "documents": len(docs), "manifest_sha256": manifest_hash,
        "edge_exact": sum(row["edge_correct"] for row in event_rows),
        "model_types": model_totals, "events": event_rows, "totals": totals, "rows": rows,
        "numeric_cases": amounts, "numeric_replays": amount_rows,
    }
    OUT.write_text(json.dumps(output, sort_keys=True, indent=2) + "\n")
    print(json.dumps({
        "events": [output["edge_exact"], len(event_rows)], "model_types": model_totals,
        "replays": {p: counts["all"] for p, counts in totals.items()},
        "equal_amount": sum(row["equal_amount"] for row in amounts), "numeric_pairs": len(amounts),
    }, sort_keys=True))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-model", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    run(with_model=args.with_model or args.live_campus, live=args.live_campus)
