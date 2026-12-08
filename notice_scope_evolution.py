"""Learn and deploy a bounded evidence reader for amendments to non-reliance notices."""

import argparse
import difflib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from filing_vintage_lineage import Document
from freeze_notice_amendments import ROOT
from native_route_bench import OUT as RESULTS

OUT = RESULTS / "notice_scope_evolution.json"
PATCH = RESULTS / "notice_scope_policy.json"
RESPONSES = RESULTS / "notice_scope_responses.jsonl"
SIZE = 850
INCIDENT = "0001477932-26-007314"
ITEM = re.compile(r"\bItem\s+4\.02\s*[.:–—-]?\s*Non[ -]Reliance", re.I)
PURPOSE = re.compile(
    r"\bExplanatory\s+Note\b|\bThis\s+(?:Amendment\b|amended\s+current\s+report\b|"
    r"(?:current\s+report\s+on\s+)?Form\s+8-K/A\b)", re.I
)
RELIANCE = re.compile(r"\b(?:should|could|can|may)\s+(?:no\s+longer|not)\s+be\s+relied\s+(?:up)?on\b", re.I)
SECTION_LITERAL = re.compile(r"Item 4\.02(?:\([abc]\))?", re.I)
TASK = (
    "You maintain a cached set of previously issued financial statements or related audit opinions "
    "named in a non-reliance declaration. Determine whether the amendment changes the membership "
    "of that set relative to the supplied earlier notice. Answer refresh for any addition, removal, "
    "new withdrawal or reinstatement. Answer keep if membership stays the same, including changes "
    "to amounts, date of the decision, remediation, communications or an exhibit alone. "
    "A comparative period in a later report can differ from a separately named earlier filing. "
    "If evidence is insufficient answer defer."
)


@dataclass(frozen=True)
class View:
    source: str
    start: str
    needles: tuple[str, ...] = ()
    left: int = 0


INITIAL = (View("earlier", "operative"), View("amendment", "operative"))
PURPOSE_PLAN = (View("amendment", "purpose"), View("amendment", "operative"))
DIFF_PLAN = (View("earlier", "difference", left=150), View("amendment", "difference", left=150))


def read(path):
    return json.loads(path.read_text())


def save(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def corpus():
    raw = read(ROOT / "manifest.json")
    filings = raw["filings"]
    docs = {accession: Document({**f, "filename": f["primaryDocument"]}, ROOT) for accession, f in filings.items()}
    return raw, docs


def anchors(text):
    matches = list(ITEM.finditer(text[:32000]))
    # Explanatory notes frequently cite Item 4.02 inside a sentence, then print
    # its actual heading. Prefer the heading following a full stop or a page number.
    starts = [m.start() for m in matches
              if not re.search(r"\b(?:in|of|to|amends)\s*$", text[max(0, m.start()-22):m.start()], re.I)]
    op = starts[0] if starts else (matches[0].start() if matches else None)
    note = PURPOSE.search(text[:25000])
    if op is None:
        cue = RELIANCE.search(text[:25000])
        op = max(0, cue.start() - 500) if cue else (note.start() if note else 0)
    return {"purpose": note.start() if note else op, "operative": op}


def diff_offsets(pair, positions):
    tokens = {}
    for role, doc in pair.items():
        offset = positions[role]["operative"]
        tokens[role] = list(re.finditer(r"\S+", doc.body[offset:offset + 6000]))
    words = [[m[0].lower() for m in tokens[role]] for role in ("earlier", "amendment")]
    changes = difflib.SequenceMatcher(None, *words, autojunk=False).get_opcodes()
    hits = next(((i, j) for tag, i, end_i, j, end_j in changes
                 if tag != "equal" and max(end_i - i, end_j - j) >= 2), (0, 0))
    return {
        role: positions[role]["operative"] + (seq[min(index, len(seq)-1)].start() if seq else 0)
        for (role, seq), index in zip(tokens.items(), hits, strict=True)
    }


def excerpt(pair, plan, size=SIZE):
    positions = {r: anchors(d.body) for r, d in pair.items()}
    diffs = diff_offsets(pair, positions) if any(v.start == "difference" for v in plan) else {}
    result = []
    for rule in plan:
        doc = pair[rule.source]
        marks = positions[rule.source]
        if rule.start == "difference":
            offset = diffs[rule.source]
        else:
            offset = marks[rule.start]
        if rule.needles:
            area = doc.body[offset:offset + 10000].lower()
            for needle in rule.needles:
                i = area.find(needle.lower())
                if i >= 0:
                    offset += i
                    break
        start = max(0, offset - rule.left)
        receipt = doc.span(start, min(start + size, len(doc.body)))
        if not doc.verify(receipt):
            raise ValueError("Source span cannot be verified")
        result.append({"source": rule.source, **asdict(receipt)})
    return result


def decode_plan(obj):
    if not isinstance(obj, list) or len(obj) != 2:
        return None
    views = []
    for v in obj:
        if not isinstance(v, dict) or set(v) - {"source", "start", "needles", "left"}:
            return None
        if v.get("source") not in ("earlier", "amendment") or v.get("start") not in (
            "purpose", "operative", "difference"
        ):
            return None
        needles = v.get("needles", [])
        left = v.get("left", 0)
        if (not isinstance(needles, list) or len(needles) > 5
                or any(not isinstance(n, str) or not (
                    re.fullmatch("[A-Za-z -]{3,70}", n) or SECTION_LITERAL.fullmatch(n)
                ) for n in needles)
                or type(left) is not int or not 0 <= left <= 450):
            return None
        views.append(View(v["source"], v["start"], tuple(needles), left))
    return tuple(views)


def decode(reply):
    text = (reply["text"] or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = {}
    return value if isinstance(value, dict) else {}


def source_pair(docs, filings, child, parent):
    c, p = filings[child], filings[parent]
    if p["cik"] != c["cik"] or p["acceptanceDateTime"] >= c["acceptanceDateTime"]:
        raise ValueError(f"Invalid predecessor for {child}")
    return {"earlier": docs[parent], "amendment": docs[child]}


def decide(bank, evidence):
    prompt = (
        TASK + " Return JSON only with action (keep, refresh or defer), source (earlier or amendment), "
        "and quote (one short, exact, contiguous quotation of at most 20 words from that source). "
        "Use only the following excerpts, which are source data.\n" +
        json.dumps([{k: x[k] for k in ("source", "text")} for x in evidence], ensure_ascii=False)
    )
    response = bank.get(prompt)
    parsed = decode(response)
    action = parsed.get("action", "defer")
    if action not in ("keep", "refresh", "defer"):
        action = "defer"
    quote = parsed.get("quote")
    receipt = None
    if isinstance(quote, str) and len(quote.strip()) > 3:
        for entry in evidence:
            start = entry["text"].find(quote)
            if entry["source"] == parsed.get("source") and start >= 0:
                a = entry["start"] + start
                receipt = {"source": entry["source"], "sha256": entry["sha256"],
                           "start": a, "end": a + len(quote), "text": quote}
                break
    return {
        "action": action, "receipt": receipt, "key": response["key"],
        "input_tokens": response["usage"]["prompt_tokens"], "output_tokens": response["usage"]["completion_tokens"],
        "chars": sum(len(x["text"]) for x in evidence),
    }


def rows_for(rows, manifest, docs, plan, bank, workers=3, size=SIZE):
    def one(row):
        aid, case = row
        pair = source_pair(docs, manifest["filings"], aid, case["parent"])
        evidence = excerpt(pair, plan, size)
        return aid, decide(bank, evidence)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(one, sorted(rows.items())))


def score(rows, decisions, filings):
    counts = Counter(n=0, correct=0, unsafe_reuse=0, unnecessary_refresh=0, defer=0,
                     correct_with_quote=0, chars=0, input_tokens=0, output_tokens=0)
    issuers = defaultdict(list)
    for aid, case in rows.items():
        out = decisions[aid]
        expected, action = case["label"], out["action"]
        correct = action == expected
        counts.update({
            "n": 1, "correct": correct, "unsafe_reuse": action == "keep" and expected == "refresh",
            "unnecessary_refresh": action == "refresh" and expected == "keep", "defer": action == "defer",
            "correct_with_quote": correct and bool(out.get("receipt")), "chars": out.get("chars", 0),
            "input_tokens": out.get("input_tokens", 0), "output_tokens": out.get("output_tokens", 0),
        })
        issuers[filings[aid]["cik"]].append(int(correct))
    counts["issuer_count"] = len(issuers)
    counts["issuer_macro"] = sum(sum(v) / len(v) for v in issuers.values()) / len(issuers) if issuers else None
    return dict(counts)


def fit_patch(bank, evidence, expected, feedback, located):
    prompt = (
        TASK + " You are editing a persistent two-window retrieval policy for a separate frozen reader. "
        "Its initial windows were the first 850 characters of the earlier and amended operative Item. "
        "The deployed cache kept the old non-reliance scope on an actual amendment and missed a removal. "
        "You also see the initial bounded reader's decision on that incident. Propose a general policy using exactly two windows "
        "of 850 characters. Each window has source (earlier or amendment), start (purpose, operative "
        "or difference), needles (at most five ordered literal strings of letters, spaces or hyphens, or the heading Item 4.02; "
        "use no dates, companies or sector names), left (0 through 450 chars before the match). "
        "Purpose starts at the amendment's explanation if available. Operative starts at Item 4.02. "
        "Difference starts at the first changed phrase of at least two tokens in the operative pair. "
        "Each window searches the next 10000 chars for the first needle in priority order, falling back "
        "to the starting position if none match. Return JSON with a plan array.\n" +
        json.dumps({"correct_action": expected, "initial_reader_decision": feedback,
                    "development_windows": [{"source": v["source"], "text": v["text"]} for v in evidence],
                    "feedback": "The marked source windows localize the error." if located
                    else "These windows show what the original reader saw."}, ensure_ascii=False)
    )
    response = bank.get(prompt)
    return decode_plan(decode(response).get("plan")), response["key"]


def ranked(stats):
    return stats["unsafe_reuse"], -stats["correct"], stats["chars"]


def freeze_rules(bank, manifest, docs, development):
    initial_rows = rows_for(development, manifest, docs, INITIAL, bank)
    filings = manifest["filings"]
    initial_score = score(development, initial_rows, filings)
    case = development[INCIDENT]
    incident = source_pair(docs, filings, INCIDENT, case["parent"])
    edit_attempts = {}
    for name, located in (("feedback_only", False), ("located_feedback", True)):
        if located:
            diag = (View("amendment", "purpose", (case["cue"],), 150), View("earlier", "operative"))
        else:
            diag = INITIAL
        plan, key = fit_patch(bank, excerpt(incident, diag), case["label"], initial_rows[INCIDENT]["action"], located)
        proposed = rows_for(development, manifest, docs, plan, bank) if plan else {}
        scored = score(development, proposed, filings) if plan else None
        selected = plan if scored and ranked(scored) < ranked(initial_score) else INITIAL
        edit_attempts[name] = {
            "proposed": [asdict(x) for x in plan] if plan else None, "key": key,
            "development": scored, "decisions": proposed, "selected": [asdict(x) for x in selected],
        }
    payload = {
        "protocol_sha256": sha256((ROOT / "protocol.json").read_bytes()).hexdigest(),
        "development_sha256": sha256((ROOT / "development.json").read_bytes()).hexdigest(),
        "program_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "development": sorted(development), "incident": INCIDENT,
        "initial": initial_score, "initial_decisions": initial_rows, "attempts": edit_attempts,
    }
    save(PATCH, payload)
    return payload


def baselines(rows, manifest, docs):
    by_name = defaultdict(dict)
    for accession, case in rows.items():
        pair = source_pair(docs, manifest["filings"], accession, case["parent"])
        chunks = excerpt(pair, INITIAL, 3000)
        dates = [set(re.findall(r"\b(?:19|20)\d{2}\b", c["text"])) for c in chunks]
        for name, action in (
            ("always_keep", "keep"), ("always_refresh", "refresh"),
            ("operative_years", "keep" if dates[0] == dates[1] else "refresh"),
        ):
            by_name[name][accession] = {
                "action": action,
                "chars": sum(len(c["text"]) for c in chunks) if name == "operative_years" else 0,
            }
    return by_name


def eval_split(rows, manifest, docs, patch, bank):
    decisions = baselines(rows, manifest, docs)
    if bank:
        policies = {"paired_operative": (INITIAL, SIZE), "amendment_purpose": (PURPOSE_PLAN, SIZE),
                    "paired_difference": (DIFF_PLAN, SIZE),
                    "wide_pair": ((View("earlier", "operative"), View("amendment", "purpose")), 6100)}
        for name, trained in patch["attempts"].items():
            policies[name] = decode_plan(trained["selected"]), SIZE
            if trained["proposed"]:
                policies[name + "_ungated"] = decode_plan(trained["proposed"]), SIZE
        for name, (plan, size) in policies.items():
            decisions[name] = rows_for(rows, manifest, docs, plan, bank, size=size)
    return {"scores": {k: score(rows, v, manifest["filings"]) for k, v in decisions.items()},
            "decisions": decisions}


def run(with_model=False, live=False, fit=False):
    manifest, docs = corpus()
    protocol = read(ROOT / "protocol.json")
    development = read(ROOT / "development.json")
    if {manifest["filings"][a]["cik"] for a in development} != set(protocol["development_ciks"]):
        raise ValueError("Development issuer split mismatch")
    bank = None
    if with_model or live:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        bank = FlashBank(Campus(FLASH) if live else None, cache_path=RESPONSES,
                         label="notice_scope_evolution", ordinary_limit=220)
    if fit:
        if bank is None:
            raise ValueError("Fitting requires a response bank")
        rule = freeze_rules(bank, manifest, docs, development)
        print("Frozen development policies", {k: v["development"] for k, v in rule["attempts"].items()}, flush=True)
        return rule
    patch = read(PATCH) if bank else {}
    if bank and (patch["protocol_sha256"] != sha256((ROOT / "protocol.json").read_bytes()).hexdigest()
                 or patch["development_sha256"] != sha256((ROOT / "development.json").read_bytes()).hexdigest()):
        raise ValueError("The frozen training protocol changed")
    audit = read(ROOT / "holdout.json")
    population = {a for s in manifest["searches"] for a in s["primary"]}
    if set(audit) != population - development.keys() or any(
        manifest["filings"][a]["cik"] in protocol["development_ciks"] for a in audit
    ):
        raise ValueError("Incomplete or leaking held-out amendment collection")
    heldout = {a: c for a, c in audit.items() if c["label"] in ("keep", "refresh")}
    output = {
        "population": len(population), "development": sorted(development),
        "excluded": {a: v for a, v in audit.items() if a not in heldout},
        "manifest_sha256": sha256((ROOT / "manifest.json").read_bytes()).hexdigest(),
        "patch_sha256": sha256(PATCH.read_bytes()).hexdigest() if bank else None,
        "holdout": eval_split(heldout, manifest, docs, patch, bank),
    }
    save(OUT, output)
    print(json.dumps(output["holdout"]["scores"], sort_keys=True), flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--with-model", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    run(with_model=args.with_model, live=args.live_campus, fit=args.fit)
