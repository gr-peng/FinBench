"""SEC fiscal Q4 cases with a separately reported quarterly value as reference."""

import collections
import datetime as dt
import gzip
import json

from build_data import DATA, DEV_FIRMS, PROBE_FIRMS, RAW, key_for

TAGS = (
    "NetIncomeLoss",
    "OperatingIncomeLoss",
    "GrossProfit",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "CostOfRevenue",
    "CostOfGoodsAndServicesSold",
    "ResearchAndDevelopmentExpense",
    "SellingGeneralAndAdministrativeExpense",
    "IncomeTaxExpenseBenefit",
    "InterestExpense",
    "OperatingExpenses",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
)
D = dt.date.fromisoformat


def one_date(rows, latest=True):
    if not rows:
        return None
    date = (max if latest else min)(r["filed"] for r in rows)
    hits = [r for r in rows if r["filed"] == date]
    return hits[0] if len({r["value"] for r in hits}) == 1 else None


def build():
    cases = []
    audit = collections.Counter()
    for path in sorted(RAW.glob("*.json.gz")):
        firm = path.name.split(".")[0]
        filing = json.loads(gzip.decompress(path.read_bytes()))
        for tag in TAGS:
            rows = []
            for r in filing["facts"]["us-gaap"].get(tag, {}).get("units", {}).get("USD", []):
                if (
                    r.get("start")
                    and r["form"] in {"10-K", "10-Q", "10-K/A", "10-Q/A"}
                    and r["filed"] < "2025"
                ):
                    rows.append(
                        {
                            "start": r["start"],
                            "end": r["end"],
                            "filed": r["filed"],
                            "value": int(r["val"]),
                            "accession": r["accn"],
                            "form": r["form"],
                        }
                    )
            annuals = collections.defaultdict(list)
            for r in rows:
                if (
                    r["form"] == "10-K"
                    and 345 <= (D(r["end"]) - D(r["start"])).days <= 385
                    and 0 <= (D(r["filed"]) - D(r["end"])).days <= 160
                ):
                    annuals[r["start"], r["end"]].append(r)
            for (start, end), options in sorted(annuals.items()):
                annual = one_date(options, latest=False)
                if not annual:
                    continue
                cutoff = annual["filed"]
                if firm in DEV_FIRMS | PROBE_FIRMS and "2008" <= cutoff < "2017":
                    split = "development"
                elif firm not in DEV_FIRMS | PROBE_FIRMS and "2018" <= cutoff < "2025":
                    split = "holdout"
                else:
                    continue
                audit[split + "_annuals"] += 1
                interim = one_date(
                    [
                        r
                        for r in rows
                        if r["start"] == start
                        and r["filed"] <= cutoff
                        and 250 <= (D(r["end"]) - D(start)).days <= 290
                    ]
                )
                if not interim:
                    audit[split + "_missing_or_ambiguous_interim"] += 1
                    continue
                qstart = (D(interim["end"]) + dt.timedelta(days=1)).isoformat()
                direct = [r for r in rows if r["start"] == qstart and r["end"] == end]
                available = [r for r in direct if r["filed"] <= cutoff]
                target = one_date(available) if available else one_date(direct, latest=False)
                if not target:
                    audit[split + "_no_unambiguous_direct_reference"] += 1
                    continue
                reconstructed = annual["value"] - interim["value"]
                if not available and reconstructed != target["value"]:
                    audit[split + "_later_reference_disagrees"] += 1
                    continue
                # Keep realistic distractors from these actual reports, including later comparatives.
                local = [
                    r
                    for r in rows
                    if (D(end) - D(r["end"])).days in range(-395, 790)
                    and r["filed"] <= (D(cutoff) + dt.timedelta(days=790)).isoformat()
                ]
                cases.append(
                    {
                        "id": key_for(firm, tag, start, end),
                        "entity": firm,
                        "metric": tag,
                        "split": split,
                        "params": {
                            "fy_start": start,
                            "fy_end": end,
                            "q4_start": qstart,
                            "cutoff": cutoff,
                        },
                        "direct_at_cutoff": bool(available),
                        "identity_agrees": reconstructed == target["value"],
                        "reference": target,
                        "annual": annual,
                        "interim": interim,
                        "rows": local,
                    }
                )
    cases.sort(key=lambda x: x["id"])
    return cases, dict(audit)


def main():
    cases, audit = build()
    packed = "".join(json.dumps(c, sort_keys=True) + "\n" for c in cases).encode()
    (DATA / "q4_cases.jsonl.gz").write_bytes(gzip.compress(packed, mtime=0))
    (DATA / "q4_extraction.json").write_text(json.dumps(audit, sort_keys=True, indent=2) + "\n")
    print(dict(collections.Counter((r["split"], r["direct_at_cutoff"]) for r in cases)))
    print(audit)


if __name__ == "__main__":
    main()
