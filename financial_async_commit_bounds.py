"""Compute paired observation lower bounds from the frozen async replay."""

import json
from fractions import Fraction

from financial_async_commit_experiment import TRACES
from sqlite_financial_contract_transfer import billing

OUT = TRACES.with_name("financial_async_commit_bounds.json")
PAIR = ("unchanged", "change_after_last_poll")
OBSERVED = ("enqueue", "last_poll", "proposed", "prefix")


def bounds(rows):
    paired = {}
    for row in rows:
        if row["scenario"] in PAIR:
            identity = row["issuer"], tuple(row["period"])
            paired.setdefault(identity, {})[row["scenario"]] = row
    by_quote = []
    for group in paired.values():
        unchanged, revised = (group[scenario] for scenario in PAIR)
        before, after = (row["policies"]["enqueue_snapshot"] for row in (unchanged, revised))
        assert tuple(before[key] for key in OBSERVED) == tuple(after[key] for key in OBSERVED)
        assert before["reference"] == "claim" and after["reference"] == "skip"
        assert unchanged["quote"] == revised["quote"]
        price = unchanged["quote"]
        savings, fee = price["skip"] - price["claim"], price["failure_fee"]
        assert savings > 0 and fee > 0
        stochastic = Fraction(savings * fee, savings + fee)
        by_quote.append({"issuer": unchanged["issuer"], "period": unchanged["period"], "savings": savings, "fee": fee,
                             "deterministic_minimax": min(savings, fee), "stochastic_minimax": str(stochastic),
                             "optimal_claim_probability": str(Fraction(savings, savings + fee))})
    deterministic = sum(row["deterministic_minimax"] for row in by_quote)
    stochastic = sum(Fraction(row["stochastic_minimax"]) for row in by_quote)
    return {"pairs": len(by_quote), "deterministic_sum": deterministic, "stochastic_sum": str(stochastic),
                "stochastic_sum_decimal": round(float(stochastic), 6), "rows": by_quote}


if __name__ == "__main__":
    data = bounds(billing.load(TRACES))
    billing.save(OUT, data)
    print(json.dumps({key: value for key, value in data.items() if key != "rows"}))
