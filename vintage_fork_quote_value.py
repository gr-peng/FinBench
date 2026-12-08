"""Bound the value of a successor quote and grade a separately submitted paid policy."""

import argparse
from collections import Counter, defaultdict
from itertools import product

import vintage_fork_learning as learner
import vintage_fork_learning_experiment as first
import vintage_fork_quote as quote
import vintage_intervention_experiment as interventions
import vintage_intervention_philadelphia as philly
import vintage_staggered_experiment as market

files = market.files
OUT = market.cohort.writers.OUT / "vintage_fork_quote_value.json.gz"
SUMMARY = market.cohort.writers.OUT / "vintage_fork_quote_value_summary.json"
SEAL = market.cohort.writers.OUT / "vintage_fork_quote_value_sha256.json"


def public_fields():
    return files.load(first.PROTOCOL)["training"]["surfaces"]["late"]


def load_sources():
    registered = files.load(quote.PROTOCOL)["holdout"]["vintages"]
    previous = files.load(market.PROTOCOL)["vintages"]
    sets = {"prospective": (quote.MANIFEST, registered), "earlier_receiver": (first.MANIFEST, previous)}
    for partition, (path, dates) in sets.items():
        assets = files.load(path)["assets"]
        yield partition, {s: list(philly.editions(s, row, dates)) for s, row in assets.items()}


def registers():
    layout = files.load(market.PROTOCOL)["arrival"]
    operator = first.operator()
    for (partition, books), regime in product(load_sources(), ("ordinary", "limited_index")):
        for key, _, prefix, pair in quote.cases(books, layout, operator, regime):
            outcome = {str(offer): after - before for offer, (_, before, after) in pair.items()}
            if prefix is None and any(outcome.values()):
                raise ValueError("Identical execution cannot benefit from learning the next quote")
            yield f"{partition}/{regime}/{key}", {"context": prefix, "delta": outcome}


def value_bounds(deltas, fee):
    """Exact pairwise information value under a balanced assignment of hidden branches."""
    blind = min(0, sum(deltas))
    separate = sum(min(0, d) for d in deltas)
    return blind - separate, max(0, blind - separate - fee * len(deltas))


def evaluate():
    archive = dict(registers())
    booking = files.load(quote.FIT)["booking"]["tree"]
    outcomes, scores = {}, defaultdict(Counter)
    for key, record in archive.items():
        partition, regime, source, *_ = key.split("/")
        fork, deltas = record["context"], record["delta"]
        raw_value, priced_value = value_bounds(list(deltas.values()), quote.FEE)
        control = Counter()
        for offer, effect in deltas.items():
            if fork is None:
                continue
            take = learner.asks_at(booking, fork)
            choice = learner.act(booking, fork, lambda offer=offer: int(offer == "16"))
            if take:
                control["quotes"] += 1
                control["quotes_without_pair_value"] += int(raw_value == 0)
            control["book_savings"] -= choice * effect + int(take) * quote.FEE
        for group in ("all", source):
            bucket = scores[f"{partition}/{regime}/{group}"]
            bucket.update(pairs=1, forks=int(fork is not None), signed_disagreement=int(raw_value > 0),
                          quote_value=raw_value, maximum_costed_gain=priced_value,
                          oracle_incumbent=-sum(min(0, v) for v in deltas.values()),
                          oracle_same_prefix=-min(0, sum(deltas.values())),
                          costed_opportunities=int(priced_value > 0), **control)
        outcomes[key] = {**record, "gross_pair_value": raw_value, "net_pair_value_at_fee": priced_value}
    return {"matrix": dict(scores), "rows": outcomes}


def grade_submission(decide):
    """The callback receives branch details only through the charged booking operation."""
    groups = defaultdict(Counter)
    fields = public_fields()
    for key, item in files.load(OUT)["rows"].items():
        partition, regime, source, *_ = key.split("/")
        fork = item["context"]
        for offer, delta in item["delta"].items():
            booking = quote.QuoteDesk(int(offer))
            choice = decide({f: fork[f] for f in fields}, booking.buy) if fork is not None else 0
            invalid = type(choice) is not int or choice not in (0, 1)
            if invalid:
                choice = 0
            for band in ("all", source):
                expense = delta * choice + booking.paid
                groups[f"{partition}/{regime}/{band}"].update(
                    cases=1, forks=int(fork is not None), invalid=int(invalid), paid=booking.paid,
                    edits=int(choice == 1), savings=-expense,
                    regret=expense - min(0, delta), harm=int(expense > 0),
                )
    return {"totals": dict(groups)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    results = evaluate()
    files.save(OUT, results)
    files.save(SUMMARY, results["matrix"])
    home = market.cohort.writers.ROOT
    entries = (OUT, SUMMARY, quote.SEAL, first.SEAL, home / "vintage_fork_quote_value.py")
    signatures = {str(name.relative_to(home)): files.sha(name.read_bytes()) for name in entries}
    if args.record:
        interventions.scope.recorded(SEAL, signatures)
    elif files.load(SEAL) != signatures:
        raise ValueError("Paired quote valuation failed archive replay")
    print(f"Verified costed quote values on {len(results['rows'])} paired records", flush=True)
