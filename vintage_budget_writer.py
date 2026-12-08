"""Freeze budget-switch predicates from the approved campus model."""

import argparse

import vintage_probe_writer as writers

PROTOCOL = writers.PROTOCOL.with_name("vintage_budget_learning_protocol.json")
CACHE = writers.OUT / "vintage_budget_flash.jsonl"
FROZEN = writers.OUT / "vintage_budget_programs.json"
ARMS = ("docs", "concentrated", "dispersed", "both")
FIELDS = ("spent", "next_cost", "price", "regions", "distinct", "span", "requests",
          "hits", "points", "transferred", "bad_checks")
INTERFACE = (
    'Return just {"buy":"a SQLite scalar expression returning 0 or 1"}. A financial archive service answers a stream of overlapping, '
    'possibly repeated queries over a newly published series. An ordinary policy takes one priced retrieval at a time, keeping all '
    'new cells, certified equal old cells and exact source answers it has already obtained. Or the harness can buy the full raw current '
    'archive once at :price and serve later requests from that cache. It can reconsider at each impending paid step. The horizon is unknown. '
    'Minimize total spending through any prefix; avoid large overspends versus the minimum of the same rent policy and buying immediately. '
    ':spent is the prior amount accumulated by the current rental path; :next_cost is the fee of its next step. :regions is how many distinct '
    'four-quarter regions all requests so far have touched. :distinct is how many individual quarters those requests have involved; :span '
    'is the distance between smallest and largest requested quarter inclusive. Those three numbers reflect requested keys, not hidden values. '
    ':requests counts query arrivals and :hits counts exact cached-result hits. :points counts cells purchased, :transferred counts old cells '
    'actually copied after certification, :bad_checks counts attempted region checks where at least one raw cell had changed. Use just those '
    'fields, comparisons, AND, OR, CASE, MIN or MAX, and integer arithmetic. The controller will always buy before spending :price or more '
    'on rental. A validation trial also restricts early buying to when :spent+:next_cost reaches at least half :price. Decide when a request '
    'pattern indicates an earlier switch inside that range is justified.'
)
BRIEFS = (
    "Repair the cost controller of an evolving financial agent. ",
    "Maintain a financial harness that must choose between using a shared evidence cache and downloading every value. ",
)
LOCAL = (
    " In one real June-to-September UK GDP replay the budget price was 64. After 16 recent concentrated requests, regional rent cost was "
    "2. When the same four queries repeated for 256 arrivals, it stayed 2. Repeated use alone did not raise rent."
)
WIDE = (
    " In the same GDP releases and price, a dispersed run over 16 requests already cost 166 under regional rent. The break-even controller "
    "paid 126 after some earlier rent was sunk; the snapshot on the first request would cost 64. The controller could observe the widening "
    "span of reference quarters and previously unseen regions, but was never told the request horizon."
)


def prompt(i, arm):
    return (BRIEFS[i] + INTERFACE + (LOCAL if arm in ("concentrated", "both") else "")
            + (WIDE if arm in ("dispersed", "both") else ""))


def freeze(live):
    proposals = writers.generate(live, prompt, ARMS, CACHE, "vintage_stream_budget")
    record = dict(policies=proposals, protocol_sha256=writers.files.sha(PROTOCOL.read_bytes()))
    if FROZEN.exists() and writers.files.load(FROZEN) != record:
        raise ValueError("Budget policy model replies changed")
    writers.files.save(FROZEN, record)
    print(f"Frozen {len(proposals)} budget predicates")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live-campus", action="store_true")
    freeze(p.parse_args().live_campus)
