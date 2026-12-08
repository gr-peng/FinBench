"""Freeze maintenance-agent dispatch edits for a chain of financial releases."""

import argparse

import vintage_probe_writer as files

PROTOCOL = files.PROTOCOL.with_name("vintage_lifecycle_protocol.json")
CACHE = files.OUT / "vintage_lifecycle_flash.jsonl"
FROZEN = files.OUT / "vintage_lifecycle_model.json"
ARMS = ("docs", "costly_future", "cheap_future", "both")
FIELDS = ("price", "block", "notice", "next_price", "retained", "available", "first_span",
          "first_overlap", "prior_requests", "prior_distinct", "prior_span")
BRIEFS = (
    "Edit the deployment policy of a persistent financial evidence service. ",
    "Maintain a financial agent that buys archival evidence for current and future releases. ",
)
INTERFACE = (
    'Return just {"action":"one SQLite scalar expression returning integer 0, 1, 2 or 3"}. At the start of each published archive edition, '
    'choose 0 for selective regional notices and point reads, 1 to pay for a complete old/current exact change list then do point reads, '
    '2 to buy all current raw values immediately, or 3 to start in mode 0 and buy the whole snapshot if the next payment would reach its price. '
    'Correctness is always guarded. Minimize total retrieval costs over a sequence of versions, including the price of information. Verified '
    'raw values acquired this round can save reads in later editions after separately paying for equality validation. Verifications return no '
    'replacement values. Prefetching this edition may pay off later, but horizons and future facts are not known. '
    ':price is the current full snapshot fee (0 if unavailable, with actions 2 and 3 then invalid). :block is the fee for a four-quarter '
    'equality notice. :notice is the fee for the complete changed-key list. A point read costs 4. :next_price is the announced next edition '
    'snapshot fee (0 if that tool will be unavailable, -1 when unknown); it may turn out inaccurate. :retained counts raw cells acquired in '
    'the preceding edition. :available counts keys in the new edition. :first_span is the length of the current first request. :first_overlap '
    'counts its keys in the previous raw cache, whose equality has not yet been validated. :prior_requests, :prior_distinct, :prior_span '
    'give the prior completed phase query count, number of distinct keys queried and distance in quarters from first to last requested key. '
    'They are zero before the first phase. There is no request horizon or future demand information. Use only the listed named parameters, '
    'comparisons, CASE, AND, OR, MIN, MAX and integer arithmetic.'
)
EXPENSIVE = (
    ' A development investment replay with a next snapshot fee of 64: using narrow reads on the current version cost 48 and left 11 cached '
    'values; then buying the next snapshot cost 64. Buying now cost 64 and left 116 values. The next edition could use a change index at cost 8, '
    'so total spending across both fell from 112 to 72. Which calls actually arrive is unknown before the decision.'
)
CHEAP = (
    ' With the same first-phase calls, if the next snapshot were available for 16 and there were no call for extended proof, the first '
    '48-unit plan would cost at most 64 across both versions. Buying the present snapshot for 64 would leave no positive budget to cover '
    'the next operation within that amount. The current snapshot is not necessarily an investment that pays in every rollout.'
)


def prompt(i, arm):
    return (BRIEFS[i] + INTERFACE + (EXPENSIVE if arm in ("costly_future", "both") else "")
            + (CHEAP if arm in ("cheap_future", "both") else ""))


def freeze(live):
    proposals = files.generate(live, prompt, ARMS, CACHE, "vintage_lifecycle")
    payload = dict(proposals=proposals, protocol_sha256=files.files.sha(PROTOCOL.read_bytes()))
    if FROZEN.exists() and files.files.load(FROZEN) != payload:
        raise ValueError("Frozen lifecycle adapters differ")
    files.files.save(FROZEN, payload)
    print(f"Frozen {len(proposals)} lifecycle policies")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live-campus", action="store_true")
    freeze(p.parse_args().live_campus)
