"""Freeze edits to a financial agent's rule-lookup policy before out-of-market replay."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import market_receipt_data as data
import quantlib_calendar_data as files
from notice_scope_evolution import decode

PROTOCOL = data.BASE / "bidirectional_tick_protocol.json"
RESPONSES = data.RESULTS / "market_tick_responses.jsonl"
FROZEN = data.RESULTS / "market_tick_programs.json"
PARENT = ":streak > 0 AND :streak % 15 = 0"
FIELDS = ("seen", "off_old", "on_coarse", "streak", "age")
ARMS = ("blind", "success", "failure", "both")
BRIEFS = (
    "Edit a persistent financial verifier. Its rule for deciding when to consult exchange metadata is live in future tasks.",
    "Maintain the source-purchasing program of a financial agent. One shared patch will run unchanged after deployment.",
)
INTERFACE = (
    ' Return only JSON {"lookup":"a SQLite scalar expression"}. Return integer 1 to buy the current official price tick for new orders, 0 to keep the installed tick. '
    "The installed tick is initially correct. During the episode it may grow tenfold, shrink tenfold or never change. The instant and direction are hidden. "
    "A lookup immediately installs the formal tick. Scoring stops purchasing after it detects a change, and an unchanged answer permits further purchases. "
    "Every minute you see the first execution price if a trade occurred. Existing orders can continue to execute under their old tick. "
    ":seen indicates any execution. :off_old indicates a seen price inconsistent with the installed tick. :on_coarse indicates a seen price divisible by ten times the installed tick. "
    ":streak counts consecutive minutes with :on_coarse=1 and resets to zero on any other minute. :age counts minutes since the last purchase including the current one. "
    "Your loss is the number of minutes operating with the wrong rule plus 15 per additional purchase. The same costs apply on days without a change. "
    "Use only these five parameters, integer constants, comparisons, arithmetic, CASE, AND, OR, MIN or MAX. The currently deployed predicate is "
)
CONTRACT = INTERFACE + PARENT + "."


def prompt(variant, arm):
    text = BRIEFS[variant] + CONTRACT
    if arm in ("success", "both"):
        text += (
            " A previous size-grid deployment considered only a change toward coarser legal quantities. "
            "The 15-consecutive-compatible heuristic bought one confirmation with 15 minutes of delay in three days. "
            "Periodic 15-minute polling used 115 purchases with 0 to 14 minutes of delay depending on offset. "
            "There was one transition in that history."
        )
    if arm in ("failure", "both"):
        text += (
            " A counterexample from a different task: the standing tick is 1, ordinary prices are 11, 13 and 17, "
            "then an execution arrives at 13.1. Keeping the existing routine for this trace can leave a verifier rejecting a now-admissible new order. "
            "An uninformative stream of old-compatible prices is also possible."
        )
    return text


def generate(live, prompt_for, arms, responses, label):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1800) if live else None,
        cache_path=responses,
        ordinary_limit=1800,
        label=label,
    )

    def ask(cell):
        reply = bank.get(prompt_for(*cell))
        return "/".join(map(str, cell)), dict(
            source=decode(reply),
            key=reply["key"],
            usage=reply["usage"],
            finish_reason=reply["finish_reason"],
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as workers:
        return dict(workers.map(ask, product(range(2), arms)))


def freeze(live=False):
    proposals = generate(live, prompt, ARMS, RESPONSES, "market_tick_policy")
    files.save(
        FROZEN,
        dict(proposals=proposals, protocol_sha256=files.sha(PROTOCOL.read_bytes())),
    )
    print("Frozen rule-lookup programs", len(proposals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-campus", action="store_true")
    freeze(parser.parse_args().live_campus)
