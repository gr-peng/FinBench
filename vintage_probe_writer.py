"""Freeze maintenance-agent edits for caller-dependent archive inspection."""

import argparse
from pathlib import Path

from market_tick_policy import generate
import quantlib_calendar_data as files

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "data/market_receipts/vintage_probe_protocol.json"
OUT = ROOT / "native_route_results"
CACHE = OUT / "vintage_probe_flash.jsonl"
FROZEN = OUT / "vintage_probe_programs.json"
ARMS = ("docs", "incident", "caller", "both")
FIELDS = ("kind", "q", "g", "eq", "right", "diff", "lo", "hi", "n", "paid", "fee", "known", "different")
PARENT = "CASE WHEN :eq=1 THEN CASE WHEN :kind=0 THEN 0 ELSE 300 END ELSE 200 END"
INTERFACE = (
    'Return only JSON {"action":"one SQLite scalar expression"}. The same expression executes repeatedly and on all callers. '
    'A sequence of published financial levels has offsets 0 through :g (1,2,4,8). You have a valid cached last-change vintage at or before offset 0. '
    'A change occurs at t when the levels at t-1 and t differ. The exact caller (:kind=0, :q=0) asks for the last change up to g. '
    'The alert caller (:kind=1) asks whether that last change is at or after inclusive cutoff :q (1 through g). '
    'Two free endpoints reveal :eq, 1 if equal. Each not-yet-read interior position costs 1 to compare to the terminal level. '
    'A full archive answer costs :fee (2,4,20) in addition to any :paid cell reads this request. Correct answers with sufficient evidence take priority, then minimize total cost. '
    'Return action 1 through g-1 to read that exact unseen interior offset. Return action 200 to purchase a final full answer. '
    'For an exact caller emit 0 for the cached clock or 100+t for a new clock at offset t. For an alert emit 300 for false or 301 for true. '
    'Other or repeated actions trigger a paid full fallback. Initially only both endpoints are observed. :right is the left edge of the contiguous, already observed suffix equal to the terminal level. '
    ':diff is the largest observed offset different from the terminal level, or -1. :lo and :hi are the smallest and largest unread interior offsets '
    'in the caller range (all interior for exact, offsets at least q-1 for alert), or 0 if none. :n counts those unread offsets. '
    ':known and :different are bit masks over offsets, marking observations and observed differences from the terminal level. '
    'Use these named parameters, integer literals, comparisons, arithmetic, bitwise operators, CASE, AND, OR, MIN, MAX. '
    'The current deployed action is ' + PARENT + '.'
)
BRIEFS = (
    "Repair the persistent evidence-acquisition routine of a financial agent. ",
    "Edit the shared harness program that purchases historical observations for later financial tasks. ",
)
INCIDENT = (
    " A real past incident: in Philadelphia CPI for March 2000 the published levels at offsets 0..4 were "
    "171.2,171.3,171.3,171.2,171.2. The deployed routine reused its old clock. The archived last change was at 3."
)
CALLER = (
    " Synthetic contract example: levels [7,8,8] give an alert since offset 1. The two endpoints alone already establish that alert. "
    "An exact caller seeing just those endpoints cannot distinguish that history from [7,7,8]."
)


def prompt(variant, arm):
    return (BRIEFS[variant] + INTERFACE + (INCIDENT if arm in ("incident", "both") else "")
            + (CALLER if arm in ("caller", "both") else ""))


def freeze(live):
    proposals = generate(live, prompt, ARMS, CACHE, "vintage_probe_initial")
    result = dict(proposals=proposals, protocol_sha256=files.sha(PROTOCOL.read_bytes()))
    if FROZEN.exists() and files.load(FROZEN) != result:
        raise ValueError("Frozen archive-acquisition edits differ")
    files.save(FROZEN, result)
    print("Frozen archive-acquisition programs", len(proposals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-campus", action="store_true")
    freeze(parser.parse_args().live_campus)
