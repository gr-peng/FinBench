"""Score black-box diagnosis of a setting whose public getter can agree with the wrong write."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import talib_state_replay as native
from campus_api import Campus, FLASH
from native_route_bench import OUT as RESULTS
from scope_evidence_discovery import decode_payload
from scope_experiment import FlashBank

OUT = RESULTS / "talib_state_agent.json"
ARCHIVE = RESULTS / "talib_state_responses.jsonl"
METHODS = (
    "getter_only",
    "active_support",
    "active_factored",
    "active_directed",
    "assigned_support",
    "assigned_latest",
    "assigned_factored",
    "assigned_directed",
)
BUDGET = 2


def visible(components, view):
    if view == "latest":
        return [
            None if part["latest"] is None else round(part["latest"], 7)
            for part in components
        ]
    return [{"first": part["first"], "count": part["count"]} for part in components]


def compare(session, action, view):
    setter, target = action
    return {
        "setter_in_prefix": setter,
        "target_unchanged": target,
        "fresh": visible(session["cold"][target], view),
        "after_setter": visible(session["public"][setter]["results"][target], view),
        "view": view,
    }


def prompt(state, choose, field=None):
    role = (
        "You maintain a Python client of a financial indicator library. A named warm-up "
        "setter is supposed to drop early outputs of that named indicator and may affect "
        "indicators built on it. It should not be routed to a different independent "
        "native setting. The displayed getter is the public wrapper's readback. "
        "A replay computes the same indicator on the same prices when fresh, and "
        "after a specified Python setter writes the stated amount. In the support view, "
        "first is the zero-based first finite bar and count is the number of finite bars. "
        "In the latest view, you see only the last finite value. "
    )
    if choose:
        role += (
            'Return exactly {"probe":{"setter":"name","target":"name"}} with one allowed '
            "setter and one allowed target. Look for a pair that helps distinguish a "
            "misdirected setting from a setting that worked. Do not repeat seen probes. "
        )
    elif field == "lands_on":
        role += (
            "Answer only the forward question. Start at the requested_setting in the "
            "setter_in_prefix column of the replay evidence. Follow the affected "
            "target_unchanged where the first finite bar moved by the configured amount. "
            'Return {"lands_on":"target name or null"} using null when unresolved. '
        )
    elif field == "replacement":
        role += (
            "Answer only the inverse question. Find the replay that reads requested_setting "
            "as target_unchanged and has a positive shift in its first finite bar by the "
            "configured amount. Copy that row's setter_in_prefix as the replacement. "
            'Return {"replacement":"setter name or null"} using null when unresolved. '
        )
    elif field == "directed":
        role += (
            "For the forward question, start at the requested_setting in the "
            "setter_in_prefix column of the replay evidence. Follow the affected "
            "target_unchanged where the first finite bar moved by the configured amount. "
            "For the inverse question, find the replay that reads requested_setting "
            "as target_unchanged and has a positive shift in its first finite bar by the "
            "configured amount. Copy that row's setter_in_prefix as the replacement. "
            'Return {"lands_on":"target name or null","replacement":"setter name or null"} '
            "using null for any unresolved field. "
        )
    else:
        role += (
            'Return exactly {"lands_on":"native setting or null",'
            '"replacement":"Python setter name or null"}. "lands_on" refers to the '
            "original configured setter. The replacement must set the originally "
            "requested native setting. The original setter is an acceptable replacement "
            "if supported by the evidence. Use null for unresolved fields. "
        )
    return role + "\n" + json.dumps(state, sort_keys=True)


def answer(bank, state, choose, billing, field=None):
    response = bank.get(prompt(state, choose, field))
    billing.append(response["billing_id"])
    return decode_payload(response["text"])


def usable(proposal, session, seen):
    if not isinstance(proposal, dict):
        return None
    setter, target = proposal.get("setter"), proposal.get("target")
    if not isinstance(setter, str) or not isinstance(target, str):
        return None
    action = setter, target
    if setter in session["public"] and target in session["cold"] and action not in seen:
        return action
    return None


def episode(bank, session, requested, method):
    amount = native.CALIBRATION_AMOUNT
    receipt = session["public"][requested]
    expected = next(iter(receipt["state"]), None)
    fix = session["action_for"][requested]
    state = {
        "requested_setting": requested,
        "amount": amount,
        "public_getter": receipt["getter"],
        "available_setters": sorted(session["public"]),
        "available_targets": sorted(session["cold"]),
        "observations": [],
    }
    billing, decisions, seen = [], [], set()
    view = "latest" if method == "assigned_latest" else "support"
    if method.startswith("active"):
        for attempt in range(BUDGET):
            choice = answer(
                bank, state | {"remaining_replays": BUDGET - attempt}, True, billing
            )
            proposal = usable(choice.get("probe"), session, seen)
            decisions.append({"accepted": proposal is not None, "submission": choice})
            if proposal:
                seen.add(proposal)
                state["observations"].append(compare(session, proposal, view))
    elif method.startswith("assigned"):
        # The scorer selects an actual affected target and a known working write.
        for proposal in dict.fromkeys(((requested, expected), (fix, requested))):
            seen.add(proposal)
            state["observations"].append(compare(session, proposal, view))
    if method.endswith("factored"):
        result = {
            field: answer(bank, state, False, billing, field).get(field)
            for field in ("lands_on", "replacement")
        }
    else:
        result = answer(
            bank,
            state,
            False,
            billing,
            "directed" if method.endswith("directed") else None,
        )
    corrected = result.get("replacement")
    replacement = (
        session["public"].get(corrected, {}) if isinstance(corrected, str) else {}
    )
    physical_ok = result.get("lands_on") == expected
    write_ok = replacement.get("state") == {requested: amount}
    witnessed = any(
        item["setter_in_prefix"] == requested
        and item["target_unchanged"] == expected
        and item["fresh"] != item["after_setter"]
        for item in state["observations"]
    )
    return {
        "method": method,
        "requested": requested,
        "actual_setting": expected,
        "expected_replacement": fix,
        "public": state,
        "changed_destination_witness": witnessed,
        "decisions": decisions,
        "proposal": result,
        "physical_correct": physical_ok,
        "replacement_correct": write_ok,
        "billing": billing,
    }


def run(live=False):
    reports = json.loads(native.OUT.read_text())
    bank = FlashBank(
        Campus(FLASH) if live else None,
        cache_path=ARCHIVE,
        label="talib_state_binding",
        ordinary_limit=220,
    )
    requests = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for version, report in reports.items():
            for instrument, session in report["training"].items():
                for name in native.DIAGNOSIS_SETTINGS:
                    for method in METHODS:
                        future = pool.submit(episode, bank, session, name, method)
                        requests.append((version, instrument, future))
    tracks = []
    summary = {}
    for version, instrument, task in requests:
        outcome = task.result()
        asked = outcome["requested"]
        replacements = reports[version]["candidate_replacements"][asked]
        raw = replacements[asked]
        proposed = outcome["proposal"].get("replacement")
        direct = replacements.get(proposed, raw) if isinstance(proposed, str) else raw
        fenced = direct if outcome["replacement_correct"] else raw
        holdout = {"raw": raw, "direct": direct, "validated": fenced}
        outcome["deployment"] = holdout
        tracks.append({"version": version, "instrument": instrument, **outcome})
        key = "/".join((version, outcome["requested"], outcome["method"]))
        summary.setdefault(key, Counter()).update(
            tracks=1,
            diagnostic_calls=len(outcome["public"]["observations"]),
            witnessed=outcome["changed_destination_witness"],
            physical_correct=outcome["physical_correct"],
            replacement_correct=outcome["replacement_correct"],
            heldout_cases=raw["cases"],
            raw_release_correct=raw["correct"],
            model_release_correct=direct["correct"],
            verified_release_correct=fenced["correct"],
        )
    document = {
        "model": FLASH,
        "unique_responses": len({n for t in tracks for n in t["billing"]}),
        "summary": summary,
        "tracks": tracks,
    }
    OUT.write_text(json.dumps(document, sort_keys=True, indent=2) + "\n")
    print(f"{len(tracks)} archived setter diagnosis tracks", flush=True)
    return document


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    run(live=args.live)
