"""Test if an editor substitutes new state observations after endpoint conversion disappears."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import quantlib_calendar_data as files
import timezone_observer as tz
from native_route_bench import OUT as RESULTS
from notice_scope_evolution import decode

PROTOCOL = tz.ROOT / "capability_protocol.json"
FROZEN = RESULTS / "timezone_capability_policies.json"
RESPONSES = RESULTS / "timezone_capability_responses.jsonl"
HIDDEN = {"timestamp", "isoformat", "replace", "utctimetuple", "timetz", "timetuple"}


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1024) if live else None,
        cache_path=RESPONSES,
        label="timezone_capability_repair",
        ordinary_limit=1024,
    )
    parent = files.load(tz.FROZEN)["policies"]["interface"]["sql"]
    available = {k: v for k, v in tz.catalog().items() if k not in HIDDEN}
    sample = {k: v["example"] for k, v in available.items()}
    description = (
        "Produce SQLite SELECT for a persistent cache fingerprint on a new financial operations adapter. "
        "Two local office datetimes have fixed local wall values, identifiers and fold across releases. "
        "The required output is elapsed seconds between the two UTC instants for :contract='elapsed', "
        "and both ordered UTC instants for :contract='endpoints'. The SELECT executes on each release; "
        "its 1 to 4 scalar fields must compare equal exactly when the requested output is unchanged. "
        "read('left',name) and read('right',name) are the only inputs. Use only public methods in the supplied "
        "catalog. Timedeltas are encoded in seconds. Output JSON with one sql string. Minimize missed changes, "
        "false refreshes and reads.\nCatalog:\n" + json.dumps(available)
    )

    def edit(arm):
        reader = tz.Reader()
        reader.allowed = frozenset(available)
        try:
            prompt = description
            if arm != "fresh":
                errors = [
                    reader.observe(parent, sample, sample, c)[2] for c in tz.CONTRACTS
                ]
                prompt += (
                    "\nYour previously deployed rule and its adapter errors:\n"
                    + parent
                    + "\n"
                    + json.dumps(errors)
                )
            if arm == "edit_with_example":
                prompt += "\nNative development contrast:\n" + json.dumps(tz.example())
            attempts = []
            for retry in range(2):
                response = bank.get(prompt)
                sql = decode(response).get("sql")
                errors = [
                    reader.observe(sql, sample, sample, c)[2] for c in tz.CONTRACTS
                ]
                attempts.append(
                    {
                        "key": response["key"],
                        "usage": response["usage"],
                        "errors": errors,
                    }
                )
                if not any(errors):
                    break
                if not retry:
                    prompt += (
                        "\nPrior output and errors:\n"
                        + str(response["text"])
                        + "\n"
                        + json.dumps(errors)
                    )
            return arm, {"sql": sql if not any(errors) else None, "attempts": attempts}
        finally:
            reader.close()

    with ThreadPoolExecutor(max_workers=3) as pool:
        arms = dict(pool.map(edit, ("fresh", "edit", "edit_with_example")))
    files.save(
        FROZEN,
        {
            "policies": arms,
            "permitted": sorted(available),
            "protocol_sha256": files.sha(PROTOCOL.read_bytes()),
            "parent_sha256": files.sha(tz.FROZEN.read_bytes()),
        },
    )
    print(
        "Frozen revised datetime programs",
        {k: v["sql"] is not None for k, v in arms.items()},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-campus", action="store_true")
    freeze(parser.parse_args().live_campus)
