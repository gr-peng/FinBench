"""Create persistent harness artifacts. Scoring is a separate offline entry point."""

import argparse
import json

from benchmark import ROOT, episodes, load_records
from editors import LLMS, RULES, Responses, choose
from campus_api import MODEL, RATES, Campus
from harness import commit


def run(mode, n, model=MODEL):
    eps = episodes(load_records(), n)
    bank = None
    if mode == "live":
        bank = Responses(Campus(model), model)
    elif mode == "replay":
        bank = Responses(None, model)
    policies = RULES if mode == "rules" else LLMS
    for name in policies:
        label = name if mode == "rules" or model == MODEL else model + "_" + name
        output = ROOT / "results" / f"artifacts_{label}.jsonl"
        partial = output.with_suffix(".partial")
        with partial.open("w") as f:
            for i, ep in enumerate(eps, 1):
                choice = choose(ep, name, bank)
                artifact = commit(ep["rec"], ep["arm"], choice["edit"], choice["reads"])
                f.write(
                    json.dumps(
                        {"episode": ep["id"], "policy": label, **choice, "artifact": artifact},
                        sort_keys=True,
                    )
                    + "\n"
                )
                if i % 12 == 0 and mode == "live":
                    f.flush()
                    print(name, i, "/", len(eps), flush=True)
        partial.replace(output)
        print(name, len(eps), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("rules", "live", "replay"))
    p.add_argument("--per-family", type=int, default=8)
    p.add_argument("--model", choices=tuple(RATES), default=MODEL)
    args = p.parse_args()
    run(args.mode, args.per_family, args.model)
