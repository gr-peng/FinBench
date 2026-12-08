"""Hold the inferred mapping fixed while varying the SQL-writing context."""

import argparse
import concurrent.futures
import itertools
import json
import random
import statistics
from collections import defaultdict

from campus_api import FLASH, Campus
from editors import parse
from native_route_bench import OUT, World, build, evaluate
from native_route_experiment import render_sql
from scope_bench import save_jsonl
from scope_experiment import FlashBank


def frozen_mappings():
    worlds = {w.id: w for f in build("holdout", 12) for w in f.worlds()}
    # Anchor all four render conditions to the first experiment's actual inferred mapping.
    metadata = {
        r["key"]: r for r in map(json.loads, (OUT / "completions.jsonl").read_text().splitlines())
    }
    scenarios = []
    for row in map(
        json.loads, (OUT / "run.holdout.12.4.flash_factored.jsonl").read_text().splitlines()
    ):
        response = metadata[row["model_calls"][0]]
        try:
            mapping = parse(response["text"])["columns"]
            world = worlds[row["world"]]
            inferred = tuple(mapping[r] for r in world.fixture.routes)
            if set(mapping) != set(world.fixture.routes) or any(
                r not in world.fixture.options for r in inferred
            ):
                raise ValueError("Invalid route mapping")
        except (ValueError, TypeError, KeyError):
            continue
        scenarios.append((world, mapping, inferred, response["billing_id"]))
    return worlds, scenarios


def run(live=False, workers=1):
    worlds, scenarios = frozen_mappings()
    bank = FlashBank(
        Campus(FLASH) if live else None,
        cache_path=OUT / "completions_factorial.jsonl",
        label="native_route",
    )
    unique = {}
    for world, mapping, inferred, input_id in scenarios:
        for example, base in itertools.product((False, True), repeat=2):
            key = (tuple(sorted(mapping.items())), example, base)
            unique.setdefault(key, mapping)

    def synthesize(item):
        key, mapping = item
        _, example, base = key
        return key, render_sql(
            bank, mapping, include_form_example=example, include_deployed_example=base
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        sqls = dict(pool.map(synthesize, unique.items()))
    rows = []
    for world, mapping, inferred, input_id in scenarios:
        for example, base in itertools.product((False, True), repeat=2):
            sql, key, error = sqls[(tuple(sorted(mapping.items())), example, base)]
            output = evaluate(world, sql)
            fidelity = evaluate(World(world.fixture, inferred), sql)
            rows.append(
                {
                    "world": world.id,
                    "fixture": world.fixture.id,
                    "include_form_example": example,
                    "include_deployed_query": base,
                    "inferred_mapping": mapping,
                    "mapping_billing_id": input_id,
                    "render_billing_id": bank.entries[key]["billing_id"],
                    "mapping_correct": world.hypothesis == inferred,
                    "mapping_fidelity": fidelity["exact"],
                    "parse_error": error,
                    "sql": sql,
                    **output,
                }
            )
    save_jsonl(OUT / "render_factorial.jsonl", rows)
    summary = {}
    for example, base in itertools.product((False, True), repeat=2):
        selected = [
            r
            for r in rows
            if (r["include_form_example"], r["include_deployed_query"]) == (example, base)
        ]
        summary[f"form_example_{int(example)}_deployed_{int(base)}"] = {
            "worlds": len(selected),
            "mapping_correct": sum(r["mapping_correct"] for r in selected),
            "faithful_render": sum(r["mapping_fidelity"] for r in selected),
            "solved": sum(r["exact"] for r in selected),
            "overturned_correct_mapping": sum(
                r["mapping_correct"] and not r["mapping_fidelity"] for r in selected
            ),
            "failed_json": sum(r["parse_error"] is not None for r in selected),
        }
    # Effects use paired outcomes for the same world and mapping, clustered per source fixture.
    effects = defaultdict(dict)
    for r in rows:
        effects[(r["fixture"], r["world"])][
            (r["include_form_example"], r["include_deployed_query"])
        ] = r["mapping_fidelity"]
    by_fixture = defaultdict(list)
    for (fixture, _), condition in effects.items():
        by_fixture[fixture].append(
            (
                statistics.mean(
                    condition[(True, b)] - condition[(False, b)] for b in (False, True)
                ),
                statistics.mean(
                    condition[(a, True)] - condition[(a, False)] for a in (False, True)
                ),
                condition[(True,True)] - condition[(True,False)]
                - condition[(False,True)] + condition[(False,False)],
            )
        )
    deltas = [
        tuple(statistics.mean(x) for x in zip(*items, strict=True)) for items in by_fixture.values()
    ]
    rng=random.Random(7342)
    samples=tuple(tuple(rng.choices(deltas,k=len(deltas))) for _ in range(4000))
    estimates={}
    for i,key in enumerate(("form_example","deployed_example","interaction")):
        draws=sorted(statistics.mean(row[i] for row in group) for group in samples)
        estimates[key]={"delta":statistics.mean(row[i] for row in deltas),
                        "cluster_95":[draws[99],draws[3899]]}
    output = {
        "conditions": summary,
        "fixture_macro_effect_on_fidelity": {
            "form_example": statistics.mean(i[0] for i in deltas),
            "deployed_example": statistics.mean(i[1] for i in deltas),
        },
        "excluded_invalid_mapping": len(worlds) - len(scenarios),
        "paired_fidelity_effects":estimates,
    }
    (OUT / "render_factorial_summary.json").write_text(
        json.dumps(output, sort_keys=True, indent=2) + "\n"
    )
    print(json.dumps(output, indent=2), flush=True)


def controls(live=False,workers=1):
    worlds,scenarios=frozen_mappings()
    bank = FlashBank(Campus(FLASH) if live else None, cache_path=OUT/"completions_context.jsonl",
                     label="native_route")
    unique = {
        (tuple(sorted(mapping.items())), style): mapping
        for _,mapping,_,_ in scenarios for style in ("neutral","scoped")
    }
    def make(item):
        key,mapping=item
        style=key[1]
        return key,render_sql(bank,mapping,include_form_example=style=="scoped",
                              context_control=style)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        generated=dict(pool.map(make,unique.items()))
    rows=[]
    for world,mapping,inferred,anchor in scenarios:
        for style in ("neutral","scoped"):
            sql,key,error=generated[(tuple(sorted(mapping.items())),style)]
            entry=bank.entries[key]
            faithful=evaluate(World(world.fixture,inferred),sql)["exact"]
            rows.append({"world":world.id,"style":style,"input_billing_id":anchor,"render_id":entry["billing_id"],
                         "prompt_tokens":entry["usage"]["prompt_tokens"],"parse_error":error,
                         "faithful":faithful,"solved":evaluate(world,sql)["exact"],"sql":sql})
    save_jsonl(OUT/"render_context_trials.jsonl",rows)
    report={}
    for style in ("neutral","scoped"):
        population=[r for r in rows if r["style"]==style]
        report[style]={"worlds":len(population),"faithful":sum(r["faithful"] for r in population),
                       "solved":sum(r["solved"] for r in population),
                       "mean_prompt_tokens":statistics.mean(r["prompt_tokens"] for r in population)}
    (OUT/"render_context_summary.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--context-controls",action="store_true")
    args = parser.parse_args()
    action = controls if args.context_controls else run
    action(args.live, args.workers)
