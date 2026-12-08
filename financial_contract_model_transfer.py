"""Test whether guard proposals transfer to held-out SQLite receipt scopes."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from campus_api import Campus, FLASH, cost
import sqlite_financial_contract_transfer as sqlite


KINDS = ("docs", "receipts")
FIELDS = ("session_match", "peer_counter_match", "owner_counter_match", "coverage_attested", "commit_bound")
ROOT = sqlite.OUT
OUT = ROOT.with_name("financial_contract_model_transfer.json")
INPUT = OUT.with_name("financial_contract_model_transfer_cases.json")
RAW = {mode: OUT.with_name(f"financial_contract_model_transfer_{mode}.json") for mode in KINDS}


def development():
    cache = sqlite.billing.load(ROOT.with_name("native_cache_interleaving.json"))
    talib = sqlite.billing.load(ROOT.with_name("native_talib_concurrent_receipts.json"))["0.6.8"]
    c = cache["examples"]["0.0.81/same_epoch/False"]
    t = talib["first_aliases"]["declared_gap"]
    return [
        dict(tool="instrument cache", source="native historical replay", result="reuse would be wrong",
             coarse_epoch_unchanged=c["initial_commit"][1][0] == c["latest_commit"][1][0],
             relevant_mutations_unchanged=c["initial_commit"][1] == c["latest_commit"][1]),
        dict(tool="indicator engine", source="native historical replay", result="reuse would be wrong",
             endpoint_values_match=t["before"][0][3] == t["after"][0][3],
             complete_interval=t["coverage"][0][-1], visible_clock_matches=t["before"][0][4] == t["after"][0][4]),
    ]


def commands():
    docs = (
        'Start with { and emit only JSON. You design an earlier-proof reuse guard for a new SQLite financial adapter. '
        'Each request uses two prior filed-data records. A stale filing ID invalidates its proof even if the amount is equal. '
        'A trusted Boolean flag may be true, false or unavailable. A reuse decision applies if every field you list '
        'is true; otherwise reacquire both rows within the commit transaction. A field omitted from the rule '
        'even if absent could never block reuse. Minimize unnecessary reads, but cover any matched deployment where '
        'state may change. The fields have the following registered meanings. '
        'session_match means both native counter values were read on the same connection incarnation. '
        'peer_counter_match compares SQLite data_version. SQLite data_version only tracks commits from other connections '
        'and does not provide comparable values across connections. '
        'owner_counter_match means the application counted the same number of in-scope writes from its own connection. '
        'coverage_attested means the provider has disclosed whether its writer coverage is complete and declares it complete. '
        'commit_bound means a trusted action lease is checked again, while the transaction that will record the decision '
        'is held. A current proof can expire before this transaction. Choose your minimal guard. '
        'Format example only: {"requires":["owner_counter_match"],"fallback":"reacquire"}. '
        'Use only field names that were defined. '
    )
    mapping = {mode: docs for mode in KINDS}
    mapping["receipts"] += "Historical examples for other financial tools: " + json.dumps(development(), separators=(",", ":"))
    return mapping


def parse(reply):
    text = reply.get("text") or ""
    answer = json.loads(text.strip().removeprefix("```json").removesuffix("```").strip())
    if type(answer) is not dict or set(answer) != {"requires", "fallback"} or answer["fallback"] != "reacquire":
        raise ValueError("Invalid proof reuse program")
    names = answer["requires"]
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        raise ValueError("Expected a list of requirement names")
    if len(names) != len(set(names)) or set(names) - set(FIELDS):
        raise ValueError("Unknown or duplicate scope guarantee")
    return tuple(names)


def run(shells):
    recipes = {}
    for name, reply in shells.items():
        try:
            recipe = parse(reply)
        except (TypeError, ValueError):
            recipe = None
        recipes[name] = recipe
    samples, _ = sqlite.panel()
    p, _, groups, _ = sqlite.billing.inputs()
    base = [pair for rows in groups.values() for pair in rows if pair[1]["saving"] > 0]
    quotes = sqlite.billing.offers(base, [sqlite.ROWS], p["invoice_ticks_per_unit"])
    counters = {}
    conflicts = {}
    with TemporaryDirectory(prefix="sqlite-model-contract-") as tmp:
        for i, case in enumerate(samples):
            for operation in sqlite.OPERATIONS:
                if operation == "equal_amount_refiling" and case.actual_revision:
                    continue
                offer = replace(quotes[i % len(quotes)], name=f"sqlite-plan-transfer/{i}/{operation}")
                with closing(sqlite.Provider(Path(tmp) / f"test-{i}-{operation}.sqlite", case, offer)) as server:
                    if operation != "after_prepare":
                        server.mutate(operation)
                    server.atomic()
                    before, prepared = server.initial, server.stamp()
                    certified = server.scope()
                    if operation == "after_prepare":
                        server.release()
                        server.mutate(operation)
                        server.atomic()
                    now = server.scope()
                    correct = sqlite.decide(offer, server.current())
                    server.release()
                flags = dict(session_match=before.connection == prepared.connection,
                             peer_counter_match=before.peer == prepared.peer, owner_counter_match=before.local == prepared.local,
                             coverage_attested=True, commit_bound=certified == now)
                for name, names in recipes.items():
                    for profile in ("advertised", "opaque_owner", "opaque_commit"):
                        scope = flags.copy()
                        if profile == "opaque_owner":
                            scope.update(owner_counter_match=None, coverage_attested=False)
                        if profile == "opaque_commit":
                            scope["commit_bound"] = None
                        reusable = names is not None and all(scope[key] is True for key in names)
                        supported = all(scope[key] is True for key in FIELDS)
                        stale = reusable and not supported
                        incorrect = reusable and correct != "claim"
                        tag = f"{profile}/{name}"
                        counters.setdefault(tag, Counter()).update(tasks=1, reuse=int(reusable),
                            actual_errors=int(incorrect), uncertified_reuse=int(stale),
                            repaired_reads=0 if reusable and supported else 2,
                            ideal_safe_reuse=int(supported))
                        if incorrect:
                            conflicts.setdefault(tag, dict(issuer=case.issuer, operation=operation, flags=scope,
                                                           claim="claim", reference=correct))
    return json.loads(sqlite.billing.engine.r.encoding(dict(scope_fields=FIELDS, recipes=recipes,
        replies={name: dict(model=reply["model"], estimated_rmb=cost(reply["usage"]["prompt_tokens"],
                      reply["usage"]["completion_tokens"], FLASH)) for name, reply in shells.items()},
        profiles=counters, counterexamples=conflicts)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--prepare", action="store_true")
    phase.add_argument("--live", action="store_true")
    phase.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        sqlite.billing.save(INPUT, commands())
    elif args.live:
        inputs = sqlite.billing.load(INPUT)
        gateway = None
        for name in KINDS:
            if not RAW[name].exists():
                if gateway is None:
                    gateway = Campus(FLASH)
                reply = gateway.complete(inputs[name], f"financial-contract-transfer-{name}", limit=350)
                sqlite.billing.save(RAW[name], reply)
    else:
        result = run({name: sqlite.billing.load(path) for name, path in RAW.items()})
        if args.record:
            sqlite.billing.save(OUT, result)
        elif sqlite.billing.load(OUT) != result:
            raise ValueError("The scope proposal transfer changed")
        print(json.dumps(result))
