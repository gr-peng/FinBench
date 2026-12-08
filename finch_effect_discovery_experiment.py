"""Measure counterexample-guided transfer of spreadsheet evidence contracts."""

import argparse
import json
from pathlib import Path

from campus_api import Campus, FLASH, cost
import finch_effect_rules as rules
import finch_release_experiment as study

DATA = study.assets.DATA
BLOB = study.RESULTS / "finch_effect_provider_observations.json"
PROTOCOL = DATA / "finch_effect_discovery_protocol.json"
PROMPT = study.RESULTS / "finch_effect_model_prompt.json"
REPLY = study.RESULTS / "finch_effect_model_reply.json"
BLIND_PROMPT = study.RESULTS / "finch_effect_blind_prompt.json"
BLIND_REPLY = study.RESULTS / "finch_effect_blind_reply.json"
REPORT = study.RESULTS / "finch_effect_discovery_summary.json"
TRACES = study.RESULTS / "finch_effect_discovery_traces.json"
SEAL = study.RESULTS / "finch_effect_discovery_sha256.json"
PILOT = study.ROOT / "finch_effect_engine_runner.py"


def load(path):
    return json.loads(path.read_text())


def data():
    protocol, source = load(PROTOCOL), load(BLOB)
    rows = source["rows"]
    groups = [[r for r in rows if r["case"] in protocol[key]] for key in ("development_cases", "holdout_cases")]
    if set(protocol["development_cases"]) & set(protocol["holdout_cases"]):
        raise ValueError("The registered development and holdout identities overlap")
    for group, split in zip(groups, ("development_cases", "holdout_cases"), strict=True):
        expected = {(case, name) for case in protocol[split] for name in protocol["variants"]}
        if len(group) != len(expected) or {(x["case"], x["name"]) for x in group} != expected:
            raise ValueError("The registered intervention design is incomplete")
    return protocol, source["versions"], *groups


def prepare():
    protocol, versions, development, _ = data()
    baseline = [row for row in development if row["name"] in ("base", "correlated")]
    descriptions = dict(filename='CELL("filename",sheet!ref), returned as normalized filepath object',
                        row_here="ROW()", column_here="COLUMN()", row_ref="ROW(sheet!ref)",
                        column_ref="COLUMN(sheet!ref)", sheet_here="SHEET()", reference_value="sheet!ref")
    prompt = (
        'Start with "{". Return only a JSON object whose keys are the seven formula-family names. '
        'Each family maps to an object with two arrays: "keys" (the smallest public context components '
        'required to reuse a successful answer safely) and "providers" (provider IDs that can actually '
        'produce a successful answer for this family). The same formula family can be moved around; '
        'query_row is its anchor row before its fixed family-specific offset. Witnesses are often confounded. '
        'The returned filename object omits a constant temporary root but preserves all logical components. '
        'A fresh engine error needs its own fallback and must not be reused as a successful answer. '
        'Provider IDs are calc and hyperformula. You may only name components in the given list. '
        'Infer dependencies for new cases and provider-safe reuse. '
        'Formula descriptions: ' + json.dumps(descriptions, sort_keys=True) +
        '. Public components: ' + json.dumps(protocol["public_components"]) +
        '. Historical counterexample traces only: ' + json.dumps(baseline, sort_keys=True)
    )
    study.save(PROMPT, dict(prompt=prompt, historical_ids=[x["id"] for x in baseline], engines=versions))


def obfuscate(value):
    if rules.failed(value):
        return {"status": "engine_error"}
    if type(value) is float and value.is_integer():
        value = int(value)
    return rules.commitment(value)[:12]


def prepare_blind():
    protocol, versions, development, _ = data()
    historical = [row for row in development if row["name"] in ("base", "correlated")]
    effects = {f"op{i}": family for i, family in enumerate(protocol["families"], 1)}
    fields = {f"k{i}": label for i, label in enumerate(protocol["public_components"], 1)}
    rows = []
    for row in historical:
        coords = {alias: obfuscate(row["context"][field]) for alias, field in fields.items()}
        responses = {name: {alias: obfuscate(raw[family]) for alias, family in effects.items()}
                     for name, raw in row["answers"].items()}
        rows.append(dict(context=coords, checked=responses))
    prompt = (
        'Start with "{". Return only a JSON object whose keys are each operation ID. '
        'For each, return {"keys": ["k1", ...], "providers": ["calc", "hyperformula", ...]}. '
        'Propose a minimal set of observable context components that predicts when we can safely '
        'reuse the answer, and list the providers that successfully implement the operation. '
        'The operation and component names are anonymized and formula semantics are unavailable. '
        'Digests only expose equality. You have only these four historical rows and many changes '
        'are correlated. Choose your best hypothesis at this budget. Observations: ' + json.dumps(rows, sort_keys=True)
    )
    study.save(BLIND_PROMPT, dict(prompt=prompt, effects=effects, keys=fields,
                                 historical_ids=[x["id"] for x in historical], engines=versions))



def live(blind=False):
    destination = BLIND_REPLY if blind else REPLY
    if not destination.exists():
        public = load(BLIND_PROMPT if blind else PROMPT)
        purpose = "finch-learn-blind-provider-effects" if blind else "finch-discover-effects-from-counterexamples"
        record = Campus(FLASH).complete(public["prompt"], purpose, limit=512)
        study.save(destination, dict(stimuli=public, response=record))


def model(protocol, blind=False):
    destination = BLIND_REPLY if blind else REPLY
    if not destination.exists():
        return {}, {}, dict(status="awaiting_model")
    response = load(destination)
    if response["stimuli"] != load(BLIND_PROMPT if blind else PROMPT):
        raise ValueError("The archived proposal used different development observations")
    payload = response["response"]
    try:
        guessed = json.loads(payload["text"].strip().removeprefix("```json").removesuffix("```"))
    except (ValueError, TypeError, AttributeError):
        guessed = {}
    if type(guessed) is not dict:
        guessed = {}
    if blind:
        aliases = response["stimuli"]
        decoded = {}
        for alias, option in guessed.items():
            if alias not in aliases["effects"] or type(option) is not dict or type(option.get("keys")) is not list:
                continue
            if any(type(k) is not str or k not in aliases["keys"] for k in option["keys"]):
                continue
            decoded[aliases["effects"][alias]] = dict(keys=[aliases["keys"][k] for k in option["keys"]],
                                                     providers=option.get("providers"))
        guessed = decoded
    valid, providers = {}, {}
    for family in protocol["families"]:
        option = guessed.get(family)
        if type(option) is not dict or set(option) != {"keys", "providers"}:
            continue
        a, b = option["keys"], option["providers"]
        if (type(a) is list and type(b) is list and all(type(x) is str for x in a + b)
                and set(a) <= set(protocol["public_components"]) and set(b) <= set(rules.PROVIDERS)):
            valid[family], providers[family] = frozenset(a), set(b)
    return valid, providers, dict(cost=cost(payload["usage"]["prompt_tokens"], payload["usage"]["completion_tokens"], FLASH),
                                  status=payload["finish_reason"], valid_families=len(valid))


def verified_audit(development, menus, families, fields, budgets, initial, *, policy):
    auditor = rules.Auditor(development, families, fields)
    version_space = rules.seed(auditor, menus, families, fields)
    choices, costs, trace = {b: {} for b in budgets}, {b: 0 for b in budgets}, {}
    for family in families:
        learned, asked = rules.improve(auditor, menus, family, version_space[family], initial.get(family),
                                      max(budgets), rule=policy)
        trace[family] = asked
        for b in budgets:
            actual = min(b, len(asked))
            choices[b][family] = learned[actual]
            costs[b] += actual
    return choices, costs, trace


def measure():
    protocol, engines, development, held = data()
    families, fields = protocol["families"], protocol["public_components"]
    history = [row for row in development if row["name"] in ("base", "correlated")]
    specs = rules.trusted_support(history, families)
    candidate, candidate_providers, model_stats = model(protocol)
    blind, blind_providers, blind_stats = model(protocol, blind=True)
    comparisons = rules.pairs(development, fields)
    auditor = rules.Auditor(development, families, fields)
    passive = {f: rules.minimize(keys) for f, keys in rules.seed(auditor, comparisons, families, fields).items()}
    high = {f: fields for f in families}
    separate = {f: {p: p for p in d} for f, d in specs.items()}
    forced_share = {f: dict.fromkeys(rules.PROVIDERS, "assumed_compatible") for f in families}
    baselines = {
        "always_refresh": ({}, specs, 0),
        "full_scope_namespaced": (high, separate, 0),
        "passive_minimum": (passive, specs, 0),
        "model_before_audit": (candidate, specs, 0),
        "blind_before_audit": (blind, specs, 0),
    }
    audits = {}
    budgets = protocol["active_budgets"]
    for label, given, policy in (("audit_only", {}, "decision"), ("model_audit", candidate, "decision"),
                                 ("blind_audit", blind, "decision"), ("model_shuffle", candidate, "shuffle"),
                                 ("blind_shuffle", blind, "shuffle")):
        by_budget, spent, trace = verified_audit(development, comparisons, families, fields, budgets, given, policy=policy)
        audits[label] = trace
        for b in budgets:
            baselines[f"{label}/{b}"] = (by_budget[b], specs, spent[b])
    batches = protocol["batched_active_budgets"]
    batched_rules, batched_costs, batched_witness = rules.batch_improve(
        rules.Auditor(development, families, fields), comparisons, families, fields, max(batches))
    audits["batched_audit"] = batched_witness
    for budget in batches:
        n = min(budget, len(batched_witness))
        baselines[f"batched_audit/{budget}"] = (batched_rules[n], specs, batched_costs[n])
    selected, _, spent = baselines[f"model_audit/{max(budgets)}"]
    baselines["no_transfer"] = (selected, separate, spent)
    baselines["unverified_transfer"] = (selected, forced_share, spent)
    output, errors = {}, {}
    monthly = protocol["read_prices"]
    for label, (chosen, authority, queries) in baselines.items():
        stats, counterexamples = rules.replay(held, development, chosen, authority, families, engines)
        stats.update(diagnostic_cost=queries * protocol["audit_cost"],
                     tick_cost={str(price): queries * protocol["audit_cost"] + price * stats["total"]["fresh"]
                                for price in monthly},
                     rules={f: sorted(bits) for f, bits in chosen.items()})
        output[label], errors[label] = stats, counterexamples
    shifted = [dict(row, route={"calc": "hyperformula"})
               if protocol["variants"].index(row["name"]) >= len(protocol["variants"]) // 2 else row for row in held]
    drift = {}
    for enabled in (True, False):
        label = "epoch_bound" if enabled else "epoch_ignored"
        scores, snippets = rules.replay(shifted, development, selected, specs, families, engines, bind_epoch=enabled)
        drift[label] = scores
        errors[label] = snippets
    conformance = {tag: {f: sorted(set(specs[f]) ^ proposal.get(f, set())) for f in families}
                   for tag, proposal in (("named", candidate_providers), ("blind", blind_providers))}
    return dict(engines=engines, support=specs, provider_proposal_disagreements=conformance,
                model={"named": model_stats, "blind": blind_stats}, registered_development=len(development),
                independent_holdout=len(held), metrics=output, routing_intervention=drift), dict(
                    audits=audits, counterexamples=errors)


def hashes():
    files = (PROTOCOL, BLOB, PROMPT, REPLY, BLIND_PROMPT, BLIND_REPLY, REPORT, TRACES, PILOT,
             DATA / "finch_hyperformula_lock.json", DATA / "finch_hyperformula_package.json", study.assets.MANIFEST)
    files += (Path(__file__), Path(rules.__file__))
    return {str(p.relative_to(study.ROOT)): rules.commitment(p.read_text()) for p in files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--blind-live", action="store_true")
    modes.add_argument("--record", action="store_true")
    modes.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
        prepare_blind()
    elif args.live or args.blind_live:
        live(args.blind_live)
    else:
        result, trace = json.loads(json.dumps(measure()))
        if args.record:
            study.save(REPORT, result)
            study.save(TRACES, trace)
            study.save(SEAL, hashes())
        elif not args.pilot and (load(SEAL) != hashes() or (result, trace) != (load(REPORT), load(TRACES))):
            raise ValueError("The FINCH effect discovery study changed")
        for name, row in result["metrics"].items():
            print(f"{name:23} fresh={row['total']['fresh']:3} wrong={row['wrong']:3} audits={row['diagnostic_cost']:3}")
