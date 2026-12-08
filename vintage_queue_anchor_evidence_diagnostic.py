"""Price identity on the same acquired signatures, with backend tags bundled in dual reads."""

import argparse
from collections import Counter
import json

import vintage_queue_anchor_evidence_experiment as study

REPORT = study.SUMMARY.with_name(f"{study.NAME}_diagnostic.json")


def placements(cfg):
    data = study.parent.parent.old.prior
    manifest = study.files.load(data.MANIFEST)
    panels = data.prior.methods.prior.prior.panel_data(cfg, manifest)
    for name, layout, _, cases, slots, _, _ in panels:
        for case, slates in zip(cases, slots, strict=True):
            context = tuple(tuple(study.anchor.codec.features(slot, i) for i in range(len(slot.task.cached)))
                            for slot in slates)
            for condition in cfg["conditions"]:
                scope = (name, layout, case.day, case.authority)
                phase = int(study.files.sha(repr(scope).encode())[-1], 16)
                yield (*scope, condition), (study.placement(slates, condition, phase), context)


def cloned_labels(episode, backend, contexts, cfg):
    """Give every already-paid dual read a free backend label. Preserve the signed execution path."""
    recognized = set()
    result = Counter(rows=1, relation_net=episode["net"], relation_paid=episode["paid"])
    canonical_price = cfg["verification_ticks"] / cfg["clock"]
    for step in episode["steps"]:
        if step["kind"] not in ("verify", "parity"):
            continue
        job, field = step["job"], step["field"]
        source, context = backend[job][field], contexts[job][field]
        key = context, source
        if step["kind"] == "parity":
            source_prior = backend[step["anchor_job"]][step["anchor_field"]]
            result.update(comparisons=1, parity_negative=not step["holds"],
                          equivalent_distinct=bool(step["holds"] and source != source_prior),
                          label_needs_dual=key not in recognized)
        recognized.add(key)
    difference = result["label_needs_dual"] * canonical_price
    result.update(extra_paid=difference, price_only_net=episode["net"] - difference,
                  over_budget=episode["paid"] + difference > cfg["budget"])
    return result


def measure(cfg):
    placement = dict(placements(cfg))
    summaries = {}
    data = study.files.load(study.TRACE)
    for key, arms in data.items():
        panel, layout, condition, _ = key.split("/")
        row = summaries.setdefault(condition, Counter())
        for equal, future, same_price in zip(arms["parity"], arms["parity_future"], arms["parity_at_label"], strict=True):
            if (equal["day"], equal["case"]) != (future["day"], future["case"]) or (
                    equal["day"], equal["case"]) != (same_price["day"], same_price["case"]):
                raise ValueError("Matched parity and label treatments do not align")
            edge = placement[(panel, layout, equal["day"], equal["case"], condition)]
            row.update(cloned_labels(same_price, *edge, cfg))
            row.update(future_changed=equal != future)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if study.hashes() != study.files.load(study.SEAL):
        raise ValueError("Anchor comparison evidence is no longer frozen")
    report = measure(study.files.load(study.PROTOCOL))
    if args.record:
        study.record(REPORT, report)
    elif report != study.files.load(REPORT):
        raise ValueError("Bundled-label attribution failed to reproduce")
    print(json.dumps(report, indent=2))
