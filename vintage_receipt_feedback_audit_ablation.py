"""Hold the model's calibration window fixed and alter only audit timing."""

from dataclasses import replace

import vintage_receipt_feedback_calibration_experiment as study


OUTPUT = study.SUMMARY.with_name("vintage_receipt_feedback_audit_ablation.json")


def run():
    cfg = study.files.load(study.PROTOCOL)
    recorded = study.files.load(study.SUMMARY)
    manifest = study.files.load(study.MANIFEST)
    if manifest["fit"] != study.files.sha(study.FIT.read_bytes()):
        raise ValueError("Audit ablations must replay the frozen held workloads")
    base = study.files.load(study.parent.PROTOCOL)
    release_names = study.files.load(study.parent.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = study.archive.editions(manifest["assets"], release_names)
    selected = study.sim.parse(recorded["fitting"]["rules"]["deepseek_repaired"])
    policies = {
        "model_schedule": selected,
        "same_window_no_audit": replace(selected, audit="none", every=0),
        "same_window_after_stamp": replace(selected, audit="after_stamp", every=4),
        "same_window_after_quote": replace(selected, audit="after_quote", every=4),
    }
    totals = {}
    for profile in cfg["profiles"]:
        blocks = tuple(study.world_jobs(cfg, base, books, len(release_names), profile))
        totals[profile] = {}
        for name, rule in policies.items():
            frames, _ = study.sim.stream(blocks, base | cfg, rule)
            totals[profile][name] = study.summarize(frames)
        baseline = recorded["profiles"][profile]["deepseek_repaired"]["total"]
        if any(v != baseline[k] for k, v in totals[profile]["model_schedule"].items()):
            raise ValueError("The isolated audit replay failed to reproduce the model")
    bindings = {p.name: study.files.sha(p.read_bytes()) for p in (study.SEAL, study.SUMMARY)}
    study.record(OUTPUT, dict(binding=bindings, window=selected.window, profiles=totals))
    print(f"Matched the model's window on {len(totals)} held environments", flush=True)


if __name__ == "__main__":
    run()
