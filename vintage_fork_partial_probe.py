"""Compile conservative receipt reuse from an incomplete paid probe history."""

from vintage_fork_probe_policy import DELIVERIES, KINDS, World


def compile_partial(belief, survivors):
    if not survivors:
        raise ValueError("No registered contract is compatible with the paid probe history")
    possible_scopes = [0] * len(KINDS)
    possibly_delayed = [False] * len(DELIVERIES)
    for index in survivors:
        scopes, delays = belief.patches[index]
        for kind, scope in enumerate(scopes):
            possible_scopes[kind] |= scope
        for channel, delayed in enumerate(delays):
            possibly_delayed[channel] |= delayed
    return World(tuple(possible_scopes), tuple(possibly_delayed)).deployment()


def checkpoint(belief, tests, trace, budget):
    """Stop a purchased trajectory at an earlier budget and compile its compatible policies."""
    by_id = {test.name: test for test in tests}
    remaining = tuple(range(len(belief.worlds)))
    billed = 0
    anchors = 0
    seen = set()
    for entry in trace:
        identifier = entry["id"]
        test = by_id[identifier]
        fee = test.cost(anchors)
        if entry["cost"] != fee or identifier in seen:
            raise ValueError("The probe prefix does not agree with the registered meter")
        if billed + fee > budget:
            break
        anchors |= test.anchor
        billed += fee
        seen.add(identifier)
        remaining = belief.refine(remaining, test, tuple(entry["observed"]))
    return dict(cost=billed, remaining_patches=len(belief.groups(remaining)), patch=compile_partial(belief, remaining))


def diagnose():
    """Replay specific partial repairs on the already inspected receiver workload."""
    import vintage_fork_active_probes as study
    from vintage_fork_probe_policy import Belief, Meter, catalog

    cfg = study.files.load(study.PROTOCOL)
    fit = study.files.load(study.FIT)
    joint = cfg["primary_joint_fee"]
    slot = fit["acquisition"][f"{joint}/deployment"]
    full = slot["methods"]
    tests = catalog(joint)
    by_id = {test.name: test for test in tests}
    belief = Belief(tests)
    world = study.registered_world(cfg["provider_worlds"]["deployment"])
    routes = {"no_purchase": (), "one_client_test": ("N4",), "two_client_tests": ("N4", "O4"),
              "one_paired_test": ("N34",), "paired_and_early_clock": ("N34", "T00", "T10")}
    measured = {}
    for name, path in routes.items():
        meter = Meter(world, cfg["budget"])
        for identifier in path:
            meter.buy(by_id[identifier])
        measured[name] = checkpoint(belief, tests, meter.trace, cfg["budget"])
    measured["deepseek_partial"] = checkpoint(belief, tests, full["deepseek"]["trace"], cfg["budget"])
    measured["decision_cut_full"] = full["decision_cut"]
    slot["methods"] = measured
    replayed = study.evaluate(cfg, fit)["deployment"]
    for methods in replayed.values():
        for row in methods.values():
            if row["wrong_scope"] or row["stale"]:
                raise ValueError("The partially certified policy used the wrong receipt scope or edition")
    summary = {k: {name: {a: b for a, b in row.items() if a != "trace"} for name, row in methods.items()}
               for k, methods in replayed.items()}
    path = study.SUMMARY.with_name("vintage_fork_partial_probe_diagnostic.json")
    study.files.save(path, dict(deployment=summary, acquisitions=measured))
    return summary


if __name__ == "__main__":
    diagnose()
