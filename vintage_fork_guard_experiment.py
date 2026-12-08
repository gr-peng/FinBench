"""Test whether public action masking lets a model finish paid receipt diagnosis."""

import argparse
from itertools import product

from campus_api import Campus, FLASH, cost
import vintage_fork_active_probes as study
from vintage_fork_probe_guard import Guard, worst_remaining


PROTOCOL = study.PROTOCOL.with_name("vintage_fork_guard_protocol.json")
LOG = study.RESPONSES.with_name("vintage_fork_guard_responses.json")
SUMMARY = study.SUMMARY.with_name("vintage_fork_guard_summary.json")
REGISTRATION = SUMMARY.with_name("vintage_fork_guard_registration.json")
files, probe = study.files, study.probe
record = study.first.study.valuation.interventions.scope.recorded


def masked_learner(belief, guard, mode, replies, client, label, limit):
    def choose(current, options, ready, anchors, history, budget):
        if len(history) >= limit:
            return None, False
        informative = probe.information(belief, current, options, anchors)
        legal = informative if mode == "observably_new" else guard.menu(current, options, anchors, budget)
        if not legal:
            return None, False
        visible = [row for row in ready if row["id"] in legal]
        prompt = study.model_prompt(visible, history, budget, len(belief.groups(current)))
        key = f"{label}/{len(history):02d}"
        if key not in replies:
            if client is None:
                raise ValueError(f"Missing masked-menu model response {key}")
            replies[key] = dict(prompt=prompt, response=client.complete(prompt, f"vintage-fork-probe-guard/{key}", limit=120))
            files.save(LOG, replies)
            print(f"Archived masked-menu decision {key}", flush=True)
        archived = replies[key]
        if archived["prompt"] != prompt:
            raise ValueError("A masked-menu prompt detached from its paid prefix")
        selected = study.model_choice(archived["response"]["text"], legal)
        if selected is not None:
            return selected, False
        return study.choose_by_score({h: informative[h] for h in legal}, "captured_pairs"), True
    return choose


def run(cfg, client):
    original = files.load(study.PROTOCOL)
    first_fit = files.load(study.FIT)
    reply_dump = files.load(LOG) if LOG.exists() else {}
    worlds = original["provider_worlds"] | cfg["additional_worlds"]
    sources = (PROTOCOL, study.PROTOCOL, study.FIT, study.ROOT / "vintage_fork_guard_experiment.py",
               study.ROOT / "vintage_fork_probe_guard.py", study.ROOT / "vintage_fork_probe_policy.py")
    record(REGISTRATION, {str(p.relative_to(study.ROOT)): files.sha(p.read_bytes()) for p in sources})
    adversarial = {}
    for joint in (original["primary_joint_fee"], *original["joint_fee_sensitivities"]):
        tests = probe.catalog(joint)
        belief = probe.Belief(tests)
        guard = Guard(belief, joint)
        bound = guard.suffix_cost(tuple(range(len(belief.worlds))), 0)
        lower = first_fit["acquisition"]
        for name, row in worlds.items():
            world = study.registered_world(row)
            route = probe.replay(world, tests, belief, bound, worst_remaining(guard))
            if route["patch"] != world.deployment():
                raise ValueError("The adversarial selector broke the guarded completion guarantee")
            lower_key = f"{joint}/{name}"
            certificate = lower[lower_key]["retrospective"] if lower_key in lower else probe.certificate(world, tests, belief)
            if route["cost"] < certificate["cost"]:
                raise ValueError("An online route beat the target-specific offline lower bound")
            adversarial[lower_key] = dict(bound=bound, route=route, certificate=certificate)
    joint = original["primary_joint_fee"]
    tests = probe.catalog(joint)
    belief = probe.Belief(tests)
    guard = Guard(belief, joint)
    model = {}
    for name in original["model_worlds"]:
        model[name] = {"full_menu": first_fit["acquisition"][f"{joint}/{name}"]["methods"]["deepseek"]}
    for mode, name in product(cfg["model_modes"], original["model_worlds"]):
        world = study.registered_world(worlds[name])
        pick = masked_learner(belief, guard, mode, reply_dump, client, f"{mode}/{name}", original["model_max_decisions"])
        result = probe.replay(world, tests, belief, original["budget"], pick)
        if mode == "completion_guard" and result["patch"] != world.deployment():
            raise ValueError("Live guard lost the ability to complete inside the registered call and spend limits")
        model[name][mode] = result
    fees = {k: cost(r["response"]["usage"]["prompt_tokens"], r["response"]["usage"]["completion_tokens"], FLASH)
            for k, r in reply_dump.items()}
    record(SUMMARY, dict(registration=files.sha(REGISTRATION.read_bytes()), transcript=files.sha(LOG.read_bytes()),
                         adversarial=adversarial, model=model, api_rmb=fees))
    print(f"Verified {len(adversarial)} tight-budget adversarial routes and {len(fees)} model decisions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    run(files.load(PROTOCOL), Campus(FLASH) if args.live else None)
