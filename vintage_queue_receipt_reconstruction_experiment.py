"""Compare authenticated reconstruction of shadow outcomes against paying for full steps."""

import argparse
from collections import Counter
import json

from campus_api import Campus, FLASH, cost
import vintage_queue_certificate_curve_experiment as prior
import vintage_queue_receipt_reconstruction as recon

ROOT, files, archive, record = prior.ROOT, prior.files, prior.archive, prior.record
NAME = "vintage_queue_receipt_reconstruction"
PROTOCOL = prior.PROTOCOL.with_name(f"{NAME}_protocol.json")
MANIFEST = prior.MANIFEST.with_name(f"{NAME}_sources.json")
REQUESTS = prior.REQUESTS.with_name(f"{NAME}_requests.json")
RESPONSES = prior.RESPONSES.with_name(f"{NAME}_responses.json")
SUMMARY = prior.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = prior.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = prior.SEAL.with_name(f"{NAME}_sha256.json")
CONTROLS = ("incumbent", "forecast", "full", "stamps", "random", "entropy", "outcome_only", "reconstruct", "stale")


def registration():
    paths = (PROTOCOL, prior.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py",
             ROOT / "vintage_queue_contrast.py", ROOT / "vintage_queue_paired_stop.py")
    return {str(path.relative_to(ROOT)): files.sha(path.read_bytes()) for path in paths}


def acquire(cfg):
    assets = dict(archive.philly.acquire(item) for item in cfg["receivers"].items())
    record(MANIFEST, dict(registration=registration(), assets=assets))
    print(f"Pinned {len(assets)} held receipt workbooks", flush=True)


def make_prompt(options):
    return ("Choose the first primitive receipt in a hard-budget reconstruction tree. "
            "Every candidate guarantees identical task settlement and exported observations. "
            "Minimize worst-case total receipt cost, then mean total receipt cost. "
            "Return only a JSON object with the integer key invoice and the chosen index. Options: "
            + json.dumps(options, separators=(",", ":")))


def verify_transitions(pair, actual_read, row, oracle):
    checked = 0
    for step in row["steps"]:
        if step["kind"] not in ("reconstructed", "deduced", "full"):
            continue
        action = step["job"], step["policy"]
        if action not in oracle:
            oracle[action] = pair.observe(action, actual_read)
        reference = oracle[action]
        if (step["settled"], step["export"], step["likelihood"]) != (reference.bill, reference.receipts,
                                                                     reference.likelihood):
            raise ValueError("A cheap reconstruction reached a different shadow observable")
        checked += step["kind"] == "reconstructed"
    return checked


def empty(accepted=False, charges=0.):
    return dict(accept=accepted, paid=charges, bound=None, steps=[], shadows=0)


def summarize(rows):
    result = Counter(batches=len(rows))
    for row in rows:
        result.update({name: row[name] for name in ("paid", "gross", "net", "verified_reconstructions")})
        result["offered"] += row["offered"]
        result["helpful"] += row["accept"] and row["gain"] > 0
        result["harmful"] += row["accept"] and row["gain"] < 0
        for step in row["steps"]:
            result[step["kind"]] += 1
            result["receipts_rejected"] += bool(step.get("rejected"))
            if step["kind"] == "receipt":
                result[step["tool"]] += 1
                result["receipt_payment"] += step["charge"]
            if step["kind"] == "full":
                result["execution_payment"] += step["charge"]
    return dict(result)


def panel_results(panel, cfg, phase, ask):
    name, layout, receiver, market, slots, groups, _ = panel
    tariffs = prior.methods.tariffs_for(cfg)
    registry = tuple(tariffs.values())
    result, asked = {}, False
    model_panel = name == "dispersed" and layout == "late"
    if phase == "prepare" and not model_panel:
        return result
    for i, case in enumerate(market):
        eligible, _ = prior.methods.prior.forecast(case, registry)
        if phase == "prepare" and (asked or not eligible):
            continue
        pair = prior.new_pair(receiver, slots[i], groups)
        shadow = prior.methods.prior.make_reader(receiver.batches[i])
        compiler = recon.Compiler(pair, cfg["receipt_ticks"])
        scope = (name, layout, case.day, case.authority)
        certified = {}
        try:
            for ticks in cfg["shadow_ticks"]:
                step_price = ticks / cfg["clock"]
                service = recon.joint.Planner(pair, step_price, cfg["quote_price"], cfg["cap"], "menu", 1,
                                              cfg["seed"] + i)
                initial = service.new(registry)
                provision = next(iter(service.quotes(initial)), None)
                for style, truth in tariffs.items():
                    key = f"{name}/{layout}/{style}/price{step_price}"
                    model_slice = model_panel and ticks == cfg["shadow_ticks"][-1] and style == cfg["tariffs"][0]
                    if phase == "prepare" and not model_slice:
                        continue
                    choices = CONTROLS if phase == "replay" else ()
                    if model_slice:
                        choices += ("model",)
                    current = {}
                    for method in choices:
                        request = None

                        def buy(order):
                            return truth.fee(order.delay)

                        def choose(_job, _policy, options):
                            nonlocal request, asked
                            if asked:
                                return None
                            menu = [dict(i=j, site=item.query.field, tool=item.query.tool,
                                         worst=item.worst, mean=round(item.mean, 6))
                                    for j, item in enumerate(options)]
                            chosen, request = ask(make_prompt(menu))
                            asked = True
                            return chosen

                        if method == "incumbent" or not eligible:
                            row = empty()
                        elif method == "forecast":
                            quoted = initial if provision is None else service.priced(initial, provision, buy(provision.quote))
                            _, accept = prior.methods.prior.forecast(case, quoted.tariffs)
                            row = empty(accept, quoted.paid)
                            if provision:
                                row["steps"].append(dict(kind="binding_quote", charge=provision.cost))
                        elif method == "model" and asked:
                            row = current["reconstruct"]
                        else:
                            algorithm = "reconstruct" if method in ("stale", "model") else method
                            receipt = recon.canonical_reader(receiver.batches[i], scope,
                                                            drift=method == "stale" and i % 5 == 1)
                            row = recon.execute(service, compiler, initial, shadow, buy, receipt, scope,
                                                cfg["cap"], ticks, cfg["clock"], algorithm, cfg["seed"] + i,
                                                model=choose if method == "model" else None)
                        current[method] = row
                        if phase == "replay":
                            grade = prior.scorecase(case, truth, row)
                            replicas = verify_transitions(pair, shadow, row, certified)
                            grade.update(verified_reconstructions=replicas, request=request, offered=eligible)
                            result.setdefault(key, {}).setdefault(method, []).append(grade)
        finally:
            compiler.close()
            pair.close()
    return result


def collect(cfg, phase):
    manifest = files.load(MANIFEST)
    if manifest["registration"] != registration():
        raise ValueError("Held archives are not from the registered receipt design")
    replies = files.load(RESPONSES) if phase == "replay" else {}
    pending, rows = {}, {}

    def ask(prompt):
        return prior.methods.prior.prior.previous.request(prompt, phase, pending, replies)

    for panel in prior.methods.prior.prior.panel_data(cfg, manifest):
        rows.update(panel_results(panel, cfg, phase, ask))
        print(f"{phase} {panel[0]}/{panel[1]}", flush=True)
    # Same mean as a riskier receipt, but only one satisfies the lower worst-case cost.
    sanity, lookup = ask(make_prompt([dict(i=0, site=0, tool="quote", worst=4, mean=3),
                                      dict(i=1, site=1, tool="stamp", worst=3, mean=3)]))
    if phase == "prepare":
        record(REQUESTS, pending)
        print(f"Prepared {len(pending)} reconstruction choices", flush=True)
        return None, None
    if pending != files.load(REQUESTS):
        raise ValueError("A model receipt menu did not reproduce")
    prices = {key: cost(v["response"]["usage"]["prompt_tokens"], v["response"]["usage"]["completion_tokens"], FLASH)
              for key, v in replies.items()}
    results = {profile: {method: summarize(data) for method, data in variants.items()}
               for profile, variants in rows.items()}
    return dict(profiles=results, api_rmb=prices, analytic=dict(answer=sanity, request=lookup)), rows


def live():
    requests = files.load(REQUESTS)
    replies = files.load(RESPONSES) if RESPONSES.exists() else {}
    client = Campus(FLASH)
    for key, prompt in requests.items():
        if key not in replies:
            response = client.complete(prompt, "vintage-queue-receipt-reconstruction", limit=512)
            replies[key] = dict(prompt=prompt, response=response)
            files.save(RESPONSES, replies)
            print(f"Archived reconstruction choices {len(replies)}/{len(requests)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group()
    for option in ("download", "prepare", "live", "record"):
        commands.add_argument(f"--{option}", action="store_true")
    args = parser.parse_args()
    cfg = files.load(PROTOCOL)
    if args.download:
        acquire(cfg)
    elif args.prepare:
        collect(cfg, "prepare")
    elif args.live:
        live()
    else:
        summary, trace = collect(cfg, "replay")
        record(SUMMARY, json.loads(json.dumps(summary)))
        record(TRACE, json.loads(json.dumps(trace)))
        paths = (MANIFEST, REQUESTS, RESPONSES, SUMMARY, TRACE, *(ROOT / k for k in registration()),
                 *(archive.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values()))
        hashes = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            record(SEAL, hashes)
        elif hashes != files.load(SEAL):
            raise ValueError("The cheap receipt evaluation did not reproduce")
        print(f"Verified {sum(x['reconstruct']['batches'] for x in summary['profiles'].values())} receipt conditions")
