"""Reprice the same evidence tasks when providers sell complete workbook replies."""

import argparse
from collections import Counter
import json

import finch_effect_discovery_experiment as study

r = study.rules
REPORT = study.study.RESULTS / "finch_effect_bundle_prices.json"


class BundledSource(r.Source):
    def __init__(self, corpus, epochs, families):
        super().__init__(corpus, epochs)
        self.families = families
        self._tickets = {}

    def read(self, identity, provider, family):
        key = identity, provider
        if key not in self._tickets:
            answers = {f: super(BundledSource, self).read(identity, provider, f) for f in self.families}
            self._tickets[key] = answers
            # Provider returns the complete signed vector for a single purchase.
            self.paid -= len(self.families) - 1
        return self._tickets[key][family]


def measure():
    if study.load(study.SEAL) != study.hashes():
        raise ValueError("The registered dependency benchmark changed")
    protocol, epochs, development, held = study.data()
    families = protocol["families"]
    folded = [row for row in development if row["name"] in ("base", "correlated")]
    compatibility = r.trusted_support(folded, families)
    full = study.load(study.REPORT)["metrics"]
    most = max(protocol["batched_active_budgets"])
    summary = full[f"batched_audit/{most}"]
    baselines = {"bundled_refresh": ({}, 0), "scoped_under_bundle_prices": (summary["rules"], summary["diagnostic_cost"])}
    result = {}
    for label, (keys, audit) in baselines.items():
        registry = {f: r.freeze(f, k, compatibility[f], epochs) for f, k in keys.items()}
        authority = BundledSource(held + development, epochs, families)
        cache = r.Cache(authority, registry)
        for row in folded:
            if row["name"] != "base":
                continue
            for provider in r.PROVIDERS:
                for family in families:
                    cache.run(row["id"], provider, family, row["context"])
        authority.paid = 0
        out = Counter()
        for row in held:
            for provider in r.PROVIDERS:
                for family in families:
                    got = cache.run(row["id"], provider, family, row["context"])
                    actual = r.value_from(row, family, provider)
                    out.update(wrong=got != actual, unsupported=r.failed(actual))
        result[label] = dict(out, provider_bundles=authority.paid, diagnostic_ticks=audit,
                             total_cost={str(p): audit + p * authority.paid for p in protocol["read_prices"]})
    return dict(price_unit="one_complete_workbook_reply_per_provider", metrics=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = measure()
    if args.record:
        study.study.save(REPORT, result)
    elif study.load(REPORT) != result:
        raise ValueError("The bundled product comparison did not reproduce")
    print(json.dumps(result, indent=2))
