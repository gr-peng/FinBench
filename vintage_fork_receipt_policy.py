"""Executable cache keys and validation modes for paid financial contract receipts."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations, product
import json

from vintage_fork_notice_policy import NOTICES


FIELDS = ("archive", "successor", "entitlement", "horizon_end", "client")
DELIVERIES = ("prompt", "lagged")
MODES = ("reuse", "push", "check", "conditional", "fresh")


@dataclass(frozen=True)
class Visit:
    notice: str
    archive: str
    successor: str
    entitlement: int
    horizon_end: str
    client: str
    delivery: str
    published_revision: int
    revision: int
    bit: int
    regional_cost: int = 0

    def scope(self):
        horizon = self.horizon_end if self.notice == "prolonged_outage" else self.successor
        return self.notice, self.archive, self.successor, self.entitlement, horizon


@dataclass(frozen=True)
class Receipt:
    authority: tuple
    revision: int
    value: int


def parse(obj):
    if not isinstance(obj, dict) or set(obj) != {"keys", "modes"}:
        raise ValueError("Expected per-notice keys and per-channel validation modes")
    keys, modes = obj["keys"], obj["modes"]
    if not isinstance(keys, dict) or set(keys) != set(NOTICES) or not isinstance(modes, dict) or set(modes) != set(DELIVERIES):
        raise ValueError("Unrecognized notice or delivery channel")
    for fields in keys.values():
        if not isinstance(fields, list) or any(not isinstance(f, str) or f not in FIELDS for f in fields):
            raise ValueError("Keys can name only public request fields")
        if len(fields) != len(set(fields)):
            raise ValueError("Repeated key field")
    if any(not isinstance(m, str) or m not in MODES for m in modes.values()):
        raise ValueError("Unrecognized validation mode")
    return dict(keys={k: sorted(v) for k, v in keys.items()}, modes=dict(modes))


def parse_reply(response):
    text = (response or "").strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    try:
        return parse(json.loads(text))
    except (TypeError, ValueError):
        return None


def action(notice, bit):
    return int(bit if notice == "next_snapshot" else not bit)


def apply(visits, patch, receipt_fee, stamp_fee):
    stored = {}
    summaries, details = Counter(), []
    for v in visits:
        mode = patch["modes"][v.delivery]
        key = v.notice, *(getattr(v, f) for f in patch["keys"][v.notice])
        prior = None if mode == "fresh" else stored.get(key)
        probe = 0
        if prior is not None:
            if mode == "conditional":
                if (prior.authority, prior.revision) == (v.scope(), v.revision):
                    probe = stamp_fee
                else:
                    prior = None
            elif mode in ("push", "check"):
                known = v.published_revision
                if mode == "check" and prior.revision >= known:
                    known, probe = v.revision, stamp_fee
                if prior.revision < known:
                    prior = None
        new = Receipt(v.scope(), v.revision, v.bit) if prior is None else prior
        stored[key] = new
        quote = receipt_fee if prior is None else 0
        op = action(v.notice, new.value) * v.regional_cost
        baseline = action(v.notice, v.bit) * v.regional_cost
        cash = quote + probe
        total = baseline + receipt_fee - op - cash
        terms = dict(visits=1, buys=int(prior is None), reuse=int(prior is not None), quote_fee=quote, check_fee=probe,
                     wrong_scope=int(new.authority != v.scope()), stale=int(new.revision != v.revision),
                     wrong_bit=int(new.value != v.bit), changed_action=int(action(v.notice, new.value) != action(v.notice, v.bit)),
                     ops_regret=op - baseline, saved_vs_fresh=total, harm_vs_fresh=int(total < 0))
        summaries.update(terms)
        details.append(dict(client=v.client, notice=v.notice, chosen=action(v.notice, new.value), oracle=action(v.notice, v.bit), **terms))
    return dict(summaries), details


def witness_suites():
    cases = {}

    def row(kind, **custom):
        fields = dict(notice=kind, archive="workbook/A", successor="edition/1", entitlement=0,
                      horizon_end="edition/4", client="customer/0", delivery="prompt",
                      published_revision=0, revision=0, bit=0)
        return Visit(**(fields | custom))

    for kind in NOTICES:
        for field, changed in (("archive", "workbook/B"), ("successor", "edition/2"),
                               ("entitlement", 1), ("horizon_end", "edition/6"), ("client", "customer/1")):
            distinct = field not in ("client", "horizon_end") or field == "horizon_end" and kind == "prolonged_outage"
            delta = {field: changed, "bit": int(distinct)}
            cases[f"{kind}/vary_{field}"] = (row(kind), row(kind, **delta))
        for channel in DELIVERIES:
            cases[f"{kind}/{channel}_hits"] = (row(kind, delivery=channel), row(kind, delivery=channel))
            seen = int(channel == "prompt")
            cases[f"{kind}/{channel}_change"] = (row(kind, delivery=channel), row(kind, delivery=channel, bit=1, revision=1, published_revision=seen))
    return cases


def score_witnesses(suites, patch, receipt_fee, stamp_fee):
    table = {}
    for k, episode in suites.items():
        counters = apply(episode, patch, receipt_fee, stamp_fee)[0]
        table[k] = {n: counters[n] for n in ("wrong_scope", "stale", "wrong_bit", "quote_fee", "check_fee")}
    return table


def induce(suites, receipt_fee, stamp_fee):
    """Exact search in the registered space using paired behavior and metered cost."""
    observed = {}
    for kind in NOTICES:
        episodes = {label: rows for label, rows in suites.items() if label.startswith(kind + "/") and "/vary_" in label}
        def order(keys):
            runtime = {"keys": dict.fromkeys(NOTICES, keys), "modes": dict.fromkeys(DELIVERIES, "reuse")}
            score = score_witnesses(episodes, runtime, receipt_fee, stamp_fee)
            return sum(v["wrong_scope"] + v["wrong_bit"] for v in score.values()), sum(v["quote_fee"] for v in score.values()), len(keys), keys
        observed[kind] = list(min((c for n in range(len(FIELDS) + 1) for c in combinations(FIELDS, n)), key=order))

    def rank(modes):
        result = score_witnesses(suites, {"keys": observed, "modes": dict(zip(DELIVERIES, modes, strict=True))}, receipt_fee, stamp_fee)
        return sum(c["wrong_scope"] + c["stale"] + c["wrong_bit"] for c in result.values()), sum(c["quote_fee"] + c["check_fee"] for c in result.values()), modes

    return parse({"keys": observed, "modes": dict(zip(DELIVERIES, min(product(MODES, repeat=len(DELIVERIES)), key=rank), strict=True))})
