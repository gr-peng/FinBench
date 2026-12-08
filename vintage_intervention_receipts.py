"""Keep only billing telemetry or share paid evidence by its source version."""

from copy import copy

import vintage_delayed_feedback as delay
import vintage_lazy_feedback as lazy
from vintage_lifecycle_shadow import Transcript


def endpoints(log, queries):
    keys = {k for request in queries for k in (request.keys[0], request.keys[-1])}
    return Transcript(raw={k: log.raw[k] for k in keys}, certified_results=log.certified_results)


class BillingInterview(lazy.LazyInterview):
    """Audit an exact bill with request endpoints, but no retained tool payloads from either release."""

    def __init__(self, context, cap):
        redacted = copy(context)
        redacted.first_log = endpoints(context.first_log, context.opening.requests)
        redacted.second_log = endpoints(context.second_log, context.following.requests)
        redacted.after_actual = delay.archive({})
        super().__init__(redacted, cap)

    def compare(self, action):
        if action == self.context.initial:
            return delay.TwoReleaseCost(self.context.baseline, self.context.baseline)
        return super().compare(action)


class SharedReceipts:
    """Share learned source replies without inserting a single shared value into execution state."""

    def __init__(self, windows, interviews):
        self.windows = windows
        self.interviews = interviews
        self.purchases = set()

    def address(self, i, token):
        stage, probe = token
        phase = self.interviews[i].inquiries[stage].phase
        source = self.windows[i].source
        if probe.tool in ("old", "current"):
            edition = phase.old_version if probe.tool == "old" else phase.current_version
            return source, edition, "point", probe.key
        if probe.tool == "snapshot":
            return source, phase.current_version, "snapshot", 0
        return source, (phase.old_version, phase.current_version), probe.tool, probe.key

    def publish(self, i, token):
        stage, probe = token
        paid = self.interviews[i].inquiries[stage]
        source, version, tool, key = self.address(i, token)
        named = source, version, tool, key
        if named in self.purchases:
            raise ValueError("A shared receipt was purchased twice")
        self.purchases.add(named)
        if tool == "point":
            records = {key: (paid.previous if probe.tool == "old" else paid.tape.raw)[key]}
        elif tool == "snapshot":
            records = {k: paid.tape.raw[k] for k in paid.new_keys}
        changed = {i}
        for j, (case, session) in enumerate(zip(self.windows, self.interviews, strict=True)):
            if case.source != source:
                continue
            for connector in session.inquiries:
                phase = connector.phase
                if tool in ("point", "snapshot"):
                    if version == phase.current_version:
                        changed.add(j)
                        merge(connector.tape.raw, records)
                    if version == phase.old_version:
                        changed.add(j)
                        merge(connector.previous, records)
                elif version == (phase.old_version, phase.current_version):
                    changed.add(j)
                    if tool == "region":
                        merge(connector.tape.block_notices, {key: paid.tape.block_notices[key]})
                    elif tool == "index":
                        before = connector.tape.change_index
                        if before is not None and before != paid.tape.change_index:
                            raise ValueError("One change index cannot have two values")
                        connector.tape.change_index = paid.tape.change_index.copy()
            if j in changed:
                session.close()
        return changed


def merge(bank, replies):
    for k, v in replies.items():
        if k in bank and bank[k] != v:
            raise ValueError("Shared source receipts disagree at the same version")
        bank[k] = v
