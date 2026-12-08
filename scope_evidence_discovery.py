"""Discover which receipt evidence to expose from budgeted connector replays."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import combinations, product

import gdp_vintage as gdp
import scope_transfer_experiment as transfer
import scope_transfer_tape as tape
from benchmark import stable
from campus_api import Campus, FLASH
from native_route_bench import OUT as RESULTS
from scope_experiment import FlashBank
from scope_gate import ScopeGate

OUT = RESULTS / "scope_evidence_discovery.json"
ARCHIVE = RESULTS / "scope_evidence_discovery_responses.jsonl"
CORE = ("period", "build", "worker")
CAPABILITIES = {
    "subject": "canonical entity or security identifier",
    "duration": "the measured period length, such as a quarter or an entire year",
    "request_mode": "caller-facing operation and request mode",
    "delivery_scope": "what the runtime route delivered or the delivery context it declares",
    "authorized_scope": "independent identity of the requested source revision, accession or price basis",
    "transformation": "the computation applied to the source, such as a growth recipe",
}
GATE = ScopeGate((*CORE, *CAPABILITIES))
CORE_MASK = GATE.mask(CORE)
CAP_MASK = GATE.mask(CAPABILITIES)
IDENTITY_MASK = GATE.mask(("subject", "duration", "authorized_scope", "transformation"))
FAULTS = {
    "market": ("subject", "authorized_scope"),
    "filing": ("duration", "authorized_scope"),
    "gdp": ("transformation", "authorized_scope"),
}
CONSTANT_FIELDS = {
    "market": ("duration", "delivery_scope", "transformation"),
    "filing": ("transformation",),
    "gdp": ("subject", "duration", "request_mode"),
}
TASK = {
    "market": "Reuse a verified Yahoo daily close receipt after a change in the financial connector.",
    "filing": "Reuse a verified SEC statement amount receipt after a change in the financial connector.",
    "gdp": "Reuse a verified Philadelphia Fed GDP growth receipt after a change in the financial connector.",
}
TOTAL_BUDGETS = (4, 6, 8, 10)
SEEDS = range(3)


def full_change(row):
    origin, target = (
        {"transformation": "as reported", **evidence}
        for evidence in (row["origin"], row["target"])
    )
    return GATE.compare(origin, target)


@dataclass(frozen=True)
class Replay:
    change: int
    valid: bool
    source: dict


@dataclass
class Incident:
    tool: str
    anchor: str
    seed: int
    replays: dict[str, Replay]
    alert: tuple[str, str]
    deployment: tuple[tuple[int, dict], ...]


def raw_pair(replay):
    return transfer.visible_pair(replay.source, CORE)


def choose_alert(rows, anchor, seed):
    pairs = defaultdict(lambda: ([], []))
    for row in rows:
        if row.valid or row.change & CAP_MASK == GATE.mask((anchor,)):
            pairs[raw_pair(row)][int(row.valid)].append(row)
    matched = [key for key, (bad, good) in pairs.items() if bad and good]
    matched.sort(key=lambda key: stable(anchor, str(seed), str(key)))
    if not matched:
        raise ValueError(
            f"No matched incident contains an isolated hidden change in {anchor}"
        )
    key = matched[0]
    bad, good = pairs[key]
    return good[0], bad[0]


def build():
    source_rows = [
        *json.loads(tape.OUT.read_text())["rows"],
        *json.loads(gdp.OUT.read_text())["rows"],
    ]
    rows = defaultdict(list)
    for row in source_rows:
        rows[row["tool"], row["split"]].append(
            Replay(full_change(row), row["valid"], row),
        )
    for tool, anchors in FAULTS.items():
        training = rows[tool, "edit"]
        deployment = tuple((r.change, r.source) for r in rows[tool, "deploy"])
        constants = GATE.mask(CONSTANT_FIELDS[tool])
        if any(change & constants for change, _ in deployment) or any(
            row.change & constants for row in training
        ):
            raise ValueError(f"{tool} changed a field declared constant")
        if tool == "filing":
            subject = GATE.mask(("subject",))
            accession = GATE.mask(("authorized_scope",))
            if any(
                change & subject and not change & accession
                for change in [
                    *(r.change for r in training),
                    *(m for m, _ in deployment),
                ]
            ):
                raise ValueError("A filing accession aliases more than one subject")
        by_change = defaultdict(list)
        for row in training:
            by_change[row.change].append(row)
        for anchor, seed in product(anchors, SEEDS):
            alert = choose_alert(training, anchor, seed)
            representative = [
                examples[seed % len(examples)] for examples in by_change.values()
            ]
            records = [*alert, *representative]
            records = list({(r.change, raw_pair(r)): r for r in records}.values())
            ordering = sorted(
                records,
                key=lambda r: stable(tool, str(seed), str(r.change), str(raw_pair(r))),
            )
            menu = {f"r{i + 1}": r for i, r in enumerate(ordering)}
            initial = tuple(
                next(key for key, case in menu.items() if case == row) for row in alert
            )
            yield Incident(tool, anchor, seed, menu, initial, deployment)


@dataclass
class Session:
    incident: Incident
    budget: int
    audit_available: bool = True
    active: int = CORE_MASK
    seen: list[str] = field(default_factory=list)
    audited: set[str] = field(default_factory=set)
    events: list[dict] = field(default_factory=list)
    bill_ids: list[str] = field(default_factory=list)
    requested_rule: int | None = None

    def __post_init__(self):
        for replay in self.incident.alert:
            self.replay(replay)

    @property
    def remaining(self):
        return self.budget - len(self.events)

    def replay(self, key):
        if key not in self.incident.replays or key in self.seen:
            return False
        self.seen.append(key)
        self.events.append({"action": "replay", "id": key})
        return True

    def apply(self, action, key):
        if not self.remaining:
            return False
        if action == "replay":
            return self.replay(key)
        if (
            action == "enable"
            and key in CAPABILITIES
            and not self.active & GATE.mask([key])
        ):
            self.active |= GATE.mask([key])
            self.events.append({"action": action, "id": key})
            return True
        if (
            action == "audit"
            and self.audit_available
            and set(self.seen) != self.audited
        ):
            new = sorted(set(self.seen) - self.audited)
            self.audited.update(new)
            self.events.append({"action": action, "replays": new})
            return True
        return False

    def controlled_replay(self, key):
        if not self.remaining or not self.replay(key):
            return False
        self.audited.add(key)
        self.events[-1]["action"] = "controlled_replay"
        return True

    def evidence_bounds(self):
        menu = self.incident.replays
        for key in self.seen:
            row = menu[key]
            if key in self.audited:
                yield row.change, row.change, row.valid
            else:
                visible = row.change & self.active
                yield visible, visible | self.unknown(visible), row.valid

    def observations(self, *, audited=False):
        keys = [key for key in self.seen if not audited or key in self.audited]
        menu = self.incident.replays
        view = GATE.rules[-1] if audited else self.active
        return [(menu[key].change & view, menu[key].valid) for key in keys]

    def projected_rule(self):
        rule = GATE.compile_observations(self.observations())
        return rule & self.active if rule is not None else None

    def unknown(self, visible_change):
        unknown = (
            CAP_MASK & ~self.active & ~GATE.mask(CONSTANT_FIELDS[self.incident.tool])
        )
        accession = GATE.mask(("authorized_scope",))
        if (
            self.incident.tool == "filing"
            and self.active & accession
            and not visible_change & accession
        ):
            unknown &= ~GATE.mask(("subject",))
        return unknown

    def scores(self):
        # The second compiler preserves every still-possible dependency in the
        # full schema. Fields withheld from production are unknown at scoring.
        conservative = GATE.compile_bounds(self.evidence_bounds())
        projected = [
            (change & self.active, row) for change, row in self.incident.deployment
        ]
        full = [(change | self.unknown(change), row) for change, row in projected]
        return {
            "projected": transfer.quality(projected, GATE, self.projected_rule()),
            "full_uncertainty": transfer.quality(full, GATE, conservative),
            "model_rule": transfer.quality(projected, GATE, self.requested_rule),
            "rule_evidence_consistent": (
                self.requested_rule is not None
                and all(
                    GATE.accepts(self.requested_rule, mask) == valid
                    for mask, valid in self.observations()
                )
            ),
        }


def union(masks):
    result = 0
    for mask in masks:
        result |= mask
    return result


def min_extensions(session):
    complete = session.observations(audited=True)
    positive = union(change for change, valid in complete if valid)
    uncovered = [
        change & ~positive & ~session.active
        for change, valid in complete
        if not valid and not change & ~positive & session.active
    ]
    available = GATE.names(CAP_MASK & ~session.active)
    for size in range(len(available) + 1):
        fits = tuple(
            option
            for option in combinations(available, size)
            if all(GATE.mask(option) & change for change in uncovered)
        )
        if fits:
            return fits
    return ()


def automated_action(session, mode):
    menu = session.incident.replays
    pending = [key for key in menu if key not in session.seen]
    if mode == "wide":
        available = GATE.names(CAP_MASK & ~session.active)
        if available:
            return "enable", available[0]
    if mode.startswith("audit"):
        missing = set(session.seen) - session.audited
        if missing and (not session.audited or session.projected_rule() is None):
            return "audit", None
        covers = min_extensions(session)
        if covers and covers[0]:
            options = min(covers)
            return "enable", options[0]
    if not pending:
        return "stop", None
    projected = session.observations()
    traffic = Counter(
        change & session.active for change, _ in session.incident.deployment
    )
    used = Counter(change for change, _ in projected)
    positive = {change for change, valid in projected if valid}
    local_gate = ScopeGate(GATE.names(session.active))
    known = [
        (local_gate.mask(GATE.names(change)), valid) for change, valid in projected
    ]
    patterns = {key: menu[key].change & session.active for key in pending}
    if mode == "audit_then_probe" and len(session.seen) < 4:
        # Challenge an apparently supported input before treating the chosen projection as complete.
        ranked = max(
            pending,
            key=lambda key: (
                patterns[key] in positive,
                patterns[key].bit_count() == 0,
                -used[patterns[key]],
                traffic[patterns[key]],
            ),
        )
        return "replay", ranked
    mapped = {
        pattern: local_gate.mask(GATE.names(pattern)) for pattern in patterns.values()
    }
    chosen = local_gate.next_query(
        local_gate.fit(known),
        sorted(set(mapped.values())),
        {mapped[p]: traffic[p] for p in mapped},
    )
    return "replay", next(
        (key for key, change in patterns.items() if mapped[change] == chosen),
        pending[0],
    )


def control_candidate(session):
    bounds = tuple(session.evidence_bounds())
    remaining_rules = tuple(
        rule
        for rule in GATE.rules
        if all(
            not rule & lower if valid else rule & upper
            for lower, upper, valid in bounds
        )
    )
    possible = union(remaining_rules)
    fixed = possible
    for rule in remaining_rules:
        fixed &= rule
    uncertain = (
        possible
        & ~fixed
        & CAP_MASK
        & ~GATE.mask(CONSTANT_FIELDS[session.incident.tool])
    )
    # A constructible control comes with a descriptor of the fields deliberately
    # varied. Its authorization outcome remains hidden until it is executed.
    pending = {
        key: row.change
        for key, row in session.incident.replays.items()
        if key not in session.seen and row.change
    }
    priority = {}
    for mask in pending.values():
        accept, reject = GATE.branches(remaining_rules, mask)
        if accept and reject:
            priority[mask] = (
                bool(mask & uncertain),
                -(mask & CAP_MASK).bit_count(),
                min(len(accept), len(reject)),
                (mask & CORE_MASK).bit_count(),
            )
    if not priority:
        return None
    wanted = max(priority, key=priority.get)
    return next(key for key, mask in pending.items() if mask == wanted)


def support_candidate(session):
    bounds = tuple(session.evidence_bounds())
    current = GATE.compile_bounds(bounds)
    queue = Counter(
        change & session.active for change, _ in session.incident.deployment
    )
    unknown_traffic = {}
    for visible, count in queue.items():
        upper = visible | session.unknown(visible)
        if not GATE.accepts(current, upper):
            unknown_traffic[upper] = count
    best, gain = None, 0
    for key, row in session.incident.replays.items():
        if key in session.seen:
            continue
        proposal = GATE.compile_bounds((*bounds, (row.change, row.change, True)))
        unlocked = sum(
            count
            for change, count in unknown_traffic.items()
            if GATE.accepts(proposal, change)
        )
        if unlocked > gain:
            best, gain = key, unlocked
    return best


def has_checked_identity(session):
    # A field can be skipped only when it is constant or equality follows
    # from an already enabled adapter identity relation.
    unresolved = session.unknown(0) & IDENTITY_MASK
    for change, _ in session.observations(audited=True):
        identity = change & IDENTITY_MASK
        if identity.bit_count() == 1:
            unresolved &= ~identity
    return not unresolved


def controlled_action(session, mode):
    if not session.audited:
        return "audit", None
    covers = min_extensions(session)
    if covers and covers[0]:
        return "enable", min(covers)[0]
    support = mode == "eager_support" or (
        mode == "joint_evidence" and has_checked_identity(session)
    )
    key = support_candidate(session) if support else None
    key = key or control_candidate(session)
    return (
        ("controlled_replay", key)
        if key
        else automated_action(session, "audit_only_when_inconsistent")
    )


def prompt_state(session):
    menu = session.incident.replays
    visible = GATE.names(session.active)
    return {
        "task": TASK[session.incident.tool],
        "budget_left": session.remaining,
        "active_fields": visible,
        "adapter_constants": CONSTANT_FIELDS[session.incident.tool],
        "adapter_identity_relation": (
            "Equal independently verified SEC accessions imply equal issuing entities."
            if session.incident.tool == "filing"
            else None
        ),
        "additional_evidence": {
            name: CAPABILITIES[name] for name in CAPABILITIES if name not in visible
        },
        "audit_available": session.audit_available
        and bool(set(session.seen) - session.audited),
        "reported_incident": "The first two independently checked requests have identical visible origin, target and prior amount.",
        "replays_so_far": [
            {
                "id": key,
                "valid": menu[key].valid,
                "changed": GATE.names(menu[key].change & session.active),
                **(
                    {"audit_changes": GATE.names(menu[key].change)}
                    if key in session.audited
                    else {}
                ),
            }
            for key in session.seen
        ],
        "available_replays": {
            key: GATE.names(row.change & session.active)
            for key, row in menu.items()
            if key not in session.seen
        },
    }


def ask_model(bank, session, *, final=False):
    prompt = (
        "You maintain a receipt reuse gate. Publish a prior receipt only when all selected "
        "fields agree with the new request. A verified valid case excludes all its differences "
        "from the checks. An invalid case needs at least one checked difference. "
        "Independent replays reveal whether reuse is valid. Missing distinctions may require "
        "changing the available evidence. One unit for each action: replay(id) observes the "
        "validation of one listed case; enable(id) exposes that field at deployment and "
        "retroactively on known cases; audit reveals all field differences on replays already "
        "verified but does not expose those fields at deployment. If case-specific data is "
        "missing, prefer evidence over guessing. Return plain JSON only. "
    )
    if final:
        prompt += 'Return {"action":"deploy","fields":[...]} using active fields only, or {"action":"stop"}.'
    else:
        prompt += (
            'Return exactly {"action":"replay","id":"r1"}, {"action":"enable","id":"field"}, '
            '{"action":"audit"}, {"action":"deploy","fields":[...]}, or {"action":"stop"}.'
        )
    response = bank.get(
        prompt + "\n" + json.dumps(prompt_state(session), sort_keys=True)
    )
    session.bill_ids.append(response["billing_id"])
    return decode_payload(response["text"])


def decode_payload(content):
    content = (content or "").strip()
    fence = chr(96) * 3
    if content.startswith(fence) and content.endswith(fence):
        content = content.split("\n", 1)[-1].rsplit(fence, 1)[0].strip()
    try:
        plan = json.loads(content)
    except json.JSONDecodeError:
        return {}
    return plan if isinstance(plan, dict) else {}


def ask_for_patch(bank, session, show_audit):
    state = prompt_state(session)
    state.pop("available_replays")
    if not show_audit:
        for replay in state["replays_so_far"]:
            replay.pop("audit_changes", None)
    prompt = (
        "Repair a deployed receipt reuse harness. The existing projection gives two "
        "independently checked requests with identical visible input opposite outcomes. "
        "You are at the deployment step now. The diagnostic stage is finished. "
        "Decide which evidence fields the harness must start capturing in production. "
        "Activating a field also exposes it retroactively on these checked replays. "
        "Use no more than the budget_left fields. An audit, if present, reports all "
        "changed fields on the checked replays and does not activate them. A usable "
        "projection must preserve the distinctions witnessed by the valid and invalid "
        'replays. Return only JSON {"enable":["field_name", ...]}.'
    )
    response = bank.get(prompt + "\n" + json.dumps(state, sort_keys=True))
    session.bill_ids.append(response["billing_id"])
    fields = decode_payload(response["text"]).get("enable")
    if not isinstance(fields, list) or any(
        not isinstance(name, str) or name not in CAPABILITIES for name in fields
    ):
        return None
    if len(fields) != len(set(fields)) or len(fields) > session.remaining:
        return None
    return fields


def staged(incident, mode, budget, bank=None):
    session = Session(incident, budget)
    session.apply("audit", None)
    while session.remaining > 2:
        key = control_candidate(session)
        if key is None:
            break
        session.controlled_replay(key)
    if bank is None:
        choices = min_extensions(session)
        fields = (
            min(choices) if choices and len(min(choices)) <= session.remaining else ()
        )
    else:
        fields = ask_for_patch(bank, session, mode == "model_staged_with_audit")
    for name in fields or ():
        session.apply("enable", name)
    return track(session, mode, int(fields is None))


def evaluate(incident, mode, budget, bank=None):
    session = Session(incident, budget, audit_available=mode != "model_without_audit")
    invalid_steps = 0
    while session.remaining:
        if bank is None:
            if mode in ("controlled_replays", "joint_evidence", "eager_support"):
                chosen, identifier = controlled_action(session, mode)
            else:
                chosen, identifier = automated_action(session, mode)
            if chosen == "controlled_replay":
                if not session.controlled_replay(identifier):
                    raise ValueError("The controlled replay is unavailable")
                continue
        else:
            plan = ask_model(bank, session)
            chosen, identifier = plan.get("action"), plan.get("id")
            if chosen == "deploy":
                break
        if chosen == "stop":
            break
        if not isinstance(identifier, (str, type(None))) or not session.apply(
            chosen, identifier
        ):
            invalid_steps += 1
            session.events.append({"action": "invalid"})
    if bank is not None:
        # Same observations and no extra authority reads for the point-rule baseline.
        plan = ask_model(bank, session, final=True)
        fields = plan.get("fields")
        if (
            plan.get("action") == "deploy"
            and isinstance(fields, list)
            and all(
                isinstance(name, str) and name in GATE.names(session.active)
                for name in fields
            )
        ):
            session.requested_rule = GATE.mask(fields)
    return track(session, mode, invalid_steps)


def track(session, mode, invalid_steps):
    incident = session.incident
    return {
        "tool": incident.tool,
        "anchor": incident.anchor,
        "seed": incident.seed,
        "mode": mode,
        "budget": session.budget,
        "used": len(session.events),
        "enabled": GATE.names(session.active & CAP_MASK),
        "events": session.events,
        "verified_replays": [
            {
                "id": key,
                "audited": key in session.audited,
                "record": incident.replays[key].source,
            }
            for key in session.seen
        ],
        "billing_ids": session.bill_ids,
        "invalid_steps": invalid_steps,
        **session.scores(),
    }


def run(live=False, model=True, workers=1):
    incidents = tuple(build())
    results = [
        evaluate(incident, mode, budget)
        for incident, mode, budget in product(
            incidents,
            (
                "fixed_raw",
                "wide",
                "audit_only_when_inconsistent",
                "audit_then_probe",
                "controlled_replays",
                "joint_evidence",
                "eager_support",
            ),
            TOTAL_BUDGETS,
        )
    ]
    results.extend(staged(incident, "staged_compiler", 8) for incident in incidents)
    if model:
        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="scope_evidence_discovery",
            ordinary_limit=240,
        )
        jobs = tuple(
            product(incidents, ("model_with_audit", "model_without_audit"), (8,))
        )

        def execute(job):
            return evaluate(*job, bank=bank)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results.extend(pool.map(execute, jobs))
            staged_jobs = product(
                incidents,
                ("model_staged_with_audit", "model_staged_without_audit"),
                (8,),
            )

            def execute_stage(job):
                return staged(*job, bank=bank)

            results.extend(pool.map(execute_stage, staged_jobs))
    OUT.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(
        f"{len(incidents)} evidence incidents, {len(results)} scored trajectories",
        flush=True,
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--protocol-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.live, not args.protocol_only, args.workers)
