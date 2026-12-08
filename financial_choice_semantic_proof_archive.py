"""Carry a proved optimum from one authorized semantic portfolio to another."""

import json
from base64 import b64decode, b64encode
from dataclasses import dataclass
from functools import cache
from hmac import digest
from itertools import groupby
from os import urandom

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from financial_choice_semantic_proof_vault import is_reference
from finch_release_revalidation import commitment, encoding, sign, verify
from finch_symbolic_exposure import Diagram, DiagramCapacity

RECEIPT = "semantic-portfolio-optimum/v1"
TRANSPORT = "semantic-portfolio-optimum/v2"
DOMINANCE = "semantic-portfolio-optimum/v3"


@dataclass(frozen=True)
class ProofScope:
    context: str
    caps: tuple
    horizon: int
    probes: tuple
    products: tuple

    @property
    def body(self):
        return self.context, self.caps, self.horizon, self.probes, self.products

    def restricts(self, earlier):
        return self.context == earlier.context and self.resources_restrict(earlier)

    def resources_restrict(self, earlier, *, weaker_replies=False):
        if (self.horizon > earlier.horizon
                or any(current > previous for current, previous in zip(self.caps, earlier.caps, strict=True))):
            return False
        return restricts(self.products, earlier.products) and (
            restricts(self.probes, earlier.probes) or weaker_replies and _probe_matching(earlier.probes, self.probes)
        )


def restricts(current, previous):
    older = {name: (fee, facts) for name, fee, *facts in previous}
    for name, fee, *facts in current:
        archived = older.get(name)
        if archived is None or fee < archived[0] or facts != archived[1]:
            return False
    return True


def _probe_matching(previous, current):
    """Injectively match each current probe to a cheaper, at least as informative prior probe."""
    if len(current) > len(previous):
        return False

    def informative(older, newer):
        (old_profile, _), old_fee = older
        (new_profile, _), new_fee = newer
        old, new = dict(old_profile), dict(new_profile)
        return old_fee <= new_fee and old.keys() == new.keys() and any(
            all({answer ^ flip for answer in bits} <= set(new[label]) for label, bits in old.items())
            for flip in (False, True)
        )

    choices = [tuple(i for i, old in enumerate(previous) if informative(old, new)) for new in current]
    owners = {}

    def assign(slot, visited):
        for i in choices[slot]:
            if i in visited:
                continue
            visited.add(i)
            if i not in owners or assign(owners[i], visited):
                owners[i] = slot
                return True
        return False

    return all(assign(slot, set()) for slot in sorted(range(len(current)), key=lambda i: len(choices[i])))


def proof_scope(key, conditions, caps, horizon, probes, products):
    context = sign(key, ("semantic-portfolio-context/v1", conditions))
    questions = tuple((name, item.fee, tuple((candidate, tuple(sorted(answers)))
                       for candidate, answers in sorted(item.answers.items()))) for name, item in sorted(probes.items()))
    catalogue = tuple(sorted((item.name, item.fee, item.kind, tuple(sorted(item.roles))) for item in products))
    return ProofScope(context, caps, horizon, questions, catalogue)


def issue(key, scope, origin, optimum):
    body = RECEIPT, scope.body, origin, None if optimum is None else (optimum["coverage"], optimum["cost"])
    return body, sign(key, body)


def _read_receipt(key, receipt, domain):
    if type(receipt) is not tuple or len(receipt) != 2 or type(receipt[0]) is not tuple or type(receipt[1]) is not str:
        raise ValueError("Invalid semantic receipt envelope")
    return verify(key, receipt, domain)


def previous_bound(key, receipt, scope):
    if receipt is None:
        return "missing", None
    try:
        encoded, origin, optimum = _read_receipt(key, receipt, RECEIPT)
        if not scope.restricts(ProofScope(*encoded)):
            return "incompatible", None
    except (TypeError, ValueError):
        return "invalid", None
    return "eligible", (origin, optimum)


def matching_roles(earlier, current, proposed):
    """Check the shape of a proposed map from earlier role names to current names."""
    if proposed is None and set(earlier) == set(current):
        return {role: role for role in earlier}
    if (type(proposed) is dict and proposed.keys() == set(earlier)
            and all(type(role) is str for role in proposed.values()) and set(proposed.values()) == set(current)
            and len(earlier) == len(current)):
        return proposed
    return None


def _anonymous_items(items):
    """Match interchangeable resources injectively, starting at the cheapest tier."""
    return tuple(((kind, i), fee) for kind, instances in groupby(sorted(items), key=lambda item: item[0])
                 for i, (_, fee) in enumerate(instances))


def _align_diagram(old, source_roles, receiving_order):
    """Reorder existing decision and obligation roots together under a field bijection."""
    ranks = {role: index for index, role in enumerate(receiving_order)}
    variables = tuple(ranks[role] for role in source_roles)
    diagram = Diagram(old.max_nodes)

    @cache
    def move(root):
        if root < 2:
            return root
        previous, low, high = old.nodes[root]
        position = variables[previous]
        left, right = move(low), move(high)
        if all(child < 2 or diagram.nodes[child][0] > position for child in (left, right)):
            return diagram.node(position, left, right)
        selector = diagram.node(position, 0, 1)
        return diagram.unite(diagram.intersect(diagram.negate(selector), left), diagram.intersect(selector, right))

    return diagram, move


@dataclass(frozen=True)
class Behavior:
    scope: ProofScope
    environment: str
    diagram: Diagram
    permissions: dict
    obligations: dict

    def export(self):
        """Serialize the reachable nodes once, shared between all signed roots."""
        nodes = [None, None]

        @cache
        def copy(root):
            if root < 2:
                return root
            role, low, high = self.diagram.nodes[root]
            node = role, copy(low), copy(high)
            nodes.append(node)
            return len(nodes) - 1

        permissions = {label: copy(root) for label, root in sorted(self.permissions.items())}
        obligations = {label: copy(root) for label, root in sorted(self.obligations.items())}
        return nodes, permissions, obligations


def behavioral_scope(key, planner, targets, source_terms, rates, caps, horizon, probes, products, labels, order=None):
    """Bind a conditioned decision problem in the earlier vocabulary and variable order."""
    certificate = planner.certificate
    roles = certificate.quote.required
    receiving = roles if order is None else order
    names = tuple(labels[role] for role in receiving)
    if roles == receiving:
        diagram = planner.diagram

        def move(root):
            return root
    else:
        diagram, move = _align_diagram(planner.diagram, roles, receiving)

    @cache
    def identify(root):
        if root < 2:
            return root
        index, low, high = diagram.nodes[root]
        return commitment((names[index], identify(low), identify(high)))

    paid = sorted((labels[role], value) for role, value in zip(roles, certificate.fixed, strict=True))
    permissions = {action: move(certificate.good[action]) for action in planner.actions}
    obligations = {label: move(root) for label, root in targets.items()}
    minimum = sorted((label, identify(root)) for label, root in permissions.items())
    protected = sorted((label, identify(root)) for label, root in obligations.items())
    prices = sorted((labels[role], value) for role, value in rates.items())
    behavior = source_terms, paid, minimum, protected, prices
    context = sign(key, ("semantic-portfolio-behavior/v2", behavior))
    environment = sign(key, ("semantic-portfolio-environment/v3", source_terms, paid, prices))
    questions = _anonymous_items((tuple((candidate, tuple(sorted(bits))) for candidate, bits in sorted(p.answers.items())), p.fee)
                                 for p in probes.values())
    catalogue = _anonymous_items(((p.kind, tuple(sorted(labels[role] for role in p.roles))), p.fee) for p in products)
    return Behavior(ProofScope(context, caps, horizon, questions, catalogue), environment, diagram, permissions, obligations)


def issue_transport(key, scope, roles, origin, optimum):
    value = None if optimum is None else (optimum["coverage"], optimum["cost"])
    body = TRANSPORT, roles, scope.body, origin, value
    return body, sign(key, body)


def transport_bound(key, receipt, roles, proposed, build_scope):
    try:
        earlier, encoded, origin, optimum = _read_receipt(key, receipt, TRANSPORT)
        alignment = matching_roles(earlier, roles, proposed)
        if alignment is None:
            return "alignment_mismatch", None
        mapped = build_scope(alignment, earlier).scope
        if not mapped.restricts(ProofScope(*encoded)):
            return "incompatible", None
    except (TypeError, ValueError):
        return "invalid", None
    return "eligible", (origin, optimum)


def _graph_key(key):
    return AESGCM(digest(key, b"semantic-portfolio-graph/v3", "sha256"))


def issue_dominance(key, behavior, roles, origin, optimum):
    value = None if optimum is None else (optimum["coverage"], optimum["cost"])
    header = DOMINANCE, roles, behavior.scope.body, behavior.environment
    nonce = urandom(12)
    sealed = _graph_key(key).encrypt(nonce, encoding(behavior.export()), encoding((*header, origin, value)))
    body = (*header, b64encode(nonce + sealed).decode("ascii"), origin, value)
    return body, sign(key, body)


def _implication(lhs, rhs, remaining):
    """Compare two diagrams in the same order without constructing their product diagram."""
    @cache
    def entails(left, right):
        if remaining[0] is not None:
            if not remaining[0]:
                raise DiagramCapacity("The paired proof traversal reached its symbolic budget")
            remaining[0] -= 1
        if left == 0 or right == 1:
            return True
        if left == 1 or right == 0:
            return False
        lv, ll, lh = lhs[left]
        rv, rl, rh = rhs[right]
        if lv < rv:
            return entails(ll, right) and entails(lh, right)
        if rv < lv:
            return entails(left, rl) and entails(left, rh)
        return entails(ll, rl) and entails(lh, rh)

    return entails


def dominance_bound(key, receipt, roles, proposed, build_scope):
    try:
        earlier, encoded, env, sealed, origin, optimum = _read_receipt(key, receipt, DOMINANCE)
        alignment = matching_roles(earlier, roles, proposed)
        if alignment is None:
            return "alignment_mismatch", None, None
        current = build_scope(alignment, earlier)
        archived = ProofScope(*encoded)
        if current.environment != env:
            return "incompatible", None, None
        exact_terms = current.scope.resources_restrict(archived)
        if not exact_terms and not current.scope.resources_restrict(archived, weaker_replies=True):
            return "incompatible", None, None
        if current.scope.context == archived.context:
            return "eligible", (origin, optimum), "equivalent" if exact_terms else "one_way"
        capsule = b64decode(sealed, validate=True)
        plain = _graph_key(key).decrypt(capsule[:12], capsule[12:], encoding((DOMINANCE, earlier, encoded, env, origin, optimum)))
        nodes, permissions, obligations = json.loads(plain)
        remaining = [current.diagram.max_nodes]
        new_implies_old = _implication(current.diagram.nodes, nodes, remaining)
        if any(action not in permissions or not new_implies_old(root, permissions[action])
               for action, root in current.permissions.items()):
            return "permission_expanded", None, None
        old_implies_new = _implication(nodes, current.diagram.nodes, remaining)
        if (obligations.keys() != current.obligations.keys()
                or any(not old_implies_new(root, current.obligations[label]) for label, root in obligations.items())):
            return "obligation_weakened", None, None
    except (TypeError, ValueError, InvalidTag):
        return "invalid", None, None
    return "eligible", (origin, optimum), "one_way"


def reaches_bound(plan, bound):
    direct = (-1, 0) if plan is None else (plan.coverage, -plan.cost)
    ceiling = (-1, 0) if bound is None else (bound[0], -bound[1])
    return direct >= ceiling


def lookup_archive(candidates, limits, direct, check, resolve=None, *, addresses=None):
    """Accept only authenticated, comparable receipts that certify the live direct plan."""
    stats = {"archive_received": len(candidates) if type(candidates) is tuple else 0,
             "archive_bytes": 0, "archive_checked": 0, "archive_value_skips": 0}
    if type(candidates) is not tuple or len(candidates) > limits["count"]:
        return "archive_limit", None, None, None, stats
    try:
        stats["archive_bytes"] = len(encoding(candidates))
    except (TypeError, ValueError):
        return "archive_invalid", None, None, None, stats
    if stats["archive_bytes"] > limits["bytes"]:
        return "archive_limit", None, None, None, stats
    remaining = limits.get("resolved_bytes")
    if remaining is not None:
        stats.update(archive_object_bytes=0, archive_reference_found=0, archive_reference_missing=0,
                     archive_reference_invalid=0, archive_reference_limit=0, archive_reference_used=0)
    target = None if direct is None else (direct.coverage, direct.cost)
    for item in candidates:
        if type(item) is not tuple or len(item) != 2:
            continue
        receipt, alignment = item
        reference = is_reference(receipt)
        if reference and resolve is None:
            continue
        if not reference and (type(receipt) is not tuple or len(receipt) != 2 or type(receipt[0]) is not tuple
                              or len(receipt[0]) != 7 or receipt[0][0] != DOMINANCE):
            continue
        # Claimed values only rule out work. Authentication and implication still gate every hit.
        if limits["policy"] == "match" and receipt[0][-1] != target:
            stats["archive_value_skips"] += 1
            continue
        if reference:
            outcome, receipt, loaded = resolve(receipt, remaining)
            stats[f"archive_reference_{outcome}"] += 1
            stats["archive_object_bytes"] += loaded
            remaining -= loaded
            if outcome != "found":
                continue
            if addresses is not None:
                addresses.append(item[0][0][1])
        elif remaining is not None:
            size = len(encoding(receipt))
            if size > remaining:
                continue
            remaining -= size
            stats["archive_object_bytes"] += size
        stats["archive_checked"] += 1
        try:
            _, prior, relation = check(receipt, alignment)
        except DiagramCapacity:
            continue
        if prior is not None and prior[1] == target:
            if reference:
                stats["archive_reference_used"] = 1
                stats["archive_reference_address"] = item[0][0][1]
            return "eligible", prior, relation, receipt, stats
    return "archive_miss", None, None, None, stats
