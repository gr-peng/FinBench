"""Execute and certify sequential cell purchases against partially observed vintage histories."""

from functools import lru_cache
import sqlite3

from receipt_interface_repair import scalar
from vintage_probe_writer import FIELDS

FULL = 200


def cutoffs(g):
    return (0, *sorted({1, (g + 1) // 2, g}))


def truth(world, q):
    t = world.bit_length()
    return (100 + t if t else 0) if not q else 300 + int(t >= q)


def oracle_by_transitions(world, g, q):
    levels = [(world >> p) & 1 for p in range(g)] + [0]
    latest = max((p for p in range(1, g + 1) if levels[p] != levels[p - 1]), default=0)
    if q:
        return 300 + int(latest >= q)
    return 100 + latest if latest else 0


def positions(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


@lru_cache(maxsize=32768)
def state(g, q, known, differences, fee):
    all_bits = (1 << (g + 1)) - 1
    unknown = all_bits ^ known
    relevant = unknown & ~((1 << max(0, q - 1)) - 1)
    non_equal_or_unknown = unknown | differences
    return dict(kind=int(bool(q)), q=q, g=g, eq=int(not differences & 1),
                right=non_equal_or_unknown.bit_length(), diff=differences.bit_length()-1,
                lo=(relevant & -relevant).bit_length()-1 if relevant else 0,
                hi=relevant.bit_length()-1 if relevant else 0,
                n=relevant.bit_count(), paid=known.bit_count()-2, fee=fee,
                known=known, different=differences)


def certificate(s):
    d = s["diff"]
    if s["kind"]:
        if d >= s["q"] - 1:
            return 301
        return None if s["n"] else 300
    if not s["n"] or d >= s["hi"]:
        return 101 + d if d >= 0 else 0
    return None


def minimum_cost(g, world, q, fee):
    """Minimum cost of a certificate for this particular hidden history, allowing a full read."""
    if not q:
        cells = g - max(1, world.bit_length() - 1)
    elif q == 1 and world & 1:
        cells = 0
    elif world >> (q - 1):
        cells = 1
    else:
        cells = g - max(1, q - 1)
    return min(cells, fee)


def exact_or_probe(s, *, ascending=False, limit=False):
    certain = certificate(s)
    if certain is not None:
        return certain
    if limit and s["n"] > s["fee"]:
        return FULL
    return s["lo"] if ascending and s["kind"] else s["hi"]


class SqlPolicy:
    def __init__(self, obj):
        self.db = sqlite3.connect(":memory:")
        self.error = None
        try:
            if not isinstance(obj, dict) or set(obj) != {"action"}:
                raise ValueError("Expected one action expression")
            self.query = "SELECT (" + "".join(scalar(obj["action"], {":" + k for k in FIELDS}, bitwise=True)) + ")"
            self.db.execute("EXPLAIN " + self.query, dict.fromkeys(FIELDS, 0))
        except (ValueError, sqlite3.Error) as exc:
            self.error = str(exc)

    def __call__(self, s):
        if self.error is None:
            try:
                return self.db.execute(self.query, s).fetchone()[0]
            except sqlite3.Error:
                pass
        return None

    def close(self):
        self.db.close()


def classify(action, s):
    if type(action) is not int:
        return "invalid"
    if action == FULL:
        return "full"
    if 0 < action < s["g"] and not s["known"] & (1 << action):
        return "probe"
    if s["kind"]:
        emit = action in (300, 301)
    else:
        emit = action == 0 or 100 < action <= 100 + s["g"]
    return "emit" if emit else "invalid"


def run(decide, g, world, q, fee, *, guard=False, trace=None):
    """Count model proposals separately from unsupported answers actually returned."""
    known = 1 | (1 << g)
    wrong_action, protected = 0, 0
    target = truth(world, q)
    while True:
        s = state(g, q, known, known & world, fee)
        action = decide(s)
        move = classify(action, s)
        unsupported = move == "emit" and action != certificate(s)
        wrong_action += int(move == "invalid")
        if trace is not None:
            trace.append(dict(known=known, different=known & world, action=action, move=move))
        if guard and (move == "invalid" or unsupported):
            action = exact_or_probe(s, limit=True)
            move = classify(action, s)
            protected += 1
            unsupported = False
        if move == "probe":
            known |= 1 << action
            continue
        full = move in ("invalid", "full")
        return dict(requests=1, wrong=int(not full and action != target), unsupported=int(unsupported),
                    invalid=wrong_action, protected=protected, cells=s["paid"], full=int(full),
                    cost=s["paid"] + fee * full)


def check_certificates(gaps):
    checked = {}
    for g in gaps:
        states = histories = minimums = 0
        for q in range(g + 1):
            groups = {}
            minimum = {world: g + 1 for world in range(1 << g)}
            for world in range(1 << g):
                label = oracle_by_transitions(world, g, q)
                if truth(world, q) != label:
                    raise ValueError("Transition oracle and mask disagree")
                histories += 1
                for chosen in range(1 << (g - 1)):
                    known = 1 | (chosen << 1) | (1 << g)
                    groups.setdefault((known, world & known), set()).add(label)
            for (known, obs), outputs in groups.items():
                predicted = certificate(state(g, q, known, obs, 20))
                if predicted != (next(iter(outputs)) if len(outputs) == 1 else None):
                    raise ValueError("Stopping condition disagrees with all completions")
                states += 1
                if predicted is not None:
                    hidden = ((1 << g) - 1) & ~known
                    sub = hidden
                    while True:
                        w = obs | sub
                        minimum[w] = min(minimum[w], known.bit_count() - 2)
                        if sub == 0:
                            break
                        sub = (sub - 1) & hidden
            for w, n in minimum.items():
                for fee in (2, 4, 20):
                    if minimum_cost(g, w, q, fee) != min(n, fee):
                        raise ValueError("Certificate cost disagrees with exhaustive search")
                    minimums += 1
        checked[str(g)] = dict(partial_states=states, labeled_histories=histories, per_history_minima=minimums)
    return checked


class LearnedTree:
    """Bayes decision tree using additive smoothing, exact certificates and integer costs."""

    def __init__(self, patterns):
        @lru_cache(maxsize=None)
        def mass(g, known, diff):
            return sum(1 + patterns.get((g, w), 0) for w in range(1 << g) if w & known == diff)

        @lru_cache(maxsize=None)
        def solve(g, q, fee, known, diff):
            s = state(g, q, known | (1 << g), diff, fee)
            certain = certificate(s)
            if certain is not None:
                return 0, certain
            total = mass(g, known, diff)
            best_cost, best_action = total * fee, FULL
            start = max(1, q - 1 if q else diff.bit_length())
            for p in reversed(range(start, g)):
                bit = 1 << p
                if known & bit:
                    continue
                yes = solve(g, q, fee, known | bit, diff | bit)[0]
                no = solve(g, q, fee, known | bit, diff)[0]
                expected_numerator = total + yes + no
                if expected_numerator < best_cost or (expected_numerator == best_cost and best_action == FULL):
                    best_cost, best_action = expected_numerator, p
            return best_cost, best_action

        self.solve = solve

    def __call__(self, s):
        return self.solve(s["g"], s["q"], s["fee"], s["known"] ^ (1 << s["g"]), s["different"])[1]
