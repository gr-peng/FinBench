"""Run versioned evidence purchases with a request-independent cache and explicit tariffs."""

from collections import Counter
from dataclasses import dataclass, replace

from vintage_paired_experiment import category
import vintage_paired_version as proof
from vintage_stream_data import ANSWER, BLOCK_SIZE, POINT


@dataclass(frozen=True)
class Tariffs:
    snapshot: int
    block: int
    index: int


@dataclass(frozen=True)
class Strategy:
    share_values: bool = True
    share_answers: bool = True
    use_prior: bool = False
    allow_whole_answer: bool = True
    acquire_snapshot: bool = False
    index: str = "never"
    regions: str = "never"
    break_even: bool = False


ALL_POINTS = Strategy(allow_whole_answer=False)
HYBRID = Strategy()
REGIONAL = Strategy(use_prior=True, regions="retain")
STRATEGIES = {
    "isolated": Strategy(share_values=False, share_answers=False),
    "results_only": Strategy(share_values=False),
    "shared_points": ALL_POINTS,
    "shared_hybrid": HYBRID,
    "snapshot": Strategy(acquire_snapshot=True),
    "regional": REGIONAL,
    "regional_request_only": replace(REGIONAL, regions="current_request"),
    "regional_no_old_answer": replace(REGIONAL, use_prior=False),
    "index_upfront": Strategy(use_prior=True, index="upfront"),
    "index_on_demand": replace(REGIONAL, index="on_demand"),
    "point_break_even": replace(ALL_POINTS, break_even=True),
    "hybrid_break_even": replace(HYBRID, break_even=True),
    "regional_break_even": replace(REGIONAL, break_even=True),
}


class Source:
    """All truth-bearing methods are purchases, or free observations supplied by the request."""

    def __init__(self, older, current):
        self._earlier = older
        self._current = current

    def endpoints(self, keys):
        return {k: self._current[k] for k in (keys[0], keys[-1])}

    def cell(self, key):
        return self._current[key]

    def snapshot(self):
        return self._current.copy()

    def answer(self, request):
        word = tuple(category(self._current[k], request.band) for k in request.keys)
        return proof.output(word, 3, request.cutoff)

    def unchanged(self):
        return {k for k, raw in self._earlier.items() if raw == self._current.get(k)}

    def block_unchanged(self, start):
        return all(k in self._earlier and self._earlier[k] == self._current.get(k)
                   for k in range(start, start + BLOCK_SIZE))


class Stream:
    def __init__(self, source, earlier, fees, strategy):
        self.source = source
        self.earlier = earlier
        self.fees = fees
        self.strategy = strategy
        self.raw = {}
        self.answers = {}
        self.verified_equal = set()
        self.blocks = set()
        self.indexed = self.loaded = False
        self.read_keys = set()
        self.metrics = Counter()
        self.old_cache = earlier.raw

    @property
    def cost(self):
        return self.metrics["cost"]

    def tally(self, price, name):
        self.metrics["cost"] += price
        self.metrics[name] += 1

    def download(self):
        self.tally(self.fees.snapshot, "snapshot")
        self.raw.update(self.source.snapshot())
        self.loaded = True

    def purchase(self, price, name):
        if self.strategy.break_even and not self.loaded and self.cost + price >= self.fees.snapshot:
            self.download()
            return False
        self.tally(price, name)
        return True

    def transfer(self, keys):
        for key in keys:
            self.verified_equal.add(key)
            if key in self.old_cache and key not in self.raw:
                self.raw[key] = self.old_cache[key]
                self.metrics["transferred_cells"] += 1

    def index(self):
        if not self.indexed and self.purchase(self.fees.index, "index"):
            self.indexed = True
            self.transfer(self.source.unchanged())

    def check_region(self, block, request):
        if not self.purchase(self.fees.block, "region"):
            return
        self.blocks.add(block)
        if self.source.block_unchanged(block):
            scope = set(range(block, block + BLOCK_SIZE))
            if self.strategy.regions == "current_request":
                scope.intersection_update(request.keys)
            self.transfer(scope)
        else:
            self.metrics["regions_changed"] += 1

    def best_region(self, unknown):
        options = {}
        for k in unknown:
            if k in self.old_cache:
                start = k // BLOCK_SIZE * BLOCK_SIZE
                if start not in self.blocks:
                    options[start] = options.get(start, 0) + 1
        if not options:
            return None, 0
        block = min(options, key=lambda k: (-options[k], k))
        return block, options[block]

    def possible(self, request, *, use_prior=True):
        keys, band = request.keys, request.band
        obs = tuple(1 << category(self.raw[k], band) if k in self.raw else proof.ALL for k in keys)
        cached = self.earlier.receipts.get((request.old_keys, band)) if self.strategy.use_prior and use_prior else None
        if cached is None or not self.verified_equal.intersection(request.old_keys):
            return proof.support((), obs, 0, None, 3, request.cutoff)
        old = tuple(1 << category(self.old_cache[k], band) if k in self.old_cache else proof.ALL
                    for k in request.old_keys)
        suspect = sum(1 << i for i, k in enumerate(request.old_keys) if k not in self.verified_equal)
        return proof.support(old, obs, suspect, cached, 3, request.cutoff)

    def emit(self, request, answer, exact=False):
        actual = self.source.answer(request)
        if not exact and self.possible(request) != 1 << answer:
            self.metrics["unsupported"] += 1
        if answer != actual:
            self.metrics["wrong"] += 1
        if self.strategy.share_answers:
            self.answers[request.result_key] = answer
        return answer

    def run(self, request):
        self.metrics["requests"] += 1
        if not self.strategy.share_values:
            self.raw.clear()
        self.raw.update(self.source.endpoints(request.keys))
        key = request.result_key
        if key in self.answers:
            self.metrics["answer_hits"] += 1
            if self.answers[key] != self.source.answer(request):
                raise ValueError("A version-local certified answer changed")
            return self.answers[key]
        if self.strategy.acquire_snapshot and not self.loaded:
            self.download()
        if self.strategy.index == "upfront" and not self.indexed and not self.loaded:
            self.index()
        while True:
            candidates = self.possible(request)
            if candidates == 0:
                raise ValueError("Evidence from trusted operations contradicts the current archive")
            if candidates.bit_count() == 1:
                self.metrics["proven"] += 1
                if self.strategy.use_prior and self.possible(request, use_prior=False).bit_count() > 1:
                    self.metrics["prior_answer_stops"] += 1
                return self.emit(request, candidates.bit_length() - 1)
            unknown = [k for k in request.keys if k not in self.raw]
            potential = sum(k in self.old_cache for k in unknown)
            block, active = self.best_region(unknown)
            buy_index = self.strategy.index == "on_demand" and not self.indexed and self.fees.index < potential * POINT
            buy_block = self.strategy.regions != "never" and block is not None and self.fees.block < active * POINT
            action = int(buy_block) if not buy_index else 2
            if action == 2:
                self.index()
            elif action == 1:
                self.check_region(block, request)
            elif self.strategy.allow_whole_answer and ANSWER < len(unknown) * POINT:
                if self.purchase(ANSWER, "full_answer"):
                    return self.emit(request, self.source.answer(request), exact=True)
            else:
                shape = tuple(0 if k in self.raw else proof.monitor.UNKNOWN for k in request.keys)
                next_key = request.keys[proof.monitor.middle(shape, [i for i, k in enumerate(request.keys) if k not in self.raw])]
                if self.purchase(POINT, "point"):
                    self.metrics["point_repeats"] += int(next_key in self.read_keys)
                    self.read_keys.add(next_key)
                    self.raw[next_key] = self.source.cell(next_key)
