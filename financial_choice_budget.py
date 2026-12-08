"""Durable verification budgets and upper bounds for a baseline purchase suffix."""

from dataclasses import dataclass

BUDGET_STAGES = ("budget_base", "budget_greedy", "budget_reserve", "budget_packed", "budget_complete")
DEFERRED_STAGE = "budget_defer"
BRANCH_STAGES = ("budget_partial", "budget_branch")
RELEASE_STAGE = "budget_release"
HYBRID_STAGE = "budget_branch_release"
RELEASE_STAGES = (RELEASE_STAGE, HYBRID_STAGE)
BUDGET_CONTROLLERS = (*BUDGET_STAGES, DEFERRED_STAGE, *BRANCH_STAGES, *RELEASE_STAGES)


def reserve_bound(prices, ceiling, *, packed):
    """Bound the affordable sum of one-use products in a fixed catalog."""
    bound = min(ceiling, sum(prices))
    if bound <= 0 or not packed or bound > 10000:
        return max(0, bound)
    reachable = 1
    mask = (1 << (bound + 1)) - 1
    for price in prices:
        if price <= bound:
            reachable |= (reachable << price) & mask
    return reachable.bit_length() - 1


@dataclass
class VerificationBudget:
    db: object
    attempt: str
    ceiling: int
    prior: int
    attempt_cap: int | None = None
    future_reserve: int = 0
    base: int = 0
    extra: int = 0
    products: int = 0
    seq: int = 0
    omitted: int = 0
    explored: int = 0
    tariff_budget: bool = False
    rebates: int = 0
    terminal_cash: int = 0
    shared_premiums: int = 0
    prior_semantic: int = 0

    @classmethod
    def open(cls, db, attempt, ceiling, *, attempt_cap=None, future_reserve=0, reference_budget=False,
             tariff_budget=False, aggregate_budget=False, shared_premiums=0, prior_semantic=0):
        read, = db.execute("SELECT coalesce(sum(fee),0) FROM verification_reads").fetchone()
        purchases, = db.execute("SELECT coalesce(sum(fee),0) FROM evidence_spend").fetchone()
        if read + purchases + shared_premiums + prior_semantic > ceiling:
            raise ValueError("The stored verification debits exceed the authorized ceiling")
        omitted = explored = rebates = terminal = advance = 0
        prior = read + purchases
        if reference_budget:
            omitted, = db.execute(
                "SELECT (SELECT coalesce(sum(fee),0) FROM evidence_reference) + "
                "(SELECT coalesce(sum(fee),0) FROM evidence_reference_reads)"
            ).fetchone()
            explored, terminal = db.execute(
                "SELECT coalesce(sum(CASE WHEN kind='explore' THEN fee END),0), "
                "coalesce(sum(CASE WHEN kind IN ('terminal','menu_probe','reference_terminal') THEN fee END),0) "
                "FROM verification_reads"
            ).fetchone()
            if tariff_budget:
                rebates, logical_explore = db.execute(
                    "SELECT coalesce(sum(tariff.delta),0), "
                    "coalesce(sum(CASE WHEN entry.kind='explore' THEN tariff.delta END),0) "
                    "FROM verification_tariffs AS tariff JOIN verification_reads AS entry USING(attempt,seq)"
                ).fetchone()
                explored += logical_explore
                if aggregate_budget:
                    advance, = db.execute(
                        "SELECT (SELECT coalesce(sum(fee),0) FROM evidence_advances) - "
                        "(SELECT coalesce(sum(fee),0) FROM evidence_reused) + "
                        "(SELECT coalesce(sum(fee),0) FROM evidence_spend WHERE result IN ('tail','tail_permit','exact'))"
                    ).fetchone()
                prior += rebates - terminal - advance
            shadow = prior if tariff_budget else prior - terminal
            if explored > omitted or shadow + omitted - explored > ceiling:
                raise ValueError("The reference verification balance is inconsistent")
        return cls(db, attempt, ceiling, prior, attempt_cap=attempt_cap, future_reserve=future_reserve,
                   omitted=omitted, explored=explored, tariff_budget=tariff_budget, rebates=rebates,
                   terminal_cash=terminal + advance if tariff_budget else 0, shared_premiums=shared_premiums,
                   prior_semantic=prior_semantic)

    @property
    def remaining(self):
        return self.ceiling - self.prior - self.base - self.extra - self.products

    @property
    def cash_remaining(self):
        return self.remaining + self.rebates - self.terminal_cash - self.shared_premiums - self.prior_semantic

    @property
    def baseline_remaining(self):
        shadow = self.remaining + self.extra
        return shadow if self.attempt_cap is None else min(shadow, self.attempt_cap - self.base - self.products)

    @property
    def ordinary_remaining(self):
        return min(self.remaining, self.baseline_remaining)

    @property
    def supplemental_remaining(self):
        return max(0, self.remaining - self.future_reserve)

    @property
    def reference_supplemental_remaining(self):
        return max(0, self.supplemental_remaining - self.omitted + self.explored)

    @property
    def exploration_remaining(self):
        return min(self.supplemental_remaining, self.omitted - self.explored)

    def read(self, role, fee, *, supplemental=False, exploratory=False, terminal=False, cash_fee=None, lane=None):
        available = self.supplemental_remaining if supplemental else self.ordinary_remaining
        if exploratory:
            if not supplemental:
                raise ValueError("Only supplemental reads can use the exploration account")
            available = self.exploration_remaining
        if terminal and (not supplemental or exploratory or self.future_reserve):
            raise ValueError("Only terminal supplemental reads can use the released balance")
        if lane is not None and (not terminal or not self.tariff_budget or lane not in ("menu_probe", "reference_terminal")):
            raise ValueError("Menu proof reads require the terminal tariff account")
        paid = fee if cash_fee is None else cash_fee
        if not 0 < paid <= fee or (paid != fee and (not self.tariff_budget or terminal)):
            raise ValueError("Invalid live price for a reference read")
        terminal_cash = terminal and self.tariff_budget
        if terminal_cash:
            available = self.cash_remaining
        if fee > available or paid > self.cash_remaining:
            return False
        kind = lane or ("terminal" if terminal else "explore" if exploratory else "supplement" if supplemental else "base")
        self.db.execute("INSERT INTO verification_reads VALUES (?,?,?,?,?)",
                        (self.attempt, self.seq, role, kind, paid))
        if paid < fee:
            self.db.execute("INSERT INTO verification_tariffs VALUES (?,?,?)", (self.attempt, self.seq, fee - paid))
            self.rebates += fee - paid
        self.seq += 1
        if terminal_cash:
            self.terminal_cash += paid
        elif supplemental:
            self.extra += fee
            self.explored += fee if exploratory else 0
        else:
            self.base += fee
        return True

    def buy(self, fee, *, reuse=False):
        if fee > self.ordinary_remaining or (not reuse and fee > self.cash_remaining):
            raise ValueError("The quote exceeds the remaining verification budget")
        self.products += fee
        if reuse:
            self.terminal_cash -= fee

    def advance(self, fee):
        if not self.tariff_budget or fee > self.cash_remaining:
            raise ValueError("An aggregate advance exceeds the signed cash balance")
        self.terminal_cash += fee


def initialize(db, *, tariff_budget=False):
    db.execute("""
        CREATE TABLE verification_reads (
            attempt TEXT NOT NULL REFERENCES jobs(attempt), seq INTEGER NOT NULL,
            role TEXT NOT NULL, kind TEXT NOT NULL, fee INTEGER NOT NULL CHECK(fee > 0),
            PRIMARY KEY(attempt, seq)
        )
    """)
    if tariff_budget:
        db.execute("CREATE TABLE verification_menus (attempt TEXT PRIMARY KEY REFERENCES jobs(attempt), "
                   "lease INTEGER NOT NULL, status TEXT NOT NULL)")
        db.execute("""
            CREATE TABLE verification_tariffs (
                attempt TEXT NOT NULL, seq INTEGER NOT NULL, delta INTEGER NOT NULL CHECK(delta > 0),
                PRIMARY KEY (attempt, seq),
                FOREIGN KEY (attempt, seq) REFERENCES verification_reads(attempt, seq)
            )
        """)
