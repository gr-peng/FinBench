"""Application-authorized ordinary spending limits for an ordered retry chain."""

from dataclasses import dataclass

RETRY_BASE = "retry_base"
RETRY_LOCAL = "retry_local"
RETRY_COMMIT = "retry_commit"
RETRY_STAGES = (RETRY_BASE, RETRY_LOCAL, RETRY_COMMIT)
RETRY_ACTUAL = "retry_actual"
RETRY_REFERENCE = "retry_reference"
RETRY_BRANCH = "retry_branch"
RETRY_ACTUAL_BRANCH = "retry_actual_branch"
RETRY_REFERENCE_BRANCH = "retry_reference_branch"
RETRY_STRUCTURE = "retry_structure"
RETRY_OVERLAP = "retry_overlap"
RETRY_LAZY_OVERLAP = "retry_lazy_overlap"
RETRY_AUGMENTED = "retry_augmented"
RETRY_REFERENCE_BUDGET = "retry_reference_budget"
RETRY_BUDGET_SLACK = "retry_budget_slack"
RETRY_TERMINAL_PLAN = "retry_terminal_plan"
RETRY_MENU_TAIL = "retry_menu_tail"
RETRY_MENU_EARLY = "retry_menu_early"
RETRY_MENU_RECOVER = "retry_menu_recover"
RETRY_MENU_EXACT = "retry_menu_exact"
RETRY_MENU_ADVANCE = "retry_menu_advance"
RETRY_MENU_IDENTITY = "retry_menu_identity"
RETRY_MENU_BUNDLE_TAIL = "retry_menu_bundle_tail"
RETRY_MENU_BUNDLE_EXACT = "retry_menu_bundle_exact"
RETRY_MENU_BUNDLE_SYMBOLIC = "retry_menu_bundle_symbolic"
RETRY_MENU_BUNDLE_MINIMUM = "retry_menu_bundle_minimum"
RETRY_MENU_BUNDLE_SYMBOLIC_STAGES = (RETRY_MENU_BUNDLE_SYMBOLIC, RETRY_MENU_BUNDLE_MINIMUM)
RETRY_MENU_BUNDLE_SEARCH_STAGES = (RETRY_MENU_BUNDLE_EXACT, *RETRY_MENU_BUNDLE_SYMBOLIC_STAGES)
RETRY_MENU_AGGREGATE_STAGES = (RETRY_MENU_ADVANCE, RETRY_MENU_IDENTITY, RETRY_MENU_BUNDLE_TAIL,
                               *RETRY_MENU_BUNDLE_SEARCH_STAGES)
RETRY_MENU_STAGES = (RETRY_MENU_TAIL, RETRY_MENU_EARLY, RETRY_MENU_RECOVER, RETRY_MENU_EXACT, *RETRY_MENU_AGGREGATE_STAGES)
RETRY_TERMINAL_STAGES = (RETRY_TERMINAL_PLAN, *RETRY_MENU_STAGES)
RETRY_EXPLORATION_STAGES = (RETRY_BUDGET_SLACK, *RETRY_TERMINAL_STAGES)
RETRY_BUDGET_STAGES = (RETRY_REFERENCE_BUDGET, *RETRY_EXPLORATION_STAGES)
RETRY_OVERLAP_STAGES = (RETRY_STRUCTURE, RETRY_OVERLAP, RETRY_LAZY_OVERLAP, RETRY_AUGMENTED, *RETRY_BUDGET_STAGES)
RETRY_CARRY_STAGES = (RETRY_ACTUAL, RETRY_REFERENCE, RETRY_ACTUAL_BRANCH, RETRY_REFERENCE_BRANCH, *RETRY_OVERLAP_STAGES)
RETRY_REFERENCE_STAGES = (RETRY_REFERENCE, RETRY_REFERENCE_BRANCH, *RETRY_OVERLAP_STAGES)
RETRY_BRANCH_STAGES = (RETRY_BRANCH, RETRY_ACTUAL_BRANCH, RETRY_REFERENCE_BRANCH, *RETRY_OVERLAP_STAGES)
RETRY_FUNDED = (RETRY_COMMIT, RETRY_BRANCH, *RETRY_CARRY_STAGES)
RETRY_CONTROLLERS = (*RETRY_STAGES, RETRY_BRANCH, *RETRY_CARRY_STAGES)


@dataclass(frozen=True)
class RetryPlan:
    attempts: tuple[tuple[str, int], ...]

    @classmethod
    def parse(cls, entries, total):
        if not isinstance(entries, (list, tuple)) or not entries:
            raise ValueError("A retry plan requires an ordered list of attempts")
        seen = set()
        limits = []
        for entry in entries:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError("A retry entry needs an attempt and its ordinary fee limit")
            attempt, cap = entry
            if type(attempt) is not str or not attempt or attempt in seen or type(cap) is not int or cap < 0:
                raise ValueError("Invalid or repeated retry attempt")
            seen.add(attempt)
            limits.append((attempt, cap))
        if sum(cap for _, cap in limits) > total:
            raise ValueError("The intent cannot fund all its authorized retry limits")
        return cls(tuple(limits))

    def index(self, attempt):
        for i, (name, _) in enumerate(self.attempts):
            if name == attempt:
                return i
        raise ValueError("Attempt is outside the authorized retry plan")

    def limits(self, attempt):
        i = self.index(attempt)
        return self.attempts[i][1], sum(cap for _, cap in self.attempts[i + 1:])

    def check_predecessors(self, db, attempt):
        for name, _ in self.attempts[:self.index(attempt)]:
            row = db.execute("SELECT status FROM jobs WHERE attempt=?", (name,)).fetchone()
            if row is None or row[0] not in ("evidence_incomplete", "action_changed"):
                raise ValueError("A predecessor must finish without an effect before its retry can execute")

    def offer_terms(self, attempt):
        return "verification-retries/v1", self.attempts, *self.limits(attempt)
