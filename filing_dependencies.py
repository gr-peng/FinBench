"""Maintain evidence for as-of facts against an append-only filing feed."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FactHeader:
    tag: str
    period: str
    filed: str
    accession: str
    form: str
    days: int | None
    ordinal: int


@dataclass(frozen=True)
class Claim:
    tags: tuple[str, ...]
    period: str
    cutoff: str
    span: tuple[int, int]
    annual_forms: tuple[str, ...]


class FilingDependencies:
    """Track eligible candidates and what makes a tag valid for a fiscal year.

    Accessions and original row ordinals identify immutable facts. A later
    value wins by filing date, then by its position in the provider's snapshot.
    The ingestion order is independent of both. Metadata contains no amount.
    """

    def __init__(self, claim):
        self.claim = claim
        self.latest = {}
        self.covered_tags = set()

    def observe(self, records):
        """Update the claim from an inserted batch. Return headers inspected."""
        claim = self.claim
        inspected = 0
        for row in records:
            inspected += 1
            if (
                row.tag not in claim.tags
                or row.period != claim.period
                or row.filed > claim.cutoff
            ):
                continue
            if row.days is not None and not claim.span[0] <= row.days <= claim.span[1]:
                continue
            if not claim.annual_forms or row.form.startswith(claim.annual_forms):
                self.covered_tags.add(row.tag)
            incumbent = self.latest.get(row.tag)
            if incumbent is None or (row.filed, row.ordinal) > (
                incumbent.filed,
                incumbent.ordinal,
            ):
                self.latest[row.tag] = row
        return inspected

    @property
    def winner(self):
        # A new annual filing can authorize a newer comparative amount already
        # present under a nonannual form. Keep coverage and ranking separately.
        return next(
            (self.latest[tag] for tag in self.claim.tags if tag in self.covered_tags),
            None,
        )
