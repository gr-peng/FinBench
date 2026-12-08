"""Learn a two-word rank writer from collisions returned by an executable verifier."""

import itertools

import quantlib_calendar_data as files
import rank_transfer_data as data
import receipt_collision as collision
import receipt_writer_agent as writer

PROTOCOL = writer.ROOT / "search_protocol.json"
FROZEN = collision.RESULTS / "receipt_search_policies.json"
TRANSFORMS = {
    "raw": "score",
    "plus_high": "(score+(id>:pivot))",
    "plus_low": "(score+(id<:pivot))",
    "minus_high": "(score-(id>:pivot))",
    "minus_low": "(score-(id<:pivot))",
}


def grammar():
    sql = {
        key: collision.CONTROLS[key]
        for key in ("public_only", "linear_moments", "extremes")
    }
    specs = {}
    offsets = sorted(
        itertools.combinations(range(-2, 3), 2),
        key=lambda pair: (sum(abs(x) for x in pair), pair),
    )
    for transform, expr in TRANSFORMS.items():
        for left, right in offsets:
            name = f"{transform}/{left}/{right}"
            sql[name] = f"""WITH ranks AS (
              SELECT {expr} AS h, ROW_NUMBER() OVER (ORDER BY {expr} DESC,id DESC) AS pos
              FROM old_rows WHERE id<>:pivot)
              SELECT max(CASE WHEN pos=:k+({left}) THEN h END),
                     max(CASE WHEN pos=:k+({right}) THEN h END) FROM ranks"""
            specs[name] = (transform, left, right)
    return sql, specs


def observe(table, p, programs):
    w = data.Window("old-world", len(table), 0, "fixed", "integer", table, table)
    run = writer.Runner(w)
    try:
        result = {}
        for n, sql in programs.items():
            words, error = run.call(sql, p, "old_rows", 2)
            if error:
                raise ValueError(f"Failed to execute {n}: {error}")
            result[n] = words
        return result
    finally:
        run.close()


def select_by_counterexample(programs, failures, observe_pair):
    survivors = list(programs)
    transcript = []
    while survivors:
        choice = survivors[0]
        witness = failures.get(choice)
        if witness is None:
            break
        remaining = {n: programs[n] for n in survivors}
        left, right = observe_pair(witness, remaining)
        updated = [n for n in survivors if left[n] != right[n]]
        if len(updated) >= len(survivors):
            raise ValueError(
                "The returned counterexample failed to eliminate its candidate"
            )
        transcript.append(
            {
                "candidate": choice,
                "remaining_before": len(survivors),
                "remaining_after": len(updated),
                "witness": witness,
            }
        )
        survivors = updated
    if not survivors:
        raise ValueError("All candidates in this grammar were refuted")
    return survivors[0], transcript


def freeze():
    programs, specs = grammar()
    scores, failures = collision.audit(programs, collision.universe(False))
    if any(s["invalid"] for s in scores.values()):
        raise ValueError("A search candidate could not run")
    fixed = max(scores, key=lambda n: scores[n]["fixed_pairs_separated"])

    def observe_pair(witness, remaining):
        return (
            observe(dict(witness[side]["old_rows"]), witness["public"], remaining)
            for side in ("realized", "alternative")
        )

    answer, transcript = select_by_counterexample(programs, failures, observe_pair)
    files.save(
        FROZEN,
        {
            "selected_all_worlds": answer,
            "selected_fixed_pairs": fixed,
            "finite_perfect": [
                n for n, s in scores.items() if not s["ambiguous_worlds"]
            ],
            "programs": {n: programs[n] for n in (answer, fixed)},
            "specs": {n: specs.get(n) for n in (answer, fixed)},
            "transcript": transcript,
            "training": scores,
            "protocol_sha256": files.sha(PROTOCOL.read_bytes()),
        },
    )
    print("Receipt search", len(programs), len(transcript), answer, fixed, flush=True)


if __name__ == "__main__":
    freeze()
