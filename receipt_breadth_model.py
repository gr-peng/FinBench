"""Ask the same model to redesign its stored evidence for a nonlinear financial predicate."""

import argparse
import json

import quantlib_calendar_data as files
import receipt_breadth_data as data
import receipt_stream_model as model
import receipt_writer_agent as writer
from notice_scope_evolution import decode

FROZEN = model.FROZEN.parent / "receipt_breadth_policies.json"
RESPONSES = model.FROZEN.parent / "receipt_breadth_responses.jsonl"
TASK = (
    "Design a persistent financial agent's cache for this exact macroeconomic breadth question. "
    "old_rows(id,score) contains :n fixed time periods and integer measurements. Its old public boolean :old_flag is 1 "
    "iff AT LEAST :k of these observations were STRICTLY GREATER than the numeric :threshold. The same set of periods, "
    "k and threshold apply to the next data vintage, with any number of value revisions. Before seeing the next vintage "
    "write ONE nullable signed integer with one SQLite write_sql query over old_rows. Then read_sql can use :word (your old saved integer), "
    ":threshold,:k,:n,:old_flag, and only edits(id,old_value,new_value) containing ALL revisions, possibly empty. Return 1 if "
    "the old flag is still correct, 0 if it flipped, or NULL to purchase a definitive reread. Avoid wrong assertions and "
    "then minimize full rereads. Submit only one JSON object containing two executable SQLite SELECT strings write_sql and read_sql."
)


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=2048) if live else None,
        cache_path=RESPONSES,
        label="breadth_memory_transfer",
        ordinary_limit=2048,
    )
    examples = data.development()

    def submit(prompt):
        case = examples[0][0]
        env = writer.Runner(model.window(case))
        attempts = []
        try:
            for retry in range(2):
                reply = bank.get(prompt)
                obj = decode(reply)
                pr = {k: obj.get(k) for k in ("write_sql", "read_sql")}
                _, _, error = model.execute(env, pr, case.public())
                attempts.append(
                    {"key": reply["key"], "usage": reply["usage"], "error": error}
                )
                if not error:
                    break
                if not retry:
                    prompt += (
                        "\nPrevious output: "
                        + str(reply["text"])
                        + "\nExecution check: "
                        + error
                    )
        finally:
            env.close()
        return pr | {"attempts": attempts}

    parent = submit(TASK)
    feedback = None
    for case, probes in examples:
        env = writer.Runner(model.window(case))
        try:
            word, act, err = model.execute(env, parent, case.public())
        finally:
            env.close()
        for p in probes:
            if not p.opposite:
                continue
            other = writer.Runner(model.window(case, p.rows))
            try:
                twin, ta, ee = model.execute(other, parent, case.public())
            finally:
                other.close()
            # A forbidden reader query does not invalidate an independently executed writer.
            if word is not None and twin is not None and word == twin:
                ok = case.truth(case.before) == case.truth(case.after)
                feedback = {
                    "old": case.before,
                    "alternate": p.rows,
                    "public": case.public(),
                    "edits": case.edits,
                    "common_word": word,
                    "actions": [act, ta],
                    "reader_errors": [err, ee],
                    "correct": [ok, not ok],
                }
                break
        if feedback:
            break
    base = (
        TASK
        + "\nReview and revise your previous pair:\n"
        + json.dumps({k: parent[k] for k in ("write_sql", "read_sql")})
    )
    blind = submit(base)
    carry = files.load(model.FROZEN)["writers"]["feedback"]
    transferred = submit(
        base
        + "\nIn a different task, a basket share was compared to a rational threshold. This earlier working "
        "write/read pair was learned for that distinct business rule:\n"
        + json.dumps({k: carry[k] for k in ("write_sql", "read_sql")})
    )
    local = (
        submit(
            base
            + "\nThe following verified local histories produced the same previous word:\n"
            + json.dumps(feedback)
        )
        if feedback
        else blind
    )
    files.save(
        FROZEN,
        {
            "writers": {
                "initial": parent,
                "blind": blind,
                "share_transfer": transferred,
                "paired": local,
            },
            "paired_example": feedback,
            "protocol_sha256": files.sha(data.PROTOCOL.read_bytes()),
            "share_sha256": files.sha(model.FROZEN.read_bytes()),
        },
    )
    print(
        "Frozen breadth programs",
        {
            "paired_example": bool(feedback),
            "syntax": [
                p["attempts"][-1]["error"] for p in (parent, blind, transferred, local)
            ],
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-campus", action="store_true")
    freeze(parser.parse_args().live_campus)
