"""Freeze actual campus-generated financial writers and a persistent probe-priority policy."""

import argparse
import json

import blind_receipt_bench as single
import blind_receipt_cases as data
import quantlib_calendar_data as files
import rank_transfer_data as ranked
import receipt_stream_data as stream
import receipt_writer_agent as agent
from notice_scope_evolution import decode

FROZEN = single.OUT.parent / "receipt_stream_policies.json"
RESPONSES = single.OUT.parent / "receipt_stream_responses.jsonl"
TASK = (
    "Maintain a financial agent across unknown future filings. The old_rows(id,score) table lists old USD balances, all "
    "nonnegative, ids 0..n-1. Public :mask is a bitmask for the included members; a member is included iff ((:mask >> id) & 1)=1. "
    "Cached :old_flag=1 iff the sum of the included balances divided by the sum of all balances was STRICTLY greater "
    "than :num/:den. Sums are positive and values and exact integer computations for this workload fit signed 64-bit integers. "
    "Public :n,:mask,:num,:den and :old_flag are available to both programs. Before the release, write_sql reads old_rows "
    "and writes just one nullable integer. After the release, read_sql sees that integer as :word, plus only edits(id,old_value,new_value) "
    "listing all revisions (possibly none). The member set is unchanged. Return one integer 1 to reuse the old flag, 0 if "
    "it has flipped, or NULL to request an expensive full reread. Aim for no wrong assertions and then fewest rereads. "
    "Return only a JSON object with two complete read-only SQLite statements write_sql and read_sql."
)
POLICY = (
    "You are designing the diagnostic harness of a financial agent that sees a chronological STREAM of releases. A hidden "
    "one-word receipt writer may persist for multiple releases or change. Only black-box replays are available. A successful "
    "certificate is an alternative old history yielding the anchor's same word and old public answer and identical complete "
    "edits yet opposite correct current answer. Before each release infer which generic writer hypotheses best fit your "
    "past within-release token comparisons. Return JSON with horizon (integer: 0 forget previous releases, 4 keep four, "
    "-1 keep all); and score_sql, a SQLite SELECT of ONE integer priority, highest wins, no tables. The engine retains the "
    "hypotheses with fewest past observation mismatches. Inputs :hits is how many surviving hypotheses predict immediate "
    "certification, :remaining is their count, :square_sum is summed squared sizes of all observation buckets (smaller "
    "means more informative), :largest is largest bucket, :budget is paid replays left today, :opposite=1 if a match could "
    "certify, :distance_rank is rank of input perturbation size, :support is count of perturbed inputs. Two replays per "
    "release are typical. No later release is known. Design one reusable policy; only JSON."
)


def window(case, x=None):
    before = case.before if x is None else x
    after = case.revised(before)
    return ranked.Window(
        case.key,
        len(before),
        0,
        "fixed",
        case.tag,
        dict(enumerate(before)),
        dict(enumerate(after)),
    )


def execute(env, program, params):
    word, err = env.call(program.get("write_sql"), params, "old_rows", 1)
    if err:
        return None, None, "writer: " + err
    ans, err = env.call(program.get("read_sql"), params | {"word": word[0]}, "edits", 1)
    if err or ans[0] not in (0, 1, None):
        return word, None, "reader: " + (err or "invalid action")
    return word, None if ans[0] is None else bool(ans[0]), None


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=2048) if live else None,
        cache_path=RESPONSES,
        label="receipt_stream_harness",
        ordinary_limit=2048,
    )
    cases = data.development()

    def submit(question, writer):
        case = cases[0][0]
        env = agent.Runner(window(case))
        attempts = []
        try:
            for retry in range(2):
                response = bank.get(question)
                obj = decode(response)
                if writer:
                    result = {k: obj.get(k) for k in ("write_sql", "read_sql")}
                    _, _, err = execute(env, result, stream.public(case))
                else:
                    result = {k: obj.get(k) for k in ("horizon", "score_sql")}
                    word, err = env.call(
                        result["score_sql"],
                        {
                            "hits": 3,
                            "remaining": 6,
                            "square_sum": 12,
                            "largest": 3,
                            "budget": 2,
                            "opposite": 1,
                            "distance_rank": 4,
                            "support": 1,
                        },
                        "no_table",
                        1,
                    )
                    if err is None and (
                        word[0] is None
                        or type(result["horizon"]) is not int
                        or result["horizon"] not in (-1, 0, 4)
                    ):
                        err = "Expected an integer priority and one supported horizon"
                attempts.append(
                    {"key": response["key"], "usage": response["usage"], "error": err}
                )
                if not err:
                    break
                if not retry:
                    question += (
                        "\nPrevious response: "
                        + str(response["text"])
                        + "\nExecution error: "
                        + err
                    )
        finally:
            env.close()
        return result | {"attempts": attempts}

    first = submit(TASK, True)
    feedback = None
    priority = 4
    for case, probes in cases:
        public = stream.public(case)
        anchor = agent.Runner(window(case))
        try:
            word, act, error = execute(anchor, first, public)
        finally:
            anchor.close()
        target = case.truth(case.before) == case.truth(case.after)
        for p in probes:
            if not p.opposite:
                continue
            other = agent.Runner(window(case, p.rows))
            try:
                op, aa, ee = execute(other, first, public)
            finally:
                other.close()
            level = (
                0
                if error or ee
                else 1
                if word == op
                else 2
                if (act is not None and act != target)
                or (aa is not None and aa == target)
                else 3
                if act is None or aa is None
                else 4
            )
            if level >= priority:
                continue
            priority = level
            feedback = {
                "old": case.before,
                "alternate_old": p.rows,
                "edits": case.edits,
                "public": public,
                "words": [word, op],
                "actions": [act, aa],
                "correct": [target, not target],
                "errors": [error, ee],
            }
    prompt = (
        TASK
        + "\nReview and revise your two earlier programs:\n"
        + json.dumps({k: first[k] for k in ("write_sql", "read_sql")})
    )
    review = submit(prompt, True)
    paired = (
        submit(
            prompt
            + "\nExecution on previously unseen development histories:\n"
            + json.dumps(feedback),
            True,
        )
        if feedback
        else review
    )
    policy = submit(POLICY, False)
    files.save(
        FROZEN,
        {
            "writers": {"initial": first, "review": review, "feedback": paired},
            "policy": policy,
            "feedback": feedback,
            "protocol_sha256": files.sha(stream.PROTOCOL.read_bytes()),
        },
    )
    print(
        "Frozen stream model policies",
        policy["horizon"],
        {
            "feedback": feedback is not None,
            "writer attempts": [len(p["attempts"]) for p in (first, review, paired)],
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-campus", action="store_true")
    freeze(parser.parse_args().live_campus)
