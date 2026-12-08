"""Use a real dual-fault parent to isolate feedback content and executable repair interfaces."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import itertools
import json
import re

import blind_receipt_cases as cases
from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_breadth_data as data
import receipt_breadth_model as prior
import receipt_stream_model as runtime
import receipt_writer_agent as writer

PROTOCOL = cases.ROOT / "interface_protocol.json"
RESPONSES = prior.FROZEN.parent / "receipt_interface_responses.jsonl"
FROZEN = prior.FROZEN.parent / "receipt_interface_policies.json"
RECIPE = (
    "You can choose an integer-valued per-row function f(x,threshold), and a current-flag "
    "predicate g(s,k,n,threshold). A possible representation has old word s=sum_i f(x_i,threshold); "
    "updated s equals the word plus sum over all edits of f(new_value,threshold)-f(old_value,threshold). "
    "Reuse iff g(updated s,k,n,threshold) equals the cached flag. You must design f and g."
)
SURFACES = ("free", "advised", "compiled")
EVIDENCE = ("different_edits", "same_edits")
REF = {"row_expr": "(:x > :threshold)", "flag_expr": "(:s >= :k)"}
TOKEN = re.compile(
    r"\s+|:[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*|[0-9]+|<=|>=|!=|<>|==|[(),%+*/<>=-]"
)
BIT_TOKEN = re.compile(TOKEN.pattern + r"|[&|~]")
SQL_TOKENS = {
    "case",
    "when",
    "then",
    "else",
    "end",
    "and",
    "or",
    "not",
    "is",
    "null",
    "true",
    "false",
    "iif",
    "abs",
    "min",
    "max",
    "coalesce",
    "ifnull",
    "cast",
    "as",
    "integer",
    "between",
    "in",
}


def scalar(expr, allowed, *, bitwise=False):
    if not isinstance(expr, str) or not 0 < len(expr) <= 1500:
        raise ValueError("Missing scalar expression")
    if any(marker in expr for marker in ("--", "/*", "*/")):
        raise ValueError("Unexpected scalar expression comment")
    parts = (BIT_TOKEN if bitwise else TOKEN).findall(expr)
    if "".join(parts) != expr:
        raise ValueError("Unexpected scalar expression token")
    for t in parts:
        if (t.startswith(":") and t not in allowed) or (
            t[0].isalpha() and t.lower() not in SQL_TOKENS
        ):
            raise ValueError(f"Scalar expression cannot reference {t}")
    return parts


def compile_pair(obj, *, with_index=False, bitwise=False):
    row_params = {":x", ":threshold", ":id"} if with_index else {":x", ":threshold"}
    row = scalar(obj.get("row_expr"), row_params, bitwise=bitwise)
    flag = scalar(
        obj.get("flag_expr"), {":s", ":k", ":n", ":threshold"}, bitwise=bitwise
    )

    def bind(parts, name, col):
        bindings = {name: col, ":id": "id"}
        return "(" + "".join(bindings.get(t, t) for t in parts) + ")"

    old = bind(row, ":x", "score")
    removed = bind(row, ":x", "old_value")
    added = bind(row, ":x", "new_value")
    current = bind(flag, ":s", "acc")
    return {
        "write_sql": f"SELECT SUM({old}) FROM old_rows",
        "read_sql": f"SELECT ({current} = :old_flag) FROM (SELECT :word + COALESCE(SUM({added} - {removed}),0) AS acc FROM edits)",
    }


def observe(case, program):
    env = writer.Runner(runtime.window(case))
    try:
        word, _, error = runtime.execute(env, program, case.public())
    finally:
        env.close()
    if word is None:
        raise ValueError("Parent writer could not be executed")
    return {
        "old": list(case.before),
        "edits": list(case.edits),
        "saved_word": word[0],
        "correct_reuse": int(case.truth(case.before) == case.truth(case.after)),
    }, error


def blocks(parent):
    out = []
    seen = set()
    for case, probes in data.development():
        anchor, error = observe(case, parent)
        idx, was, now = case.edits[0]
        if len(case.edits) != 1 or not error:
            continue
        for p in probes:
            if not p.opposite:
                continue
            twin = replace(case, before=p.rows, after=case.revised(p.rows))
            other, _ = observe(twin, parent)
            if other["saved_word"] != anchor["saved_word"]:
                continue
            foil = None
            for v in sorted(
                set(range(case.lower, case.upper + 1)) - {was, now},
                key=lambda x: (abs(x - now), x),
            ):
                after = list(twin.after)
                after[idx] = v
                alt, _ = observe(replace(twin, after=tuple(after)), parent)
                if alt["correct_reuse"] == other["correct_reuse"]:
                    foil = alt
                    break
            if foil:
                item = {
                    "development": case.key,
                    "public": case.public(),
                    "reader_error": error,
                    "anchor": anchor,
                    "same_edits": other,
                    "different_edits": foil,
                }
                key = (case.count, case.public()["old_flag"])
                out.append((key, item))
                seen.add(key)
                break
        if len(seen) == 4:
            break
    picked = []
    used = set()
    for k, item in out:
        if k not in used:
            picked.append(item)
            used.add(k)
    for _, item in out:
        if len(picked) >= 4:
            break
        if item not in picked:
            picked.append(item)
    if len(picked) != 4:
        raise ValueError("Could not construct four matched development blocks")
    return picked


def prompt(block, parent, surface, evidence):
    task = prior.TASK.split("Submit only")[0]
    task += "\nYour previously deployed pair: " + json.dumps(
        {k: parent[k] for k in ("write_sql", "read_sql")}
    )
    task += "\nReader execution result: " + block["reader_error"]
    task += (
        "\nTwo executed, labelled development histories with these common parameters: "
        + json.dumps(block["public"])
    )
    task += "\n" + json.dumps([block["anchor"], block[evidence]])
    if surface != "free":
        task += "\n" + RECIPE
    if surface == "compiled":
        return (
            task
            + "\nThe runtime implements this update. Return only a JSON object with row_expr and flag_expr, two scalar SQLite expressions. row_expr may use :x and :threshold. flag_expr may use :s, :k, :n and :threshold, and returns the current flag. No SELECT, tables, identifiers or explanations."
        )
    return (
        task
        + "\nFix the original pair. Return only a JSON object with two executable SQLite SELECT strings write_sql and read_sql. No explanation."
    )


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1500) if live else None,
        cache_path=RESPONSES,
        label="receipt_interface_repair",
        ordinary_limit=1500,
    )
    parent = files.load(prior.FROZEN)["writers"]["initial"]
    blocks_used = blocks(parent)

    def train(params):
        i, surface, evidence = params
        result = bank.get(prompt(blocks_used[i], parent, surface, evidence))
        obj = decode(result)
        error = None
        try:
            prog = (
                compile_pair(obj)
                if surface == "compiled"
                else {k: obj.get(k) for k in ("write_sql", "read_sql")}
            )
        except ValueError as exc:
            error = str(exc)
            prog = {"write_sql": None, "read_sql": None}
        return f"{i}/{surface}/{evidence}", dict(
            program=prog,
            source=obj,
            compile_error=error,
            key=result["key"],
            usage=result["usage"],
            finish_reason=result["finish_reason"],
        )

    jobs = itertools.product(range(4), SURFACES, EVIDENCE)
    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        repairs = dict(pool.map(train, jobs))
    files.save(
        FROZEN,
        dict(
            blocks=blocks_used,
            repairs=repairs,
            parent_sha256=files.sha(prior.FROZEN.read_bytes()),
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
        ),
    )
    print("Frozen crossed repair conditions", len(repairs), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-campus", action="store_true")
    freeze(parser.parse_args().live_campus)
