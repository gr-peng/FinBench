"""Execute the frozen SEC programs on the complete historical screen population."""

from collections import Counter, defaultdict

import quantlib_calendar_data as files
import receipt_stream_data as data
import receipt_stream_model as model
import receipt_writer_agent as writer

OUT = model.FROZEN.parent / "receipt_population_audit.json"


def run():
    _, metadata, population = data.source(include_population=True)
    programs = files.load(model.FROZEN)["writers"]
    totals = defaultdict(Counter)
    by_tag = defaultdict(lambda: defaultdict(Counter))
    dates = set()
    for case in population:
        dates.add(case.key.split("/")[0])
        params = data.public(case)
        unchanged = case.truth(case.before) == case.truth(case.after)
        env = writer.Runner(model.window(case))
        try:
            for name, program in programs.items():
                _, answer, error = model.execute(env, program, params)
                item = dict(
                    screens=1,
                    flips=not unchanged,
                    rereads=answer is None,
                    correct_direct=answer is not None and answer == unchanged,
                    wrong=answer is not None and answer != unchanged,
                    unsafe_reuse=answer is True and not unchanged,
                    errors=bool(error),
                )
                totals[name].update(item)
                by_tag[case.tag][name].update(item)
        finally:
            env.close()
    if len(population) != sum(v["screens"] for v in metadata["groups"].values()):
        raise ValueError("Incomplete financial statement screen population")
    files.save(
        OUT,
        dict(
            totals=totals,
            by_tag=by_tag,
            unique_dates=len(dates),
            source=metadata,
            frozen_sha256=files.sha(model.FROZEN.read_bytes()),
        ),
    )
    print("All financial statement screens", len(population), dict(totals), flush=True)


if __name__ == "__main__":
    run()
