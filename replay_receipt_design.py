"""Rebuild the evidence-writing benchmarks from the frozen campus responses and public source archives."""

from pathlib import Path

import macro_reader_repair as repair
import macro_reader_replication as replication
import macro_receipt as macro
import plot_receipt_design as figures
import quantlib_calendar_data as files
import receipt_collision as collision
import receipt_collision_eval as receiver
import receipt_design_bench as design
import receipt_search as search
import receipt_stage_diagnosis as diagnosis
import receipt_writer_agent as writer

BASE = Path(__file__).resolve().parent
DIGESTS = design.OUT.parent / "receipt_design_replay_sha256.json"
INPUTS = (
    writer.PROTOCOL,
    collision.PROTOCOL,
    search.PROTOCOL,
    macro.PROTOCOL,
    repair.PROTOCOL,
    replication.PROTOCOL,
    diagnosis.PROTOCOL,
    writer.RESPONSES,
    collision.RESPONSES,
    macro.RESPONSES,
    repair.RESPONSES,
    replication.RESPONSES,
    diagnosis.RESPONSES,
)
PRODUCTS = (
    writer.FROZEN,
    design.FROZEN,
    design.OUT,
    collision.FROZEN,
    search.FROZEN,
    collision.OUT,
    macro.FROZEN,
    macro.OUT,
    repair.FROZEN,
    repair.OUT,
    replication.FROZEN,
    replication.OUT,
    diagnosis.FROZEN,
    diagnosis.OUT,
    figures.PNG,
    figures.PDF,
)


def fingerprints(paths):
    return {str(p.relative_to(BASE)): files.sha(p.read_bytes()) for p in paths}


def verify(paths, expected):
    actual = fingerprints(paths)
    if actual != expected:
        changed = sorted(
            k
            for k in actual.keys() | expected.keys()
            if actual.get(k) != expected.get(k)
        )
        raise ValueError(f"Receipt replay hashes do not match: {changed}")


def run():
    expected = files.load(DIGESTS)
    verify(INPUTS, expected["inputs"])
    design.freeze()
    writer.freeze()
    design.run()
    collision.freeze()
    search.freeze()
    receiver.run()
    macro.freeze()
    macro.run()
    repair.freeze()
    repair.run()
    replication.freeze()
    replication.run()
    diagnosis.freeze()
    diagnosis.run()
    figures.run()
    verify(PRODUCTS, expected["rebuilt"])
    print(
        f"Verified {len(INPUTS)} fixed inputs and {len(PRODUCTS)} rebuilt artifacts",
        flush=True,
    )


if __name__ == "__main__":
    run()
