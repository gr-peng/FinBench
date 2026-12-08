"""Rebuild the blind diagnosis, writer memory and repair experiments without a model service."""

import blind_receipt_bench as blind
import blind_receipt_cases as single_data
import macro_reader_repair as early_reader
import macro_reader_replication as early_replication
import macro_receipt as early_writer
import plot_blind_receipt as figures
import quantlib_calendar_data as files
import receipt_breadth_data as breadth_data
import receipt_breadth_model as breadth_model
import receipt_forgetting_bench as forgetting
import receipt_interface_bench as interface
import receipt_interface_repair as repair
import receipt_parent_ablation as parent
import receipt_population_audit as population
import receipt_stage_diagnosis as earlier
import receipt_stream_bench as stream
import receipt_stream_data as stream_data
import receipt_stream_model as stream_model
from replay_receipt_design import verify

DIGESTS = blind.OUT.parent / "blind_receipt_replay_sha256.json"
DATA = single_data.ROOT.parent
SEC_MANIFEST = DATA / "rank_transfer" / "companyfacts_sources.json"
INPUTS = (
    single_data.PROTOCOL,
    stream_data.PROTOCOL,
    breadth_data.PROTOCOL,
    repair.PROTOCOL,
    parent.PROTOCOL,
    blind.RESPONSES,
    stream_model.RESPONSES,
    breadth_model.RESPONSES,
    repair.RESPONSES,
    parent.RESPONSES,
    earlier.OUT,
    early_writer.FROZEN,
    early_reader.FROZEN,
    early_replication.FROZEN,
    SEC_MANIFEST,
    DATA / "sources.json",
    DATA / "raw" / "rucQvMd.xlsx",
    DATA / "raw" / "ROUTPUTQvQd.xlsx",
    *[
        DATA / "raw" / v["file"]
        for v in sorted(files.load(SEC_MANIFEST).values(), key=lambda x: x["file"])
    ],
)
PRODUCTS = (
    blind.FROZEN,
    blind.OUT,
    stream_model.FROZEN,
    stream.OUT,
    stream.STEPS,
    population.OUT,
    breadth_model.FROZEN,
    forgetting.OUT,
    forgetting.STEPS,
    repair.FROZEN,
    interface.OUT,
    parent.FROZEN,
    parent.OUT,
    figures.PNG,
    figures.PDF,
)


def run():
    expected = files.load(DIGESTS)
    verify(INPUTS, expected["inputs"])
    blind.freeze()
    blind.run()
    stream_model.freeze()
    stream.run()
    population.run()
    breadth_model.freeze()
    forgetting.run()
    repair.freeze()
    interface.run()
    parent.freeze()
    parent.run()
    figures.run()
    verify(PRODUCTS, expected["rebuilt"])
    print(
        f"Verified {len(INPUTS)} fixed inputs and {len(PRODUCTS)} rebuilt artifacts",
        flush=True,
    )


if __name__ == "__main__":
    run()
