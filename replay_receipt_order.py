"""Rebuild the ordered-memory, local edit and counterexample teaching experiments offline."""

import plot_receipt_teaching as figure
import quantlib_calendar_data as files
import receipt_interface_repair as earlier
import receipt_new_vintages as news
import receipt_natural_pool as generated_pool
import receipt_matched_scope as matched
import receipt_routing_labels as labels
import receipt_routing_bridge as bridge
import receipt_order_bench as order
import receipt_order_local as local
import receipt_order_model as model
import receipt_teaching as teaching
import receipt_triple_transfer as triple
from replay_receipt_design import verify

DIGESTS = model.FROZEN.parent / "receipt_order_replay_sha256.json"
DATA = earlier.PROTOCOL.parent.parent
INPUTS = (
    model.PROTOCOL,
    local.PROTOCOL,
    teaching.PROTOCOL,
    generated_pool.PROTOCOL,
    triple.PROTOCOL,
    matched.PROTOCOL,
    labels.PROTOCOL,
    bridge.PROTOCOL,
    model.RESPONSES,
    local.RESPONSES,
    teaching.RESPONSES,
    triple.RESPONSES,
    matched.RESPONSES,
    labels.RESPONSES,
    bridge.RESPONSES,
    earlier.FROZEN,
    DATA / "sources.json",
    DATA / "raw" / "rucQvMd.xlsx",
    DATA / "raw" / "ROUTPUTQvQd.xlsx",
    news.MANIFEST,
    DATA / "raw" / "cpiQvMd.xlsx",
    DATA / "raw" / "iptMvMd.xlsx",
)
PRODUCTS = (
    model.FROZEN,
    order.OUT,
    local.FROZEN,
    local.OUT,
    teaching.FROZEN,
    teaching.OUT,
    generated_pool.OUT,
    triple.FROZEN,
    triple.OUT,
    matched.FROZEN,
    matched.OUT,
    labels.FROZEN,
    labels.OUT,
    bridge.FROZEN,
    bridge.OUT,
    figure.PNG,
    figure.PDF,
)


def run():
    expected = files.load(DIGESTS)
    verify(INPUTS, expected["inputs"])
    model.freeze()
    order.run()
    local.freeze()
    local.run()
    teaching.freeze()
    teaching.run()
    generated_pool.run()
    triple.freeze()
    triple.run()
    matched.freeze()
    matched.run()
    labels.freeze()
    labels.run()
    bridge.freeze()
    bridge.run()
    figure.run()
    verify(PRODUCTS, expected["rebuilt"])
    print(
        f"Verified {len(INPUTS)} fixed inputs and {len(PRODUCTS)} reconstructed ordered-memory artifacts",
        flush=True,
    )


if __name__ == "__main__":
    run()
