"""Rebuild the cross-exchange verifier transfer from archived books and frozen Nasdaq programs."""

import market_indexed_upgrade as upgrade
import market_lot_data as data
import market_lot_transfer as transfer
import market_lot_learning as learning
import market_cutover_trades as cutover
import market_rule_queries as rule_queries
import plot_market_lots as figure
from replay_receipt_design import verify

DIGESTS = data.data.RESULTS / "market_lot_replay_sha256.json"
INPUTS = (
    data.PROTOCOL,
    learning.PROTOCOL,
    data.SOURCES,
    *(data.raw(d) for d in data.DATES),
    upgrade.FROZEN,
    cutover.PROTOCOL,
    rule_queries.PROTOCOL,
    cutover.SOURCE,
    *(cutover.path(d) for d in cutover.DAYS),
)
PRODUCTS = (
    transfer.OUT,
    learning.OUT,
    figure.PNG,
    figure.PDF,
    cutover.OUT,
    rule_queries.OUT,
)


def run():
    expected = data.files.load(DIGESTS)
    verify(INPUTS, expected["inputs"])
    transfer.run()
    learning.run()
    figure.run()
    cutover.run()
    rule_queries.run()
    verify(PRODUCTS, expected["rebuilt"])
    print(
        f"Verified {len(INPUTS)} cross-market inputs and {len(PRODUCTS)} rebuilt results",
        flush=True,
    )


if __name__ == "__main__":
    run()
