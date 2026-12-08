"""Rebuild the financial market harness benchmark from the published source ZIPs and model replies."""

import market_band_repair as band
import market_counterfactual as cf
import market_indexed_upgrade as indexed
import market_matched_feedback as feedback
import market_receipt_agent as agent
import market_receipt_bench as bench
import market_receipt_data as data
import market_thresholds as thresholds
import plot_market_receipts as figure
import plot_market_upgrade as upgrade_figure
import quantlib_calendar_data as files
from replay_receipt_design import verify

DIGESTS = data.RESULTS / "market_receipts_replay_sha256.json"
INPUTS = (
    data.PROTOCOL,
    cf.PROTOCOL,
    feedback.PROTOCOL,
    thresholds.PROTOCOL,
    band.PROTOCOL,
    band.WITNESS_PROTOCOL,
    indexed.PROTOCOL,
    data.SOURCES,
    *(data.fetch_data.RAW / data.filename(t) for t in data.TICKERS),
    agent.RESPONSES,
    cf.RESPONSES,
    feedback.RESPONSES,
    thresholds.RESPONSES,
    indexed.RESPONSES,
)
PRODUCTS = (
    bench.CASES,
    bench.AUDIT,
    agent.FROZEN,
    agent.OUT,
    cf.FROZEN,
    cf.OUT,
    feedback.FROZEN,
    feedback.OUT,
    thresholds.FROZEN,
    thresholds.OUT,
    band.FROZEN,
    band.OUT,
    indexed.FROZEN,
    indexed.OUT,
    figure.PNG,
    figure.PDF,
    upgrade_figure.PNG,
    upgrade_figure.PDF,
)


def run():
    expected = files.load(DIGESTS)
    verify(INPUTS, expected["inputs"])
    bench.build()
    agent.freeze()
    agent.run()
    cf.freeze()
    cf.run()
    feedback.freeze()
    feedback.run()
    thresholds.freeze()
    thresholds.run()
    band.run()
    indexed.freeze()
    indexed.run()
    figure.run()
    upgrade_figure.run()
    verify(PRODUCTS, expected["rebuilt"])
    print(
        f"Verified {len(INPUTS)} market inputs and {len(PRODUCTS)} rebuilt products",
        flush=True,
    )


if __name__ == "__main__":
    run()
