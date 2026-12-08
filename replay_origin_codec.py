"""Check both training and held evidence, rebuild the writers and repeat crossed-date scoring."""

import argparse

import market_origin_codec as codec
import market_origin_codec_data as crossed
import market_origin_codec_repair as repair
import market_origin_unseen_calls as unseen
import market_origin_vintage_transfer as vintage
import plot_origin_codec as figure
import market_origin_witness_audit as origin_audit
import replay_origin_acquisition as replay

data = codec.mem.data
AUDIT = codec.mem.RESULTS / "origin_crossed_witnesses.json"
DIGESTS = codec.mem.RESULTS / "origin_codec_replay_sha256.json"


def inputs():
    base = codec.itch
    return [
        crossed.PROTOCOL,
        repair.PROTOCOL,
        unseen.PROTOCOL,
        vintage.PROTOCOL,
        *vintage.MANIFESTS,
        *(vintage.RAW / name for name in vintage.NAMES.values()),
        crossed.SOURCES,
        base.SOURCES,
        base.EXTRACT,
        *(base.extracted_file(v) for v in ("BX", "PSX")),
        *(base.archive_file(s) for s in data.files.load(crossed.SOURCES).values()),
        codec.RESPONSES,
        repair.RESPONSES,
    ]


def products():
    return [
        crossed.FROZEN,
        repair.FROZEN,
        crossed.EXTRACT,
        *(codec.itch.extracted_file(v, crossed.PREFIX) for v in ("BX", "PSX")),
        codec.OUT,
        repair.OUT,
        unseen.OUT,
        vintage.OUT,
        figure.PNG,
        figure.PDF,
        AUDIT,
    ]


def audit():
    groups = codec.first_rows(crossed.held())
    pending = {}
    for key, rows in groups.items():
        venue, symbol = key.split("/")
        cases = pending.setdefault(venue, {})
        choices = (
            ("first_eligible", list(rows[:1])),
            ("first_earlier_root", [r for r in rows if r.root < r.birth][:1]),
            (
                "first_unresolved_equal_bit",
                [
                    r
                    for r in rows
                    if any(
                        codec.answer(
                            ("root", "equal"),
                            codec.receipt(
                                ("root", "equal"), r.birth, r.root, r.time, r.cutoff
                            ),
                            r.time,
                            0,
                            q,
                        )
                        == 2
                        for _, q in codec.paired.cutoffs(r)
                    )
                ][:1],
            ),
        )
        for reason, selection in choices:
            for r in selection:
                item = cases.setdefault(
                    r.row,
                    dict(
                        symbol=symbol,
                        raw_frame=r.row,
                        physical_id=r.order,
                        fill_ns=r.time,
                        shares=r.shares,
                        reported_price=r.price,
                        lineage_ns=r.root,
                        physical_ns=r.birth,
                        reasons=[],
                    ),
                )
                item["reasons"].append(reason)
    manifest = data.files.load(crossed.SOURCES)
    result = {
        v: origin_audit.witness_rows(v, cases, manifest) for v, cases in pending.items()
    }
    data.files.save(AUDIT, result)
    print(
        "Verified crossed raw witness frames",
        {k: len(v) for k, v in result.items()},
        flush=True,
    )


def run():
    expected = data.files.load(DIGESTS)
    replay.compare(inputs(), expected["inputs"])
    codec.freeze(False)
    repair.freeze(False)
    crossed.extract()
    codec.run()
    repair.run()
    unseen.run()
    vintage.run()
    figure.run()
    audit()
    replay.compare(products(), expected["products"])
    print(
        "Verified crossed replay fingerprints",
        len(inputs()),
        len(products()),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--audit", action="store_true")
    group.add_argument("--record", action="store_true")
    args = p.parse_args()
    if args.audit:
        audit()
    elif args.record:
        if DIGESTS.exists():
            raise ValueError("Reference digests already exist")
        data.files.save(
            DIGESTS,
            dict(inputs=replay.hashes(inputs()), products=replay.hashes(products())),
        )
    else:
        run()
