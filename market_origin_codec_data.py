"""Hold out the opposite date on each registered exchange."""

import argparse

import market_itch_execution as itch
import market_origin_memory as mem

PROTOCOL = mem.data.origin.data.BASE / "origin_codec_protocol.json"
SOURCES = mem.data.origin.data.BASE / "origin_crossed_sources.json"
EXTRACT = mem.RESULTS / "origin_crossed_extraction.json"
FROZEN = mem.RESULTS / "origin_codec_writers.json"
PREFIX = "itch_crossed"


def source():
    return mem.data.files.load(PROTOCOL)["holdout"]


def extract():
    if not FROZEN.exists():
        raise ValueError("Freeze the writers before decoding the crossed archives")
    itch.extract(SOURCES, EXTRACT, PREFIX, source())


def held():
    return itch.held(EXTRACT, PREFIX, source())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    if p.parse_args().fetch:
        itch.fetch(SOURCES, source())
    else:
        extract()
