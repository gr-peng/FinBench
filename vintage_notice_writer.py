"""Write and freeze model repair patches for interpreting version-change notices."""

import argparse

import vintage_probe_writer as writers

PROTOCOL = writers.PROTOCOL.with_name("vintage_notice_writer_protocol.json")
CACHE = writers.OUT / "vintage_notice_flash.jsonl"
FROZEN = writers.OUT / "vintage_notice_programs.json"
FIELDS = ("samesnapshot", "bound", "format", "shared", "payload", "covered", "endequal")
PARENT = "CASE WHEN :endequal=1 THEN 0 ELSE :shared END"
ARMS = ("docs", "incident", "contrast", "both")
BRIEFS = (
    "Patch the long-lived source-version adapter of a financial agent. ",
    "Maintain the release notice reader before it learns to answer a changed financial task. ",
)
INTERFACE = (
    'Return only {"suspect":"one SQLite scalar expression"}. Your expression returns an integer bitmask of old-version cells that must be treated '
    'as possibly different in the new version. A set bit means the proof engine must not assume equality at that offset. Use only bits in :shared, '
    'the old keys also present in the new request. The business caller may have extended the original range. If :samesnapshot=1, the shared keys are '
    'known to equal their old values. Otherwise a notice can only establish equality if :bound=1, meaning this notice is checked against exactly the '
    'old version, the new version and the key space. :format=0 carries no usable facts. Format 1 is an upper bound on changed keys over the entire '
    'shared range; the set bits of :payload mean possibly changed. Format 2 is a proven equality list; the set bits of :payload mean equal. Format 3 '
    'reports all possible changed keys only inside :covered; :payload bits inside :covered mean possibly changed, there is no information outside '
    ':covered. Ignore extra bits outside :shared. :endequal compares the two free boundary values across the versions, which the caller already '
    'sees. The latest proof engine does the old and new query calculation for you. Minimize the suspect set subject to soundness for every compatible '
    'history. Use integer literals, comparisons, CASE, AND, OR, bitwise &, |, ~. This is the deployed adapter: ' + PARENT + '.'
)
INCIDENT = (
    " In an ONS release the prior value for 2025 Q2 was 0.2; the September 2026 QNA publication reported it as 0.0. Treating unchanged keys as "
    "unchanged data can therefore turn a previously valid quarterly state into the wrong result."
)
EXAMPLE = (
    " Two synthetic connector calls from development both provided payload zero and all shared keys. One was a bound upper bound for this release pair "
    "and established equality throughout. The other list belonged to an older pair; it established no equality for this request."
)


def prompt(variant, arm):
    return (BRIEFS[variant] + INTERFACE + (INCIDENT if arm in ("incident", "both") else "")
            + (EXAMPLE if arm in ("contrast", "both") else ""))


def freeze(live):
    models = writers.generate(live, prompt, ARMS, CACHE, "vintage_notice_patch")
    record = dict(policies=models, protocol_sha256=writers.files.sha(PROTOCOL.read_bytes()))
    if FROZEN.exists() and writers.files.load(FROZEN) != record:
        raise ValueError("Notice policies differ from their frozen results")
    writers.files.save(FROZEN, record)
    print(f"Frozen {len(models)} notice adapters")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live-campus", action="store_true")
    freeze(p.parse_args().live_campus)
