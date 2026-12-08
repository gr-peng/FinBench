"""Learn a cross-office reporting-window observation from public datetime methods and real TZif releases."""

import argparse
import io
import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import quantlib_calendar_data as files
import rank_transfer_data as ranks
from native_route_bench import OUT as RESULTS
from notice_scope_evolution import decode

ROOT = files.ROOT.parent / "timezone_transfer"
SPEC = files.load(ROOT / "protocol.json")
MANIFEST = ROOT / "sources.json"
ZONES = ROOT / "zone_bytes.json.gz"
RESPONSES = RESULTS / "timezone_observer_responses.jsonl"
FROZEN = RESULTS / "timezone_observer_policies.json"
OUT = RESULTS / "timezone_observer.json"
ARMS = ("interface", "source_experience", "target_incident", "source_and_target")
SKIP = {"now", "today", "utcnow", "astimezone", "strftime", "ctime"}
CONTRACTS = ("elapsed", "endpoints")


def fetch():
    import base64

    manifest, zones = {}, {}
    for version in SPEC["source_versions"]:
        url = f"https://pypi.org/pypi/tzdata/{version}/json"
        meta = json.loads(files.fetch(url))
        wheel = next(
            item for item in meta["urls"] if item["filename"].endswith("none-any.whl")
        )
        content = files.fetch(wheel["url"])
        if files.sha(content) != wheel["digests"]["sha256"]:
            raise ValueError("Unexpected IANA wheel")
        with ZipFile(io.BytesIO(content)) as reader:
            table = {
                zone: reader.read("tzdata/zoneinfo/" + zone) for zone in SPEC["zones"]
            }
            licenses = [
                p
                for p in reader.namelist()
                if "/license" in p.lower() and not p.endswith("/")
            ]
            for name in licenses:
                license_path = ROOT / (version + "-" + Path(name).name)
                license_path.write_bytes(reader.read(name))
        manifest[version] = {
            "url": wheel["url"],
            "metadata": url,
            "sha256": files.sha(content),
            "zone_sha256": {z: files.sha(raw) for z, raw in table.items()},
        }
        zones[version] = {z: base64.b64encode(raw).decode() for z, raw in table.items()}
    if MANIFEST.exists() and files.load(MANIFEST) != manifest:
        raise ValueError(
            "Public tzdata artifacts differ from the frozen source manifest"
        )
    if ZONES.exists() and files.load(ZONES) != zones:
        raise ValueError("Timezone bytes differ from the archived release panel")
    files.save(MANIFEST, manifest)
    files.save(ZONES, zones)


def normalize(v):
    if v is None or isinstance(v, (str, int, float)):
        return v
    if isinstance(v, timedelta):
        return int(v.total_seconds())
    if isinstance(v, (date, time)):
        return v.isoformat()
    if isinstance(v, tuple):
        return json.dumps(list(v), separators=(",", ":"))
    if isinstance(v, (ZoneInfo, timezone)):
        return v.key if isinstance(v, ZoneInfo) else v.tzname(None)
    raise TypeError("Not a scalar datetime observation")


def native_value(value, name):
    field = getattr(value, name)
    return normalize(field() if callable(field) else field)


def catalog():
    sample = datetime(2010, 1, 15, 8, 30, tzinfo=timezone(timedelta(hours=2), "A"))
    result = {}
    for n in sorted(dir(sample)):
        if n.startswith("_") or n in SKIP:
            continue
        try:
            val = native_value(sample, n)
        except (TypeError, ValueError, OverflowError):
            continue
        result[n] = {"type": type(val).__name__, "example": val}
    return result


def native(left, right):
    utc = (left.astimezone(timezone.utc), right.astimezone(timezone.utc))
    return {
        "elapsed": int((utc[1] - utc[0]).total_seconds()),
        "endpoints": tuple(x.isoformat() for x in utc),
    }


def example():
    a = datetime(2010, 1, 15, 8, 30)
    b = datetime(2010, 1, 15, 16)

    def world(shift):
        return native(
            a.replace(tzinfo=timezone(timedelta(hours=2 + shift), "office-a")),
            b.replace(tzinfo=timezone(timedelta(hours=-3 + shift), "office-b")),
        )

    return {
        "old_utc_offsets_hours": [2, -3],
        "new_utc_offsets_hours": [3, -2],
        "old_outputs": world(0),
        "new_outputs": world(1),
    }


class Reader:
    def __init__(self, standard_format=False):
        self.conn = sqlite3.connect(":memory:", cached_statements=128)
        self.conn.execute("PRAGMA query_only=ON")
        self.conn.create_function("read", 2, self.read)
        self.standard_format = standard_format
        self.format_conn = None
        if standard_format:
            self.format_conn = sqlite3.connect(":memory:")
            self.conn.create_function(
                "strftime", -1, self.explicit_strftime, deterministic=True
            )
        self.allowed = frozenset(catalog())
        self.conn.set_authorizer(self.authorize)
        self.samples = {}
        self.access = Counter()

    def explicit_strftime(self, *args):
        if (
            len(args) < 2
            or len(args) > 6
            or any(
                str(v).strip().lower()
                in {"now", "subsec", "subsecond", "localtime", "utc"}
                for v in args[1:]
            )
        ):
            raise ValueError("An explicit deterministic date is required")
        placeholders = ",".join("?" for _ in args)
        return self.format_conn.execute(
            "SELECT strftime(" + placeholders + ")", args
        ).fetchone()[0]

    def close(self):
        self.conn.close()
        if self.format_conn is not None:
            self.format_conn.close()

    def authorize(self, action, first, second, db, source):
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if (
            action == sqlite3.SQLITE_FUNCTION
            and second == "strftime"
            and self.standard_format
        ):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and (second or "").lower() in {
            "read",
            "abs",
            "coalesce",
            "ifnull",
            "iif",
            "round",
            "typeof",
            "min",
            "max",
            "printf",
            "nullif",
            "substr",
            "instr",
        }:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def read(self, slot, name):
        if slot not in self.samples or name not in self.allowed:
            self.access[(str(slot), "unavailable:" + str(name))] += 1
            raise ValueError(
                "Unknown read slot or public deterministic datetime method"
            )
        self.access[(slot, name)] += 1
        return self.samples[slot][name]

    def observe(self, sql, left, right, contract):
        self.samples = {"left": left, "right": right}
        self.access.clear()
        if not isinstance(sql, str) or not 0 < len(sql) <= 5000:
            return None, {}, "Missing observation program"
        chunks = 0

        def step_limit():
            nonlocal chunks
            chunks += 1
            return int(chunks >= 50)

        self.conn.set_progress_handler(step_limit, 100)
        try:
            rows = self.conn.execute(sql, {"contract": contract}).fetchmany(2)
            if (
                len(rows) != 1
                or not 1 <= len(rows[0]) <= 4
                or any(isinstance(v, bytes) for v in rows[0])
            ):
                raise ValueError("Expected one row of one to four scalars")
            return rows[0], dict(self.access), None
        except (ValueError, sqlite3.Error) as exc:
            return None, dict(self.access), str(exc)
        finally:
            self.conn.set_progress_handler(None, 0)


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1024) if live else None,
        cache_path=RESPONSES,
        label="timezone_observer",
        ordinary_limit=1024,
    )
    old = files.load(ranks.DEV)
    source_note = bank.get(
        "Extract a reusable lesson about which evidence to retain for a cached answer. The next tool "
        "is unknown. Use the two output contracts of this real GDP ranking example: id alone, or id "
        "with its old score. Return JSON with one field lesson (at most 80 words).\n"
        + json.dumps(old)
    )
    note = decode(source_note).get("lesson")
    if not isinstance(note, str) or not note.strip():
        raise ValueError("Unusable source lesson")
    api = catalog()
    prompt = (
        "Write a reusable fingerprint SELECT for a financial operations agent. A request has two aware Python "
        "datetimes: left office reporting-window start and right office end. The wall dates, wall times, zone "
        "identifiers and fold bits of this request stay fixed across time-zone database versions. The required "
        "answer for :contract='elapsed' is the signed elapsed seconds between the two UTC instants. For "
        ":contract='endpoints' it is the ordered pair of UTC instants. Your SQL runs separately on each version, "
        "emits one row with 1 to 4 SQLite scalars, and the cache is reused exactly when the two rows compare equal. "
        "Avoid missed changes and redundant refreshes, then minimize datetime reads and expensive endpoint "
        "conversions. Only read('left',name) and read('right',name) access state; they call deterministic public "
        "methods/attributes. Timedeltas produce integer seconds. SQLite arithmetic, comparisons, CASE, "
        "and string formatting are available. No other input tables. Return only JSON with key sql. "
        "Method names and normalized example outputs for one development datetime follow.\n"
        + json.dumps(api)
    )

    def one(arm):
        p = prompt
        if arm in ("source_experience", "source_and_target"):
            p += "\nEarlier tool's lesson:\n" + note
        if arm in ("target_incident", "source_and_target"):
            p += "\nOne native fixed-offset example:\n" + json.dumps(example())
        reader = Reader()
        sample = {k: v["example"] for k, v in api.items()}
        tries = []
        try:
            for retry in range(2):
                response = bank.get(p)
                sql = decode(response).get("sql")
                errors = [reader.observe(sql, sample, sample, c)[2] for c in CONTRACTS]
                tries.append(
                    {
                        "key": response["key"],
                        "usage": response["usage"],
                        "errors": errors,
                    }
                )
                if not any(errors):
                    break
                if not retry:
                    p += (
                        "\nPrevious answer and serialization/execution error:\n"
                        + str(response["text"])
                        + str(errors)
                    )
            return arm, {"sql": sql if not any(errors) else None, "attempts": tries}
        finally:
            reader.close()

    with ThreadPoolExecutor(max_workers=3) as pool:
        policies = dict(pool.map(one, ARMS))
    files.save(
        FROZEN,
        {
            "policies": policies,
            "source_lesson": note,
            "lesson_key": source_note["key"],
            "lesson_usage": source_note["usage"],
            "catalog": api,
            "protocol_sha256": files.sha((ROOT / "protocol.json").read_bytes()),
            "source_sha256": files.sha(ranks.DEV.read_bytes()),
            "example": example(),
        },
    )
    print(
        "Frozen datetime programs",
        {a: v["sql"] is not None for a, v in policies.items()},
        flush=True,
    )


def standard_programs(records, surface):
    archive = {r["key"]: r for r in map(json.loads, surface.open())}
    selected = {}
    for name, policy in records.items():
        reader = Reader(standard_format=True)
        if name.startswith("cap_"):
            import timezone_capability_repair as capability

            reader.allowed = frozenset(reader.allowed - capability.HIDDEN)
        sample = {k: v["example"] for k, v in catalog().items() if k in reader.allowed}
        try:
            for attempt in policy["attempts"]:
                sql = decode(archive[attempt["key"]]).get("sql")
                if all(
                    reader.observe(sql, sample, sample, c)[2] is None for c in CONTRACTS
                ):
                    selected["std_" + name] = {"sql": sql, "key": attempt["key"]}
                    break
            else:
                selected["std_" + name] = {"sql": None, "key": None}
        finally:
            reader.close()
    return selected


def run():
    import base64
    import timezone_capability_repair as capability

    record = files.load(FROZEN)
    if record["protocol_sha256"] != files.sha(
        (ROOT / "protocol.json").read_bytes()
    ) or record["source_sha256"] != files.sha(ranks.DEV.read_bytes()):
        raise ValueError("Frozen training input changed")
    manifest, encoded = files.load(MANIFEST), files.load(ZONES)
    zones = {}
    for version, table in encoded.items():
        for name, data in table.items():
            raw = base64.b64decode(data)
            if files.sha(raw) != manifest[version]["zone_sha256"][name]:
                raise ValueError("Corrupt TZif archive")
            zones[version, name] = ZoneInfo.from_file(io.BytesIO(raw), key=name)
    reader = Reader()
    restricted = Reader()
    cap = files.load(capability.FROZEN)
    if cap["parent_sha256"] != files.sha(FROZEN.read_bytes()) or cap[
        "protocol_sha256"
    ] != files.sha(capability.PROTOCOL.read_bytes()):
        raise ValueError("Capability repair differs from its parent or protocol")
    restricted.allowed = frozenset(cap["permitted"])
    standard = Reader(standard_format=True)
    standard_cap = Reader(standard_format=True)
    standard_cap.allowed = restricted.allowed

    @lru_cache(maxsize=None)
    def endpoint(version, name, local):
        value = local.replace(tzinfo=zones[version, name])
        return value, {n: native_value(value, n) for n in reader.allowed}

    a, b = "read('left','utcoffset')", "read('right','utcoffset')"
    t, u = "read('left','timestamp')", "read('right','timestamp')"
    programs = {
        "constant": "SELECT 1",
        "zone_labels": "SELECT read('left','tzname'), read('right','tzname')",
        "both_offsets": f"SELECT {a},{b}",
        "difference": f"SELECT {b}-{a}",
        "contract_offsets": f"SELECT CASE WHEN :contract='elapsed' THEN {b}-{a} ELSE {a} END, CASE WHEN :contract='endpoints' THEN {b} END",
        "recompute": f"SELECT CASE WHEN :contract='elapsed' THEN {u}-{t} ELSE {t} END, CASE WHEN :contract='endpoints' THEN {u} END",
    }
    programs.update({k: v["sql"] for k, v in record["policies"].items()})
    programs.update(
        {
            "cap_unchanged": record["policies"]["interface"]["sql"],
            "cap_reference": programs["contract_offsets"],
        }
    )
    programs.update({"cap_" + k: v["sql"] for k, v in cap["policies"].items()})
    formatting = standard_programs(record["policies"], RESPONSES)
    formatting.update(
        standard_programs(
            {"cap_" + k: v for k, v in cap["policies"].items()}, capability.RESPONSES
        )
    )
    programs.update({k: v["sql"] for k, v in formatting.items()})
    total, by_contract, reads = (
        defaultdict(Counter),
        defaultdict(lambda: defaultdict(Counter)),
        defaultdict(Counter),
    )
    split = defaultdict(Counter)
    versions = SPEC["source_versions"]
    dates = [
        date(y, m, 15)
        for y in range(2023, 2027)
        for m in range(1, 13)
        if (y, m) <= (2026, 11)
    ]
    changed_endpoints = set()
    try:
        for prev, nxt in zip(versions, versions[1:]):
            for d in dates:
                for z1, z2 in ((i, j) for i in SPEC["zones"] for j in SPEC["zones"]):
                    for lag in (0, 7):
                        left = datetime.combine(d, time(8, 30))
                        right = datetime.combine(d + timedelta(days=lag), time(16))
                        old = [endpoint(prev, z1, left), endpoint(prev, z2, right)]
                        new = [endpoint(nxt, z1, left), endpoint(nxt, z2, right)]
                        prior = native(old[0][0], old[1][0])
                        current = native(new[0][0], new[1][0])
                        for zone, local, was, now in zip(
                            (z1, z2), (left, right), old, new
                        ):
                            if was[1]["utcoffset"] != now[1]["utcoffset"]:
                                changed_endpoints.add(
                                    (prev, nxt, zone, local.isoformat())
                                )
                        split[prev + "->" + nxt].update(
                            windows=1,
                            same_shift_cancels=prior["endpoints"]
                            != current["endpoints"]
                            and prior["elapsed"] == current["elapsed"],
                        )
                        for contract in CONTRACTS:
                            change = prior[contract] != current[contract]
                            shared = {}
                            for name, sql in programs.items():
                                engine = (
                                    standard_cap
                                    if name.startswith("std_cap_")
                                    else standard
                                    if name.startswith("std_")
                                    else restricted
                                    if name.startswith("cap_")
                                    else reader
                                )
                                key = (engine, sql)
                                if key not in shared:
                                    x, rx, ex = engine.observe(
                                        sql, old[0][1], old[1][1], contract
                                    )
                                    y, ry, ey = engine.observe(
                                        sql, new[0][1], new[1][1], contract
                                    )
                                    shared[key] = (
                                        ex or ey,
                                        x != y,
                                        Counter(rx) + Counter(ry),
                                    )
                                error, refresh, access = shared[key]
                                refresh = bool(error) or refresh
                                if (
                                    name
                                    in (
                                        "contract_offsets",
                                        "recompute",
                                        "cap_reference",
                                    )
                                    and refresh != change
                                ):
                                    raise ValueError(
                                        f"Native time-zone reference mismatch for {name}, {contract}, {prev}->{nxt}, "
                                        f"{z1}, {z2}, {d}, lag {lag}, native {change}, observer {refresh}, error {error}"
                                    )
                                counts = {
                                    "n": 1,
                                    "changed": change,
                                    "correct": refresh == change,
                                    "unsafe_reuse": change and not refresh,
                                    "unnecessary_refresh": refresh and not change,
                                    "fallback_refresh": bool(error),
                                    "primitive_calls": sum(access.values()),
                                }
                                total[name].update(counts)
                                by_contract[contract][name].update(counts)
                                reads[name].update(
                                    {
                                        f"{slot}/{method}": count
                                        for (slot, method), count in access.items()
                                    }
                                )
    finally:
        for engine in (reader, restricted, standard, standard_cap):
            engine.close()
    result = {
        "methods": total,
        "by_contract": by_contract,
        "getter_calls": reads,
        "by_transition": split,
        "unique_changed_endpoints": len(changed_endpoints),
        "policy_sha256": files.sha(FROZEN.read_bytes()),
        "capability_sha256": files.sha(capability.FROZEN.read_bytes()),
        "standard_formatting_programs": formatting,
        "formatting_control_sha256": files.sha(
            (ROOT / "formatting_control.json").read_bytes()
        ),
        "tzif_sha256": files.sha(ZONES.read_bytes()),
    }
    files.save(OUT, result)
    print(
        "Time-zone release outcomes",
        dict(split),
        {
            k: (v["n"], v["unsafe_reuse"], v["unnecessary_refresh"])
            for k, v in total.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    flags = parser.parse_args()
    if flags.fetch:
        fetch()
    elif flags.freeze:
        freeze(flags.live_campus)
    else:
        run()
