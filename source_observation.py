"""Bind bounded, read-only observation plans to pinned Python source."""

import ast
import datetime as dt
import math
import re
import sys
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache

import numpy as np
import pandas as pd

IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
QUALIFIED = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\Z")
MAX_ROWS = 64
MAX_EVENTS = 32


class InvalidPlan(ValueError):
    """The proposed plan falls outside the observer language."""


def field_name(name):
    return isinstance(name, str) and bool(IDENTIFIER.fullmatch(name))


def fields(mapping):
    if not isinstance(mapping, dict) or not 1 <= len(mapping) <= 8:
        raise InvalidPlan("Capture fields must be a mapping of 1 to 8 aliases")
    result = {}
    for alias, names in mapping.items():
        if isinstance(names, str):
            names = [names]
        if (
            not field_name(alias)
            or not isinstance(names, list)
            or not 1 <= len(names) <= 3
            or any(not field_name(n) and n != "$return" for n in names)
        ):
            raise InvalidPlan(
                "Capture values must name the return value or frame locals"
            )
        result[alias] = tuple(names)
    return result


@dataclass(frozen=True)
class Observer:
    key: str
    function: str
    event: str
    anchor: str | None
    fields: dict

    @classmethod
    def parse(cls, item):
        if not isinstance(item, dict) or not {"id", "function", "event", "read"} <= set(
            item
        ):
            raise InvalidPlan("Observer needs id, function, event and read")
        if set(item) - {"id", "function", "event", "read", "anchor"}:
            raise InvalidPlan("Unknown observer attribute")
        key, function, event = (item[k] for k in ("id", "function", "event"))
        anchor = item.get("anchor")
        if (
            not field_name(key)
            or not isinstance(function, str)
            or not QUALIFIED.fullmatch(function)
        ):
            raise InvalidPlan("Invalid observer or qualified function")
        if event not in ("call", "return", "line"):
            raise InvalidPlan("Unsupported observer event")
        if event == "line":
            if (
                not isinstance(anchor, str)
                or not 3 <= len(anchor.strip()) <= 150
                or "\n" in anchor
            ):
                raise InvalidPlan("Line observers need a one-line source anchor")
        elif anchor is not None:
            raise InvalidPlan("Only line observers have anchors")
        return cls(key, function, event, anchor, fields(item["read"]))


@dataclass(frozen=True)
class Decision:
    source: str
    column: str | None
    mode: str
    link: tuple
    scope: tuple
    value: str | None

    @classmethod
    def parse(cls, item, observers):
        required = {"rows", "mode", "link", "scope"}
        if (
            not isinstance(item, dict)
            or not required <= set(item)
            or set(item) - required - {"value"}
        ):
            raise InvalidPlan("Decision needs rows, mode, link and scope")
        origin = item["rows"]
        if not isinstance(origin, str) or origin.count(".") > 1:
            raise InvalidPlan("Rows must identify an observer or one captured table")
        key, _, column = origin.partition(".")
        if key not in observers or (column and column not in observers[key].fields):
            raise InvalidPlan("Decision references an undeclared capture")
        mode = item["mode"]
        value = item.get("value")
        if mode not in ("bind", "unique") or (
            mode == "unique" and not field_name(value)
        ):
            raise InvalidPlan(
                "Choose bind or unique, naming a source value column for unique"
            )
        if mode == "bind" and value is not None:
            raise InvalidPlan("Bind retains the native response")
        return cls(
            key,
            column or None,
            mode,
            clauses(item["link"]),
            clauses(item["scope"]),
            value,
        )


def clauses(items):
    if not isinstance(items, list) or len(items) > 6:
        raise InvalidPlan("A predicate list can contain at most six comparisons")
    if any(
        not isinstance(x, list)
        or len(x) != 3
        or not field_name(x[0])
        or x[1] not in ("eq", "between")
        or not field_name(x[2])
        for x in items
    ):
        raise InvalidPlan(
            "Comparison must give evidence field, operator and context field"
        )
    return tuple(tuple(x) for x in items)


def parse_plan(document):
    if not isinstance(document, dict) or set(document) != {"observers", "decision"}:
        raise InvalidPlan("Plan needs observers and decision")
    payload = document["observers"]
    if not isinstance(payload, list) or not 1 <= len(payload) <= 3:
        raise InvalidPlan("One to three observers are supported")
    observers = {}
    for item in payload:
        observer = Observer.parse(item)
        if observer.key in observers:
            raise InvalidPlan("Observer ids must be unique")
        observers[observer.key] = observer
    return tuple(observers.values()), Decision.parse(document["decision"], observers)


@cache
def source_index(path):
    source = path.read_text()
    functions = {}

    def walk(node, namespace=""):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = namespace + child.name
                if not isinstance(child, ast.ClassDef):
                    functions[name] = child
                walk(child, name + ".")
            else:
                walk(child, namespace)

    walk(ast.parse(source))
    return tuple(source.splitlines()), functions


def statement_lines(node):
    """Return statement starts within this function, excluding nested scopes."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(child, ast.stmt):
            yield child.lineno
        yield from statement_lines(child)


def resolve(observers, paths):
    hits, absent = {}, []
    for observer in observers:
        matches = []
        for path in paths:
            source, functions = source_index(path)
            function = functions.get(observer.function)
            if function is None:
                continue
            line = None
            if observer.event == "line":
                lines = sorted(
                    {
                        i
                        for i in statement_lines(function)
                        if observer.anchor.strip() in source[i - 1].strip()
                    }
                )
                if len(lines) != 1:
                    continue
                line = lines[0]
            matches.append((str(path), observer.function, observer.event, line))
        if len(matches) == 1:
            hits.setdefault(matches[0], []).append(observer)
        else:
            absent.append(observer.key)
    return hits, tuple(absent)


def snapshot(value):
    """Copy only bounded data keys and scalar values from trusted tool frames."""
    if isinstance(value, (np.bool_, np.integer, np.floating)):
        value = value.item()
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is str and len(value) <= 300:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, (dt.date, dt.datetime, pd.Timestamp)) and not pd.isna(value):
        return value.isoformat()
    if (
        isinstance(value, pd.DataFrame)
        and len(value.index) <= MAX_ROWS
        and len(value.columns) <= 20
    ):
        return [record(row) for row in value.to_dict(orient="records")]
    if isinstance(value, pd.Series) and len(value.index) <= 20:
        return record(value.to_dict())
    if isinstance(value, tuple) and hasattr(type(value), "_fields"):
        return record(dict(zip(type(value)._fields, value, strict=True)))
    if isinstance(value, (tuple, list)) and len(value) <= MAX_ROWS:
        if all(v is None or type(v) in (str, int, float, bool) for v in value):
            return [snapshot(v) for v in value]
    return None


def record(row):
    return {
        key: snapshot(value)
        for key, value in row.items()
        if field_name(key)
        and (
            value is None
            or isinstance(
                value, (str, int, float, bool, dt.date, np.generic, pd.Timestamp)
            )
        )
    }


class ObserverSession:
    def __init__(self, observers, paths):
        self.watch, self.absent = resolve(observers, paths)
        self.frames = defaultdict(list)
        self.exhausted = set()
        self.locations = defaultdict(dict)
        for (filename, function, event, line), items in self.watch.items():
            self.locations[filename, function][event, line] = items

    def _entry(self, frame, event, arg):
        if event != "call":
            return None
        name = frame.f_code.co_qualname.replace(".<locals>", "")
        points = self.locations.get((frame.f_code.co_filename, name))
        if not points:
            return None
        self._capture(frame, None, points.get(("call", None), ()))
        if all(e == "call" for e, _ in points):
            return None

        def on_event(active, phase, value):
            line = active.f_lineno if phase == "line" else None
            self._capture(active, value, points.get((phase, line), ()))
            return on_event

        return on_event

    def _capture(self, frame, result, observers):
        if not observers:
            return
        locals_ = frame.f_locals
        for observer in observers:
            rows = self.frames[observer.key]
            if len(rows) >= MAX_EVENTS:
                self.exhausted.add(observer.key)
                continue
            observed = {}
            for alias, names in observer.fields.items():
                for name in names:
                    if name == "$return" and observer.event == "return":
                        observed[alias] = snapshot(result)
                        break
                    if name in locals_:
                        observed[alias] = snapshot(locals_[name])
                        break
            rows.append(observed)

    @contextmanager
    def installed(self):
        previous = sys.gettrace()
        sys.settrace(self._entry)
        try:
            yield
        finally:
            sys.settrace(previous)


def equivalent(left, right):
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    return left == right


def passes(row, comparisons, context):
    for field, operator, target in comparisons:
        left, right = row.get(field), context.get(target)
        if left is None or right is None:
            return False
        if operator == "eq":
            if not equivalent(left, right):
                return False
        elif (
            type(left) not in (int, float)
            or not isinstance(right, tuple)
            or len(right) != 2
            or not right[0] <= left <= right[1]
        ):
            return False
    return True


def linked_rows(plan, frames, context, exhausted=()):
    if plan.source in exhausted:
        return ()
    observed = frames.get(plan.source, ())
    if plan.column:
        groups = [r.get(plan.column) for r in observed]
        if any(group is None for group in groups):
            return ()
        observed = [
            row
            for group in groups
            for row in (group if isinstance(group, list) else (group,))
            if isinstance(row, dict)
        ]
    return tuple(row for row in observed if passes(row, plan.link, context))


def decide(plan, frames, context, exhausted=()):
    linked = linked_rows(plan, frames, context, exhausted)
    if plan.mode == "bind":
        if linked and all(passes(row, plan.scope, context) for row in linked):
            return context.get("response_value")
        return None
    eligible = [
        row.get(plan.value) for row in linked if passes(row, plan.scope, context)
    ]
    if (
        eligible
        and all(type(v) in (int, float) for v in eligible)
        and len(set(eligible)) == 1
    ):
        return eligible[0]
    return None
