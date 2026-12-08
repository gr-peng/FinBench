"""Versioned config commits shared by streaming runs and durable deployments."""

import fcntl
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from benchmark import stable


@dataclass(frozen=True)
class State:
    slots: dict
    revision: int = 0
    applied: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Patch:
    transaction: str
    revision: int
    assignments: dict

    @property
    def digest(self):
        return stable(str(self.revision), json.dumps(self.assignments, sort_keys=True))


def propose(state, adapters, transaction):
    if len(set(adapters)) != len(adapters):
        raise ValueError("Duplicate adapter")
    updates = {adapter: 1 - state.slots[adapter] for adapter in adapters}
    return Patch(transaction, state.revision, updates)


def apply(state, patch):
    """Assignments are absolute. Repeating an identical transaction leaves the state unchanged."""
    if patch.transaction in state.applied:
        if state.applied[patch.transaction] != patch.digest:
            raise ValueError("Transaction ID reused with a different patch")
        return state
    if patch.revision != state.revision:
        raise ValueError("Patch was prepared against an older harness revision")
    if any(
        key not in state.slots or type(value) is not int or value not in (0, 1)
        for key, value in patch.assignments.items()
    ):
        raise ValueError("Patch has an invalid adapter or clock")
    return State(
        {**state.slots, **patch.assignments},
        state.revision + 1,
        {**state.applied, patch.transaction: patch.digest},
    )


def commit_checkpoint(path, initial, patch):
    """Apply one transaction using an atomic, locked checkpoint on the local filesystem."""
    path = Path(path)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = State(**json.loads(path.read_text())) if path.exists() else initial
        updated = apply(current, patch)
        if updated is current and path.exists():
            return current
        fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "w") as out:
                json.dump(asdict(updated), out, sort_keys=True)
                out.write("\n")
                out.flush()
                os.fsync(out.fileno())
            os.replace(temp, path)
            parent_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
        return updated
