"""Discover a local quote tool's wire dialect and verify scoped responses."""

import json
import select
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from financial_choice_delegate import TierSummaries
from financial_choice_supplier import ACTIONS, STATES
from finch_release_revalidation import commitment, encoding

SERVER = Path(__file__).with_name("financial_choice_supplier.py")


class ToolClosed(RuntimeError):
    """The tool exited or stopped responding before a response arrived."""


def authenticate(public, response, *, request, supplier, case, kind):
    body = response["body"]
    public.verify(bytes.fromhex(response["signature"]), encoding(body))
    if (body["request"], body["supplier"], body["case"], body["kind"]) != (request, supplier, case, kind):
        raise ValueError("Unexpected signed response scope")
    return body["payload"]


class Wire:
    def __init__(self, root, supplier, dialect, public, *, response_timeout=12, vault_entries=None, vault_policy="fifo"):
        self.root, self.supplier, self.dialect = root, supplier, dialect
        self.public = Ed25519PublicKey.from_public_bytes(public)
        self.response_timeout = response_timeout
        self.vault_entries = vault_entries
        self.vault_policy = vault_policy
        self.process = None

    def __enter__(self):
        options = ("--vault-entries", str(self.vault_entries)) if self.vault_entries is not None else ()
        if self.vault_policy != "fifo":
            options += ("--vault-policy", self.vault_policy)
        self.process = subprocess.Popen((sys.executable, "-u", str(SERVER), "--root", str(self.root),
                                         "--supplier", self.supplier, "--dialect", self.dialect, *options),
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        return self

    def __exit__(self, *_):
        process = self.process
        process.stdin.close()
        try:
            process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=4)
        finally:
            process.stdout.close()

    def call(self, case, method, **params):
        process = self.process
        request = uuid4().hex
        message = {"jsonrpc": "2.0", "id": request, "method": method, "params": {"case": case, **params}}
        try:
            process.stdin.write(encoding(message).decode() + "\n")
            process.stdin.flush()
        except BrokenPipeError as error:
            raise ToolClosed("Write could not reach the supplier") from error
        ready, _, _ = select.select((process.stdout,), (), (), self.response_timeout)
        if not ready:
            raise ToolClosed("Timed out waiting on the supplier")
        line = process.stdout.readline()
        if not line:
            raise ToolClosed("Supplier stopped delivering results")
        reply = json.loads(line)
        if (reply.get("jsonrpc"), reply["id"]) != ("2.0", request):
            raise ValueError("Unmatched tool response")
        if "error" in reply:
            raise ValueError(reply["error"]["message"])
        try:
            return authenticate(self.public, reply["result"], request=request, supplier=self.supplier,
                                case=case, kind=method)
        except InvalidSignature as error:
            raise ValueError("A tool response failed authentication") from error


@dataclass(frozen=True)
class Prepared:
    attempt: str
    action: str
    digest: str
    ticket: list
    choices: tuple[str, ...] = ()


class Harness:
    def __init__(self, wire, case, quote):
        self.wire, self.case, self.quote = wire, case, quote
        self.identity = commitment(quote.body)
        discovery = self.scoped("describe")
        methods, codes, field = (discovery[name] for name in ("methods", "codes", "phase_field"))
        if (set(methods) != set(ACTIONS) or len(set(methods.values())) != len(ACTIONS)
                or set(codes) != set(STATES) or len(set(codes.values())) != len(STATES)
                or field not in ("phase", "status")):
            raise ValueError("The authenticated tool vocabulary is incomplete or ambiguous")
        self.methods, self.phase_field = methods, field
        self.codes = {code: state for state, code in codes.items()}

    def scoped(self, method, **args):
        data = self.wire.call(self.case, method, **args)
        if data["quote"] != self.identity:
            raise ValueError("Response is about another quote")
        return data

    def operation(self, name, **args):
        return self.scoped(self.methods[name], **args)

    def prepare(self, identity, *, choices=None):
        args = {"choices": choices} if choices is not None else {}
        data = self.operation("prepare", attempt=identity, **args)
        ticket = data["ticket"]
        allowed = tuple(data.get("choices", (data["action"],)))
        if (data["attempt"] != identity or data["digest"] != commitment((identity, ticket))
                or not allowed or allowed[0] != data["action"] or set(allowed) - set(self.quote.actions)
                or len(allowed) != len(set(allowed))
                or (choices is not None and set(choices) != set(allowed))):
            raise ValueError("A prepared action does not match its request")
        return Prepared(identity, data["action"], data["digest"], ticket, allowed)

    def result(self, name, prepared, **args):
        data = self.operation(name, attempt=prepared.attempt, **args)
        if (not data["available"] or (data["attempt"], data["digest"], data["action"]) != (
                prepared.attempt, prepared.digest, prepared.action)):
            raise ValueError("Result is not about the prepared attempt")
        state = self.codes[data[self.phase_field]]
        if "choices" in data:
            permitted = prepared.choices or (prepared.action,)
            posted = data.get("posted_action")
            if (tuple(data["choices"]) != permitted or (state == "committed" and posted not in permitted)
                    or (state != "committed" and posted is not None)):
                raise ValueError("The actual effect does not match its staged scope")
        elif len(prepared.choices) > 1:
            raise ValueError("The delegated receipt omitted its action scope")
        if data.get("summaries"):
            evidence = TierSummaries(self.quote)
            paid = {row[0] for row in data["purchases"] if row[1] == "summary"}
            if paid != {row["product"] for row in data["summaries"]}:
                raise ValueError("A summary is not bound to a paid product")
            for group in data["summaries"]:
                evidence.accept(group["roles"], group["tiers"])
            raw = data.get("observation", [])
            if raw and (len(raw) != len(self.quote.required) or any(bit not in (-1, 0, 1) for bit in raw)
                        or any(raw[i] != -1 for i in evidence.covered)):
                raise ValueError("The signed summary overlaps a raw observation")
        return data | {"state": state}

    def submit(self, prepared):
        return self.result("submit", prepared, ticket=prepared.ticket)

    def coverage(self):
        return self.operation("coverage")["coverage"]
