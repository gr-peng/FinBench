"""Validate model-produced expressions before inserting them into trusted tool source."""

import ast

from edgartools_cashflow import CONTINUING, TOTAL

PERIODS = {"annual", "quarterly"}
CASH_FIELDS = {"fiscal_year", "fiscal_period", "unit", "concept", "is_dimensioned"}
CASH_DATES = {"period_start", "period_end"}
CASH_DISCOVERABLE = CASH_DATES | {"filing_date", "scale"}
CASH_STRINGS = {"USD", "us-gaap:" + CONTINUING, "us-gaap:" + TOTAL}


class InvalidEdit(ValueError):
    """The expression requests operations outside the supported edit surface."""


def parse_patch(kind, text, expanded):
    if not isinstance(text, str) or len(text) > 900:
        raise InvalidEdit("Expected a short expression")
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, RecursionError) as error:
        raise InvalidEdit("Invalid expression syntax") from error
    if sum(1 for _ in ast.walk(node)) > 180:
        raise InvalidEdit("Expression exceeds the allowed size")
    if kind == "revenue":
        revenue_rows(node, expanded)
    elif kind == "cash_flow":
        cash_predicate(node, expanded)
    else:
        raise ValueError("Unknown tool family")
    return ast.unparse(node)


def revenue_period(node, expanded):
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value in PERIODS
    ):
        return
    if expanded and isinstance(node, ast.Name) and node.id == "period":
        return
    raise InvalidEdit("Expected a fixed period or the exposed requested period")


def revenue_rows(node, expanded):
    if isinstance(node, ast.Name) and node.id in {"ts", "filtered"}:
        return
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and not node.keywords
    ):
        name = node.func.id
        if len(node.args) == 2 and name == "_prefer_consolidated_totals":
            for arg in node.args:
                revenue_rows(arg, expanded)
            return
        if len(node.args) == 2 and name == "_of_period_type":
            revenue_rows(node.args[0], expanded)
            revenue_period(node.args[1], expanded)
            return
    if expanded and isinstance(node, ast.IfExp):
        comparison = node.test
        if (
            isinstance(comparison, ast.Compare)
            and len(comparison.ops) == 1
            and isinstance(comparison.ops[0], (ast.Eq, ast.NotEq))
        ):
            revenue_period(comparison.left, expanded)
            revenue_period(comparison.comparators[0], expanded)
            revenue_rows(node.body, expanded)
            revenue_rows(node.orelse, expanded)
            return
    raise InvalidEdit("Expected a row set composed with the listed helpers")


def cash_atom(node, binder, expanded):
    if isinstance(node, ast.Constant):
        value = node.value
        if value is None or type(value) is bool or type(value) is int and value == 0:
            return
        if isinstance(value, str) and value in CASH_STRINGS:
            return
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        name = node.value.id
        fields = CASH_FIELDS | CASH_DISCOVERABLE if expanded else CASH_FIELDS
        if name in {"fact", binder} and node.attr in fields:
            return
        if binder and name == binder and node.attr == "numeric_value":
            return
    if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) <= 4:
        if all(isinstance(elt, ast.Constant) for elt in node.elts):
            for elt in node.elts:
                cash_atom(elt, binder, expanded)
            return
    raise InvalidEdit("Expected a listed fact field or a comparison constant")


def cash_predicate(node, expanded, binder=None):
    if isinstance(node, ast.BoolOp):
        for value in node.values:
            cash_predicate(value, expanded, binder)
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        cash_predicate(node.operand, expanded, binder)
        return
    if isinstance(node, ast.Compare):
        for arg in [node.left, *node.comparators]:
            cash_atom(arg, binder, expanded)
        return
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and not node.keywords
        and len(node.args) == 1
    ):
        name, arg = node.func.id, node.args[0]
        if name == "bool" and isinstance(arg, ast.Name) and arg.id == "discontinued":
            return
        if name == "any" and binder is None and isinstance(arg, ast.GeneratorExp):
            if len(arg.generators) == 1:
                source = arg.generators[0]
                if (
                    not source.is_async
                    and isinstance(source.target, ast.Name)
                    and source.target.id not in {"fact", "discontinued", "any", "bool"}
                    and isinstance(source.iter, ast.Name)
                    and source.iter.id == "discontinued"
                ):
                    for part in [arg.elt, *source.ifs]:
                        cash_predicate(part, expanded, source.target.id)
                    return
    if isinstance(node, (ast.Attribute, ast.Constant)):
        cash_atom(node, binder, expanded)
        return
    raise InvalidEdit("Expected a Boolean expression over the supplied facts")
