"""A fail-closed evaluator for the scalar and bounded-range formulas in the FINCH pilot."""

from collections import namedtuple
from decimal import Decimal, ROUND_HALF_UP, InvalidOperation
from functools import lru_cache
from itertools import product
from math import isfinite
import operator
import re

from openpyxl.formula import Tokenizer
from openpyxl.formula.tokenizer import TokenizerError
from openpyxl.utils.cell import get_column_letter, range_boundaries


class Unsupported(ValueError):
    """Request the provider-computed value for formulas outside the fragment."""


Range = namedtuple("Range", "values")
PRECEDENCE = {"=": 1, "<>": 1, "<": 1, ">": 1, ">=": 1, "<=": 1, "&": 2,
              "+": 3, "-": 3, "*": 4, "/": 4, "^": 5}
COMPARISON = {"=": operator.eq, "<>": operator.ne, "<": operator.lt, ">": operator.gt,
              ">=": operator.ge, "<=": operator.le}
ARITHMETIC = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
              "^": operator.pow}


class Parser:
    def __init__(self, expression):
        try:
            self.tokens = [t for t in Tokenizer(expression).items if t.type != "WHITE-SPACE"]
        except TokenizerError as exc:
            raise Unsupported("Unrecognized formula") from exc
        self.pos = 0

    def next(self):
        if self.pos >= len(self.tokens):
            raise Unsupported("Truncated expression")
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def at(self, kind, subtype=None):
        if self.pos >= len(self.tokens):
            return False
        token = self.tokens[self.pos]
        return token.type == kind and (subtype is None or token.subtype == subtype)

    def require(self, kind, subtype):
        if not self.at(kind, subtype):
            raise Unsupported("Invalid formula structure")
        self.next()

    def expression(self, minimum=0):
        token = self.next()
        value = token.value
        if token.type == "OPERAND":
            if token.subtype == "RANGE":
                left = ("ref", value)
            elif token.subtype == "NUMBER":
                left = ("lit", float(value))
            elif token.subtype == "TEXT":
                left = ("lit", value[1:-1].replace('""', '"'))
            elif token.subtype == "LOGICAL":
                left = ("lit", value == "TRUE")
            else:
                raise Unsupported("Unsupported operand")
        elif token.type == "OPERATOR-PREFIX" and value in ("+", "-"):
            left = ("prefix", value, self.expression(7))
        elif token.type == "PAREN" and token.subtype == "OPEN":
            left = self.expression()
            self.require("PAREN", "CLOSE")
        elif token.type == "FUNC" and token.subtype == "OPEN":
            arguments = []
            if not self.at("FUNC", "CLOSE"):
                arguments.append(self.expression())
                while self.at("SEP", "ARG"):
                    self.next()
                    arguments.append(self.expression())
            self.require("FUNC", "CLOSE")
            left = ("function", value[:-1].upper(), tuple(arguments))
        else:
            raise Unsupported("Unrecognized expression")
        while self.at("OPERATOR-POSTFIX") and minimum <= 6:
            if self.next().value != "%":
                raise Unsupported("Unsupported postfix operator")
            left = ("percent", left)
        while self.at("OPERATOR-INFIX"):
            symbol = self.tokens[self.pos].value
            level = PRECEDENCE.get(symbol)
            if level is None:
                raise Unsupported("Unrecognized infix operator")
            if level < minimum:
                break
            self.next()
            left = ("infix", symbol, left, self.expression(level + 1))
        return left


@lru_cache(maxsize=16384)
def parse(expression):
    parser = Parser(expression)
    tree = parser.expression()
    if parser.pos != len(parser.tokens):
        raise Unsupported("Unsupported formula suffix")
    return tree


@lru_cache(maxsize=16384)
def addresses(text, sheet, maximum):
    if "!" in text:
        sheet, text = text.rsplit("!", 1)
        if sheet.startswith("'") and sheet.endswith("'"):
            sheet = sheet[1:-1].replace("''", "'")
        if not sheet or any(mark in sheet for mark in "[]:"):
            raise Unsupported("External or multi-sheet reference")
    if not re.fullmatch(r"\$?[A-Za-z]{1,3}\$?[1-9][0-9]*(?::\$?[A-Za-z]{1,3}\$?[1-9][0-9]*)?", text):
        raise Unsupported("Named, dynamic, or unbounded reference")
    c1, r1, c2, r2 = range_boundaries(text)
    if not (c1 <= c2 <= 16384 and r1 <= r2 <= 1048576) or (c2 - c1 + 1) * (r2 - r1 + 1) > maximum:
        raise Unsupported("Unregistered range size")
    return tuple((sheet, f"{get_column_letter(col)}{row}") for row, col in
                 product(range(r1, r2 + 1), range(c1, c2 + 1)))


def numeric(value):
    if value is None:
        return 0
    if type(value) in (int, float, bool):
        return value
    raise Unsupported("Unsupported numeric coercion")


def compare(left, right, symbol):
    if left is None:
        left = "" if isinstance(right, str) else 0
    if right is None:
        right = "" if isinstance(left, str) else 0
    if isinstance(left, str) and isinstance(right, str):
        left, right = left.casefold(), right.casefold()
    elif (isinstance(left, str) or isinstance(right, str) or isinstance(left, bool) != isinstance(right, bool)):
        raise Unsupported("Cross-type comparison")
    return COMPARISON[symbol](left, right)


def aggregate(name, args):
    numbers = []
    for val in args:
        if isinstance(val, Range):
            numbers.extend(x for x in val.values if type(x) in (int, float))
        elif val is not None and type(val) in (int, float):
            numbers.append(val)
        elif val is not None:
            raise Unsupported("Unsupported aggregate argument")
    if name == "COUNT":
        return len(numbers)
    if name == "SUM":
        return sum(numbers)
    if name == "AVERAGE":
        return sum(numbers) / len(numbers)
    return (min if name == "MIN" else max)(numbers, default=0)


AGGREGATE = {"SUM", "MIN", "MAX", "AVERAGE", "COUNT"}
SUPPORTED = AGGREGATE | {"IF", "ABS", "ROUND"}


def evaluate(tree, sheet, get, maximum):
    kind, *parts = tree

    def visit(child):
        return evaluate(child, sheet, get, maximum)

    if kind == "lit":
        return parts[0]
    if kind == "ref":
        text, = parts
        keys = addresses(text, sheet, maximum)
        return Range(tuple(get(key) for key in keys)) if ":" in text.rsplit("!", 1)[-1] else get(keys[0])
    if kind == "prefix":
        sign, child = parts
        return numeric(visit(child)) * (-1 if sign == "-" else 1)
    if kind == "percent":
        return numeric(visit(parts[0])) / 100
    if kind == "infix":
        symbol, left, right = parts
        a, b = visit(left), visit(right)
        if symbol in COMPARISON:
            return compare(a, b, symbol)
        if symbol == "&" and (a is None or isinstance(a, str)) and (b is None or isinstance(b, str)):
            return (a or "") + (b or "")
        if symbol in ARITHMETIC:
            return ARITHMETIC[symbol](numeric(a), numeric(b))
        raise Unsupported("Unregistered concatenation")
    name, args = parts
    if name == "IF" and len(args) in (2, 3):
        condition = numeric(visit(args[0]))
        return visit(args[1]) if condition else visit(args[2]) if len(args) == 3 else False
    if name not in SUPPORTED:
        raise Unsupported("Formula function is outside the fragment")
    values = [visit(child) for child in args]
    if name in AGGREGATE and values:
        return aggregate(name, values)
    if name == "ABS" and len(values) == 1:
        return abs(numeric(values[0]))
    if name == "ROUND" and len(values) == 2:
        number, digits = map(numeric, values)
        if abs(digits) > 100:
            raise Unsupported("Unsupported rounding precision")
        return float(Decimal(str(number)).quantize(Decimal(1).scaleb(-int(digits)), rounding=ROUND_HALF_UP))
    raise Unsupported("Invalid argument count")


def scalar(tree, sheet, get, maximum):
    try:
        value = evaluate(tree, sheet, get, maximum)
    except (ArithmeticError, InvalidOperation, OverflowError) as exc:
        raise Unsupported("Numeric formula failed") from exc
    if type(value) not in (str, int, float, bool, type(None)) or (isinstance(value, float) and not isfinite(value)):
        raise Unsupported("Unsupported scalar formula result")
    return 0 if value is None else value


def footprint(tree, sheet, maximum):
    kind, *parts = tree
    if kind == "ref":
        return set(addresses(parts[0], sheet, maximum))
    if kind == "lit":
        return set()
    if kind == "function":
        name, children = parts
        if name not in SUPPORTED:
            raise Unsupported("No static contract for this function")
    else:
        children = parts[-2:] if kind == "infix" else parts[-1:]
    return set().union(*(footprint(child, sheet, maximum) for child in children))
