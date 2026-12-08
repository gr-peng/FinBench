"""Decode quarterly growth where the year-ago base is valid for the queue's receiving window."""

from decimal import Decimal
from itertools import pairwise

import openpyxl
from openpyxl.utils import get_column_letter

START_QUARTER = 2010 * 4


def editions(source, code, metadata, releases):
    path = source.verify(metadata)
    reader = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = reader.active
        rows = iter(sheet.values)
        headings = {str(cell).upper().strip(): i for i, cell in enumerate(next(rows))}
        positions = {release: headings[code + release] for release in releases}
        values = {release: {} for release in releases}
        for n, row in enumerate(rows, 2):
            quarter = source.quarter(str(row[0]).replace(":", " "))
            if quarter is None or quarter < START_QUARTER - 4:
                continue
            for release, col in positions.items():
                level = row[col]
                if type(level) in (int, float):
                    address = f"{sheet.title}!{get_column_letter(col + 1)}{n}"
                    values[release][quarter] = Decimal(str(level)), address
        for release, vintage in values.items():
            growth = {}
            for quarter in sorted(vintage):
                if quarter < START_QUARTER or quarter - 4 not in vintage:
                    continue
                before, before_ref = vintage[quarter - 4]
                value, current_ref = vintage[quarter]
                if before <= 0:
                    raise ValueError(f"Nonpositive growth base in receiving window {code}/{release}/{quarter}")
                change = (100 * (value / before - 1)).quantize(Decimal("0.0001"))
                growth[quarter] = source.Observation(change, f"{current_ref},{before_ref}")
            axis = tuple(growth)
            if len(axis) < 12 or any(b != a + 1 for a, b in pairwise(axis)):
                raise ValueError(f"The receiving window has incomplete quarterly coverage: {code}/{release}")
            yield source.Archive(f"20{release}", axis, {code: growth}, False)
    finally:
        reader.close()
