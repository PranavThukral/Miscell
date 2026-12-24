"""A read-only picture of the workbook for the reviewer page: values, formulas and basic colors."""

import colorsys
import re
from datetime import date, datetime, time
from decimal import ROUND_HALF_UP, Decimal

from defusedxml import DefusedXmlException
from defusedxml import ElementTree as ET
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.utils.cell import coordinate_to_tuple

ROWS, COLUMNS, NEAR = 120, 40, 8  # rows from the top, columns, rows kept around each flag
FLAGS = 200  # flags on one sheet that get rows of their own
THEME = ["lt1", "dk1", "lt2", "dk2", *(f"accent{i}" for i in range(1, 7)), "hlink", "folHlink"]


def number(value, code):
    """Show a stored number the way common Excel formats would."""
    if code in (None, "", "General", "@"):
        return f"{value:.10g}"
    parts = code.split(";")
    if value < 0 and len(parts) > 1:
        part, value = parts[1], -value
    elif value == 0 and len(parts) > 2:
        part = parts[2]
    else:
        part = parts[0]
    part = re.sub(r"\[\$([^\]-]*)[^\]]*\]", r'"\1"', part)
    part = re.sub(r"\[[^\]]*\]|_.|\*.", "", part)
    tokens = re.findall(r'"[^"]*"|\\.|.', part)
    plain = "".join(t[1:-1] if t[0] == '"' else t[1:] if t[0] == "\\" else t for t in tokens)
    slots = "".join("\0" * len(t) if t[0] in '"\\' else t for t in tokens)
    spot = re.search(r"[#0?][#0?,.]*", slots)
    if spot is None:
        return plain if part else ""
    shape = spot.group()
    literal = ["", ""]
    for i, text in enumerate((slots[: spot.start()], slots[spot.end() :])):
        whole = tokens if i == 0 else tokens[::-1]
        size, taken = len(text), []
        for t in whole:
            if size <= 0:
                break
            size -= len(t)
            taken.append(t[1:-1] if t[0] == '"' else t[1:] if t[0] == "\\" else t)
        literal[i] = "".join(taken if i == 0 else taken[::-1])
    if "%" in slots:
        value *= 100
    if re.search(r"[eE][+-]", slots):
        return f"{value:.2E}"
    decimals = len(re.sub(r"[^#0?]", "", shape.partition(".")[2]))
    # Excel rounds halves away from zero. Python rounds them to even.
    exact = Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-decimals), ROUND_HALF_UP)
    body = f"{exact:{',' if ',' in shape else ''}f}"
    return literal[0] + body + literal[1]


def shown(value, code):
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).upper()
    if isinstance(value, (int, float)):
        return number(value, code)
    if isinstance(value, datetime):
        return f"{value:%Y-%m-%d}" if value.time() == time() else f"{value:%Y-%m-%d %H:%M}"
    if isinstance(value, (date, time)):
        return value.isoformat()
    return str(value)


def _theme(book):
    try:
        root = ET.fromstring(book.loaded_theme)
        scheme = root.find(".//{*}clrScheme")
        named = {n.tag.split("}")[1]: n[0].get("lastClr") or n[0].get("val") for n in scheme}
        return [named.get(k) for k in THEME]
    except (TypeError, ET.ParseError, DefusedXmlException, AttributeError, IndexError):
        return []


def _color(c, theme):
    """#rrggbb for a direct or theme color, else None."""
    if c is None:
        return None
    if c.type == "rgb" and isinstance(c.rgb, str) and len(c.rgb) == 8:
        return "#" + c.rgb[2:].lower()
    if c.type == "theme" and c.theme < len(theme) and theme[c.theme]:
        raw = theme[c.theme]
        h, light, s = colorsys.rgb_to_hls(*(int(raw[i : i + 2], 16) / 255 for i in (0, 2, 4)))
        light = light * (1 + c.tint) if c.tint < 0 else light * (1 - c.tint) + c.tint
        rgb = colorsys.hls_to_rgb(h, min(1, max(0, light)), s)
        return "#" + "".join(f"{round(v * 255):02x}" for v in rgb)
    return None


def _style(cell, theme):
    font, fill, side = cell.font, cell.fill, cell.alignment.horizontal
    style = {}
    if fill is not None and fill.fill_type == "solid":
        style["fill"] = _color(fill.fgColor, theme)
    if font is not None:
        color = _color(font.color, theme)
        if color not in (None, "#000000"):
            style["color"] = color
        if font.b:
            style["bold"] = True
        if font.i:
            style["italic"] = True
        if font.sz and font.sz >= 14:
            style["large"] = True
    if side in ("left", "center", "right"):
        style["align"] = side
    return {k: v for k, v in style.items() if v}


def preview(path, flagged):
    """Sheets as sparse rows. Long sheets keep the top and the rows around each flag.

    List the flags most suspicious first: past FLAGS on one sheet, the rest get no extra rows.
    """
    formulas = load_workbook(path, keep_links=False)
    values = load_workbook(path, data_only=True, keep_links=False)
    theme, styles, index, sheets = _theme(formulas), [], {}, []
    for ws in formulas.worksheets:
        marks = [coordinate_to_tuple(a) for s, a in flagged if s == ws.title]
        last_row = max([ws.max_row, *(r for r, _ in marks)])
        last_col = min(COLUMNS, max([ws.max_column, *(c for _, c in marks)]) + 2)
        keep = set(range(1, min(last_row + 3, ROWS) + 1))
        for r, _ in marks[:FLAGS]:
            keep.update(range(max(1, r - NEAR), min(last_row, r + NEAR) + 1))
        cached = values[ws.title]
        rows = []
        for r in sorted(keep):
            cells = []
            for c in range(1, last_col + 1):
                cell = ws.cell(r, c)
                raw = cell.value
                style = _style(cell, theme) if cell.has_style else {}
                if raw is None and not style:
                    continue
                formula = raw if cell.data_type == "f" and isinstance(raw, str) else None
                value = cached.cell(r, c).value if cell.data_type == "f" else raw
                text = shown(value, cell.number_format)
                if formula and value is None:
                    text = formula  # saved without results
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    style.setdefault("align", "right")
                    if value < 0 and "[Red]" in (cell.number_format or ""):
                        style["color"] = "#c00000"
                key = tuple(sorted(style.items()))
                if key not in index:
                    index[key] = len(styles)
                    styles.append(style)
                cells.append([c, text, formula, index[key]])
            rows.append([r, cells])
        widths = []
        for c in range(1, last_col + 1):
            d = ws.column_dimensions.get(get_column_letter(c))
            widths.append(round(min(60, (d.width if d and d.width else 9)) * 7.6 + 6))
        tab = _color(ws.sheet_properties.tabColor, theme)
        sheets.append(dict(name=ws.title, tab=tab, widths=widths, rows=rows))
    formulas.close()
    values.close()
    return dict(styles=styles, sheets=sheets)
