"""Static inputs for predicting the operator hidden in a two-reference formula.

A formula such as =F2-G2, =+$B$1*C7 or =Rates!B2/C2 is eligible. Its operator supplies
the label. The inputs describe the headings of the target and both operands, where the
operands sit, their anchors and sheets, constant operand values and the lines that hold
them, and the cells around the run. No formula's operator, result or cached value is
read, so changing the operator throughout a run leaves every input and the group
unchanged. Other formulas contribute only their position, references and leading
function name.

A group is a maximal row or column run of cells on one sheet with the same relative
operands. Each connected block of such cells is cut along the direction that gives
fewer runs, columns on a tie.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

OPS = ("+", "-", "*", "/")

CLASSES = (
    "total", "difference", "ratio", "per", "percent", "rate", "amount", "currency",
    "quantity", "prior", "current", "inflow", "outflow", "plan", "actual", "date",
    "duration", "unit", "period", "dimension",
)  # fmt: skip

_LEXICON = {
    "total": """total tot ttl sum subtotal grand overall combined aggregate cumulative cum
        cumul ytd mtd qtd running together altogether whole both totale totales totaux gesamt
        summe suma soma somme totaal""",
    "difference": """change chg chng delta diff difference differ variance var variation net
        nett balance bal remaining remain remainder rest left leftover gap surplus deficit
        gain loss losses increase decrease incr decr inc dec movement mvmt profit margin
        saving saved over under overrun underrun shortfall short shortage excess outstanding
        owing owed unpaid residual deviation discrepancy reduction improvement spread vs
        versus check error offset yoy mom qoq wow ebit ebitda unused available headroom
        adjustment adjusted wdv diferencia diferença diferenca différence differenz
        differenza verschil saldo variación variacion variação variacao écart ecart abweichung
        resto restante restant beneficio lucro bénéfice gewinn utile margen marge neto netto""",
    "ratio": """ratio share proportion fraction average avg mean yield return roi roe roa roce
        efficiency utilization utilisation util conversion index multiple growth coverage
        productivity density intensity achievement attainment completion progress cagr
        frequency probability likelihood accuracy promedio média media moyenne durchschnitt
        gemiddelde rendimiento rendement anteil índice indice""",
    "per": "per each every ea unit avg average mean capita head apiece",
    "percent": """% percent percentage pct bps porcentaje porcentagem pourcentage prozent
        percentuale procent""",
    "rate": """rate price pricing factor multiplier coefficient coef coeff tariff hourly fx
        exchange markup weight weighting discount tax taxes vat gst hst commission interest
        premium unit levy duty royalty precio preço preco prix preis prezzo tarifa tarif taux
        tasa taxa iva impuesto imposto steuer mwst tva descuento desconto remise rabatt
        sconto""",
    "amount": """amount amt value val extended ext charge fee pay payable wage salary
        salaries earnings cost revenue sales turnover income spend spending weighted energy
        kwh bill billing invoice proceeds worth gross tax taxes vat gst commission interest
        discount premium royalty importe valor montant betrag importo monto montante costo
        coste custo coût cout kosten ventas vendas ventes umsatz vendite salario salaire lohn
        sueldo""",
    "currency": """$ £ € ¥ ₹ usd eur gbp inr aud cad nzd chf jpy cny rmb sgd hkd zar rs
        rupee dollar euro cent cents""",
    "quantity": """qty qnty qtty quantity quantities units hours hrs number no nos num nbr
        count cnt pcs piece pieces item people person staff headcount employee fte volume
        tons tonnes lots case boxes order visit visitor user customer client student pupil
        patient seat session attendee member transaction call ticket sold stock inventory
        ordered shipped produced production output population household bed room night trip
        load bag bottle carton pallet pack kit set pair dozen roll days times cantidad cantidades
        quantidade quantité quantite menge anzahl quantità quantita cant qtde unidades unités
        stück stuck pezzi horas heures stunden dias días jours tage giorni número numero
        aantal""",
    "prior": """prior previous prev pre last old older opening beginning begin beg start
        starting initial original orig base baseline before earlier py ly lfy brought bf
        bfwd past preceding yesterday former historical hist existing anterior précédent
        precedente vorjahr vormonat inicial apertura abertura ouverture anfang inicio início
        début""",
    "current": """current curr cur this new newer closing ending end final latest after post
        cy ty cfy now today revised updated carried cf cfwd present later future cierre
        fechamento clôture actuel aktuell attuale corriente atual nuevo nouveau neu nuovo""",
    "inflow": """add added addition plus receipt received receive deposit deposited inflow
        incoming income purchase purchased bought buy credit credited bonus allowance earned
        accrued accrual contribution topup refill restock acquired acquisition inward
        inwards raised collected collection grant entrada ingreso ingresos receita recette
        einnahmen entrate abono depósito deposito""",
    "outflow": """less minus deduct deducted deduction withdrawal withdrawn payment paid
        outflow outgoing expense expenditure spent used use usage consumed consumption sold
        issued issue disposal disposed depreciation dep depr amortization amortisation debit
        debited refund return returned rebate writeoff cogs shrinkage waste wastage scrap
        repayment repaid outward outwards drawing drawn dispatched opex salida saída saida
        gasto despesa dépense depense ausgaben uscite egreso pago pagamento paiement zahlung
        retiro depreciación depreciacion depreciação amortización amortizacion""",
    "plan": """budget budgeted bud bgt plan planned target forecast fcst fc estimate
        estimated est expected expectation projected projection goal quota standard std
        allocated allocation allotted limit cap capacity required requirement requested
        request scheduled committed approved presupuesto orçamento orcamento prévu prevu
        previsto meta objetivo objectif ziel soll previsión prevision""",
    "actual": """actual act achieved real realized realised observed measured recorded
        reported counted delivered completed done incurred booked posted invoiced billed réel
        reel realizado effectif ist reale ejecutado""",
    "date": """date dated dob birth birthday born due deadline time timestamp expiry
        expiration hired hire joined joining until since arrival departure checkin checkout
        commencement maturity inception dt when clock am pm fecha datum""",
    "duration": """duration days dys term tenure age aged aging ageing elapsed lead
        leadtime overdue span interval hour hours hrs minute minutes mins second seconds
        secs weeks wks months mths years yrs night nights stay life lifetime
        useful turnaround tat wait waiting delay late lateness runtime downtime uptime
        worked working duración duracion duração duracao durée duree dauer durata plazo
        prazo""",
    "unit": """kg kgs g gm gms gram mg lb lbs oz ounce km kms m cm mm mi mile ft feet foot
        inch inches yd yard l ltr litre liter ml gal gallon kwh mwh gwh kw mw watt kb mb gb
        tb thousand thousands k mn million millions bn billion billions lakh lakhs crore
        crores celsius fahrenheit degree mph kph kmh psi metric imperial converted
        equivalent sq cubic ha hectare acre 000""",
    "period": """year years yr yearly annual annually annualized annualised fy month months
        monthly mth mo quarter quarters quarterly qtr q1 q2 q3 q4 h1 h2 week weeks weekly wk
        daily jan january feb february mar march apr april may jun june jul july aug august sep
        sept september oct october nov november dec december año ano años anos mes meses mês
        mois monat monate jahr jahre anno mese trimestre semana semaine woche settimana""",
    "dimension": """length width height depth breadth thickness thick diameter radius area
        volume perimeter size sqft sqm m2 m3 ft2 square wide long tall dimension dim""",
}

_SUB = {
    **{m: i for i, m in enumerate(
        "jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)},
    **{m: i for i, m in enumerate(
        """january february march april may june july august september october november
        december""".split(), 1)},
    "sept": 9, "q1": 3, "q2": 6, "q3": 9, "q4": 12, "h1": 6, "h2": 12,
}  # fmt: skip

_BIT = {name: 1 << i for i, name in enumerate(CLASSES)}
_WORDS: dict[str, int] = {}
for _name, _words in _LEXICON.items():
    for _word in _words.split():
        _WORDS[_word] = _WORDS.get(_word, 0) | _BIT[_name]
_TIME = _BIT["period"] | _BIT["prior"] | _BIT["current"] | _BIT["plan"] | _BIT["actual"]
_RATIO = _BIT["ratio"] | _BIT["percent"] | _BIT["per"]
_STOP = frozenset(
    """the of a an and or in on at to for by from with as is be are vs per de la el le les los
    las del des du der die das und y e et di da do em""".split()
)

_SUM = frozenset("SUM SUMIF SUMIFS SUBTOTAL SUMPRODUCT AGGREGATE DSUM".split())
_AVERAGE = frozenset("AVERAGE AVERAGEA AVERAGEIF AVERAGEIFS MEDIAN DAVERAGE".split())
_COUNT = frozenset("COUNT COUNTA COUNTIF COUNTIFS COUNTBLANK DCOUNT DCOUNTA ROWS".split())
_CONVERSIONS = frozenset(
    (7, 12, 24, 52, 60, 100, 360, 365, 366, 1000, 1024, 3600, 86400, 10**6, 10**9)
)

_CONTEXTS = ("target", "a", "b")
NAMES = tuple(f"{ctx}_{cls}" for ctx in _CONTEXTS for cls in CLASSES) + (
    "target_plus_sign", "target_minus_sign", "target_times_sign", "target_divide_sign",
    "target_has_heading", "a_has_heading", "b_has_heading",
    "ab_word_overlap", "ab_same_measure_other_time",
    "target_shares_a_words", "target_shares_b_words",
    "ab_time_order", "ab_current_vs_prior", "ab_actual_vs_plan",
    "per_names_b", "per_names_a", "heading_distance", "ab_magnitude_gap",
    "run_vertical", "run_horizontal", "run_length",
    "a_row_offset", "a_col_offset", "b_row_offset", "b_col_offset",
    "a_row_anchor", "a_col_anchor", "b_row_anchor", "b_col_anchor",
    "a_cross_sheet", "b_cross_sheet", "ab_same_cell", "ab_same_row", "ab_same_col",
    "ab_order", "a_previous_in_run", "b_previous_in_run", "a_adjacent", "b_adjacent",
    "operands_precede",
    *(f"{x}_{n}" for x in "ab" for n in (
        "number_or_text", "formula_or_empty", "function_family", "magnitude",
        "unit_interval", "special_constant", "integer", "negative", "date_or_time")),
    *(f"{x}_line_{n}" for x in "ab" for n in ("unit_share", "formula_share", "magnitude")),
    "run_then_aggregate", "run_dependent_share", "dependent_shares_operand",
    "dependent_ratio_heading",
)  # fmt: skip
_N = len(CLASSES)
if len(NAMES) != 128 or len(set(NAMES)) != 128:
    raise AssertionError("operator feature schema must hold 128 unique names")

_SHEET = r"(?:'(?:[^']|'')+'|[^\W\d][\w.]*)"
_REF = rf"(?:({_SHEET})!)?(\$?)([A-Za-z]{{1,3}})(\$?)([1-9]\d{{0,6}})"
_SIMPLE = re.compile(rf"=\s*(?:\+\s*)?(\(\s*)?{_REF}\s*([-+*/])\s*{_REF}\s*(\)\s*)?")
_ANY_REF = re.compile(
    rf"(?<![\w.$:!'])(?:({_SHEET})!)?\$?([A-Za-z]{{1,3}})\$?([1-9]\d{{0,6}})(?![\w(!:.])"
)
_STRING = re.compile(r'"[^"]*"')
_LEAD = re.compile(r"=\s*[+(\s]*(?:_xlfn\.|_xlws\.)*([A-Za-z][A-Za-z0-9.]*)\s*\(", re.I)
_CELL = re.compile(r"([A-Za-z]{1,3})([1-9]\d{0,6})")
_LETTER = re.compile(r"[^\W\d_]|%")
_WORD = re.compile(r"[^\W\d_]{2,}")
_TOKEN = re.compile(r"[^\W_]+|[%$£€¥₹]")
_YEAR = re.compile(r"(?:fy)?((?:19|20)\d\d|\d\d)[a-z]?")
_DIGITS = re.compile(r"\d+")
_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
)
_CLOCK = r"\d{1,2}:\d\d(?::\d\d(?:\.\d+)?)?(?:\s*[ap]\.?m\.?)?"
_DATE = re.compile(
    rf"(?:\d{{1,4}}[/.\-]\d{{1,2}}[/.\-]\d{{1,4}}|\d{{1,2}}[\s\-]*{_MONTH}[\s\-,']*\d{{2,4}}"
    rf"|{_MONTH}[\s\-.,']*\d{{1,4}}(?:,?\s*\d{{4}})?)(?:[\sT]+{_CLOCK})?|{_CLOCK}"
)
_CLOCK_END = re.compile(rf"[\sT]*{_CLOCK}$")
_SLASHED = re.compile(r"\b([^\W\d_])/([^\W\d_])\b")  # b/f, c/f, n/a
_PER = re.compile(r"(?:\bper\b|\beach\b|/)\s*([^\W\d_]+)")
_SIGNS = (
    re.compile(r"\w\s*\+\s*\w|\bplus\b"),
    re.compile(r"\s[-−–]\s|\bminus\b|\bless\b"),
    re.compile(r"\w\s*[*×]\s*\w|\sx\s|\btimes\b|\bmultiplied\b"),
    re.compile(r"[^\W\d_]{2}\s*/|/\s*[^\W\d_]{2}|÷|\bper\b|\bdivided\b"),
)
_ROW_LIMIT = 256  # furthest heading above a cell
_COL_LIMIT = 64  # furthest label to the left of a cell


@dataclass(frozen=True)
class Observation:
    """One eligible formula. ``label`` indexes OPS and ``values`` follows NAMES.

    ``group`` is (sheet, axis, first row, first column) of the run, with axis "col",
    "row" or "cell" for a formula without copies. ``heading`` is the nearest label above a
    column run, left of a row run or nearest a single cell. ``operator_at`` indexes the
    operator in ``formula``.
    """

    values: tuple[float, ...] = field(repr=False)
    label: int
    group: tuple
    heading: str
    formula: str
    operator_at: int

    def suggest(self, op: str) -> str:
        """The original formula with only its operator replaced."""
        if op not in OPS:
            raise ValueError(f"unknown operator {op!r}")
        at = self.operator_at
        return self.formula[:at] + op + self.formula[at + 1 :]


@lru_cache(maxsize=1 << 14)
def _col(letters: str) -> int:
    n = 0
    for ch in letters.upper():
        n = n * 26 + ord(ch) - 64
    return n


@lru_cache(maxsize=1 << 18)
def _position(addr: str) -> tuple[int, int] | None:
    m = _CELL.fullmatch(addr)
    if m is None:
        return None
    r, c = int(m[2]), _col(m[1])
    return (r, c) if r <= 1_048_576 and c <= 16_384 else None


def _unquote(sheet: str) -> str:
    return sheet[1:-1].replace("''", "'") if sheet.startswith("'") else sheet


def _number(v) -> float | None:
    if type(v) is int or type(v) is float:
        return float(v) if math.isfinite(v) else None
    return None


def _family(v) -> float:
    """Leading function of a formula: sums 1, averages 0.5, counts -1, others 0.25."""
    if type(v) is not str or not v.startswith("="):
        return 0.0
    m = _LEAD.match(v)
    if m is None:
        return 0.0
    name = m[1].upper()
    if name in _SUM:
        return 1.0
    if name in _AVERAGE:
        return 0.5
    if name in _COUNT:
        return -1.0
    return 0.25


def _clip(x: float) -> float:
    return -1.0 if x < -1.0 else 1.0 if x > 1.0 else x


def _sign(x: float) -> float:
    return float((x > 0) - (x < 0))


def _offset(d: int) -> float:
    return math.copysign(min(1.0, math.log2(1 + abs(d)) / 10), d) if d else 0.0


def _norm(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


@dataclass(frozen=True)
class _Text:
    bits: int
    words: frozenset
    content: frozenset
    year: int | None
    sub: int | None
    signs: tuple[bool, ...]
    per: frozenset


def _date(s: str) -> _Text | None:
    """A date or clock time label: a period, with its year and month when readable."""
    if _DATE.fullmatch(s) is None:
        return None
    body = _CLOCK_END.sub("", s)
    nums = _DIGITS.findall(body)
    months = [_SUB[t] for t in _TOKEN.findall(body) if t in _SUB]
    year = None
    sub = months[0] if months else None
    if nums and len(nums[0]) == 4:
        year = int(nums[0])
        if sub is None and len(nums) > 1 and 1 <= int(nums[1]) <= 12:
            sub = int(nums[1])
    elif nums and (len(nums) > 1 or months):
        last = nums[-1]
        if len(last) == 4:
            year = int(last)
        elif len(last) == 2:
            year = int(last) + (2000 if int(last) < 70 else 1900)
    if year is not None and not 1900 <= year <= 2100:
        year = None
    words = frozenset(_TOKEN.findall(s))
    return _Text(_BIT["period"], words, frozenset(), year, sub, (False,) * 4, frozenset())


@lru_cache(maxsize=1 << 16)
def _text(raw: str) -> _Text:
    """Lexical classes, normalized words and period of one label."""
    s = _SLASHED.sub(r"\1\2", raw.casefold())
    date = _date(s)
    if date is not None:
        return date
    bits = 0
    words, content = set(), set()
    year = sub = None
    for tok in _TOKEN.findall(s):
        b = _WORDS.get(tok)
        if b is None and len(tok) > 3 and tok.endswith("s"):
            b = _WORDS.get(tok[:-1])
        b = b or 0
        if tok.isascii() and tok[:1].isdigit() or tok.startswith("fy"):
            m = _YEAR.fullmatch(tok)
            if m and (len(m[1]) == 4 or tok.startswith("fy")):
                b |= _BIT["period"]
                if year is None:
                    year = int(m[1]) if len(m[1]) == 4 else 2000 + int(m[1])
        bits |= b
        if sub is None:
            sub = _SUB.get(tok)
        word = _norm(tok)
        words.add(word)
        if tok.isalpha() and len(tok) > 1 and tok not in _STOP and not b & _TIME:
            content.add(word)
    signs = tuple(bool(rx.search(s)) for rx in _SIGNS)
    per = frozenset(_norm(w) for w in _PER.findall(s))
    return _Text(bits, frozenset(words), frozenset(content), year, sub, signs, per)


def _classes(bag) -> list[float]:
    out = [0.0] * _N
    for raw, weight in bag:
        bits = _text(raw).bits
        k = 0
        while bits:
            if bits & 1 and weight > out[k]:
                out[k] = weight
            bits >>= 1
            k += 1
    return out


def _merge(texts) -> tuple[int, frozenset, frozenset, int | None, int | None]:
    bits, words, content = 0, set(), set()
    year = sub = None
    for raw in texts:
        t = _text(raw)
        bits |= t.bits
        words |= t.words
        content |= t.content
        year = t.year if year is None else year
        sub = t.sub if sub is None else sub
    return bits, frozenset(words), frozenset(content), year, sub


def _label(v: str) -> str | None:
    """Text of at most eight words with a letter, a year or a date, whitespace collapsed.

    Longer text is usually a note or an instruction, so it is not a label.
    """
    if v.startswith("="):
        return None
    s = " ".join(v.split())
    if not 0 < len(s) <= 100 or len(_WORD.findall(s)) > 8:
        return None
    if _LETTER.search(s) or _YEAR.fullmatch(s) and len(s) == 4 or _DATE.fullmatch(s.casefold()):
        return s
    return None


def _year(x: float | None) -> bool:
    return x is not None and x.is_integer() and 1900 <= x <= 2100


class _Sheet:
    __slots__ = ("name", "cells", "labels", "above", "left", "_lines")

    def __init__(self, name: str):
        self.name = name
        self.cells: dict[tuple[int, int], object] = {}
        self.labels: dict[tuple[int, int], str] = {}
        self.above: dict[int, list[int]] = defaultdict(list)
        self.left: dict[int, list[int]] = defaultdict(list)
        self._lines = None

    def index(self) -> None:
        """Index text labels, and numeric years that sit beside the next or previous year."""
        cells = self.cells
        for (r, c), v in cells.items():
            if type(v) is str:
                text = _label(v)
            else:
                x = _number(v)
                text = None
                if _year(x):
                    near = (
                        _number(cells.get(p))
                        for k in (1, 2)
                        for p in ((r, c - k), (r, c + k), (r - k, c), (r + k, c))
                    )
                    if any(y is not None and abs(y - x) == 1 for y in near):
                        text = str(int(x))
            if text is not None:
                self.labels[r, c] = text
                self.above[c].append(r)
                self.left[r].append(c)
        for table in (self.above, self.left):
            for lines in table.values():
                lines.sort()

    def heading(self, r: int, c: int, axis: str) -> tuple[tuple[str, ...], int | None]:
        """Nearest label above (axis "col") or to the left ("row"), plus one stacked label."""
        if axis == "col":
            lines, at, limit = self.above.get(c), r, _ROW_LIMIT
        else:
            lines, at, limit = self.left.get(r), c, _COL_LIMIT
        if not lines:
            return (), None
        i = bisect_left(lines, at) - 1
        if i < 0 or at - lines[i] > limit:
            return (), None
        near = lines[i]
        found = [near] + ([lines[i - 1]] if i and near - lines[i - 1] <= 2 else [])
        labels = self.labels
        texts = tuple(labels[(x, c) if axis == "col" else (r, x)] for x in found)
        return texts, at - near

    def line(self, axis: str, index: int) -> tuple[float, float, float | None]:
        """Share of constants in (0, 1], share of formulas and mean log10 size of a line."""
        if self._lines is None:
            cols, rows = (
                defaultdict(lambda: [0, 0, 0, 0, 0.0]),
                defaultdict(lambda: [0, 0, 0, 0, 0.0]),
            )
            for (r, c), v in self.cells.items():
                formula = type(v) is str and v.startswith("=")
                x = _number(v)
                for acc in (cols[c], rows[r]):
                    acc[0] += 1
                    if formula:
                        acc[1] += 1
                    elif x is not None:
                        acc[2] += 1
                        acc[3] += 0 < x <= 1
                        acc[4] += math.log10(1 + abs(x))
            self._lines = tuple(
                {
                    k: (a[3] / a[2] if a[2] else 0.0, a[1] / a[0], a[4] / a[2] if a[2] else None)
                    for k, a in table.items()
                }
                for table in (cols, rows)
            )
        return self._lines[axis == "row"].get(index, (0.0, 0.0, None))


class _Book:
    def __init__(self, book):
        self.sheets: dict[str, _Sheet] = {}
        for (name, addr), value in book.items():
            pos = _position(addr)
            if pos is None or value is None:
                continue
            sheet = self.sheets.get(name)
            if sheet is None:
                sheet = self.sheets[name] = _Sheet(name)
            sheet.cells[pos] = value
        for sheet in self.sheets.values():
            sheet.index()
        self.folded: dict[str, str] = {}
        for name in sorted(self.sheets):
            self.folded.setdefault(name.casefold(), name)
        self._headings: dict = {}
        self._graph = None

    def resolve(self, host: str, raw: str | None) -> str | None:
        return host if raw is None else self.folded.get(_unquote(raw).casefold())

    def heading(self, sheet: _Sheet, r: int, c: int, axis: str | None):
        """(texts, gap, axis). A None axis picks the nearer label, above on a tie."""
        key = (sheet.name, r, c, axis)
        hit = self._headings.get(key)
        if hit is None:
            if axis is None:
                up, left = self.heading(sheet, r, c, "col"), self.heading(sheet, r, c, "row")
                hit = left if left[1] is not None and (up[1] is None or left[1] < up[1]) else up
            else:
                texts, gap = sheet.heading(r, c, axis)
                hit = (texts, gap, axis)
            self._headings[key] = hit
        return hit

    def graph(self):
        """Single-cell references of every formula, and the formulas reading each cell."""
        if self._graph is None:
            refs, readers = {}, defaultdict(list)
            for name, sheet in self.sheets.items():
                for pos, v in sheet.cells.items():
                    if type(v) is not str or not v.startswith("="):
                        continue
                    found = set()
                    for s, letters, row in _ANY_REF.findall(_STRING.sub("", v)):
                        target = self.resolve(name, s or None)
                        ref = _position(letters + row)
                        if target is not None and ref is not None:
                            found.add((target, ref))
                    if found:
                        refs[name, pos] = found
                        for key in found:
                            readers[key].append((name, pos))
            self._graph = (refs, readers)
        return self._graph


@dataclass
class _Item:
    key: tuple[str, str]
    pos: tuple[int, int]
    match: re.Match
    a: tuple
    b: tuple
    run: list | None = None
    axis: str | None = None


def _operand(m: re.Match, i: int):
    r, c = int(m[i + 4]), _col(m[i + 2])
    if c > 16_384 or r > 1_048_576:
        return None
    return (m[i], m[i + 3] == "$", m[i + 1] == "$", r, c)


def _relative(op, r: int, c: int) -> tuple:
    sheet, ar, ac, orow, ocol = op
    return (
        _unquote(sheet).casefold() if sheet else None,
        ar, orow if ar else orow - r,
        ac, ocol if ac else ocol - c,
    )  # fmt: skip


def _runs(items: list[_Item]) -> None:
    """Assign each item its run: a maximal line of cells sharing relative operands."""
    blocks = defaultdict(dict)
    for it in items:
        r, c = it.pos
        tpl = (it.key[0], _relative(it.a, r, c), _relative(it.b, r, c))
        blocks[tpl][it.pos] = it
    for cells in blocks.values():
        seen = set()
        for start in sorted(cells):
            if start in seen:
                continue
            comp, stack = [], [start]
            seen.add(start)
            while stack:
                r, c = stack.pop()
                comp.append((r, c))
                for n in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if n in cells and n not in seen:
                        seen.add(n)
                        stack.append(n)
            members = set(comp)
            down = sum((r - 1, c) not in members for r, c in comp)
            across = sum((r, c - 1) not in members for r, c in comp)
            if down <= across:
                axis, step = "col", (1, 0)
                comp.sort(key=lambda p: (p[1], p[0]))
            else:
                axis, step = "row", (0, 1)
                comp.sort()
            run: list = []
            for p in comp:
                if run and p != (run[-1][0] + step[0], run[-1][1] + step[1]):
                    run = []
                run.append(p)
                cells[p].run = run
                cells[p].axis = axis
    for it in items:
        if len(it.run) == 1:
            it.axis = None


def _profile(book: _Book, op, host: str, r: int, c: int):
    """Sheet, value, label texts, sheet-qualified texts and line statistics of one operand.

    An operand in the target's row is described by its column heading and one in the
    target's column by its row label; otherwise, or when that label is missing, the
    nearer label is used. A cross-sheet operand adds its sheet name.
    """
    raw, _, _, orow, ocol = op
    name = book.resolve(host, raw)
    same = name == host
    dr, dc = orow - r, ocol - c
    texts: tuple = ()
    value = None
    line = (0.0, 0.0, None)
    if name is not None:
        sheet = book.sheets[name]
        value = sheet.cells.get((orow, ocol))
        if same and dc == 0 and dr:
            axis = "row"
        elif same and dr == 0 and dc:
            axis = "col"
        else:
            axis = None
        texts, _, found = book.heading(sheet, orow, ocol, axis)
        if not texts and axis is not None:
            texts, _, found = book.heading(sheet, orow, ocol, "col" if axis == "row" else "row")
        along = found if texts else axis or "col"
        line = sheet.line(along, orow if along == "row" else ocol)
    named = texts + (_unquote(raw),) if not same and raw else texts
    return name, same, value, texts, named, line


def _content(value) -> tuple[list[float], float | None]:
    x = _number(value)
    if x is not None:
        integer = x.is_integer()
        special = 1.0 if x in _CONVERSIONS else -1.0 if _year(x) else 0.0
        mag = math.log10(1 + abs(x))
        out = [1.0, 0.0, 0.0, math.copysign(min(1.0, mag / 10), x), float(0 < x <= 1),
               special, float(integer), float(x < 0), 0.0]  # fmt: skip
        return out, mag
    if type(value) is str and value.startswith("="):
        return [0.0, 1.0, _family(value), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], None
    if value is None or (type(value) is str and not value.strip()):
        return [0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], None
    date = type(value) is str and _DATE.fullmatch(value.strip().casefold()) is not None
    return [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(date)], None


def _run_context(book: _Book, items: list[_Item]) -> list[float]:
    """Aggregate after the run and how formulas outside the run read its cells."""
    first = items[0]
    sheet = book.sheets[first.key[0]]
    end = first.run[-1]
    step = (0, 1) if first.axis == "row" else (1, 0)
    after = 0.0
    for k in range(1, 4):
        v = sheet.cells.get((end[0] + step[0] * k, end[1] + step[1] * k))
        if v is not None:
            after = _family(v)
            break
    refs, readers = book.graph()
    host = first.key[0]
    members = {(host, p) for p in first.run}
    read = shares = ratio = 0
    for it in items:
        outside = [d for d in readers.get((host, it.pos), ()) if d not in members]
        if not outside:
            continue
        read += 1
        ops = {(book.resolve(host, op[0]), (op[3], op[4])) for op in (it.a, it.b)}
        if any(ops & refs[d] for d in outside):
            shares = 1
        if not ratio:
            for name, pos in outside:
                texts, _, _ = book.heading(book.sheets[name], *pos, first.axis)
                if _merge(texts)[0] & _RATIO:
                    ratio = 1
                    break
    return [after, read / len(items), float(shares), float(ratio)]


def _features(book: _Book, it: _Item, run_values: list[float]) -> tuple[list[float], str]:
    host = it.key[0]
    sheet = book.sheets[host]
    r, c = it.pos
    single = it.axis is None
    if single:
        primary, gap, axis = book.heading(sheet, r, c, None)
    else:
        primary, gap, axis = book.heading(sheet, *it.run[0], it.axis)
    secondary = book.heading(sheet, r, c, "row" if axis == "col" else "col")[0]
    target_bag = [(t, 1.0) for t in primary] + [(t, 0.5) for t in secondary] + [(host, 0.25)]
    a_name, a_same, a_value, a_texts, a_named, a_line = _profile(book, it.a, host, r, c)
    b_name, b_same, b_value, b_texts, b_named, b_line = _profile(book, it.b, host, r, c)

    v = _classes(target_bag)
    v += _classes([(t, 1.0) for t in a_named])
    v += _classes([(t, 1.0) for t in b_named])
    signs = [False] * 4
    for raw in primary + secondary:
        signs = [x or y for x, y in zip(signs, _text(raw).signs)]
    v += [float(x) for x in signs]

    t_content = _merge(primary + secondary)[2]
    a_bits, a_words, a_content, a_year, a_sub = _merge(a_named)
    b_bits, b_words, b_content, b_year, b_sub = _merge(b_named)
    union = a_content | b_content
    if a_year is not None and b_year is not None and a_year != b_year:
        time_order = _sign(a_year - b_year)
    elif a_year == b_year and a_sub is not None and b_sub is not None:
        time_order = _sign(a_sub - b_sub)
    else:
        time_order = 0.0

    def lean(bits: int, up: str, down: str) -> int:
        return bool(bits & _BIT[up]) - bool(bits & _BIT[down])

    per = set()
    for raw in primary + secondary:
        per |= _text(raw).per
    v += [
        float(bool(primary)), float(bool(a_texts)), float(bool(b_texts)),
        len(a_content & b_content) / len(union) if union else 0.0,
        float(bool(a_named and b_named) and a_content == b_content and a_words != b_words),
        len(t_content & a_content) / len(a_content) if a_content else 0.0,
        len(t_content & b_content) / len(b_content) if b_content else 0.0,
        time_order,
        (lean(a_bits, "current", "prior") - lean(b_bits, "current", "prior")) / 2,
        (lean(a_bits, "actual", "plan") - lean(b_bits, "actual", "plan")) / 2,
        float(bool(per & b_words)), float(bool(per & a_words)),
        1.0 if gap is None else min(1.0, math.log2(1 + gap) / 8),
    ]  # fmt: skip
    a_content_values, a_mag = _content(a_value)
    b_content_values, b_mag = _content(b_value)
    a_mag = a_line[2] if a_mag is None else a_mag
    b_mag = b_line[2] if b_mag is None else b_mag
    v.append(_clip((a_mag - b_mag) / 6) if a_mag is not None and b_mag is not None else 0.0)

    v += [float(it.axis == "col"), float(it.axis == "row"), min(1.0, math.log2(len(it.run)) / 10)]

    _, a_ar, a_ac, a_r, a_c = it.a
    _, b_ar, b_ac, b_r, b_c = it.b
    v += [_offset(a_r - r), _offset(a_c - c), _offset(b_r - r), _offset(b_c - c)]
    v += [float(a_ar), float(a_ac), float(b_ar), float(b_ac)]
    v += [float(not a_same), float(not b_same)]
    together = a_name is not None and a_name == b_name
    v += [
        float(together and (a_r, a_c) == (b_r, b_c)),
        float(together and a_r == b_r),
        float(together and a_c == b_c),
        (_sign(b_c - a_c) if b_c != a_c else _sign(b_r - a_r)) if together else 0.0,
    ]
    back = (r - 1, c) if it.axis == "col" else (r, c - 1) if it.axis == "row" else None

    def precede(same: bool, orow: int, ocol: int) -> float:
        if not same or (orow, ocol) == (r, c):
            return 0.0
        return 1.0 if orow < r or (orow == r and ocol < c) else -1.0

    v += [
        float(a_same and (a_r, a_c) == back),
        float(b_same and (b_r, b_c) == back),
        float(a_same and abs(a_r - r) + abs(a_c - c) == 1),
        float(b_same and abs(b_r - r) + abs(b_c - c) == 1),
        (precede(a_same, a_r, a_c) + precede(b_same, b_r, b_c)) / 2,
    ]
    v += a_content_values + b_content_values
    for line in (a_line, b_line):
        v += [line[0], line[1], 0.0 if line[2] is None else min(1.0, line[2] / 10)]
    v += run_values
    return v, primary[0] if primary else ""


def extract(book) -> dict[tuple[str, str], Observation]:
    """Observations for every eligible formula, sorted by sheet, then row and column."""
    items = []
    for key, value in book.items():
        if type(value) is not str or not value.startswith("="):
            continue
        m = _SIMPLE.fullmatch(value)
        if m is None or bool(m[1]) != bool(m[13]):
            continue
        pos = _position(key[1])
        a, b = _operand(m, 2), _operand(m, 8)
        if pos is not None and a is not None and b is not None:
            items.append(_Item(key, pos, m, a, b))
    if not items:
        return {}
    book_index = _Book(book)
    _runs(items)
    by_run = defaultdict(list)
    for it in items:
        by_run[id(it.run)].append(it)
    out = {}
    for members in by_run.values():
        run_values = _run_context(book_index, members)
        first = members[0]
        start = first.run[0]
        group = (first.key[0], first.axis or "cell", start[0], start[1])
        for it in members:
            values, heading = _features(book_index, it, run_values)
            out[it.key] = Observation(
                values=tuple(values),
                label=OPS.index(it.match[7]),
                group=group,
                heading=heading,
                formula=it.match.string,
                operator_at=it.match.start(7),
            )
    return dict(sorted(out.items(), key=lambda kv: (kv[0][0], _position(kv[0][1]))))
