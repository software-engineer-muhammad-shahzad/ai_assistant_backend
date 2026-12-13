"""The numbers of an answer: find them, and check that the sources really say them (no model involved).

Every number, limit, time, distance, percentage and date of a sentence is extracted: ASCII and Urdu digits, English and
Urdu number words, ranges ("10 to 15", "10-15", "دس سے پندرہ"), units and qualifiers ("at least", "not more than",
"within", "کم از کم").

A number of the answer is SUPPORTED when a source sent to the model has
    * the same value (a range only as the same range),
    * a unit that does not contradict it (minutes are not hours), and
    * the same qualifier: "at least 15 minutes" supports neither "15 minutes" nor "within 15 minutes".

Numbers that are part of a NAME or a CODE are not values and are not checked (in the answer or in the sources):
    * letters and digits in one token: GD4-77213, PBR-138, H2S, CO2, m3, ISO-45001 (but "15min", "230V", "15-minute"
      are values: the letters are a unit)
    * a number after a label word: chapter / page / section / step / annex / class / type / form / no. / tank / room ...
      (also باب، صفحہ، سیکشن، مرحلہ), or after an abbreviation in capitals (NFPA 70) when no unit follows
    * list numbering at the start of a line ("2." / "2)") and source markers ("[1]")
    * a count of the answer's own items ("three steps", "دو اقسام") and the number words one to three on their own
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

# ------------------------------------------------------------------ normalising

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_MARKS = re.compile("[ً-ٰٟـۖ-ۭ‌‍‎‏]")
_DASHES = str.maketrans({"–": "-", "—": "-", "−": "-", "‑": "-", "‐": "-"})
_WORD_MARK = "\x01"                     # follows a number that was written as a word


def normalise(text: str) -> str:
    text = (text or "").translate(_DIGITS).translate(_DASHES)
    text = text.replace("٫", ".").replace("٬", ",").replace("٪", "%").replace(" ", " ")
    text = text.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک").replace("ه", "ہ")
    return _MARKS.sub("", text).replace("**", "").replace("__", "")


# ------------------------------------------------------------------ units

_UNIT_WORDS = {
    "second": "seconds second secs sec سیکنڈ سیکنڈوں",
    "minute": "minutes minute mins min منٹ منٹوں",
    "hour": "hours hour hrs hr h گھنٹہ گھنٹے گھنٹوں گھنٹا",
    "day": "days day دن دنوں روز",
    "week": "weeks week ہفتہ ہفتے ہفتوں",
    "month": "months month monthly ماہ مہینہ مہینے مہینوں",
    "year": "years year yearly سال سالوں برس",
    "mm": "mm millimetres millimeters millimetre millimeter",
    "cm": "cm centimetres centimeters centimetre centimeter",
    "m": "m metres meters metre meter میٹر",
    "km": "km kilometres kilometers kilometre kilometer کلومیٹر",
    "foot": "feet foot ft فٹ",
    "percent": "% percent percentage فیصد",
    "ppm": "ppm",
    "celsius": "°c ℃ celsius centigrade",
    "degree": "° degrees degree ڈگری",
    "litre": "l litres liters litre liter لیٹر",
    "ml": "ml millilitres milliliters",
    "kg": "kg kilograms kilogram kilos kilo کلو کلوگرام",
    "g": "g grams gram گرام",
    "mg": "mg milligrams milligram",
    "volt": "v volts volt وولٹ",
    "kv": "kv kilovolts",
    "amp": "a amps amp amperes ampere",
    "ma": "ma milliamps milliamperes",
    "bar": "bars",
    "psi": "psi",
    "db": "db dba decibels decibel",
    "hz": "hz hertz",
    "times": "times time مرتبہ دفعہ بار",
    "person": "persons person people workers worker men افراد اشخاص آدمی لوگ",
}
_UNIT_OF = {word: unit for unit, words in _UNIT_WORDS.items() for word in words.split()}
_UNIT_PATTERN = "|".join(sorted((re.escape(w) for w in _UNIT_OF), key=len, reverse=True))
_UNIT = re.compile(rf"\s*-?\s*({_UNIT_PATTERN})(?!\w)", re.I)

_MONTHS = {}
for _n, _names in enumerate(("january jan جنوری", "february feb فروری", "march mar مارچ", "april apr اپریل", "may مئی",
                             "june jun جون", "july jul جولائی", "august aug اگست", "september sept sep ستمبر",
                             "october oct اکتوبر", "november nov نومبر", "december dec دسمبر"), start=1):
    for _name in _names.split():
        _MONTHS[_name] = _n
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))

# ------------------------------------------------------------------ number words -> digits

_EN_UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
             "seventeen eighteen nineteen").split()
_EN_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_WORDS: dict[str, float] = {w: n for n, w in enumerate(_EN_UNITS)}
_WORDS.update({w: (n + 2) * 10 for n, w in enumerate(_EN_TENS)})
for _value, _names in (
    (1, "ایک"), (2, "دو"), (3, "تین"), (4, "چار"), (5, "پانچ"), (6, "چھ چھے"), (7, "سات"), (8, "آٹھ"), (9, "نو"), (10, "دس"),
    (11, "گیارہ"), (12, "بارہ"), (13, "تیرہ"), (14, "چودہ"), (15, "پندرہ"), (16, "سولہ"), (17, "سترہ"), (18, "اٹھارہ"),
    (19, "انیس"), (20, "بیس"), (24, "چوبیس"), (25, "پچیس"), (30, "تیس"), (35, "پینتیس"), (36, "چھتیس"), (40, "چالیس"),
    (45, "پینتالیس"), (48, "اڑتالیس"), (50, "پچاس"), (60, "ساٹھ"), (70, "ستر"), (72, "بہتر"), (75, "پچھتر"), (80, "اسی"),
    (90, "نوے"), (0.5, "آدھا آدھے آدھی"), (1.5, "ڈیڑھ"), (2.5, "ڈھائی"),
):
    for _name in _names.split():
        _WORDS[_name] = _value
_SCALES = {"hundred": 100, "thousand": 1000, "سو": 100, "ہزار": 1000, "لاکھ": 100_000}
# words that are usually something else ("one of", دو "give", نو "new", اسی "the same", بہتر "better"): a number only
# when a unit or a range follows
_AMBIGUOUS = {"one", "ایک", "دو", "نو", "سو", "اسی", "بہتر"}

_WORD_ALT = "|".join(sorted((re.escape(w) for w in [*_WORDS, *_SCALES]), key=len, reverse=True))
_WORD_RUN = re.compile(rf"(?<!\w)(?:{_WORD_ALT})(?:(?:[ -]|\s+and\s+)(?:{_WORD_ALT}))*(?!\w)", re.I)
_HALF_HOUR = re.compile(r"\bhalf an hour\b", re.I)
_RANGE_SEP = r"(?:-|to|and|سے|تا)"


def _fmt(value: float) -> str:
    return str(int(value)) if value == int(value) else str(value)


def _run_value(words: list[str]) -> list[float]:
    """The number(s) in a run of number words: "twenty five" is 25, "دو سو" 200, "ten fifteen" two numbers."""
    numbers: list[float] = []
    current: float | None = None
    for word in words:
        if word == "and":
            continue
        if word in _SCALES:
            current = (current or 1) * _SCALES[word]
        elif current is None:
            current = _WORDS[word]
        elif current % 100 == 0 and current >= 100:
            current += _WORDS[word]
        elif current % 10 == 0 and 20 <= current < 100 and _WORDS[word] < 10:
            current += _WORDS[word]
        else:
            numbers.append(current)
            current = _WORDS[word]
    if current is not None:
        numbers.append(current)
    return numbers


def words_to_digits(text: str) -> str:
    """Number words become digits (marked with \\x01). Ambiguous words stay unless a unit or a range follows."""
    text = _HALF_HOUR.sub(f"30{_WORD_MARK} minutes", text)

    def digits(found: re.Match) -> str:
        run = found.group()
        words = [w for w in re.split(r"[ -]+", run.lower()) if w]
        if len(words) == 1 and words[0] in _AMBIGUOUS:
            rest = found.string[found.end():]
            follows_unit = _UNIT.match(rest)
            follows_range = re.match(rf"\s*{_RANGE_SEP}\s*(?:\d|(?:{_WORD_ALT})(?!\w))", rest, re.I)
            if not (follows_unit or follows_range):
                return run
        return " ".join(_fmt(v) + _WORD_MARK for v in _run_value(words))

    return _WORD_RUN.sub(digits, text)


def has_number(text: str) -> bool:
    """Could this text contain a number? (Used to decide whether a half-written sentence may be shown yet.)"""
    plain = normalise(text)
    return bool(re.search(r"\d", plain) or _WORD_RUN.search(plain) or _HALF_HOUR.search(plain))


# ------------------------------------------------------------------ qualifiers

MIN, MAX, MORE, LESS = "at least", "not more than", "more than", "less than"

_BEFORE = (
    (MIN, r"at least|at the least|a minimum of|minimum of|minimum|not less than|no less than|no fewer than|کم از کم|کم سے کم|≥|>="),
    (MAX, r"not more than|no more than|no longer than|not longer than|within|up to|at most|a maximum of|maximum of|maximum|"
          r"not exceed(?:ing)?|no later than|زیادہ سے زیادہ|≤|<="),
    (MORE, r"more than|greater than|longer than|higher than|over|above|exceed(?:s|ing)?|>"),
    (LESS, r"less than|fewer than|shorter than|lower than|below|under|<"),
)
_AFTER = (
    (MIN, r"or more|or longer|or above|minimum|at least|at a minimum|یا زیادہ|یا اس سے زیادہ|سے کم (?:نہ|نہیں)"),
    (MAX, r"or less|or fewer|or below|maximum|at most|کے اندر|کے اندر اندر|سے زیادہ (?:نہ|نہیں)"),
    (MORE, r"سے زیادہ|سے زائد|سے اوپر|سے تجاوز|سے بڑھ"),
    (LESS, r"سے کم"),
)
# whole words / bracketed text in front of سے. Each repeat takes a whole word, so there is one way to match (no backtracking).
_ENGLISH_BEFORE_URDU = re.compile(r"^\s*(?:(?:\([^)]*\)|[A-Za-z]+(?![A-Za-z]))\s*)+(?=سے)")
_SOFT_AFTER = re.compile(r"^\s*(?:کے\s+)?(?:میں|تک)(?!\w)")     # "24 گھنٹوں میں" may mean "within 24 hours"


def _qualifier(before: str, after: str) -> tuple[str | None, tuple[str, ...]]:
    """(the qualifier of a value, other qualifiers its wording may also mean). The one nearest the value wins."""
    best: tuple[int, int, str] | None = None
    for name, pattern in _BEFORE:
        for found in re.finditer(rf"(?<!\w)(?:{pattern})(?!\w)" if pattern[0].isalpha() else pattern, before, re.I):
            key = (found.end(), found.end() - found.start(), name)    # nearest, then longest ("not more than")
            if best is None or key[:2] > best[:2]:
                best = key
    if best is not None and len(before) - best[0] <= 25:
        return best[2], ()
    # "10 فیصد LEL (Lower Explosive Limit) سے کم": English words between the number and the Urdu qualifier
    after = _ENGLISH_BEFORE_URDU.sub("", after)
    for name, pattern in _AFTER:
        if re.match(rf"^\s*(?:{pattern})(?!\w)", after, re.I):
            return name, ()
    return None, (MAX,) if _SOFT_AFTER.match(after) else ()


# ------------------------------------------------------------------ restatements that keep the meaning

_NEGATED_WITHIN = re.compile(r"(?<!\w)(?:no|not|never)(?!\w)[^.;!?]{0,80}(?<!\w)within(?!\w)", re.I)
_FORBIDDEN = re.compile(r"ممنوع|اجازت نہیں|prohibited|forbidden|not allowed|not permitted|not be (?:allowed|permitted)", re.I)
_OR = re.compile(r"^\s*,?\s*(?:or|یا)\s*$", re.I)


def _restated(text: str, qualifier: str | None) -> tuple[str, ...]:
    """Qualifiers that say the same thing in this sentence.
    "No ignition source within 11 m"               keeps them AT LEAST 11 m away.
    "If it is more than 10 %, entry is forbidden"  says it must be LESS THAN 10 %."""
    if qualifier == MAX and _NEGATED_WITHIN.search(text):
        return (MIN,)
    if qualifier == MORE and _FORBIDDEN.search(text):
        return (LESS, MAX)
    if qualifier == LESS and _FORBIDDEN.search(text):
        return (MORE, MIN)
    return ()


# ------------------------------------------------------------------ extraction

@dataclass(frozen=True)
class Value:
    kind: str                       # "number" | "range" | "date" | "text" (a time of day, a phone number)
    value: tuple                    # (15.0,) | (10.0, 15.0) | (day, month, year) | ("8:30",)
    unit: str | None = None
    qualifier: str | None = None
    also: tuple[str, ...] = ()      # qualifiers the wording may mean
    shown: str = ""                 # as written (digits), for the log and the strict instruction

    def label(self) -> str:
        return " ".join(x for x in (self.qualifier, self.shown) if x)


_NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"
_NUMBER = re.compile(rf"(?<![\d.,])({_NUM}){_WORD_MARK}?")
_SECOND = re.compile(
    rf"\s*(?:(?:{_UNIT_PATTERN})(?!\w)\s*)?(?P<sep>-|(?<!\w)to(?!\w)|(?<!\w)سے(?!\w)|(?<!\w)تا(?!\w)|(?<!\w)and(?!\w))\s*"
    rf"(?P<n>{_NUM}){_WORD_MARK}?", re.I)
_DATE = re.compile(
    rf"(?<![\w.])(?:(?P<y1>(?:19|20)\d\d)-(?P<m1>\d\d?)-(?P<d1>\d\d?)"
    rf"|(?P<d2>\d\d?)[/.](?P<m2>\d\d?)[/.](?P<y2>(?:19|20)\d\d)"
    rf"|(?P<d3>\d\d?){_WORD_MARK}?(?:st|nd|rd|th)?[\s-]+(?P<m3>{_MONTH})(?!\w)\.?,?(?:[\s-]+(?P<y3>(?:19|20)\d\d))?"
    rf"|(?P<m4>{_MONTH})(?!\w)\.?\s+(?P<d4>\d\d?)(?:st|nd|rd|th)?(?!\d),?(?:\s+(?P<y4>(?:19|20)\d\d))?"
    rf"|(?P<m5>{_MONTH})(?!\w)\.?,?\s+(?P<y5>(?:19|20)\d\d))(?!\d)", re.I)
_CLOCK = re.compile(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])")
_PHONE = re.compile(r"(?<![\w.-])(?:\+\d[\d -]{6,}\d|0\d+(?:-\d+)+)(?![\w-])")
_TOKEN = re.compile(rf"[A-Za-z0-9_./{_WORD_MARK}-]+")
_UNIT_TOKEN = re.compile(rf"^{_NUM}(?:-{_NUM})?-?(?:{_UNIT_PATTERN}|x|st|nd|rd|th)$", re.I)
_LABEL = re.compile(
    r"(?:(?<!\w)(?:chapter|page|pages|p|pp|section|sec|clause|para|paragraph|step|annex|appendix|table|figure|fig|item|"
    r"class|type|category|cat|group|level|grade|form|part|rule|regulation|article|volume|vol|number|no|sop|tank|room|"
    r"gate|bay|block|zone|building|plant|unit|point|slide|sheet|version|revision|rev|باب|صفحہ|صفحات|سیکشن|مرحلہ|"
    r"قدم|شق|ضمیمہ|نمبر)(?!\w)\.?|#)\s*[:\-]?\s*$", re.I)
_ABBREVIATION = re.compile(r"(?<!\w)[A-Z]{2,}[ -]$")
_LIST_MARKER = re.compile(rf"(?m)^[ \t>*#•-]*\d+{_WORD_MARK}?[.)](?=\s)")
_MARKER = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
_COUNTED = re.compile(
    r"^\s*(?:main\s+|key\s+|basic\s+|important\s+|simple\s+)?(?:steps?|types?|points?|things?|ways?|categories|kinds?|"
    r"reasons?|parts?|items?|measures?|actions?|precautions?|rules?|methods?|stages?|elements?|"
    r"مراحل|اقسام|قسمیں|باتیں|نکات|طریقے|اقدامات|چیزیں|وجوہات)(?!\w)", re.I)


def _blank(text: str, pattern: re.Pattern) -> str:
    """The matches replaced by spaces (positions stay)."""
    return pattern.sub(lambda m: " " * len(m.group()), text)


def _float(number: str) -> float:
    return float(number.replace(",", ""))


def extract(text: str, check_list: bool = True) -> list[Value]:
    """Every value of a text (one sentence of an answer, or a whole source)."""
    flat = words_to_digits(normalise(text))
    if check_list:
        flat = _blank(flat, _LIST_MARKER)
    flat = _blank(flat, _MARKER)
    values: list[Value] = []
    previous_end = 0
    spans: list[tuple[int, int, int]] = []      # (index in values, start, end with its unit)

    def add_fixed(pattern: re.Pattern, build) -> None:
        nonlocal flat
        for found in pattern.finditer(flat):
            values.append(build(found))
        flat = _blank(flat, pattern)

    def date(found: re.Match) -> Value:
        g = found.groupdict()
        day = next((g[k] for k in ("d1", "d2", "d3", "d4") if g[k]), None)
        month = next(g[k] for k in ("m1", "m2", "m3", "m4", "m5") if g[k])
        year = next((g[k] for k in ("y1", "y2", "y3", "y4", "y5") if g[k]), None)
        number = int(month) if month.isdigit() else _MONTHS[month.lower()]
        parts = (int(day) if day else None, number, int(year) if year else None)
        return Value("date", parts, shown=found.group().replace(_WORD_MARK, "").strip())

    add_fixed(_DATE, date)
    add_fixed(_CLOCK, lambda f: Value("text", (f"{int(f[1])}:{f[2]}",), shown=f.group()))
    add_fixed(_PHONE, lambda f: Value("text", (re.sub(r"[ -]", "", f.group()),), shown=f.group()))

    # codes: a token with Latin letters and digits that is not "15min" / "15-minute"
    def code(found: re.Match) -> str:
        token = found.group().strip("./-")
        bare = token.replace(_WORD_MARK, "")
        if re.search(r"[A-Za-z_]", bare) and re.search(r"\d", bare) and not _UNIT_TOKEN.match(bare):
            return " " * len(found.group())
        return found.group()

    flat = _TOKEN.sub(code, flat)

    position = 0
    while True:
        found = _NUMBER.search(flat, position)
        if not found:
            break
        start, end = found.start(), found.end()
        position = end
        word = _WORD_MARK in found.group()
        low = _float(found[1])
        high = None
        before = flat[max(previous_end, start - 40):start]
        between = re.search(r"(?<!\w)between\s*$", before, re.I)
        second = _SECOND.match(flat, end)
        if second and (second["sep"].lower() != "and" or between) and _float(second["n"]) > low:
            high = _float(second["n"])
            end = position = second.end()
        unit_found = _UNIT.match(flat, end)
        unit = _UNIT_OF[unit_found[1].lower()] if unit_found else None
        if unit is None and second and high is not None:
            first_unit = _UNIT.match(flat, found.end())
            unit = _UNIT_OF[first_unit[1].lower()] if first_unit else None
        after_at = unit_found.end() if unit_found else end
        after = flat[after_at:after_at + 60]
        clause = re.split(r"[.;!?۔؟\n،|]", before)[-1]
        qualifier, also = _qualifier(clause, after)
        previous_end = after_at
        if high is None and unit is None:
            if _LABEL.search(flat[max(0, start - 25):start]):
                continue
            if _ABBREVIATION.search(flat[max(0, start - 8):start]):
                continue
        if high is None and qualifier is None and unit is None:
            if _COUNTED.match(flat[end:end + 30]) or (word and low <= 3):
                continue
        shown = (f"{_fmt(low)} to {_fmt(high)}" if high is not None else _fmt(low))
        if unit:
            shown += f"%" if unit == "percent" else f" {unit}"
        values.append(Value("range" if high is not None else "number",
                            (low, high) if high is not None else (low,), unit, qualifier, also + _restated(flat, qualifier), shown))
        spans.append((len(values) - 1, start, after_at))
    # "above 1.8 metres, or six feet" / "1.8 میٹر یا چھ فٹ سے اوپر": the qualifier belongs to both
    for (i, _, end_a), (j, start_b, _) in zip(spans, spans[1:]):
        if _OR.match(flat[end_a:start_b]):
            a, b = values[i], values[j]
            if a.qualifier and not b.qualifier:
                values[j] = replace(b, qualifier=a.qualifier, also=a.also)
            elif b.qualifier and not a.qualifier:
                values[i] = replace(a, qualifier=b.qualifier, also=b.also)
    return values


def source_values(text: str) -> list[Value]:
    """Every value of a source passage, sentence by sentence. A value in a table row may carry the limit word of its
    column header, which the row does not repeat, so it supports any qualifier."""
    values: list[Value] = []
    for sentence in source_sentences(text):
        found = extract(sentence)
        if "|" in sentence:
            found = [replace(v, also=(MIN, MAX, MORE, LESS)) for v in found]
        values += found
    return values


# ------------------------------------------------------------------ support

def _same_unit(a: str | None, b: str | None) -> bool:
    if a is None or b is None or a == b:
        return True
    return {a, b} <= {"celsius", "degree"}


def _supports(source: Value, value: Value) -> bool:
    if source.kind != value.kind:
        return False
    if value.kind == "date":
        day, month, year = value.value
        s_day, s_month, s_year = source.value
        return month == s_month and (day is None or day == s_day) and (year is None or year == s_year)
    if source.value != value.value or not _same_unit(source.unit, value.unit):
        return False
    if value.kind == "text":
        return True
    if value.qualifier == source.qualifier:
        return True
    if value.qualifier is None:
        return source.qualifier in value.also
    return value.qualifier in source.also or source.qualifier in value.also


def unsupported(sentence: str, sources: list[Value], question: str = "") -> list[Value]:
    """The values of a sentence that no source says.

    A number the user typed in the question ("for a 230 V shock ...") may be repeated, but only when the sources say
    nothing at all in that unit: otherwise it could contradict them."""
    asked = extract(question, check_list=False) if question else []
    bad = []
    years = {s.value[2] for s in sources if s.kind == "date"}
    for value in extract(sentence):
        if any(_supports(s, value) for s in sources):
            continue
        # a year on its own: of a date in the sources, or typed by the user ("a fire in 2026?")
        if (value.kind == "number" and not value.unit and not value.qualifier and 1900 <= value.value[0] <= 2099
                and (value.value[0] in years or any(a.value == value.value for a in asked))):
            continue
        echoed = any(a.kind == value.kind and a.value == value.value and a.unit == value.unit for a in asked)
        if echoed and value.qualifier is None and value.unit and not any(_same_unit(s.unit, value.unit) and s.unit for s in sources):
            continue
        bad.append(value)
    return bad


# ------------------------------------------------------------------ sentences

_END = re.compile(r"(?<=[.!?۔؟])[\"”')\]]*[ \t]+|\n")
_LIST_START = re.compile(r"^[ \t>*#•-]*\d+[.)]$")


def sentence_end(text: str) -> int | None:
    """Where the first complete sentence / line of `text` ends (including the white space after it), else None."""
    for found in _END.finditer(text):
        line = text[:found.start()].split("\n")[-1]
        if found.group() != "\n" and line.lstrip().startswith("|"):       # a table row ends only with its line
            continue
        if _LIST_START.match(text[:found.start()].split("\n")[-1]):     # "2." is a list number, not the end
            continue
        if re.search(r"(?<!\w)(?:e\.g|i\.e|no|approx|min|max|fig|vs)\.$", text[:found.start()], re.I):
            continue
        return found.end()
    return None


def split_sentences(text: str) -> list[str]:
    """The sentences / lines of an answer; joined again they give the text exactly."""
    parts = []
    while text:
        end = sentence_end(text)
        if end is None:
            parts.append(text)
            break
        parts.append(text[:end])
        text = text[end:]
    return parts


def source_sentences(text: str) -> list[str]:
    """The sentences of a passage. Lines that were only wrapped (PDF) are joined first."""
    lines: list[str] = []
    for line in (text or "").splitlines():
        line = " ".join(line.split())
        if not line:
            lines.append("")
        elif lines and lines[-1] and not re.search(r"[.!?:;|۔؟]$", lines[-1]) and re.match(r"[a-z0-9(]", line):
            lines[-1] += " " + line
        else:
            lines.append(line)
    return [s.strip(" \t•*-") for line in lines for s in split_sentences(line) if s.strip(" \t•*-")]
