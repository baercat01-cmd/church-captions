"""Writes numbers the usual way: Romans 8:28, 6:30 PM, December 27, 2026, $20, 5,000."""
import re

ONES = dict(zip("one two three four five six seven eight nine".split(), range(1, 10)))
TEENS = dict(zip("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen "
                 "nineteen".split(), range(10, 20)))
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(),
                range(20, 100, 10)))
NTH = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
       "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
       "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17,
       "eighteenth": 18, "nineteenth": 19, "twentieth": 20, "thirtieth": 30, "fortieth": 40,
       "fiftieth": 50, "sixtieth": 60, "seventieth": 70, "eightieth": 80, "ninetieth": 90}

# Books of the Bible, with how many chapters each has.
BOOKS = {
    "Genesis": 50, "Exodus": 40, "Leviticus": 27, "Numbers": 36, "Deuteronomy": 34,
    "Joshua": 24, "Judges": 21, "Ruth": 4, "Samuel": 31, "Kings": 25, "Chronicles": 36,
    "Ezra": 10, "Nehemiah": 13, "Esther": 10, "Job": 42, "Psalm": 150, "Psalms": 150,
    "Proverbs": 31, "Ecclesiastes": 12, "Song of Solomon": 8, "Song of Songs": 8,
    "Isaiah": 66, "Jeremiah": 52, "Lamentations": 5, "Ezekiel": 48, "Daniel": 12, "Hosea": 14,
    "Joel": 3, "Amos": 9, "Obadiah": 1, "Jonah": 4, "Micah": 7, "Nahum": 3, "Habakkuk": 3,
    "Zephaniah": 3, "Haggai": 2, "Zechariah": 14, "Malachi": 4, "Matthew": 28, "Mark": 16,
    "Luke": 24, "John": 21, "Acts": 28, "Romans": 16, "Corinthians": 16, "Galatians": 6,
    "Ephesians": 6, "Philippians": 4, "Colossians": 4, "Thessalonians": 5, "Timothy": 6,
    "Titus": 3, "Philemon": 1, "Hebrews": 13, "James": 5, "Peter": 5, "Jude": 1,
    "Revelation": 22, "Revelations": 22}
PARTS = "Samuel|Kings|Chronicles|Corinthians|Thessalonians|Timothy|Peter|John"
SURE = "Chronicles|Corinthians|Thessalonians"      # never a person or anything else

_one = "|".join(ONES)
_teen = "|".join(TEENS)
_ten = "|".join(TENS)
SMALL = rf"(?:(?:{_ten})(?:[- ](?:{_one}))?|{_teen}|{_one})"               # 1 to 99
HUNDRED = rf"(?:{SMALL} hundred(?: and {SMALL}| {SMALL})?|{SMALL})"        # up to 9,999
BIG = rf"(?:{HUNDRED} thousand(?:(?: and)? {HUNDRED})?|{HUNDRED})"
REF = rf"(?:one hundred(?: and)? {SMALL}|(?:one )?hundred|\d{{1,3}}|{SMALL})"   # a chapter or verse
_book = "|".join(sorted(BOOKS, key=len, reverse=True))
MONTH = ("January|February|March|April|May|June|July|August|September|October|November|"
         "December")
DAY = (rf"(?:(?:twenty|thirty)[- ](?:{'|'.join(list(NTH)[:9])})|{'|'.join(list(NTH)[:20])}|"
       rf"thirtieth|(?:twenty|thirty)(?:[- ](?:{_one}))?|{_teen}|{_one}|\d{{1,2}}(?:st|nd|rd|th)?)")
HOUR = rf"(?:1[0-2]|[1-9]|ten|eleven|twelve|{_one})"
MINUTE = (rf"(?:[0-5]\d|(?:oh|o) (?:{_one})|(?:twenty|thirty|forty|fifty)(?:[- ](?:{_one}))?|"
          rf"{_teen})")
HALF = r"(?:([ap])\.? ?m\b\.?)"
YEAR = (rf"(?:(?:fifteen|sixteen|seventeen|eighteen|nineteen|twenty) "
        rf"(?:(?:oh|o) (?:{_one})|(?:{_ten})(?:[- ](?:{_one}))?|{_teen}))")


def value(words):
    """A number in words or digits, as a number."""
    total = part = 0
    for w in re.findall(r"[a-z]+|\d+", words.lower()):
        if w.isdigit():
            part += int(w)
        elif w == "hundred":
            part = (part or 1) * 100
        elif w == "thousand":
            total, part = total + (part or 1) * 1000, 0
        else:
            part += ONES.get(w) or TEENS.get(w) or TENS.get(w) or NTH.get(w) or 0
    return total + part


def rx(pattern, flags=re.I):
    return re.compile(pattern, flags)


# --- scripture
_verse = rf"(?:verses?|vs\.?|v\.)"
_range = rf"(?:\s*(-|to|through|and)\s*(?:verse )?({REF}))?"
FULL = rx(rf"\b({_book}),? (?:chapter )?({REF})(?:\s*:\s*|,? (?:and )?{_verse} )({REF})\b"
          rf"{_range}(?![\w:])")
PAIR = rx(rf"\b({_book}),? (?:chapter )?({REF}) ({REF})\b(?: (through|to) ({REF})\b)?(?![\w:-])")
SQUASHED = rx(rf"\b({_book}) (\d{{3,5}})\b(?![:,]\d)")
CHAPTER = rx(rf"\b({_book}),? (chapter )?({REF})\b(?=(\s*)(\w*))")
NUMBERED = rx(rf"\b(first|second|third|1st|2nd|3rd) ({PARTS})\b(?= (?:chapter )?(?:{REF})\b)")
NUMBERED_SURE = rx(rf"\b(first|second|1st|2nd) ({SURE})\b")
LABEL = rx(rf"\b(chapters?|verses?|page|hymn|psalm|number) ({BIG})\b(?![- ](?:of|thing))")
LABEL_TO = rx(rf"\b((?:chapters?|verses?) \d+(?:,? (?:to|through|and|or))) ({REF})\b")
# --- time
CLOCK = rx(rf"\b({HOUR})(?:[: ]({MINUTE}))? ?{HALF}(?=[^\w]|$)")
RUN_ON = rx(rf"\b(1[0-2]|[1-9])([0-5]\d) ?{HALF}(?=[^\w]|$)")
OCLOCK = rx(rf"\b({HOUR}) o['\u2019 ]?clock\b")
PAST = rx(rf"\b(half|quarter|ten|twenty|five) (past|after|to|till|until) ({HOUR})\b(?! \w*(?:people|years))")
_when = r"(?:tonight|tomorrow|today|this (?:morning|afternoon|evening)|(?:mon|tues|wednes|thurs|fri|satur|sun)day(?: (?:morning|afternoon|evening|night))?)"
AT = rx(rf"\b((?:{_when}|start\w*|meet\w*|begin\w*|service\w*|supper|dinner|lunch) (?:is |are )?at "
        rf")({HOUR})(?: ({MINUTE}))?\b(?![- :]\w|')")
AT_THEN = rx(rf"\b(at )({HOUR})(?: ({MINUTE}))?(?= (?:{_when}|in the (?:morning|afternoon|evening)|at night)\b)")
HALF_HOURS = rx(rf"\b(at )({HOUR}) (thirty|fifteen|forty[- ]five)\b(?! \w)")
# --- the rest
DATE = rx(rf"\b({MONTH}),? (?:the )?({DAY})\b(?:,? ({YEAR}|two thousand(?:(?: and)? {SMALL})?|\d{{4}})\b)?"
          , 0)
YEARS = rx(rf"\b({YEAR})\b(?![- ](?:{_one}|hundred|thousand|percent|dollars)\b)")
MONEY = rx(rf"\b({BIG}|[\d,]+) dollars?(?: and ({SMALL}|\d+) cents?)?\b")
PERCENT = rx(rf"\b({BIG}|\d+(?:\.\d+)?) percent\b")
MILLION = rx(rf"\b({HUNDRED}) (million|billion|trillion)\b")
ORDINAL = rx(rf"\b(?:({_ten})[- ]({'|'.join(list(NTH)[:9])})|({'|'.join(list(NTH)[9:])}))\b")
PLAIN = rx(rf"\b{BIG}\b")


def _split(book, digits):
    """828 after Romans is 8:28. Only when it can't be anything else."""
    if int(digits) <= BOOKS[book]:
        return None
    ways = []
    for i in range(1, len(digits)):
        c, v = digits[:i], digits[i:]
        if v[0] != "0" and int(c) <= BOOKS[book] and int(v) <= (
                176 if book.startswith("Psalm") and c == "119" else 89):
            ways.append(f"{c}:{v}")
    return ways[0] if len(ways) == 1 else None


def _name(book):
    return next(b for b in BOOKS if b.lower() == book.lower())


def _full(m):
    book = _name(m[1])
    c, v = value(m[2]), value(m[3])
    if not 0 < c <= BOOKS[book]:
        return m[0]
    end = ""
    if m[4]:
        last = value(m[5])
        if m[4].lower() == "and":
            end = f", {last}" if last == v + 1 else f" and {m[5]}"
        else:
            end = f"-{last}" if last > v else f" {m[4]} {m[5]}"
    return f"{book} {c}:{v}{end}"


def _pair(m):
    book = _name(m[1])
    c, v = value(m[2]), value(m[3])
    if not 0 < c <= BOOKS[book] or not m[1][0].isupper():
        return m[0]
    end = f"-{value(m[5])}" if m[4] and value(m[5]) > v else f" {m[4]} {m[5]}" if m[4] else ""
    return f"{book} {c}:{v}{end}"


def _chapter(m):
    # "Mark one thing" is a man called Mark, so a word right after it leaves it alone.
    follows = m[5].lower()
    if not m[1][0].isupper() or not 0 < value(m[3]) <= BOOKS[_name(m[1])]:
        return m[0]
    if not m[2] and not m[3].isdigit() and follows and m[4] and follows not in (
            "and", "says", "tells", "is", "we", "where", "in", "this", "to", "again", "for",
            "it", "he", "as", "when", "with", "today", "that", "has", "talks", "speaks"):
        return m[0]
    return f"{m[1]} {m[2] or ''}{value(m[3])}"


def _time(hour, minute="", half=""):
    minute = value(minute) if minute else 0
    return f"{value(hour)}:{minute:02d}" + (f" {half.upper()}M" if half else "")


def _clock(m):
    dot = "." if m[0].endswith(".") and not m.string[m.end():].strip() else ""
    return _time(m[1], m[2], m[3]) + dot


def _past(m):
    n = {"half": 30, "quarter": 15}.get(m[1].lower()) or value(m[1])
    h = value(m[3])
    if m[2].lower() in ("past", "after"):
        return f"{h}:{n:02d}"
    return m[0] if n == 30 else f"{(h - 2) % 12 + 1}:{60 - n:02d}"


def _year(words):
    if words.isdigit():
        return words
    if "thousand" in words.lower():
        return str(value(words))
    a, b = words.split(" ", 1)
    return f"{value(a)}{value(b):02d}"


def _date(m):
    n = value(re.sub(r"(?<=\d)(st|nd|rd|th)", "", m[2]))
    if not 0 < n <= 31 or (m[1] in ("May", "March") and value(m[2]) < 10
                           and m[2].lower() in ONES and not m[3]):
        return m[0]
    return f"{m[1]} {n}" + (f", {_year(m[3])}" if m[3] else "")


def _nth(m):
    n = value(m[1]) + NTH[m[2].lower()] if m[1] else NTH[m[3].lower()]
    end = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{end}"


def _plain(m):
    words, n = m[0], value(m[0])
    before = m.string[:m.start()].rstrip()
    starts = not before or before[-1] in ".?!"
    after = m.string[m.end():m.end() + 14].lower()
    if after.startswith("-"):                  # twenty one-on-one meetings
        return words
    if n < 10 or (starts and " " not in words and "-" not in words
                  and not re.search(r"\b(?:and|times|or|to)\b", m.string[m.end():m.end() + 25])):
        return words                           # one to nine, or opening a sentence
    if words[0].isupper() and not starts:
        return words                           # a name, such as the Ten Commandments
    if words.lower() == "ten" and after.startswith(" command"):
        return words
    if re.match(r"two thousand(?: and)? \w", words, re.I) and n < 2100:
        return str(n)                          # a year
    return f"{n:,}"


def tidy_numbers(text):
    if not re.search(r"\d|" + "|".join([_one, _teen, _ten, "hundred", *NTH]), text, re.I):
        return text
    digit = {"first": "1", "second": "2", "third": "3", "1st": "1", "2nd": "2", "3rd": "3"}
    for find in (NUMBERED, NUMBERED_SURE):
        text = find.sub(lambda m: f"{digit[m[1].lower()]} {m[2]}", text)
    text = CLOCK.sub(_clock, text)
    text = RUN_ON.sub(lambda m: _time(m[1], m[2], m[3]), text)
    text = FULL.sub(_full, text)
    text = PAIR.sub(_pair, text)
    text = SQUASHED.sub(lambda m: (lambda r: f"{m[1]} {r}" if r else m[0])(
        _split(_name(m[1]), m[2])), text)
    text = CHAPTER.sub(_chapter, text)
    text = LABEL.sub(lambda m: f"{m[1]} {value(m[2])}", text)
    text = LABEL_TO.sub(lambda m: f"{m[1]} {value(m[2])}", text)
    text = OCLOCK.sub(lambda m: _time(m[1]), text)
    text = PAST.sub(_past, text)
    for find in (AT, AT_THEN):
        text = find.sub(lambda m: m[1] + _time(m[2], m[3] or ""), text)
    text = HALF_HOURS.sub(lambda m: m[1] + _time(m[2], m[3]), text)
    text = DATE.sub(_date, text)
    text = YEARS.sub(lambda m: _year(m[1]), text)
    text = MONEY.sub(lambda m: f"${value(m[1].replace(',', '')):,}"
                     + (f".{value(m[2]):02d}" if m[2] else ""), text)
    text = PERCENT.sub(lambda m: (m[1] if m[1][0].isdigit() else str(value(m[1]))) + "%", text)
    text = MILLION.sub(lambda m: f"{value(m[1]):,} {m[2]}", text)
    text = ORDINAL.sub(_nth, text)
    return PLAIN.sub(_plain, text)
