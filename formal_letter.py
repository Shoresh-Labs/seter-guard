"""Optional "formal-letter" profile: suggests a role and a redact/keep hint for every flagged span.

Opt-in post-processing, pure Python and deterministic. It never changes the model's spans and never
drops one: it only adds `role`, `item_type`, `suggestion` and `reason` for a human reviewer.
Roles come from general Hebrew formal-letter conventions (address block, signature block, cc list,
title cues, e-mail domain). Anything the rules do not recognise is `unclear` -> `redact` (fail safe).
"""
import bisect, re

PROFILES = ("formal-letter",)
ROLES = ("requester", "requester_rep", "official", "third_party", "vendor", "elected", "unclear")
ITEM_TYPES = ("name", "personal_contact", "institutional_contact", "business_contact")

# Names are decided by role, contacts by item_type. Callers may override any key.
DEFAULT_POLICY = {
    "requester": "redact", "requester_rep": "redact", "third_party": "redact", "unclear": "redact",
    "official": "keep", "elected": "keep", "vendor": "keep",
    "personal_contact": "redact", "institutional_contact": "keep", "business_contact": "keep",
}

H = "א-ת"
_TITLES = ("הממונה|ממונה|מנהל|מנהלת|ראש אגף|ראש מחלקה|ראש מינהל|ראש מנהל|יועץ משפטי|יועצת משפטית|יועמ\"ש|"
           "רפ\"ק|רס\"ר|פקד|נצ\"מ|סנ\"צ|תנ\"צ|ניצב|דובר|דוברת|חופש המידע|פניות הציבור|מזכיר|מזכירת|"
           "מנכ\"ל|מנכ\"לית|סמנכ\"ל|סמנכ\"לית|רכז|רכזת")
TITLE = re.compile(rf"(?<![{H}])[הולב]?(?:{_TITLES})")
ELECTED = re.compile(rf"(?<![{H}])(?:ראש העיר|ראש העירייה|ראש המועצה|ח\"כ|חה\"כ|חבר הכנסת|חברת הכנסת|"
                     rf"חבר מועצה|חברת מועצה|השר|השרה)(?![{H}])")
PRIVATE = re.compile(rf"(?<![{H}])(?:התובע|התובעת|הנתבע|הנתבעת|המתלונן|המתלוננת|העותר|העותרת|המערער|המשיב|"
                     rf"הנאשם|מר|גב'|גברת|קטין|קטינה)(?![{H}])|ת\"ז|תעודת זהות")
VENDOR = re.compile(rf"בע\"מ|(?<![{H}])חברת(?![{H}])|\bLtd\b|\bInc\b|\bLLC\b", re.I)
REP = re.compile(rf"באמצעות|ב\"כ|עו\"ד|עמותת|עמותה|בע\"מ|(?<![{H}])(?:ארגון|מכון|לשכת)(?![{H}])")
ANSWER_CUES = ("פנייתך", "פניתך", "בקשתך", "תשובתנו", "בתשובה ל", "להלן תשובת", "נדחתה", "אושרה")
REQUEST_CUES = ("אבקש", "הנני מבקש", "אני מבקש", "אני מבקשת", "מבקש לקבל", "מבקשת לקבל", "מרשי", "מרשתי")
CLOSING = re.compile(rf"^\s*(?:בברכה|בכבוד רב|בכבוד|בתודה|בהוקרה)(?![{H}])")
CC = re.compile(rf"^\s*(?:העתקים|העתק|מכותבים)(?![{H}])")
ADDR_START = re.compile(rf"^\s*לכבוד(?![{H}])")
ADDR_END = re.compile(r"הנדון|שלום רב|א\.ג\.נ|אג\"נ")
EMAIL_HEADER = re.compile(r"^\s*(?:from|to|subject|מאת|אל|נושא)\s*:", re.I | re.M)
FREE_MAIL = ("gmail.", "walla.", "yahoo.", "hotmail.", "outlook.", "live.com", "icloud.", "msn.", "protonmail.",
             "mail.com", "aol.com", "netvision.", "012.net", "bezeqint.", "zahav.")
INSTITUTIONAL = (".gov.il", "muni.il", ".ac.il", ".k12.il", ".idf.il", ".police.", ".gov.", ".edu")
MOBILE = re.compile(r"(?<!\d)(?:\+?972[-\s]?5|05)\d")
_QUOTES = str.maketrans({"״": '"', "”": '"', "“": '"', "׳": "'", "’": "'", "‘": "'"})  # same length: offsets hold


def document_type(text: str):
    """`answer_letter`, `request` (from the requester or their lawyer), `email`, or `unknown` (treated like a request)."""
    text = text.translate(_QUOTES)
    if len(EMAIL_HEADER.findall("\n".join(text.splitlines()[:8]))) >= 2:
        return "email"
    a = sum(c in text for c in ANSWER_CUES)
    r = sum(c in text for c in REQUEST_CUES)
    return "answer_letter" if a > r else "request" if r else "unknown"


class _Layout:
    """Which line of the letter a character is on, and which block (address, signature, cc, letterhead, footer)."""

    def __init__(self, text):
        self.lines = text.split("\n")
        self.starts, pos = [], 0
        for ln in self.lines:
            self.starts.append(pos)
            pos += len(ln) + 1
        n = len(self.lines)
        find = lambda rx, lo=0: next((i for i in range(lo, n) if rx.search(self.lines[i])), None)
        addr = find(ADDR_START)
        self.address = set()
        if addr is not None:
            end = find(ADDR_END, addr + 1)
            self.address = set(range(addr, min(end if end is not None else n, addr + 8)))
        close = max((i for i in range(n) if CLOSING.search(self.lines[i])), default=None)
        cc = find(CC, (close or 0))
        self.cc = set(range(cc, n)) if cc is not None else set()
        sig_end = cc if cc is not None else n
        self.signature = set(range(close + 1, sig_end)) if close is not None else set()
        self.letterhead = set(range(0, min(addr if addr is not None else 5, 5)))
        self.footer = set(range(max(n - 4, 0), n))

    def line(self, pos):
        return max(bisect.bisect_right(self.starts, pos) - 1, 0)

    def near(self, i, rx, reach=1):
        """True when rx matches on lines i-reach .. i+reach."""
        return any(rx.search(self.lines[j]) for j in range(max(i - reach, 0), min(i + reach + 1, len(self.lines))))


def _window(text, a, b, left=30, right=30):
    """Characters around the span on its own line."""
    lo = text.rfind("\n", 0, a) + 1
    hi = text.find("\n", b)
    return text[max(lo, a - left):min(len(text) if hi < 0 else hi, b + right)]


def _classify(text, lay, doc, a, b, label):
    """(role, item_type, reason) for one span."""
    i, answer = lay.line(a), doc == "answer_letter"
    raw = text[a:b]
    in_addr = i in lay.address
    zone = i in lay.signature or i in lay.cc or i in lay.letterhead or i in lay.footer
    if label == "EMAIL":
        d = raw.lower().rsplit("@", 1)[-1]
        if any(f in d for f in FREE_MAIL):
            return "unclear", "personal_contact", "free-mail e-mail address"
        if any(s in "." + d for s in INSTITUTIONAL):
            return "official", "institutional_contact", "institutional e-mail domain"
        if VENDOR.search(_window(text, a, b, 60, 60)):
            return "vendor", "business_contact", "business e-mail next to a company cue"
        return "unclear", "personal_contact", "unknown e-mail domain"
    if label == "PHONE":
        if MOBILE.search(raw.replace(" ", "")):
            return "unclear", "personal_contact", "mobile number"
        if answer and not in_addr and zone:
            return "official", "institutional_contact", "office phone in letterhead, signature or footer"
        return "unclear", "personal_contact", "phone number outside an official block"
    if label == "ADDRESS":
        if in_addr and answer:
            return "requester", "personal_contact", "address in the addressee block"
        if answer and zone:
            return "official", "institutional_contact", "address or PO box in letterhead, signature or footer"
        return "unclear", "personal_contact", "address outside an official block"
    if label != "PERSON":  # ID numbers and anything else: never suggested for keeping
        return ("requester" if in_addr and answer else "unclear"), "personal_contact", f"{label.lower()} is always redacted"
    # ---- names ----
    near = _window(text, a, b, 40, 40).translate(_QUOTES)
    if ELECTED.search(near):
        return "elected", "name", "elected-official title nearby"
    if in_addr:
        if REP.search(" ".join(lay.lines[j] for j in sorted(lay.address))):
            return "requester_rep", "name", "addressee block with representative/organisation cue"
        if answer:
            return "requester", "name", "addressee block of an answer letter"
        return "unclear", "name", "addressee block of a document that is not an answer letter"
    if i in lay.signature or i in lay.cc:
        if not answer:
            return ("requester_rep" if lay.near(i, re.compile('עו"ד|ב"כ')) else "requester"), "name", \
                   "signer of a request or e-mail is on the requester's side"
        if lay.near(i, TITLE):
            return "official", "name", "official title near the name in the signature or cc block"
        return "unclear", "name", "name in the signature or cc block without an official title"
    if VENDOR.search(near):
        return "vendor", "name", "company cue nearby"
    if PRIVATE.search(near):
        return "third_party", "name", "private-party cue nearby"
    return "unclear", "name", "no rule matched"


def suggest(text: str, spans, policy=None):
    """Annotate [(start, end, label), ...] spans of `text`. Returns (document_type, [dict per span, same order])."""
    text = text.translate(_QUOTES)
    pol = {**DEFAULT_POLICY, **(policy or {})}
    doc, lay, out = document_type(text), _Layout(text), []
    for a, b, label in spans:
        role, item, reason = _classify(text, lay, doc, a, b, label)
        suggestion = pol.get(item if item != "name" else role, "redact")
        out.append({"role": role, "item_type": item,
                    "suggestion": suggestion if suggestion in ("redact", "keep") else "redact", "reason": reason})
    return doc, out
