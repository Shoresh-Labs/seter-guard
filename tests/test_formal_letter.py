"""The formal-letter profile, on synthetic letters only (invented names, numbers and addresses)."""
import formal_letter as fl

ANSWER = """משרד הדוגמה - לשכת הממונה
ת.ד. 1234, עיר הדוגמה
טלפון: 02-5550123

לכבוד
מר דנה לוי
רחוב הבדיה 5, עיר הדוגמה

הנדון: בקשתך לפי חוק חופש המידע
שלום רב,
בתשובה לפנייתך, המידע שהתבקש נמסר בזאת.
התובע רון כהן הוזכר בתיק.

בברכה,
אורי מזרחי
הממונה על חופש המידע

העתק:
שרה אבגי, דוברת המשרד
tamar@example.gov.il
אתר: 03-5550199
"""

REQUEST = """לכבוד
הממונה על חופש המידע
משרד הדוגמה

הנדון: בקשה לפי חוק חופש המידע
אבקש לקבל מידע על מרשי.

בברכה,
נועם ברק, עו"ד
"""


def spans(text, *pairs):
    out = []
    for needle, label in pairs:
        a = text.index(needle)
        out.append((a, a + len(needle), label))
    return out


def run(text, *pairs, policy=None):
    doc, ann = fl.suggest(text, spans(text, *pairs), policy)
    return doc, {p[0]: a for p, a in zip(pairs, ann)}


def test_answer_letter():
    doc, r = run(ANSWER, ("דנה לוי", "PERSON"), ("רון כהן", "PERSON"), ("אורי מזרחי", "PERSON"),
                 ("שרה אבגי", "PERSON"), ("tamar@example.gov.il", "EMAIL"), ("02-5550123", "PHONE"),
                 ("ת.ד. 1234", "ADDRESS"), ("03-5550199", "PHONE"), ("רחוב הבדיה 5", "ADDRESS"))
    assert doc == "answer_letter"
    assert (r["דנה לוי"]["role"], r["דנה לוי"]["suggestion"]) == ("requester", "redact")
    assert (r["רון כהן"]["role"], r["רון כהן"]["suggestion"]) == ("third_party", "redact")
    for n in ("אורי מזרחי", "שרה אבגי"):
        assert (r[n]["role"], r[n]["suggestion"]) == ("official", "keep") and r[n]["reason"]
    for k in ("tamar@example.gov.il", "02-5550123", "ת.ד. 1234", "03-5550199"):
        assert (r[k]["item_type"], r[k]["suggestion"]) == ("institutional_contact", "keep")
    assert (r["רחוב הבדיה 5"]["role"], r["רחוב הבדיה 5"]["suggestion"]) == ("requester", "redact")


def test_request_signed_by_lawyer_is_not_an_official():
    doc, r = run(REQUEST, ("נועם ברק", "PERSON"))
    assert doc == "request"
    assert (r["נועם ברק"]["role"], r["נועם ברק"]["suggestion"]) == ("requester_rep", "redact")


def test_official_with_personal_gmail_is_redacted():
    t = ANSWER.replace("tamar@example.gov.il", "tamar.sample@gmail.com")
    _, r = run(t, ("אורי מזרחי", "PERSON"), ("tamar.sample@gmail.com", "EMAIL"))
    assert r["אורי מזרחי"]["suggestion"] == "keep"
    assert (r["tamar.sample@gmail.com"]["item_type"], r["tamar.sample@gmail.com"]["suggestion"]) == ("personal_contact", "redact")


def test_mobile_elected_vendor_and_unclear():
    t = "ראש העיר דוד פלוני פנה אלינו.\nחברת אלפא בע\"מ שלחה הצעה.\nנציג בשם יעל נוי.\nנייד 050-1234567"
    _, r = run(t, ("דוד פלוני", "PERSON"), ("אלפא", "PERSON"), ("יעל נוי", "PERSON"), ("050-1234567", "PHONE"))
    assert (r["דוד פלוני"]["role"], r["דוד פלוני"]["suggestion"]) == ("elected", "keep")
    assert (r["אלפא"]["role"], r["אלפא"]["suggestion"]) == ("vendor", "keep")
    assert (r["יעל נוי"]["role"], r["יעל נוי"]["suggestion"]) == ("unclear", "redact")
    assert r["050-1234567"]["suggestion"] == "redact"


def test_policy_override():
    _, r = run(ANSWER, ("אורי מזרחי", "PERSON"), policy={"official": "redact"})
    assert r["אורי מזרחי"]["suggestion"] == "redact"


def test_endpoint_off_by_default_and_opt_in():
    from fastapi.testclient import TestClient  # needs the model: kept out of the pure-Python tests above
    import server
    c = TestClient(server.app)
    t = "שלום, קוראים לי יוסי כהן, הטלפון שלי 054-7812345"
    plain = c.post("/v1/redact", json={"text": t}).json()
    assert "document_type" not in plain and all("role" not in e for e in plain["entities"])
    prof = c.post("/v1/redact", json={"text": t, "profile": "formal-letter"}).json()
    assert prof["text"] == plain["text"]  # masking itself is unchanged
    assert all({"role", "item_type", "suggestion", "reason"} <= set(e) for e in prof["entities"])
    assert c.post("/v1/redact", json={"text": t, "profile": "nope"}).status_code == 400
