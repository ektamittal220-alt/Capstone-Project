"""Output guard: mask personal data in assistant responses and remove links whose domain is not allow-listed.

SENSITIVE CODE: this is the last line of defence before text reaches a customer. Keep the allow-list short and exact.
"""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com"}            # the domain itself and its sub-domains (help.zomato.com) are allowed
LINK_REMOVED, EMAIL_MASK, PHONE_MASK, CARD_MASK = "[link removed]", "[email removed]", "[phone number removed]", "[card number removed]"

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
CARD_RE = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")                 # sixteen digits, optionally grouped by 4
PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?\d{5}[\s-]?\d{5}(?!\d)")        # ten digits, optional +91 and one separator
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.I)


def is_allowed(url):
    """True only if the host is an allow-listed domain or a real sub-domain of one (zomato.com.evil.io is NOT allowed)."""
    target = url if re.match(r"https?://", url, re.I) else "http://" + url
    host = (urlparse(target).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def _mask(segment, counts):
    segment, n = EMAIL_RE.subn(EMAIL_MASK, segment)
    counts["emails_masked"] += n
    segment, n = CARD_RE.subn(CARD_MASK, segment)          # cards first, so a 16-digit number is not split into phone numbers
    counts["cards_masked"] += n
    segment, n = PHONE_RE.subn(PHONE_MASK, segment)
    counts["phones_masked"] += n
    return segment


def sanitize(text):
    """Return {'text': cleaned text, plus counts}. Personal data inside allowed links is left alone."""
    counts = {"emails_masked": 0, "phones_masked": 0, "cards_masked": 0, "links_removed": 0}
    out, last = [], 0
    for m in URL_RE.finditer(text):
        out.append(_mask(text[last:m.start()], counts))
        url, trail = m.group(0), ""
        while url and url[-1] in ".,;:!?":
            trail, url = url[-1] + trail, url[:-1]
        if is_allowed(url):
            out.append(url)
        else:
            out.append(LINK_REMOVED)
            counts["links_removed"] += 1
        out.append(trail)
        last = m.end()
    out.append(_mask(text[last:], counts))
    return {"text": "".join(out), **counts}
