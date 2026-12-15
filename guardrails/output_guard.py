import re

ALLOWED_DOMAINS = {"zomato.com", "help.zomato.com", "support.zomato.com"}

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
CARD_RE = re.compile(r"\b\d{16}\b")
PHONE_RE = re.compile(r"\b\d{10}\b")
URL_RE = re.compile(r"https?://[^\s]+")

def mask_pii(text: str) -> str:
    text = EMAIL_RE.sub("[EMAIL REDACTED]", text)
    text = CARD_RE.sub("[CARD REDACTED]", text)
    text = PHONE_RE.sub("[PHONE REDACTED]", text)
    return text

def remove_disallowed_links(text: str) -> str:
    def repl(match):
        url = match.group(0)
        m = re.search(r"https?://([^/]+)", url)
        if m:
            domain = m.group(1).lower().split(":")[0]
            if domain in ALLOWED_DOMAINS or any(domain.endswith("." + d) for d in ALLOWED_DOMAINS):
                return url
        return "[LINK REMOVED]"
    return URL_RE.sub(repl, text)

def guard_output(text: str) -> str:
    text = mask_pii(text)
    text = remove_disallowed_links(text)
    return text