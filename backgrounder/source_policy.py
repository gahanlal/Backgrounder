import re
from typing import Literal
from urllib.parse import urlsplit

PREFERRED_DOMAINS = frozenset(
    {
        "ap.org",
        "apnews.com",
        "bbc.com",
        "bbc.co.uk",
        "business-standard.com",
        "ft.com",
        "imf.org",
        "indianexpress.com",
        "livemint.com",
        "nature.com",
        "oecd.org",
        "reuters.com",
        "thehindu.com",
        "un.org",
        "who.int",
        "worldbank.org",
        "wsj.com",
    }
)
INSTITUTIONAL_SUFFIXES = frozenset(
    {
        "ac.in",
        "ac.uk",
        "edu",
        "edu.in",
        "gc.ca",
        "gov",
        "gov.au",
        "gov.in",
        "gov.uk",
        "nic.in",
        "res.in",
    }
)
UNVETTED_PLATFORMS = frozenset(
    {
        "blogspot.com",
        "medium.com",
        "scribd.com",
        "substack.com",
        "tumblr.com",
        "wixsite.com",
        "wordpress.com",
    }
)
MULTI_LABEL_SUFFIXES = frozenset({"co.in", "co.jp", "co.uk", "com.au", "org.in", "org.uk"})
ENTITY_SUFFIXES = frozenset(
    {"co", "company", "corp", "corporation", "inc", "incorporated", "limited", "ltd", "plc"}
)


def matches_domain(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def subject_domain_matches(host: str, subject: str) -> bool:
    parts = host.split(".")
    if len(parts) < 2:
        return False
    suffix = ".".join(parts[-2:])
    if suffix in MULTI_LABEL_SUFFIXES:
        if len(parts) < 3:
            return False
        registered_label = parts[-3]
    else:
        registered_label = parts[-2]
    words = [
        word for word in re.findall(r"[a-z0-9]+", subject.casefold()) if word not in ENTITY_SUFFIXES
    ]
    if not words:
        return False
    candidates = {"".join(words)}
    if len(words[0]) >= 4:
        candidates.add(words[0])
    return registered_label in candidates


def source_host_category(
    url: str, subject: str = "", additional_domains: tuple[str, ...] = ()
) -> Literal["preferred", "subject", "unlisted", "blocked"]:
    host = (urlsplit(url).hostname or "").casefold().rstrip(".")
    if not host or any(matches_domain(host, domain) for domain in UNVETTED_PLATFORMS):
        return "blocked"
    if any(
        matches_domain(host, domain)
        for domain in PREFERRED_DOMAINS | INSTITUTIONAL_SUFFIXES | set(additional_domains)
    ):
        return "preferred"
    if subject and subject_domain_matches(host, subject):
        return "subject"
    return "unlisted"
