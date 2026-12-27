"""Rights labels stored on a company-vault note.

staff_work is text an authenticated staff profile wrote as their own.
licensed_citation, supplier_internal, and unknown are the other labels.
NULL means the note has no label. Reads omit that key. A label never
changes who may read the note.
"""
from __future__ import annotations

import os
import re
import sqlite3

RIGHTS = ("staff_work", "licensed_citation", "supplier_internal", "unknown")

# Provenance stamped by import and scrape writers, not by a staff session.
IMPORT_PROVENANCE = frozenset({
    "bulk_ingest",
    "import",
    "import_missing_mem",
    "scraper",
    "scrape",
    "claude-mem",
})

# Server-set on a session artifact or session insight. Callers cannot supply it.
STAFF_SESSION_AUTHOR = "staff_session_author"
# Only these named artifact types can be a staff member's own text.
# A missing type on the sync path is own text unless the content is a link.
# The worker treats a missing or unexpected queue type as imported.
_STAFF_TEXT_TYPES = frozenset({"insight", "document"})
_REASONS = (
    "staff_profile",
    "external_source_url",
    "imported",
    "unclassified",
)
def _inside_url_patterns() -> list[re.Pattern[str]]:
    raw = (os.environ.get("VAULT_INTERNAL_DOMAINS") or "").strip()
    if not raw:
        return []
    out: list[re.Pattern[str]] = []
    for item in raw.split(","):
        dom = item.strip().lower().strip(".")
        if not dom:
            continue
        escaped = re.escape(dom)
        out.append(
            re.compile(
                rf"^https?://([a-z0-9]([a-z0-9-]*[a-z0-9])?\.)*{escaped}\.?"
                r"(:[0-9]{1,5})?([/?#][\x21-\x5b\x5d-\x7e]*)?$",
                re.IGNORECASE | re.ASCII,
            )
        )
    return out
_COLON = r"[:\uff1a\ufe55\ua789\u2236]"
_LABELS = (
    r"reproducido con permiso|reproduced with permission|"
    r"publicado en|published in|traducido de|translated from|"
    r"recuperado de|retrieved from|consultado en|basado en|based on|"
    r"cortes[ií]a de|cortesia de|courtesy of|"
    r"cr[eé]ditos|credits|cr[eé]dito|credit|"
    r"autores|authors|autor|author|reprinted|"
    r"tomado de|extra[ií]do de|adaptado de|sources|source|fuentes|fuente|origen|"
    r"referencias|referencia|bibliograf[ií]a|enlaces|enlace|urls|url|links|link|"
    r"refs|ref|isbn|issn|doi|via"
)
_LINE_START_LABELS = r"por|by|from|de"
_EMPH = r"(?:[*_]{1,3})"
_LABEL_BODY = rf"(?:{_EMPH})?(?:{_LABELS})\.?(?![a-z])(?:{_EMPH})?[ \t]*(?:{_COLON}|\|)(?:{_EMPH})?[ \t]*(.*)$"
_LABEL_AT = re.compile(rf"^{_LABEL_BODY}", re.IGNORECASE)
_LABEL_AFTER = re.compile(rf"(?<=[.!?])\s+{_LABEL_BODY}", re.IGNORECASE)
_LINE_START_AT = re.compile(
    rf"^(?:{_EMPH})?(?:{_LINE_START_LABELS})(?![a-z])(?:{_EMPH})?[ \t]*{_COLON}(?:{_EMPH})?[ \t]*(.*)$",
    re.IGNORECASE,
)
_SCHEME = re.compile(
    r"[a-z][a-z0-9+.-]*://[^\s<>]*",
    re.IGNORECASE | re.ASCII,
)
_HTTP_GAP = re.compile(r"https?:[ \t\r\n]+//", re.IGNORECASE)
_HTTP_LETTERS = re.compile(r"h[ \t]+t[ \t]+t[ \t]+p(?:[ \t]+s)?", re.IGNORECASE)
_URL_TOKENS = re.compile(
    r"https?://[^\s<>]+"
    r"|www\.[^\s<>]+"
    r"|(?<![\w@./])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}/[^\s<>]+",
    re.IGNORECASE | re.ASCII,
)
_COPY_MARK = re.compile(r"\([cC]\)\s+(?:\d{4}|[A-Z][\w.-]*)")
_SIGNAL_WORDS = re.compile(
    r"copyright|todos los derechos reservados|all rights reserved|"
    r"derechos reservados|tomado de|extra[ií]do de|adaptado de|"
    r"traducido de|translated from|reproducido con permiso|"
    r"reproduced with permission|retrieved from|recuperado de|"
    r"cortes[ií]a de|courtesy of",
    re.IGNORECASE,
)
_BIBLIO_LINE = re.compile(
    rf"^(?:[#>*|\-]+\s*)*(?:{_EMPH})?bibliograf[ií]a(?:{_EMPH})?\s*(?:{_COLON}|$)",
    re.IGNORECASE,
)
_BASE_OWN_WORK = frozenset({
    "internal",
    "own",
    "own work",
    "propia",
    "elaboración propia",
    "interna",
})


def _own_work_names() -> frozenset[str]:
    raw = (os.environ.get("VAULT_INTERNAL_NAMES") or "").strip()
    if not raw:
        return _BASE_OWN_WORK
    extra = {item.strip().casefold() for item in raw.split(",") if item.strip()}
    return _BASE_OWN_WORK | extra
_ONLY_URL = re.compile(r"https?://\S+\Z", re.IGNORECASE | re.ASCII)
_LEADING_URL = re.compile(r"https?://\S+", re.IGNORECASE | re.ASCII)


def validate_rights(value: str) -> str:
    """Refuse anything other than the four labels."""
    if not isinstance(value, str) or value not in RIGHTS:
        raise ValueError("invalid rights")
    return value


def source_url_outside_org(source_url: str | None) -> bool:
    """True when a raw value is present and is not a clean internal organization URL.

    None, empty, and whitespace-only mean no URL was given. Internal domains
    are configured via VAULT_INTERNAL_DOMAINS (comma-separated). This never raises.
    """
    if source_url is None or not isinstance(source_url, str):
        return source_url is not None
    if source_url.strip() == "":
        return False
    if not source_url.isascii() or "\\" in source_url:
        return True
    patterns = _inside_url_patterns()
    if not patterns:
        return True
    return not any(p.fullmatch(source_url) is not None for p in patterns)


def _strip_leading_decor(line: str) -> str:
    text = line
    while True:
        nxt = re.sub(r"^[\s>#|()\[\]]+", "", text)
        nxt = re.sub(r"^-\s*", "", nxt)
        nxt = re.sub(r"^\d+[.)]\s*", "", nxt)
        nxt = re.sub(r"^\*(?!\*)\s+", "", nxt)
        if nxt == text:
            return text
        text = nxt


def _is_own_work(value: str) -> bool:
    text = value.strip().casefold()
    if text.endswith("."):
        text = text[:-1].strip()
    return text in _own_work_names()


def _labelled_values(body: str) -> list[str]:
    """Label values, including labels that sit inside an HTML comment."""
    visible = re.sub(r"<!--|-->", "\n", body)
    found = []
    for line in visible.splitlines():
        stripped = _strip_leading_decor(line)
        match = _LABEL_AT.match(stripped)
        if match is None:
            match = _LINE_START_AT.match(stripped)
        if match is None:
            match = _LABEL_AFTER.search(line)
        if match is not None:
            found.append(match.group(1).strip().strip("|").strip())
    return found


def _scheme_outside(body: str) -> bool:
    """Any scheme is outside unless it is an http(s) URL on the org allow-list."""
    if _HTTP_GAP.search(body) or _HTTP_LETTERS.search(body):
        return True
    for match in _SCHEME.finditer(body):
        token = match.group(0)
        scheme = token.split(":", 1)[0].casefold()
        if scheme in {"http", "https"}:
            if source_url_outside_org(token):
                return True
        else:
            return True
    return False


def _label_value_outside(value: str) -> bool:
    tokens = _URL_TOKENS.findall(value)
    if not tokens:
        return not _is_own_work(value)
    residue = value
    for token in tokens:
        residue = residue.replace(token, " ")
    return residue.strip(" \t.,;:|()[]") != ""


def _rights_signal(body: str) -> bool:
    if "©" in body or _COPY_MARK.search(body) or _SIGNAL_WORDS.search(body):
        return True
    return any(_BIBLIO_LINE.match(_strip_leading_decor(line)) for line in body.splitlines())


def attribution_outside(source_url: str | None, body: str | None = None) -> bool:
    """True when the text names anything outside the staff member's own work.

    Any URL that is not a clean internal org URL is outside. A labelled source
    with no URL is outside unless it is on the small own-work list. A rights
    signal such as copyright or "tomado de" is outside.
    """
    if source_url_outside_org(source_url if isinstance(source_url, str) or source_url is None else str(source_url)):
        return True
    if not isinstance(body, str) or not body:
        return False
    if _rights_signal(body):
        return True
    if _scheme_outside(body):
        return True
    if any(source_url_outside_org(token) for token in _URL_TOKENS.findall(body)):
        return True
    return any(_label_value_outside(value) for value in _labelled_values(body))


def rights_profile_is_service(surface, service=0) -> bool:
    """Rights-only service check. Broader than the authorization helper.

    service = 1, or a surface that equals service after strip and lower,
    is a service profile. Authorization keeps its own exact comparison.
    """
    if str(surface or "").strip().lower() == "service":
        return True
    return bool(service)


def rights_actor_is_service(profile) -> bool:
    """True when this authenticated profile must not receive staff_work."""
    if profile is None:
        return False
    surface = getattr(profile, "surface", None)
    if rights_profile_is_service(surface, getattr(profile, "service", 0)):
        return True
    profile_id = getattr(profile, "id", None)
    if not profile_id:
        return False
    try:
        from brain.database import read_query

        rows = read_query(
            "SELECT service, surface FROM agent_profiles WHERE id = ?",
            (profile_id,),
        )
    except Exception:
        return False
    if not rows:
        return False
    row = rows[0]
    return rights_profile_is_service(row.get("surface", surface), row.get("service"))


def content_is_imported_link(content: str | None) -> bool:
    """True when the text is only a URL, or starts with a URL outside the org."""
    text = (content or "").strip()
    if not text:
        return False
    if _ONLY_URL.fullmatch(text):
        return True
    match = _LEADING_URL.match(text)
    if not match:
        return False
    return source_url_outside_org(match.group(0))


def artifact_is_imported(artifact_type: str | None, content: str | None) -> bool:
    """A url artifact is a pointer, not the staff member's own text.

    That includes an internal org link: the page behind it was not written here.
    Insight, lesson, and session end omit the type; that is still own text
    unless the content itself is a link. Any other named type is imported.
    The worker treats a missing queue type as imported before calling this.
    """
    if not isinstance(artifact_type, str) or not artifact_type.strip():
        return content_is_imported_link(content)
    kind = artifact_type.strip().lower()
    if kind not in _STAFF_TEXT_TYPES:
        return True
    return content_is_imported_link(content)


def decide_note_rights(
    *,
    staff_own_text: bool,
    source_url: str | None,
    imported: bool = False,
    body: str | None = None,
    artifact_type: str | None = None,
) -> tuple[str, str]:
    """One decision for a new write and for a backfill row.

    Own text requires all three: the body is not an imported link, nothing in
    the body or source_url is outside, and the author is active staff.
    """
    if artifact_is_imported(artifact_type, body):
        imported = True
    if attribution_outside(source_url, body):
        return "unknown", "external_source_url"
    if imported:
        return "unknown", "imported"
    if staff_own_text:
        return "staff_work", "staff_profile"
    return "unknown", "unclassified"


def classify_rights(
    *,
    staff_own_text: bool,
    source_url: str | None,
    imported: bool,
    body: str | None = None,
    artifact_type: str | None = None,
) -> tuple[str, str]:
    """Return (label, reason). External and imported never become staff_work."""
    return decide_note_rights(
        staff_own_text=staff_own_text,
        source_url=source_url,
        imported=imported,
        body=body,
        artifact_type=artifact_type,
    )


def decide_rights(
    *,
    staff_own_text: bool,
    source_url: str | None,
    imported: bool,
    body: str | None = None,
    artifact_type: str | None = None,
) -> str:
    value, _reason = decide_note_rights(
        staff_own_text=staff_own_text,
        source_url=source_url,
        imported=imported,
        body=body,
        artifact_type=artifact_type,
    )
    return value


def response_rights(value) -> str | None:
    """A stored label is returned in company mode. Personal mode omits it.

    NULL and blank stay off the response. A value already in the column is
    omitted too when this process is not the company vault.
    """
    from brain.auth_company import company_vault_enabled

    if not company_vault_enabled():
        return None
    if isinstance(value, str) and value != "":
        return value
    return None


def stamp_rights(conn, note_id: str, rights: str) -> None:
    """Set rights on a note that was just inserted.

    Personal mode stamps nothing. Databases that predate the column are
    left unchanged. An invalid label raises before the write.
    """
    from brain.auth_company import company_vault_enabled

    if not company_vault_enabled():
        return
    validate_rights(rights)
    try:
        conn.execute(
            "UPDATE notes SET rights = ? WHERE id = ?",
            (rights, note_id),
        )
    except sqlite3.OperationalError as exc:
        if "no such column" not in str(exc).lower():
            raise


def staff_slugs(conn: sqlite3.Connection) -> set[str]:
    """Active non-service profile slugs. Empty when the table is absent.

    service = 1 and a surface of service (any case, surrounding space)
    are both service profiles. The fallback is a table that has no service
    column; surface still excludes them. Filtering goes through
    rights_profile_is_service, not the authorization helper.
    """
    queries = (
        """SELECT slug, surface, service FROM agent_profiles
            WHERE active = 1
              AND COALESCE(service, 0) = 0
              AND lower(COALESCE(surface, '')) != 'service'""",
        """SELECT slug, surface, 0 AS service FROM agent_profiles
            WHERE active = 1
              AND lower(COALESCE(surface, '')) != 'service'""",
    )
    for sql in queries:
        try:
            rows = conn.execute(sql).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such" not in str(exc).lower():
                raise
            continue
        slugs = set()
        for row in rows:
            slug = row[0]
            surface = row[1] if len(row) > 1 else ""
            service = row[2] if len(row) > 2 else 0
            if isinstance(slug, str) and slug != "" and not rights_profile_is_service(surface, service):
                slugs.add(slug)
        return slugs
    return set()


def propose_existing(provenance, source_url, slugs: set[str], body=None) -> tuple[str, str]:
    """Same rule as a write, read off the columns a note already has."""
    prov = (provenance or "").strip()
    return decide_note_rights(
        staff_own_text=bool(prov) and prov in slugs and prov not in IMPORT_PROVENANCE,
        source_url=source_url,
        imported=prov in IMPORT_PROVENANCE,
        body=body,
        artifact_type=None,
    )


def count_lines(proposals: list[tuple[str, str, str]], kept: int) -> str:
    values = {name: 0 for name in RIGHTS}
    reasons = {name: 0 for name in _REASONS}
    for _note_id, value, reason in proposals:
        values[value] = values.get(value, 0) + 1
        reasons[reason] = reasons.get(reason, 0) + 1
    lines = [f"proposed {name}: {values[name]}" for name in RIGHTS]
    lines.extend(f"reason {name}: {reasons[name]}" for name in _REASONS)
    lines.append(f"kept: {kept}")
    return "\n".join(lines) + "\n"
