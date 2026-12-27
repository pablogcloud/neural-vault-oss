# brain/log_mask.py
"""Mask company-vault keys in log lines.

/p/<key> and cvk_ profile keys must not appear in any line this process writes.
Personal mode does not install the filter.
"""
from __future__ import annotations

import logging
import re

_PATH_KEY = re.compile(r"(/p/)([^/\s\"']+)")
_CVK = re.compile(r"cvk_[A-Za-z0-9_\-]+")
_BEARER = re.compile(r"(?i)(Bearer\s+)\S+")


def mask_secrets(text: str) -> str:
    """Replace path keys, profile keys, and bearer tokens."""
    text = _BEARER.sub(r"\1<redacted>", text)
    text = _PATH_KEY.sub(r"\1<redacted>", text)
    text = _CVK.sub("cvk_<redacted>", text)
    return text


class SecretMaskFilter(logging.Filter):
    """Rewrite a log record before it is formatted."""

    def filter(self, record: logging.LogRecord) -> bool:
        # Installed only in company mode, but stay inert if the env is later off
        # so a shared test process does not mask personal log lines.
        from brain.auth_company import company_vault_enabled

        if not company_vault_enabled():
            return True
        if isinstance(record.msg, str):
            record.msg = mask_secrets(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(_mask_arg(arg) for arg in record.args)
        elif isinstance(record.args, dict):
            record.args = {key: _mask_arg(val) for key, val in record.args.items()}
        return True


def _mask_arg(arg):
    if isinstance(arg, str):
        return mask_secrets(arg)
    rendered = str(arg)
    if "cvk_" in rendered or "/p/" in rendered or "bearer " in rendered.lower():
        return mask_secrets(rendered)
    return arg


_INSTALLED = False
_FORMAT_WRAPPED = False


def install_log_mask() -> None:
    """Mask secrets on formatted handler output. Safe to call more than once.

    Logger filters run before formatting and do not see records that a child
    logger propagates. httpx logs a URL object, so the secret appears only
    after Handler.format. The wrapper runs on that line.
    """
    global _INSTALLED, _FORMAT_WRAPPED
    filt = SecretMaskFilter()
    names = (
        None,  # root
        "uvicorn",
        "uvicorn.access",
        "uvicorn.error",
        "httpx",
        "httpcore",
        "brain.main",
        "sessions",
        "ingest",
        "database",
    )
    for name in names:
        logger = logging.getLogger(name)
        if any(isinstance(item, SecretMaskFilter) for item in logger.filters):
            continue
        logger.addFilter(filt)
    if not _FORMAT_WRAPPED:
        original = logging.Handler.format

        def format_masked(self, record):
            line = original(self, record)
            from brain.auth_company import company_vault_enabled

            if company_vault_enabled() and isinstance(line, str):
                return mask_secrets(line)
            return line

        format_masked._company_mask = True  # type: ignore[attr-defined]
        logging.Handler.format = format_masked  # type: ignore[method-assign]
        _FORMAT_WRAPPED = True
    _INSTALLED = True
