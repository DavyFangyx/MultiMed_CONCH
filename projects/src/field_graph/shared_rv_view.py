"""Shared derived R/V view for training, structure graphs and statistics.

The accepted snapshot is never modified.  The projected R state combines the
raw R token with the field's V value: a raw ``observed`` R whose V holds only
placeholder tokens (``Stage X``/``TX``…) becomes ``placeholder``, while a
mixed ``M0 | MX`` keeps the real ``M0`` and stays ``observed``.  Placeholder
tokens are field-scoped so a legitimate ``X`` in an unrelated unordered field
is never dropped.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from common.field_policy import is_observed_state, r_three_state_token
from field_graph.field_encoding_config import (
    STAGE_CONTEXT_FIELDS,
    STAGE_PLACEHOLDER_VALUES,
    legal_real_tokens_for,
    placeholder_tokens_for,
)

R_STATES = ["observed", "placeholder", "missing"]


def _leaf_tokens(value: Any) -> list[Any]:
    if isinstance(value, (list, tuple)):
        out: list[Any] = []
        for item in value:
            out.extend(_leaf_tokens(item))
        return out
    return [value]


def split_parts(value: Any) -> list[str]:
    """Split a stored V value into candidate level parts (list + pipe)."""
    parts: list[str] = []
    for token in _leaf_tokens(value):
        if token is None:
            continue
        text = str(token).strip()
        if not text:
            continue
        for part in text.split("|"):
            part = part.strip()
            if part:
                parts.append(part)
    return parts


def part_tokens(parts: Sequence[str],
                extra: set[str] | None = None,
                legal_real_tokens: set[str] | None = None
                ) -> tuple[list[str], list[str], bool]:
    """Return (real parts, placeholder tokens, missing_seen).

    Placeholder tokens are kept verbatim so audit/description can show the
    original words; ``part_state`` projects this to booleans.  ``legal_real_tokens``
    is a field-scoped exception list (e.g. TSS ``NA``); it never changes the
    global missingness vocabulary.
    """
    from common.missingness import is_missing_token
    real: list[str] = []
    placeholder_tokens: list[str] = []
    missing = False
    legal = legal_real_tokens or set()
    for part in parts:
        lowered = " ".join(part.lower().split())
        if lowered in legal:
            real.append(part)
        elif is_missing_token(part):
            if lowered in {"", "missing", "null", "none", "nan"}:
                missing = True
            else:
                placeholder_tokens.append(part)
        elif lowered in STAGE_PLACEHOLDER_VALUES and (
                extra is None or lowered in extra):
            placeholder_tokens.append(part)
        elif extra and lowered in extra:
            placeholder_tokens.append(part)
        else:
            real.append(part)
    return real, placeholder_tokens, missing


def part_state(parts: Sequence[str],
               extra: set[str] | None = None,
               legal_real_tokens: set[str] | None = None
               ) -> tuple[list[str], bool, bool]:
    """Return (real parts, placeholder_seen, missing_seen)."""
    real, placeholder_tokens, missing = part_tokens(parts, extra, legal_real_tokens)
    return real, bool(placeholder_tokens), missing


def shared_r_token(raw: Any) -> str:
    """Project one raw R token to observed/placeholder/missing."""
    text = str(raw).strip()
    lowered = text.lower()
    if lowered in STAGE_PLACEHOLDER_VALUES:
        return "placeholder"
    if is_observed_state(raw):
        return "observed"
    return r_three_state_token(raw)


def shared_r_state(field: str, raw_r: Any, v_value: Any) -> str:
    """R state from the field context: raw R plus the V value's content."""
    if v_value is not None:
        extra = placeholder_tokens_for(field)
        legal = legal_real_tokens_for(field)
        parts = split_parts(v_value)
        real, placeholder, missing = part_state(parts, extra, legal)
        if real:
            # Real values exist (mixed real+placeholder keeps the real value).
            return "observed"
        if placeholder:
            return "placeholder"
        if missing:
            return "missing"
    return shared_r_token(raw_r)


def project_r(snapshot: Mapping[str, Any],
              fields: Sequence[str] | None = None) -> dict[str, dict[str, str]]:
    selected = set(str(field) for field in fields) if fields is not None else None
    out: dict[str, dict[str, str]] = {}
    for field, node in snapshot.get("nodes", {}).items():
        if selected is not None and field not in selected:
            continue
        v = node.get("V", {})
        out[field] = {
            str(pid): shared_r_state(field, raw_r, v.get(pid))
            for pid, raw_r in node.get("R", {}).items()
        }
    return out


def v_view(snapshot: Mapping[str, Any],
           fields: Sequence[str] | None = None) -> dict[str, dict[str, Any]]:
    """The derived legal-V view: placeholder-only entries are dropped and
    real values are kept (``M0 | MX`` -> ``M0``); multiple distinct real
    values stay joined so conflicts remain explicit.  This is the view both
    the graphs and the ordinary encoder share."""
    selected = set(str(field) for field in fields) if fields is not None else None
    out: dict[str, dict[str, Any]] = {}
    for field, node in snapshot.get("nodes", {}).items():
        if selected is not None and field not in selected:
            continue
        extra = placeholder_tokens_for(field)
        legal = legal_real_tokens_for(field)
        per_field: dict[str, Any] = {}
        for pid, value in node.get("V", {}).items():
            real, _, _ = part_state(split_parts(value), extra, legal)
            if not real:
                continue
            per_field[str(pid)] = real[0] if len(real) == 1 else "|".join(real)
        out[field] = per_field
    return out


__all__ = [
    "R_STATES", "part_state", "part_tokens", "project_r", "shared_r_state", "shared_r_token",
    "split_parts", "v_view",
]
