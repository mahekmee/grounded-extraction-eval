"""Shared text helpers: surface normalisation, canonical values, OCR repair.

Two levels of normalisation exist on purpose:

* ``normalize_surface`` is deliberately light (Unicode NFKC, case folding,
  dash unification, whitespace collapsing).  The verifier uses it to check that
  quoted evidence really contains the extracted value.
* ``canonical_value`` adds field-specific equivalences that the evaluation
  treats as the same answer (test aliases such as ``Hgb`` -> ``Hemoglobin``
  and flag codes such as ``N`` -> ``normal``).  Metrics use it; the verifier
  does not, so an abbreviation must still be quoted as written.
"""

from __future__ import annotations

import re
import unicodedata

from .catalog import ALIAS_TO_CANONICAL, FLAG_FROM_SHORTHAND, PROTECTED_TOKENS

#: Sentinel stored in ground truth when a report gives conflicting values.
AMBIGUOUS = "ambiguous"

_DASH_TABLE = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")
_WHITESPACE = re.compile(r"\s+")

# OCR confusables used by the generator and undone (partly) by the scripted LLM.
DIGIT_TO_LETTER = {"0": "O", "1": "l", "5": "S", "8": "B"}
LETTER_TO_DIGIT = {v: k for k, v in DIGIT_TO_LETTER.items()}


def normalize_surface(text: str) -> str:
    """Light, deterministic normalisation used for quote/value containment."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_DASH_TABLE)
    text = _WHITESPACE.sub(" ", text).strip()
    return text.casefold()


def canonical_value(field: str, raw: str) -> str:
    """Canonical form of a field value, used to compare predictions to truth."""
    s = normalize_surface(raw).strip(" .,;")
    if field == "test_name":
        return ALIAS_TO_CANONICAL.get(s, s)
    if field == "abnormal_flag":
        return FLAG_FROM_SHORTHAND.get(s, s)
    return s


def normalize_reference_range(raw: str) -> str:
    """Canonical printed form of a reference range: ``low-high``."""
    s = normalize_surface(raw).replace(" ", "")
    return s


def truth_status(truth: str | None) -> str:
    """Classify a ground-truth entry as ``present``, ``null`` or ``ambiguous``."""
    if truth is None:
        return "null"
    if truth == AMBIGUOUS:
        return "ambiguous"
    return "present"


def _token_is_numeric(token: str) -> bool:
    """Decide whether a token should be read as numeric or as a word."""
    letters = sum(1 for ch in token if ch.isalpha())
    digits = sum(1 for ch in token if ch.isdigit())
    return digits > 0 and digits >= letters


def repair_ocr_token(token: str, protected: frozenset[str] = PROTECTED_TOKENS) -> str:
    """Undo OCR-like confusable swaps inside one token.

    A token dominated by digits (``1O.5``, ``l3.4``, ``2O25-O3-l4``) has its
    confusable letters turned into digits; a word-like token (``n0rmal``,
    ``mmo1/L``) has its confusable digits turned into letters.  Known test
    names and aliases are left alone so that ``HbA1c`` keeps its digits.
    """
    if token.casefold() in protected:
        return token
    if _token_is_numeric(token):
        return "".join(LETTER_TO_DIGIT.get(ch, ch) for ch in token)

    # Word-like token: turn confusable digits back into letters.  The letter
    # case follows the surrounding word ("n0rmal" -> "normal", "N0rmal" ->
    # "Normal").
    out: list[str] = []
    for i, ch in enumerate(token):
        replacement = DIGIT_TO_LETTER.get(ch)
        if replacement is None:
            out.append(ch)
            continue
        prev_upper = i > 0 and token[i - 1].isupper()
        next_lower = i + 1 < len(token) and token[i + 1].islower()
        out.append(replacement if prev_upper and not next_lower else replacement.lower())
    return "".join(out)


def repair_ocr_text(text: str, protected: frozenset[str] = PROTECTED_TOKENS) -> str:
    """Apply :func:`repair_ocr_token` to every alphanumeric token in ``text``."""
    return _OCR_TOKEN_RE.sub(lambda m: repair_ocr_token(m.group(0), protected), text)


# A token is a run of alphanumerics, optionally joined by . / ^ - (so that
# "g/dL", "10^9/L", "13.4", "12.0-16.0" and "2025-03-14" stay one token).
TOKEN_PATTERN = r"[A-Za-z0-9]+(?:[./^\-][A-Za-z0-9]+)*"
_OCR_TOKEN_RE = re.compile(TOKEN_PATTERN)
