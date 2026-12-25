"""Bosch & Siemens (BSH Group) brand profile."""
import re
from .base import BaseBrandProfile, Candidate

_ENR_PATTERN = re.compile(r"^(?:E-?Nr\.?\s*:?\s*)?([A-Z0-9]{6,14}/\d{2})$", re.IGNORECASE)
_FD_PATTERN = re.compile(r"^(?:FD\s*[:\-]?\s*)?(\d{4})\s*[:\-]?\s*(\d{5,7})$", re.IGNORECASE)


class BoschProfile(BaseBrandProfile):
    name = "Bosch"
    aliases = ["BOSCH", "SIEMENS", "BSH", "GAGGENAU", "NEFF"]

    def matches_brand(self, text: str) -> str | None:
        matched = super().matches_brand(text)
        if matched:
            return matched
        if re.search(r"\bE[- ]?NR\b", text.upper()):
            return "Bosch"
        return None

    def fit_model(self, token: str) -> Candidate | None:
        clean_tok = token.strip(".-/: ")
        m = _ENR_PATTERN.match(clean_tok)
        if m:
            return Candidate(
                value=m.group(1).upper(),
                confidence=0.92,
                source="pattern",
                raw_token=token
            )
        return None

    def fit_serial(self, token: str) -> Candidate | None:
        clean_tok = token.strip(".-/: ")
        m = _FD_PATTERN.match(clean_tok)
        if m and "FD" in token.upper():
            val = f"FD{m.group(1)}{m.group(2)}"
            return Candidate(
                value=val,
                confidence=0.90,
                source="pattern",
                raw_token=token
            )
        return None

    def validate_serial(self, raw_serial: str, keyword: str | None = None, **kwargs) -> tuple[str, float, int]:
        clean_tok = raw_serial.strip(".-/: ")
        m = _FD_PATTERN.match(clean_tok)
        if m:
            is_fd = "FD" in raw_serial.upper() or (keyword and "FD" in keyword.upper())
            if is_fd:
                return f"FD{m.group(1)}{m.group(2)}", 0.95, 0
            else:
                return f"{m.group(1)}{m.group(2)}", 0.90, 0
        return clean_tok, 0.85, 0

    def extract_custom_fields(self, rows, barcodes) -> dict:
        text = " ".join(r.text for r in rows)
        m = _ENR_PATTERN.search(text)
        if m:
            return {"e_nr": m.group(1).upper()}
        return {}
