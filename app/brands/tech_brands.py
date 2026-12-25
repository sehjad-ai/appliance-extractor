"""IT and Personal Computing brands profile (Dell, HP, Lenovo, Apple)."""
import re
from .base import BaseBrandProfile, Candidate

_DELL_SERVICE_TAG = re.compile(r"^[0-9A-Z]{7}$", re.IGNORECASE)
_HP_SERIAL = re.compile(r"^[0-9A-Z]{10}$", re.IGNORECASE)
_LENOVO_SERIAL = re.compile(r"^[0-9A-Z]{8}$", re.IGNORECASE)
_APPLE_SERIAL = re.compile(r"^[0-9A-Z]{10,12}$", re.IGNORECASE)
_APPLE_MODEL = re.compile(r"^A\d{4}$", re.IGNORECASE)


class DellProfile(BaseBrandProfile):
    name = "Dell"
    aliases = ["DELL", "ALIENWARE"]

    def fit_serial(self, token: str) -> Candidate | None:
        clean_tok = token.strip(".-/: ").upper()
        if _DELL_SERVICE_TAG.match(clean_tok) and any(c.isdigit() for c in clean_tok) and any(c.isalpha() for c in clean_tok):
            return Candidate(
                value=clean_tok,
                confidence=0.85,
                source="pattern",
                raw_token=token
            )
        return None


class AppleProfile(BaseBrandProfile):
    name = "Apple"
    aliases = ["APPLE", "APPLE INC"]

    def fit_model(self, token: str) -> Candidate | None:
        clean_tok = token.strip(".-/: ").upper()
        if _APPLE_MODEL.match(clean_tok):
            return Candidate(
                value=clean_tok,
                confidence=0.92,
                source="pattern",
                raw_token=token
            )
        return None

    def fit_serial(self, token: str) -> Candidate | None:
        clean_tok = token.strip(".-/: ").upper()
        if _APPLE_SERIAL.match(clean_tok) and any(c.isdigit() for c in clean_tok) and any(c.isalpha() for c in clean_tok):
            return Candidate(
                value=clean_tok,
                confidence=0.85,
                source="pattern",
                raw_token=token
            )
        return None
