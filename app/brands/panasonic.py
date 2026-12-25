"""Panasonic brand profile."""
import re
from .base import BaseBrandProfile, Candidate

_PANASONIC_MODEL = re.compile(
    r"^(?:CS|TH|NA|NR|NN|SR|ES|DMR|SC)[-][0-9A-Z]{4,14}$",
    re.IGNORECASE
)
_PANASONIC_SERIAL = re.compile(r"^[0-9A-Z]{10,12}$", re.IGNORECASE)


class PanasonicProfile(BaseBrandProfile):
    name = "Panasonic"
    aliases = ["PANASONIC", "NATIONAL", "SANYO"]

    def fit_model(self, token: str) -> Candidate | None:
        clean_tok = token.strip(".-/: ").upper()
        if _PANASONIC_MODEL.match(clean_tok):
            return Candidate(
                value=clean_tok,
                confidence=0.88,
                source="pattern",
                raw_token=token
            )
        return None

    def fit_serial(self, token: str) -> Candidate | None:
        clean_tok = token.replace("-", "").strip(".-/: ").upper()
        if _PANASONIC_SERIAL.match(clean_tok) and any(c.isdigit() for c in clean_tok):
            return Candidate(
                value=clean_tok,
                confidence=0.80,
                source="pattern",
                raw_token=token
            )
        return None
