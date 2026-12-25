"""Daikin brand profile."""
import re
from .base import BaseBrandProfile, Candidate

_DAIKIN_MODEL = re.compile(
    r"^(?:FTKM|FTKF|ATKL|FTHT|FHK|RXM|RKM|FCQ|FXF|FTX)[0-9A-Z]{3,10}$",
    re.IGNORECASE
)
_DAIKIN_SERIAL = re.compile(r"^[A-Z0-9]\d{6,8}$", re.IGNORECASE)


class DaikinProfile(BaseBrandProfile):
    name = "Daikin"
    aliases = ["DAIKIN", "DAIKIN INDUSTRIES"]

    def fit_model(self, token: str) -> Candidate | None:
        clean_tok = token.strip(".-/: ").upper()
        if _DAIKIN_MODEL.match(clean_tok):
            return Candidate(
                value=clean_tok,
                confidence=0.88,
                source="pattern",
                raw_token=token
            )
        return None

    def fit_serial(self, token: str) -> Candidate | None:
        clean_tok = token.replace("-", "").strip(".-/: ").upper()
        if _DAIKIN_SERIAL.match(clean_tok):
            return Candidate(
                value=clean_tok,
                confidence=0.85,
                source="pattern",
                raw_token=token
            )
        return None
