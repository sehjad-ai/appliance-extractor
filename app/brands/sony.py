"""Sony Corporation brand profile."""
import re
from .base import BaseBrandProfile, Candidate

_SONY_SERIAL_7 = re.compile(r"^\d{7}$")
_SONY_SERIAL_6_8 = re.compile(r"^\d{6,8}$")

_SONY_MODEL_PREFIX = re.compile(
    r"^(?:KD|XR|KDL|XBR|FW|WH|WF|MDR|WI|HT|SRS|SA|ILCE|DSC|ZV|CFI|CUH|STR|BDV)[-][0-9A-Z]{3,12}$",
    re.IGNORECASE
)


class SonyProfile(BaseBrandProfile):
    name = "Sony"
    aliases = ["SONY", "BRAVIA", "PLAYSTATION"]

    def fit_serial(self, token: str) -> Candidate | None:
        clean_tok = token.strip(".-/:")
        if _SONY_SERIAL_7.match(clean_tok):
            return Candidate(
                value=clean_tok,
                confidence=0.85,
                source="pattern",
                raw_token=token
            )
        return None

    def validate_serial(self, raw_serial: str, **kwargs) -> tuple[str, float, int]:
        clean_tok = raw_serial.strip(".-/:")
        if _SONY_SERIAL_7.match(clean_tok):
            return clean_tok, 0.95, 0
        if _SONY_SERIAL_6_8.match(clean_tok):
            return clean_tok, 0.90, 0
        return clean_tok, 0.80, 0

    def fit_model(self, token: str) -> Candidate | None:
        clean_tok = token.strip(".-/:").upper()
        if _SONY_MODEL_PREFIX.match(clean_tok):
            return Candidate(
                value=clean_tok,
                confidence=0.88,
                source="pattern",
                raw_token=token
            )
        return None
