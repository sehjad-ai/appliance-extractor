"""Whirlpool brand profile."""
import re
from .base import BaseBrandProfile, Candidate

_WHIRLPOOL_SERIAL = re.compile(r"^(?:IN|CY|CS|CA|HR|CX|WP)[0-9A-Z]{8,12}$", re.IGNORECASE)


class WhirlpoolProfile(BaseBrandProfile):
    name = "Whirlpool"
    aliases = ["WHIRLPOOL", "WHIRL POOL", "MAYTAG", "KITCHENAID"]

    def fit_serial(self, token: str) -> Candidate | None:
        clean_tok = token.replace("-", "").strip(".-/: ")
        if _WHIRLPOOL_SERIAL.match(clean_tok):
            return Candidate(
                value=clean_tok.upper(),
                confidence=0.88,
                source="pattern",
                raw_token=token
            )
        return None

    def validate_serial(self, raw_serial: str, **kwargs) -> tuple[str, float, int]:
        clean_tok = raw_serial.replace("-", "").strip(".-/: ").upper()
        if _WHIRLPOOL_SERIAL.match(clean_tok):
            return clean_tok, 0.95, 0
        return clean_tok, 0.85, 0
