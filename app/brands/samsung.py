"""Samsung Electronics brand profile."""
import re
from .base import BaseBrandProfile, Candidate

_SAMSUNG_SERIAL_14_15 = re.compile(r"^[0-9A-Z]{14,15}$")
_SAMSUNG_SERIAL_11 = re.compile(r"^[0-9A-Z]{11}$")

# Samsung model prefixes across categories
_SAMSUNG_MODEL_PREFIX = re.compile(
    r"^(?:WW|WA|WD|RT|RF|RS|RR|QA|UA|UE|QN|QE|AR|MC|MS|MG|SM|DV|NZ|NQ|AX|VR)[0-9A-Z]{4,16}(?:/[A-Z0-9]+)?$",
    re.IGNORECASE
)


class SamsungProfile(BaseBrandProfile):
    name = "Samsung"
    aliases = ["SAMSUNG", "SAMSVNG"]

    def fit_serial(self, token: str) -> Candidate | None:
        clean_tok = token.replace("-", "").upper()
        # Do not treat Samsung model numbers (e.g. WA62M4100HY) as serials
        if _SAMSUNG_MODEL_PREFIX.match(clean_tok):
            return None
        if _SAMSUNG_SERIAL_14_15.match(clean_tok):
            has_digit = any(c.isdigit() for c in clean_tok)
            has_letter = any(c.isalpha() for c in clean_tok)
            if has_digit and has_letter:
                return Candidate(
                    value=clean_tok,
                    confidence=0.88,
                    source="pattern",
                    raw_token=token
                )
        elif _SAMSUNG_SERIAL_11.match(clean_tok):
            has_digit = any(c.isdigit() for c in clean_tok)
            has_letter = any(c.isalpha() for c in clean_tok)
            if has_digit and has_letter:
                return Candidate(
                    value=clean_tok,
                    confidence=0.80,
                    source="pattern",
                    raw_token=token
                )
        return None

    def validate_serial(self, raw_serial: str, **kwargs) -> tuple[str, float, int]:
        clean_tok = re.sub(r"^(?:NO|NUM|NUMBER)[.:\s-]+", "", raw_serial, flags=re.I)
        clean_tok = clean_tok.replace("-", "").upper()
        if _SAMSUNG_SERIAL_14_15.match(clean_tok) or _SAMSUNG_SERIAL_11.match(clean_tok):
            return clean_tok, 0.95, 0
        return clean_tok, 0.85, 0

    def validate_model(self, raw_model: str, **kwargs) -> tuple[str, float]:
        clean = re.sub(r"^(?:NO|NUM|NUMBER|CODE)[.:\s-]+", "", raw_model, flags=re.I)
        clean = clean.strip(".-/: ")
        if _SAMSUNG_MODEL_PREFIX.match(clean):
            return clean, 1.0
        return clean, 0.90

    def extract_custom_fields(self, rows, barcodes) -> dict:
        for r in rows:
            for tok in r.text.split():
                clean = tok.strip(".:,;()[] ")
                if "/" in clean and _SAMSUNG_MODEL_PREFIX.match(clean):
                    return {"product_code": clean}
        return {}

    def fit_model(self, token: str) -> Candidate | None:
        clean_tok = token.strip(".-/:").upper()
        if _SAMSUNG_MODEL_PREFIX.match(clean_tok):
            return Candidate(
                value=clean_tok,
                confidence=0.85,
                source="pattern",
                raw_token=token
            )
        return None
