"""Universal / Generic electronics and appliance profile."""
import re
from .base import BaseBrandProfile, is_noise_token

# Universal regex for Serial keywords on appliance and electronics labels
UNIVERSAL_SERIAL_KEY = re.compile(
    r"(?<![A-Z0-9])(?:"
    r"S\s*[./]?\s*NO(?![A-Z])|"
    r"S\s*/\s*N(?![A-Z])|"
    r"SERIAL\s*[./-]?\s*(?:NO|NUMBER)(?![A-Z])|"
    r"SERIALNO(?![A-Z])|"
    r"SERIAL(?![A-Z])|"
    r"SER\s*[./-]?\s*NO(?![A-Z])|"
    r"SERNO(?![A-Z])|"
    r"SR\s*[./]?\s*NO(?![A-Z])|"
    r"SL\s*[./]?\s*NO(?![A-Z])|"
    r"S\.N\.|"
    r"SERVICE\s*TAG(?:\s*\(S/N\))?|"
    r"SERVICE\s*(?:NO|NUMBER)(?![A-Z])|"
    r"PROD\s*[./]?\s*NO(?![A-Z])|"
    r"MFG\s*[./]?\s*NO(?![A-Z])|"
    r"FABRICATION\s*NO(?![A-Z])|"
    r"BARCODE\s*(?:NO|NUMBER)?(?![A-Z])|"
    r"FD(?![A-Z])"
    r")[\s.:\-/]*([A-Z0-9][A-Z0-9\-/._\s]{3,25})",
    re.IGNORECASE
)

# Universal regex for Model keywords
UNIVERSAL_MODEL_KEY = re.compile(
    r"(?<![A-Z0-9])(?:"
    r"MODEL\s*[./-]?\s*(?:NO|NUMBER|NAME|CODE)(?![A-Z])|"
    r"MODELNO(?![A-Z])|"
    r"MODEL(?![A-Z])|"
    r"MODELL(?![A-Z])|"
    r"MODELE(?![A-Z])|"
    r"MODE(?![A-Z])|"
    r"MOD\s*[./-]?\s*(?:NO|NUMBER)(?![A-Z])|"
    r"MODNO(?![A-Z])|"
    r"MOD(?![A-Z])|"
    r"MDL\s*[./-]?\s*(?:NO|NUMBER)(?![A-Z])|"
    r"MDLNO(?![A-Z])|"
    r"MDL(?![A-Z])|"
    r"TYPE(?![A-Z])|"
    r"M/C(?![A-Z])|"
    r"M/N(?![A-Z])|"
    r"UNIT\s*MODEL(?![A-Z])|"
    r"SET\s*MODEL(?![A-Z])|"
    r"INDOOR\s*UNIT(?![A-Z])|"
    r"OUTDOOR\s*UNIT(?![A-Z])|"
    r"ITEM\s*NO(?![A-Z])|"
    r"CAT(?:ALOG)?\s*NO(?![A-Z])|"
    r"E[- ]?NR\.?|"
    r"(?:MODEL|MODE|MDL)(?=[A-Z][A-Z0-9\-_]*)"
    r")[\s.:\-/]*([A-Z0-9][A-Z0-9\-/.()_]*(?:\s+[A-Z0-9\-/.()_]+){0,4})",
    re.IGNORECASE
)


class GenericProfile(BaseBrandProfile):
    name = "Generic"
    aliases = []

    def validate_serial(self, raw_serial: str, **kwargs) -> tuple[str, float, int]:
        clean_tok = re.sub(r"^(?:NO|NUM|NUMBER)[.:\s-]+", "", raw_serial, flags=re.I)
        clean_tok = clean_tok.strip(".:,;/-()[] ")
        if is_noise_token(clean_tok):
            return "", 0.0, 0
        return clean_tok, 0.70, 0

    def validate_model(self, raw_model: str, **kwargs) -> tuple[str, float]:
        clean_tok = re.sub(r"^(?:NO|NUM|NUMBER|CODE)[.:\s-]+", "", raw_model, flags=re.I)
        clean_tok = clean_tok.strip(".:,;/-()[] ")
        if clean_tok.endswith(")") and "(" not in clean_tok:
            clean_tok = clean_tok[:-1]
        if is_noise_token(clean_tok):
            return "", 0.0
        return clean_tok, 1.0
