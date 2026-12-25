"""Base classes and data models for multi-brand electronics extraction."""
import re
from dataclasses import dataclass, field


@dataclass
class Candidate:
    value: str
    confidence: float
    source: str = "keyword"  # "keyword", "pattern", "barcode", "product_code", "spatial"
    raw_token: str | None = None
    fixes_count: int = 0
    notes: list[str] = field(default_factory=list)


# Common noise words to filter out from models and serials
NON_CANDIDATE_TOKENS = {
    "MADE", "IN", "INDIA", "CHINA", "KOREA", "THAILAND", "VIETNAM", "JAPAN", "MALAYSIA",
    "VOLTAGE", "FREQUENCY", "INPUT", "OUTPUT", "WATT", "WATTS", "HERTZ",
    "REFRIGERANT", "CURRENT", "PRESSURE", "WEIGHT", "NET", "GROSS", "PHASE",
    "CAUTION", "WARNING", "DANGER", "RATED", "POWER", "TOTAL", "STANDARD",
    "DOMESTIC", "COMMERCIAL", "CAPACITY", "VOLUME", "COOLING", "HEATING",
    "WARRANTY", "SERVICE", "CUSTOMER", "CARE", "TOLL", "FREE", "NUMBER",
    "ORIGIN", "COUNTRY", "MONTH", "YEAR", "DATE", "MANUFACTURE", "MFG",
    "APPLIANCE", "ELECTRONICS", "CORPORATION", "LIMITED", "PRIVATE", "LTD", "PVT",
    "CLASS", "TYPE", "IPX4", "IPX1", "IP20", "IP21", "R32", "R410A", "R134A", "R600A",
    "220V", "230V", "240V", "110V", "120V", "50HZ", "60HZ", "10A", "16A", "1500W", "2000W",
    "FOR", "SEE", "HTTP", "HTTPS", "WWW", "PATENT", "PATENTS", "DTS", "DOLBY", "LICENSING", "LICENSE"
}

_SPEC_PATTERN = re.compile(
    r"^(?:\d+(?:\.\d+)?\s*(?:V|W|KW|HZ|A|MA|KPA|MPA|G|KG|L|LTR|BTU|PPM|RPM|DB)\b|"
    r"\d{2,3}\s*-\s*\d{2,3}\s*V|"
    r"\d{1,2}\s*PHASE|"
    r"IP[X0-9]{2})$",
    re.IGNORECASE
)


def is_noise_token(tok: str) -> bool:
    """Returns True if the entire token is a technical specification or generic sticker text."""
    clean_tok = tok.strip(".:,;/-()[] ")
    if not clean_tok or len(clean_tok) < 3:
        return True
    words = clean_tok.split()
    if len(words) == 1:
        if clean_tok.upper() in NON_CANDIDATE_TOKENS:
            return True
        if _SPEC_PATTERN.match(clean_tok):
            return True
    else:
        if all(w.upper() in NON_CANDIDATE_TOKENS for w in words):
            return True
    return False


class BaseBrandProfile:
    """Abstract base class for brand-specific extraction logic."""
    name: str = "Generic"
    aliases: list[str] = []

    def matches_brand(self, text: str) -> str | None:
        """Check if brand name or alias exists in the OCR text. Returns formatted brand name if matched."""
        for alias in [self.name] + self.aliases:
            pattern = rf"(?<![A-Z0-9]){re.escape(alias.upper())}(?![A-Z0-9])"
            if re.search(pattern, text.upper()):
                return alias if len(alias) <= 3 else alias.title()
        return None

    def fit_serial(self, token: str) -> Candidate | None:
        """Evaluate whether a standalone token matches this brand's serial format."""
        return None

    def fit_model(self, token: str) -> Candidate | None:
        """Evaluate whether a standalone token matches this brand's model format."""
        return None

    def validate_serial(self, raw_serial: str, keyword: str | None = None, **kwargs) -> tuple[str, float, int]:
        """Validate and optionally correct lookalike characters in a serial number.
        Returns: (corrected_serial, confidence_multiplier, n_fixes)
        """
        return raw_serial, 1.0, 0

    def validate_model(self, raw_model: str, **kwargs) -> tuple[str, float]:
        """Validate and clean a model candidate. Returns: (cleaned_model, confidence_multiplier)"""
        return raw_model.strip(".-/:"), 1.0

    def extract_custom_fields(self, rows, barcodes) -> dict:
        """Extract brand-specific fields (e.g. product_code for LG, FD for Bosch)."""
        return {}
