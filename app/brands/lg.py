"""LG Electronics brand profile."""
import re
from .base import BaseBrandProfile, Candidate

_TO_DIGIT = str.maketrans("OQDIZSBG", "00012586")
_TO_LETTER = str.maketrans("015826", "OISBZG")
_DOTTED = re.compile(r"(?<![A-Z0-9])([A-Z0-9]{5,14}\.[A-Z]{4,8})(?![A-Z0-9])")


def fit_lg(tok: str):
    """Return (corrected_serial, n_fixes) if tok fits the LG pattern after fixing
    at most 2 look-alike characters (O/0, I/1, S/5, B/8...), else None."""
    if len(tok) != 13:
        return None
    out, fixes = [], 0
    for i, ch in enumerate(tok):
        if i < 3 or i >= 7:  # digit positions (0-2: Year/Month, 7-12: Sequence)
            if not ch.isdigit():
                ch = ch.translate(_TO_DIGIT)
                if not ch.isdigit():
                    return None
                fixes += 1
        else:  # letter positions (3-6: Factory/Product Code)
            if not ch.isalpha():
                ch = ch.translate(_TO_LETTER)
                if not ch.isalpha():
                    return None
                fixes += 1
        out.append(ch)
    return ("".join(out), fixes) if fixes <= 2 else None


LG_MODEL_PATTERNS = [
    # Air Conditioners: AS-Q19CNXE, MS-Q18ENXA, JS-Q12APXA, S3-Q18JA3ZA, etc.
    re.compile(r"^(?:AS|MS|JS|KS|LS|TS|BS|PS|US|S3|S4|Q)[A-Z0-9]*-[A-Z0-9]+$"),
    # Washing Machines: FHP1411Z9P, FHP1210Z3O, T80VBMB1Z, T80KMMB3Z, FH0H3NDNL02, THD18SVP, WT-H750, WD-12390TD
    re.compile(r"^(?:FH[P0T]|T[0-9]{2}|TH|WT|WD)[A-Z0-9]{5,12}$"),
    # Refrigerators: GL-T292RPZY, GLT2216XZDS, GLT3416NFDS, GN-B372SLCZ, GC-B247SLUV
    re.compile(r"^G[LNC][-\s]?[A-Z0-9]{6,14}$"),
    # Microwaves: MC2886BRUM, MH2044DB, MS2043DB, MJ2886BWUM
    re.compile(r"^M[CHSJ][0-9]{4}[A-Z0-9]{2,6}$"),
    # Water Purifiers: WW184EPB, WW140NP, WW151NP
    re.compile(r"^WW[0-9]{3}[A-Z0-9]{2,6}$"),
    # TVs & Displays: 65QNED82BXA, 55UR7500PSC, 43LM5600PTC, OLED65C3PSA, 32LM563BPTC
    re.compile(r"^(?:[0-9]{2}[A-Z]{2,6}[0-9]{2,4}[A-Z]{0,4}|OLED[0-9]{2}[A-Z0-9]{3,6})$"),
    # Audio / Soundbars: S65TR, SPT5-W, SH4D, SN4
    re.compile(r"^(?:S[0-9]{2,3}[A-Z]{1,4}|SPT[0-9]-[A-Z])$"),
]


class LgProfile(BaseBrandProfile):
    name = "LG"
    aliases = ["LGE", "L.G.", "LIFE'S GOOD", "LUCKY GOLDSTAR"]

    def fit_serial(self, token: str) -> Candidate | None:
        clean_tok = token.replace("-", "").upper()
        res = fit_lg(clean_tok)
        if not res:
            return None
        corrected, fixes = res
        base_conf = 0.85 if fixes == 0 else 0.70
        return Candidate(
            value=corrected,
            confidence=base_conf,
            source="pattern",
            raw_token=token,
            fixes_count=fixes
        )

    def validate_serial(self, raw_serial: str, keyword: str | None = None, **kwargs) -> tuple[str, float, int]:
        clean_tok = raw_serial.replace("-", "").upper()
        res = fit_lg(clean_tok)
        if res:
            corrected, fixes = res
            conf = 0.95 if fixes == 0 else 0.80
            return corrected, conf, fixes
        return raw_serial, 0.55, 0

    def validate_model(self, raw_model: str, **kwargs) -> tuple[str, float]:
        clean = re.sub(r"\s+(?:PRODUCT|PROD|ITEM)\s+CODE.*$", "", raw_model, flags=re.I)
        clean = re.sub(r"\s+(?:FOR|SEE|HTTP|HTTPS|WWW|PATENT|PATENTS|CAUTION|WARNING)\b.*$", "", clean, flags=re.I).strip(".-/: ")
        # If first token alone fits an LG model pattern (e.g. S65TR or S6STR -> S65TR)
        words = clean.split()
        if words:
            cand = self.fit_model(words[0])
            if cand:
                return cand.value, 1.0
        return clean, 1.0

    def fit_model(self, token: str) -> Candidate | None:
        clean_tok = token.strip(".-/").upper()
        # Direct LG model patterns
        for pat in LG_MODEL_PATTERNS:
            if pat.match(clean_tok):
                return Candidate(
                    value=clean_tok,
                    confidence=0.88,
                    source="pattern"
                )
        # Soundbar S/5 lookalike correction: e.g. S6STR -> S65TR
        m_sb = re.match(r"^S([0-9S]{2,3})([A-Z]{1,4})$", clean_tok)
        if m_sb and "S" in m_sb.group(1):
            fixed_digits = m_sb.group(1).replace("S", "5")
            fixed_sb = f"S{fixed_digits}{m_sb.group(2)}"
            for pat in LG_MODEL_PATTERNS:
                if pat.match(fixed_sb):
                    return Candidate(
                        value=fixed_sb,
                        confidence=0.88,
                        source="pattern"
                    )
        # Fused "Model" prefix like MAS-Q19CNXE -> AS-Q19CNXE
        if clean_tok.startswith("M") and len(clean_tok) > 5:
            stripped = clean_tok[1:].lstrip(".-/: ")
            for pat in LG_MODEL_PATTERNS:
                if pat.match(stripped):
                    return Candidate(
                        value=stripped,
                        confidence=0.85,
                        source="pattern"
                    )
        # Dotted product codes can act as fallback models on LG fridges
        if _DOTTED.match(clean_tok):
            return Candidate(
                value=clean_tok,
                confidence=0.60,
                source="product_code",
                notes=["model taken from product code (no MODEL keyword); verify"]
            )
        return None

    def extract_custom_fields(self, rows, barcodes) -> dict:
        text = " ".join(r.text for r in rows)
        for m in _DOTTED.finditer(text):
            return {"product_code": m.group(1)}
        return {}
