"""Multi-brand field extraction from OCR output. Pure Python, no third-party dependencies.

Input : OCR lines (text, score, box) and optional barcode texts.
Output: model, serial, product code, brand, per-field confidence, notes.
"""
import re
from dataclasses import dataclass, field

from .brands import (
    BaseBrandProfile,
    fit_lg,
    is_noise_token,
    NON_CANDIDATE_TOKENS,
    registry,
)
from .brands.generic import UNIVERSAL_MODEL_KEY, UNIVERSAL_SERIAL_KEY

_DOTTED = re.compile(r"(?<![A-Z0-9])([A-Z0-9]{6,14}\.[A-Z]{4,8})(?![A-Z0-9])")


@dataclass
class OcrLine:
    text: str
    score: float
    box: tuple  # (x1, y1, x2, y2)


@dataclass
class Row:
    text: str
    score: float


@dataclass
class ParseResult:
    model: str | None = None
    serial: str | None = None
    product_code: str | None = None
    brand: str | None = None
    model_conf: float = 0.0
    serial_conf: float = 0.0
    notes: list = field(default_factory=list)


_DASH = str.maketrans({"\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2015": "-"})
_MONTH = r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*"
_STAMP = re.compile(rf"\b\d{{1,2}}\s+{_MONTH}\s+\d{{4}}\b.*$")  # camera date overlay


def clean(text: str) -> str:
    t = text.upper().translate(_DASH)
    t = _STAMP.sub("", t)
    return re.sub(r"\s+", " ", t).strip()


def build_rows(lines):
    """Merge OCR boxes that sit on the same horizontal row into one text row.
    This lets 'MODEL No.' + ':' + '65QNED82BXA' (separate boxes) read as one line."""
    items = [(l, (l.box[1] + l.box[3]) / 2, max(l.box[3] - l.box[1], 1))
             for l in lines if clean(l.text)]
    items.sort(key=lambda t: t[1])
    groups = []  # [cy, height, [lines]]
    for l, cy, h in items:
        if groups and abs(cy - groups[-1][0]) < 0.5 * min(h, groups[-1][1]):
            g = groups[-1]
            g[2].append(l)
            g[0] = (g[0] * (len(g[2]) - 1) + cy) / len(g[2])
        else:
            groups.append([cy, h, [l]])
    rows = []
    for _, _, ls in groups:
        ls.sort(key=lambda l: l.box[0])
        rows.append(Row(clean(" ".join(l.text for l in ls)),
                        sum(l.score for l in ls) / len(ls)))
    return rows


# ---------------------------------------------------------------- serial

def find_serial(rows: list[Row], barcodes=(), profile: BaseBrandProfile = None) -> tuple[str | None, float, str | None]:
    if profile is None:
        profile = registry.generic_profile

    found = {}  # value -> [best_conf, hits, brand_inferred]

    def add(value, conf, brand=None):
        if not value or is_noise_token(value):
            return
        e = found.setdefault(value, [0.0, 0, brand])
        e[0] = max(e[0], conf)
        e[1] += 1
        if brand and not e[2]:
            e[2] = brand

    bar_text = " ".join(b.upper() for b in barcodes)

    for i, r in enumerate(rows):
        w = 0.6 + 0.4 * r.score

        # 1) Keyword matches on same row
        for m in UNIVERSAL_SERIAL_KEY.finditer(r.text):
            raw = m.group(1).strip(".:,;/-()[] ")
            words = raw.split()
            clean_words = []
            for word in words:
                w_strip = word.strip(".:,;/-()[] ").upper()
                if w_strip in NON_CANDIDATE_TOKENS or w_strip in {"MODEL", "VOLTAGE", "SERIAL", "POWER", "FREQ"} or word.endswith(":"):
                    break
                clean_words.append(word)
            if not clean_words:
                continue

            # Prioritize first token if it matches LG serial pattern (len=13) or brand profile
            first_clean = clean_words[0].replace("-", "")
            lg_fit = fit_lg(first_clean)
            if lg_fit:
                val, fixes = lg_fit
                conf = (0.95 if fixes == 0 else 0.80) * w
                add(val, conf, brand="LG")
                continue

            first_val, first_mult, first_fixes = profile.validate_serial(clean_words[0], keyword=m.group(0))
            if first_val and len(clean_words[0]) >= 6:
                add(first_val, (0.95 if first_fixes == 0 else 0.80) * first_mult * w, brand=profile.name if profile.name != "Generic" else None)
                continue

            raw = " ".join(clean_words)
            clean_tok = raw.replace("-", "")

            # Check LG specific format first (backward compatibility & lookalike correction)
            lg_fit = fit_lg(clean_tok)
            if lg_fit:
                val, fixes = lg_fit
                conf = (0.95 if fixes == 0 else 0.80) * w
                add(val, conf, brand="LG")
            else:
                # Check brand profile validation
                val, mult, fixes = profile.validate_serial(raw, keyword=m.group(0))
                if val:
                    add(val, (0.95 if fixes == 0 else 0.80) * mult * w, brand=profile.name if profile.name != "Generic" else None)

        # 2) Standalone pattern check (tokens matching brand serial patterns without keyword)
        for tok in re.findall(r"[A-Z0-9\-]+", r.text):
            clean_tok = tok.replace("-", "")
            lg_fit = fit_lg(clean_tok)
            if lg_fit:
                val, fixes = lg_fit
                conf = (0.85 if fixes == 0 else 0.70) * w
                add(val, conf, brand="LG")
            else:
                candidate = profile.fit_serial(tok)
                if candidate:
                    add(candidate.value, candidate.confidence * w, brand=profile.name if profile.name != "Generic" else None)

    # 3) Barcode content
    for tok in re.findall(r"[A-Z0-9\-]+", bar_text):
        clean_tok = tok.replace("-", "")
        lg_fit = fit_lg(clean_tok)
        if lg_fit and lg_fit[1] == 0:
            add(lg_fit[0], 0.97, brand="LG")
        else:
            candidate = profile.fit_serial(tok)
            if candidate and candidate.fixes_count == 0:
                add(candidate.value, 0.97, brand=profile.name if profile.name != "Generic" else None)
            elif len(tok) >= 6 and not is_noise_token(tok):
                for r in rows:
                    if tok in r.text:
                        add(tok, 0.90, brand=None)

    if not found:
        return None, 0.0, None

    best = max(found, key=lambda v: found[v][0] + 0.03 * (found[v][1] - 1))
    conf = found[best][0] + 0.03 * (found[best][1] - 1)
    if best in bar_text:
        conf += 0.08
    return best, min(round(conf, 2), 0.99), found[best][2]


# ----------------------------------------------------------------- model

def _valid_model(tok: str, serial: str | None, profile: BaseBrandProfile) -> str | None:
    tok = re.sub(r"^(?:NO|NUM|NUMBER|CODE)[.:\s-]+", "", tok, flags=re.I)
    tok = tok.strip(".-/: ")
    if tok.endswith(")") and "(" not in tok:
        tok = tok[:-1]

    words = tok.split()
    clean_words = []
    for w in words:
        w_strip = w.strip(".:,;/-()[] ").upper()
        is_header = (
            w.endswith(":") or
            w_strip in NON_CANDIDATE_TOKENS or
            bool(re.match(r"^(?:VOLTAGE|FREQ|POWER|CURRENT|SERIAL|RATED|INPUT|OUTPUT|S/N)\b", w_strip))
        )
        if is_header:
            break
        clean_words.append(w)
    tok = " ".join(clean_words)

    if not 3 <= len(tok) <= 35:
        return None
    # Must have both digits and letters (or fit brand model format)
    has_alpha = any(c.isalpha() for c in tok)
    has_digit = any(c.isdigit() for c in tok)
    if not (has_alpha and has_digit):
        return None
    if is_noise_token(tok):
        return None
    if serial:
        clean_serial = serial.replace("-", "").upper()
        clean_tok = tok.replace("-", "").upper()
        if clean_tok == clean_serial:
            return None
    if fit_lg(tok.replace("-", "")):
        return None
    return tok


def find_model(rows: list[Row], serial: str | None, profile: BaseBrandProfile = None) -> tuple[str | None, float, str | None]:
    if profile is None:
        profile = registry.generic_profile

    # 1) Explicit universal model keyword on same row
    for r in rows:
        w = 0.6 + 0.4 * r.score
        for m in UNIVERSAL_MODEL_KEY.finditer(r.text):
            raw = m.group(1)
            v = _valid_model(raw, serial, profile)
            if v:
                v_clean, mult = profile.validate_model(v)
                if v_clean:
                    return v_clean, round(0.90 * mult * w, 2), "keyword"

    # 2) Fallback for keyword-less stickers (e.g. LG fridge MODEL.SUFFIX style)
    for r in rows:
        w = 0.6 + 0.4 * r.score
        for m in _DOTTED.finditer(r.text):
            v = _valid_model(m.group(1), serial, profile)
            if v:
                return v, round(0.60 * w, 2), "product_code"

    # 3) Brand profile pattern match (e.g. Bosch E-Nr, Sony KD-..., Samsung WW..., LG AS-...)
    for r in rows:
        w = 0.6 + 0.4 * r.score
        for tok in re.findall(r"[A-Z0-9\-/.()]+", r.text):
            candidate = profile.fit_model(tok)
            if candidate and _valid_model(candidate.value, serial, profile):
                return candidate.value, round(candidate.confidence * w, 2), candidate.source

    # 4) If brand profile is generic, check all brand profiles for pattern matches
    if profile.name == "Generic":
        for p in registry.all_profiles():
            for r in rows:
                w = 0.6 + 0.4 * r.score
                for tok in re.findall(r"[A-Z0-9\-/.()]+", r.text):
                    candidate = p.fit_model(tok)
                    if candidate and _valid_model(candidate.value, serial, p):
                        return candidate.value, round(candidate.confidence * w, 2), candidate.source

    return None, 0.0, None


# ----------------------------------------------------------------- brand

def find_brand(rows: list[Row], hint: str | None = None) -> tuple[str | None, BaseBrandProfile]:
    text = " ".join(r.text for r in rows)
    return registry.detect_brand(text, hint=hint)


# ----------------------------------------------------------------- main parse

def parse(lines, barcodes=(), brand_hint: str | None = None) -> ParseResult:
    rows = build_rows(lines)
    res = ParseResult()

    # Early brand identification
    brand_name, profile = find_brand(rows, hint=brand_hint)
    res.brand = brand_name

    # Field extraction informed by brand profile
    serial, res.serial_conf, inferred_brand = find_serial(rows, barcodes, profile)
    res.serial = serial
    if not res.brand and inferred_brand:
        res.brand = inferred_brand
        # Switch to inferred profile if available
        _, profile = registry.detect_brand(inferred_brand)

    model, res.model_conf, src = find_model(rows, res.serial, profile)
    res.model = model

    # Custom brand-specific fields (e.g. product_code, E-Nr)
    custom = profile.extract_custom_fields(rows, barcodes)
    if "product_code" in custom:
        res.product_code = custom["product_code"]

    # Universal dotted product code fallback if not already captured
    if not res.product_code:
        text = " ".join(r.text for r in rows)
        for m in _DOTTED.finditer(text):
            d = m.group(1)
            if d != res.model and _valid_model(d, res.serial, profile):
                res.product_code = d
                break

    if src == "product_code":
        res.notes.append("model taken from product code (no MODEL keyword); verify")
    if not res.model:
        res.notes.append("model not found")
    if not res.serial:
        res.notes.append("serial not found")

    return res
