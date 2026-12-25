"""Registry of brand profiles and brand detection engine."""
import re
from .base import BaseBrandProfile
from .lg import LgProfile
from .samsung import SamsungProfile
from .sony import SonyProfile
from .bosch import BoschProfile
from .whirlpool import WhirlpoolProfile
from .panasonic import PanasonicProfile
from .daikin import DaikinProfile
from .tech_brands import DellProfile, AppleProfile
from .generic import GenericProfile

# Comprehensive dictionary of consumer electronics and home appliance brands
GLOBAL_BRANDS = [
    # Top Global Appliance & Electronics
    "LG", "SAMSUNG", "SONY", "WHIRLPOOL", "BOSCH", "SIEMENS", "PANASONIC", "DAIKIN",
    # Indian & Regional Appliance Leaders
    "VOLTAS", "GODREJ", "HAIER", "BLUE STAR", "LLOYD", "IFB", "HITACHI", "CARRIER",
    "MITSUBISHI", "MITSUBISHI ELECTRIC", "ELECTROLUX", "TOSHIBA", "SHARP", "PHILIPS",
    "TCL", "HISENSE", "XIAOMI", "MI", "REALME", "ONEPLUS", "KENT", "EUREKA FORBES",
    "BAJAJ", "HAVELLS", "CROMPTON", "USHA", "ORIENT", "SYMPHONY", "KENSTAR", "PRESTIGE",
    # Computing & Tech Brands
    "DELL", "HP", "LENOVO", "APPLE", "ASUS", "ACER", "CANON", "NIKON", "EPSON",
    "DYSON", "MIELE", "GENERAL ELECTRIC", "GE", "MAYTAG", "KITCHENAID"
]

SPECIALIZED_PROFILES: list[BaseBrandProfile] = [
    LgProfile(),
    SamsungProfile(),
    SonyProfile(),
    BoschProfile(),
    WhirlpoolProfile(),
    PanasonicProfile(),
    DaikinProfile(),
    DellProfile(),
    AppleProfile()
]


class BrandRegistry:
    def __init__(self):
        self.specialized_profiles = SPECIALIZED_PROFILES
        self.generic_profile = GenericProfile()

    def all_profiles(self) -> list[BaseBrandProfile]:
        return self.specialized_profiles

    def detect_brand(self, text: str, hint: str | None = None) -> tuple[str | None, BaseBrandProfile]:
        """Detect brand from text or user hint, and return (brand_name, profile)."""
        upper_text = text.upper()

        # 1. User-supplied hint takes precedence if provided
        if hint:
            hint_upper = hint.strip().upper()
            for prof in self.specialized_profiles:
                matched = prof.matches_brand(hint_upper)
                if matched or prof.name.upper() == hint_upper:
                    return matched or prof.name, prof
            for b in GLOBAL_BRANDS:
                if b == hint_upper:
                    return b if len(b) <= 3 else b.title(), self.generic_profile
            return hint.title(), self.generic_profile

        # 2. Check specialized profiles against OCR text
        for prof in self.specialized_profiles:
            matched = prof.matches_brand(upper_text)
            if matched:
                return matched, prof

        # 3. Check global brand catalog against OCR text
        for b in GLOBAL_BRANDS:
            pattern = rf"(?<![A-Z0-9]){re.escape(b)}(?![A-Z0-9])"
            if re.search(pattern, upper_text):
                brand_name = b if len(b) <= 3 else b.title()
                return brand_name, self.generic_profile

        # 4. Unknown / unbranded
        return None, self.generic_profile


registry = BrandRegistry()
