"""Comprehensive unit test suite for multi-brand electronics and appliance extraction."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.parser import OcrLine, parse


def mk(rows, score=0.95):
    """rows: list of rows, each row a list of text boxes (left to right)."""
    lines = []
    for ri, row in enumerate(rows):
        for ci, text in enumerate(row):
            x = ci * 300
            lines.append(OcrLine(text, score, (x, ri * 40, x + 280, ri * 40 + 30)))
    return lines


class MultiBrandTests(unittest.TestCase):
    def check(self, rows, model, serial, brand=None, **kw):
        r = parse(mk(rows, **kw))
        self.assertEqual(r.model, model)
        self.assertEqual(r.serial, serial)
        if brand:
            self.assertEqual(r.brand, brand)
        return r

    # ---------------- Samsung Tests ----------------
    def test_samsung_washing_machine_sn_fused(self):
        r = self.check([
            ["SAMSUNG", "WASHING MACHINE"],
            ["MODEL : WA62M4100HY 01"],
            ["WA62M4100HY/TL", "S/N03XF5PBM803034F"],
            ["MADE IN INDIA"]
        ], "WA62M4100HY 01", "03XF5PBM803034F", brand="Samsung")
        self.assertGreaterEqual(r.model_conf, 0.75)
        self.assertGreaterEqual(r.serial_conf, 0.75)

    def test_samsung_washing_machine_fused_model_no(self):
        r = self.check([
            ["WASHING MACHINE", "SAMSUNG"],
            ["MODELNO.WA13F5S4"],
            ["SERIAL NO.P9JK5DBF400365E"]
        ], "WA13F5S4", "P9JK5DBF400365E", brand="Samsung")
        self.assertGreaterEqual(r.model_conf, 0.75)
        self.assertGreaterEqual(r.serial_conf, 0.75)

    def test_samsung_washing_machine(self):
        r = self.check([
            ["SAMSUNG", "FULLY AUTOMATIC WASHING MACHINE"],
            ["MODEL : WW80T504DAX/TL", "VOLTAGE: 230V~, 50Hz"],
            ["SERIAL NO. : 0B4Y3NMX100123W"]
        ], "WW80T504DAX/TL", "0B4Y3NMX100123W", brand="Samsung")
        self.assertGreaterEqual(r.model_conf, 0.75)
        self.assertGreaterEqual(r.serial_conf, 0.75)

    def test_samsung_refrigerator(self):
        self.check([
            ["SAMSUNG", "FROST FREE REFRIGERATOR"],
            ["MODEL CODE : RT28T3722S8/HL"],
            ["S/N : B3QW4567890123"],
            ["MADE IN INDIA"]
        ], "RT28T3722S8/HL", "B3QW4567890123", brand="Samsung")

    def test_samsung_tv(self):
        self.check([
            ["SAMSUNG ELECTRONICS"],
            ["MODEL : QA65QN90AAKLXL"],
            ["TYPE NO. : QA65QN90A"],
            ["S/N : 08X13PNA700142A"]
        ], "QA65QN90AAKLXL", "08X13PNA700142A", brand="Samsung")

    # ---------------- Sony Tests ----------------
    def test_sony_bravia_tv(self):
        r = self.check([
            ["SONY", "TELEVISION RECEIVER"],
            ["MODEL NO. : KD-55X80K"],
            ["SER. NO. : 5001234"],
            ["220-240 V ~ 50/60 Hz 165 W"]
        ], "KD-55X80K", "5001234", brand="Sony")
        self.assertEqual(r.brand, "Sony")

    def test_sony_soundbar(self):
        self.check([
            ["SONY", "ACTIVE SUBWOOFER"],
            ["MODEL NO. : SA-WS20R"],
            ["SERIAL NO. : 6002345"]
        ], "SA-WS20R", "6002345", brand="Sony")

    # ---------------- Bosch / Siemens Tests ----------------
    def test_bosch_washer_enr(self):
        r = self.check([
            ["Robert Bosch Hausgerate GmbH"],
            ["E-Nr: WAJ2426AIN/01"],
            ["FD : 0103 001234"],
            ["BOSCH"]
        ], "WAJ2426AIN/01", "FD0103001234", brand="Bosch")
        self.assertEqual(r.brand, "Bosch")

    def test_siemens_dishwasher(self):
        self.check([
            ["SIEMENS", "DISHWASHER"],
            ["E-Nr. : SN26L800IN/01"],
            ["S/N : 0103001234"]
        ], "SN26L800IN/01", "0103001234", brand="Siemens")

    # ---------------- Whirlpool Tests ----------------
    def test_whirlpool_refrigerator(self):
        self.check([
            ["WHIRLPOOL OF INDIA LTD"],
            ["MODEL : IF INV CNV 278"],
            ["SERIAL NO : IN2204123456"]
        ], "IF INV CNV 278", "IN2204123456", brand="Whirlpool")

    # ---------------- Panasonic Tests ----------------
    def test_panasonic_ac(self):
        self.check([
            ["PANASONIC", "ROOM AIR CONDITIONER"],
            ["MODEL NO. : CS-EU18YKY-3"],
            ["S.NO. : 12AB345678"],
            ["REFRIGERANT : R32"]
        ], "CS-EU18YKY-3", "12AB345678", brand="Panasonic")

    # ---------------- Daikin Tests ----------------
    def test_daikin_inverter_ac(self):
        self.check([
            ["DAIKIN", "AIR CONDITIONER"],
            ["TOTAL MODEL : FTKM50U"],
            ["SER. NO. : E0123456"]
        ], "FTKM50U", "E0123456", brand="Daikin")

    # ---------------- Voltas Tests ----------------
    def test_voltas_ac(self):
        self.check([
            ["VOLTAS LIMITED"],
            ["MODEL NAME : 183V VECTRA PRISM"],
            ["SR. NO. : 2210045678"]
        ], "183V VECTRA PRISM", "2210045678", brand="Voltas")

    # ---------------- Computing / Dell Tests ----------------
    def test_dell_laptop_service_tag(self):
        r = self.check([
            ["DELL INC.", "LAPTOP COMPUTER"],
            ["MODEL : INSPIRON 15 3520"],
            ["SERVICE TAG (S/N) : 7X2K9M1"]
        ], "INSPIRON 15 3520", "7X2K9M1", brand="Dell")
        self.assertEqual(r.brand, "Dell")

    # ---------------- Generic / Unbranded Electronics Tests ----------------
    def test_generic_unknown_brand(self):
        r = self.check([
            ["SMART ELECTRONICS"],
            ["MODEL NO. : SE-8800PRO"],
            ["SERIAL NO. : SN9988776655"]
        ], "SE-8800PRO", "SN9988776655")
        self.assertIsNone(r.brand)  # Unknown brand returned as None

    # ---------------- Brand Hint Override Test ----------------
    def test_brand_hint_override(self):
        lines = mk([
            ["AIR CONDITIONER"],
            ["MODEL : AR18BY5YAWZ"],
            ["SERIAL : 0B4Y3NMX999999"]
        ])
        r = parse(lines, brand_hint="Samsung")
        self.assertEqual(r.brand, "Samsung")
        self.assertEqual(r.model, "AR18BY5YAWZ")
        self.assertEqual(r.serial, "0B4Y3NMX999999")

    # ---------------- Profile Contract Compatibility Test ----------------
    def test_all_brand_profiles_signatures(self):
        from app.brands.registry import registry
        for profile in registry.specialized_profiles + [registry.generic_profile]:
            # Must accept keyword and arbitrary kwargs
            val, conf, fixes = profile.validate_serial("SN12345678", keyword="SERIAL NO.", some_future_arg="val")
            self.assertIsInstance(val, str)
            self.assertIsInstance(conf, float)
            self.assertIsInstance(fixes, int)

            m_val, m_conf = profile.validate_model("MD12345", some_future_arg="val")
            self.assertIsInstance(m_val, str)
            self.assertIsInstance(m_conf, float)

    def test_lg_label_with_keyword_nonstandard_serial(self):
        # When an LG label has a serial keyword that doesn't fit the 13-char formula
        lines = mk([
            ["LG ELECTRONICS"],
            ["MODEL : GL-T292RPZY"],
            ["SERIAL NO. : 123456789ABCDEF"]
        ])
        r = parse(lines)
        self.assertEqual(r.brand, "LG")
        self.assertEqual(r.model, "GL-T292RPZY")
        self.assertEqual(r.serial, "123456789ABCDEF")

    def test_lg_soundbar_s6str_lookalike(self):
        lines = mk([
            ["LG ELECTRONICS INC.", "WIRELESS SOUNDBAR"],
            ["MODEL NO: S6STR FOR DTS PATENTS.SEE HTTP"],
            ["607TNFA003139 MFG DATE : 03/07/2026"]
        ])
        r = parse(lines)
        self.assertEqual(r.brand, "LG")
        self.assertEqual(r.model, "S65TR")
        self.assertEqual(r.serial, "607TNFA003139")


if __name__ == "__main__":
    unittest.main(verbosity=2)
