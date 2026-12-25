import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.parser import OcrLine, fit_lg, parse  # noqa: E402


def mk(rows, score=0.95):
    """rows: list of rows, each row a list of text boxes (left to right)."""
    lines = []
    for ri, row in enumerate(rows):
        for ci, text in enumerate(row):
            x = ci * 300
            lines.append(OcrLine(text, score, (x, ri * 40, x + 280, ri * 40 + 30)))
    return lines


class SampleLabels(unittest.TestCase):
    def check(self, rows, model, serial, **kw):
        r = parse(mk(rows, **kw))
        self.assertEqual(r.model, model)
        self.assertEqual(r.serial, serial)
        return r

    def test_1_ac(self):
        r = self.check([["LG", "Split Room Air-Conditioner"],
                        ["Model", "AS\u2014Q19CNXE"],
                        ["Suffix", "AMLG(II)"],
                        ["Cooling Capacity", "5000 W"],
                        ["S.No :601PAZQ242981"]],
                       "AS-Q19CNXE", "601PAZQ242981")
        self.assertEqual(r.brand, "LG")

    def test_2_washer(self):
        self.check([["LG", "FULLY AUTOMATIC WASHING MACHINE"],
                    ["MODEL:FHP1210Z3O", "VOLTAGE/FREQ :230 V~, 50 Hz"],
                    ["S.No. :607PFVC066743"],
                    ["88862607066743NBQEIL", "6H2F06E8"]],
                   "FHP1210Z3O", "607PFVC066743")

    def test_3_fridge_no_keyword(self):
        r = self.check([["GLT2216XZDS.ADSZEBN"], ["S.No:607NRUJ204158"]],
                       "GLT2216XZDS.ADSZEBN", "607NRUJ204158")
        self.assertIn("verify", " ".join(r.notes))  # flagged as lower trust

    def test_4_washer_dark(self):
        r = self.check([["MODEL:", "T80KMMB3Z"],
                        ["PRODUCT CODE", "T80K5TDDL2.ABMQEIL"],
                        ["S/No.: 609NWFG509771"]],
                       "T80KMMB3Z", "609NWFG509771", score=0.8)
        self.assertEqual(r.product_code, "T80K5TDDL2.ABMQEIL")

    def test_5_soundbar_serial_without_keyword(self):
        self.check([["LG", "Wireless Soundbar"],
                    ["MODEL NO.: S65TR"],
                    ["607TNFA003139", "MFG Date : 03/07/2026"],
                    ["13 October 2026 7:48 pm"]],
                   "S65TR", "607TNFA003139")

    def test_6_subwoofer_no_serial(self):
        r = parse(mk([["LG", "WIRELESS ACTIVE SUBWOOFER"],
                      ["MODEL NO.: SPT5-W"],
                      ["TL101142262700825", "07 / 2026"],
                      ["P/N: COV37814142"],
                      ["13 October 2026 7:48 pm"]]))
        self.assertEqual(r.model, "SPT5-W")
        self.assertIsNone(r.serial)            # must NOT guess
        self.assertIn("serial not found", r.notes)

    def test_7_tv_table_layout(self):
        r = self.check([["MODEL No.", ":", "65QNED82BXA"],
                        ["PRODUCT CODE", ":", "65QNED82BXA.DTRDLJL"],
                        ["POWER", ":", "AC 100-240 V~ 50/60 Hz 215 W"],
                        ["SERIAL No", ":", "609PLMP475995"],
                        ["13 October 2026 7:28 pm"]],
                       "65QNED82BXA", "609PLMP475995")
        self.assertEqual(r.product_code, "65QNED82BXA.DTRDLJL")

    def test_8_fridge_tilted(self):
        self.check([["GLT3416NFDS.ADSZEBN"], ["S.No:601NRDB392050"]],
                   "GLT3416NFDS.ADSZEBN", "601NRDB392050")


class OcrErrorHandling(unittest.TestCase):
    def test_lookalike_correction(self):
        # O read instead of 0 in two places
        self.assertEqual(fit_lg("6O7PFVCO66743"), ("607PFVC066743", 2))

    def test_too_many_errors_rejected(self):
        self.assertIsNone(fit_lg("OOOPFVCO66743"))

    def test_corrected_serial_has_lower_confidence(self):
        clean = parse(mk([["S.No:607PFVC066743"]]))
        noisy = parse(mk([["S.No:6O7PFVCO66743"]]))
        self.assertEqual(noisy.serial, "607PFVC066743")
        self.assertLess(noisy.serial_conf, clean.serial_conf)

    def test_barcode_agreement_raises_confidence(self):
        base = parse(mk([["S.No:607PFVC066743"]]))
        with_bar = parse(mk([["S.No:607PFVC066743"]]), barcodes=["607PFVC066743"])
        self.assertGreater(with_bar.serial_conf, base.serial_conf)

    def test_empty_input(self):
        r = parse([])
        self.assertIsNone(r.model)
        self.assertIsNone(r.serial)


if __name__ == "__main__":
    unittest.main(verbosity=2)
