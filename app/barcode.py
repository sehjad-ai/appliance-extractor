"""Optional barcode decoding (zxing-cpp). Returns [] if the library is missing."""
try:
    import zxingcpp
except ImportError:  # pragma: no cover
    zxingcpp = None


def read_barcodes(img) -> list:
    if zxingcpp is None:
        return []
    try:
        return [r.text for r in zxingcpp.read_barcodes(img) if r.text]
    except Exception:
        return []
