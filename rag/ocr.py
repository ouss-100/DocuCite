from functools import lru_cache
from . import config


class OCRUnavailableError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as e:
        raise OCRUnavailableError(
            "OCR indisponible : installez `rapidocr-onnxruntime` (uv sync)."
        ) from e
    return RapidOCR()


def ocr_page(page) -> str:
    """OCR d'une page PyMuPDF ; retourne le texte reconnu, ligne par ligne."""
    pix = page.get_pixmap(dpi=config.OCR_DPI)
    result, _ = _engine()(pix.tobytes("png"))
    if not result:
        return ""
    items = sorted(result, key=lambda r: (round(r[0][0][1] / 15), r[0][0][0]))
    return "\n".join(r[1] for r in items)
