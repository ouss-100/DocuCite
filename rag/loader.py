
import re
import unicodedata
from pathlib import Path
import pymupdf  
from . import config, ocr

SUPPORTED = {".pdf", ".txt", ".md"}


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)           
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(?=[a-zà-ÿ])", "", text)         
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)               
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)         
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def load_pdf(path: Path) -> list[dict]:
    pages = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = clean_text(page.get_text("text"))
            if len(text) < config.MIN_PAGE_CHARS and config.OCR_ENABLED:
                try:
                    text = clean_text(ocr.ocr_page(page))
                except ocr.OCRUnavailableError as e:
                    print(f"[OCR] {path.name} p.{i} ignorée : {e}")
            if len(text) >= config.MIN_PAGE_CHARS:
                pages.append({"text": text, "source": path.name, "page": i})
    return pages


def load_text_file(path: Path) -> list[dict]:
    text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
    return [{"text": text, "source": path.name, "page": 1}] if text else []


def load_corpus(corpus_dir: Path = config.CORPUS_DIR) -> list[dict]:
    files = sorted(p for p in Path(corpus_dir).glob("*") if p.suffix.lower() in SUPPORTED)
    if not files:
        raise FileNotFoundError(
            f"Aucun document dans {corpus_dir}. Lancez `python download_corpus.py` "
            "ou déposez vos PDF dans le dossier corpus/."
        )
    pages: list[dict] = []
    for f in files:
        pages.extend(load_pdf(f) if f.suffix.lower() == ".pdf" else load_text_file(f))
    return pages
