"""Genera los PDFs operativos del corpus desde sus fuentes HTML.

Uso:
    python utils/corpus_pdf/build_pdfs.py
    python utils/corpus_pdf/build_pdfs.py --check-only
    python utils/corpus_pdf/build_pdfs.py --out-dir C:\\temp\\pdf-test
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = Path(__file__).resolve().parent / "sources"
DEFAULT_OUT_DIR = REPO_ROOT / "corpus"

SOURCES = {
    "envios.html": "politica-de-envios.pdf",
    "cuidados.html": "guia-cuidados-maderas-tapizados.pdf",
    "sustentabilidad.html": "sustentabilidad-materiales.pdf",
}

METADATA = {
    "politica-de-envios.pdf": {
        "author": "Hermanos Jota",
        "subject": "Política de envíos, embalaje y seguro de carga (HJ-LOG-001)",
        "keywords": (
            "envíos, flete propio, expreso, AMBA, CABA, GBA, interior, "
            "embalaje, seguro de carga, plazos, NOA, NEA, Patagonia, Cuyo, Centro"
        ),
        "creator": "Hermanos Jota",
    },
    "guia-cuidados-maderas-tapizados.pdf": {
        "author": "Hermanos Jota",
        "subject": "Cuidados y mantenimiento de maderas y tapizados (HJ-POS-002)",
        "keywords": (
            "cuidados, mantenimiento, maderas, tapizados, pana, lino, chenille, "
            "bouclé, cera, laca poliuretánica, manchas, humedad, sol, garantía"
        ),
        "creator": "Hermanos Jota",
    },
    "sustentabilidad-materiales.pdf": {
        "author": "Hermanos Jota",
        "subject": (
            "Abastecimiento responsable, acabados naturales y programa "
            "Herencia Viva (HJ-SUS-003)"
        ),
        "keywords": (
            "sustentabilidad, FSC, maderas nativas, algarrobo, quebracho, caldén, "
            "guatambú, COV, materiales recuperados, acabados naturales, aceite de "
            "lino, cera de abejas, tintes vegetales, Herencia Viva, recompra, "
            "trazabilidad, economía circular"
        ),
        "creator": "Hermanos Jota",
    },
}

CHECKS = {
    "politica-de-envios.pdf": {
        "pages": (14, 17),
        "terms": [
            "flete propio",
            "expreso",
            "embalaje",
            "seguro",
            "Córdoba",
            "Patagonia",
            "NOA",
            "NEA",
            "Cuyo",
            "Centro",
            "Mesa Comedor Pampa",
            "Araucaria",
        ],
    },
    "guia-cuidados-maderas-tapizados.pdf": {
        "pages": (14, 17),
        "terms": [
            "pana",
            "lino",
            "chenille",
            "bouclé",
            "cera",
            "laca",
            "humedad",
            "sol",
            "mancha",
            "mármol",
            "cuero",
        ],
    },
    "sustentabilidad-materiales.pdf": {
        "pages": (17, 20),
        "terms": [
            "FSC",
            "algarrobo",
            "quebracho",
            "caldén",
            "COV",
            "Herencia Viva",
            "recompra",
            "certificado",
            "30%",
            "guatambú",
            "mármol",
        ],
    },
}

FORBIDDEN = [
    "Contactos",
    "Contacto de posventa",
    "ventas@hermanosjota",
    "WhatsApp",
    "Instagram",
    "+54 11",
    "@hermanosjota_ba",
    "manual de marca",
]


def find_chrome(explicit: str | None = None) -> str:
    candidates = [
        explicit,
        os.environ.get("CHROME_PATH"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        shutil.which("google-chrome"),
        shutil.which("chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise FileNotFoundError(
        "No encontré Chrome/Chromium. Instalalo o pasá --chrome o CHROME_PATH."
    )


def build_pdf(chrome: str, html: Path, output: Path) -> None:
    if not html.is_file():
        raise FileNotFoundError(f"Falta la fuente HTML: {html}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hermanos-jota-pdf-") as profile:
        command = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile}",
            "--virtual-time-budget=5000",
            f"--print-to-pdf={output}",
            html.resolve().as_uri(),
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if output.is_file() and output.stat().st_size > 20_000:
            break
        time.sleep(0.2)
    else:
        raise RuntimeError(
            f"Chrome no generó {output.name}. "
            f"stdout={result.stdout[-400:]!r} stderr={result.stderr[-400:]!r}"
        )


def set_metadata(pdf: Path, metadata: dict[str, str]) -> None:
    doc = pymupdf.open(pdf)
    current = doc.metadata or {}
    current.update(metadata)
    doc.set_metadata(current)
    tmp = pdf.with_suffix(".tmp.pdf")
    doc.save(tmp, garbage=4, deflate=True)
    doc.close()
    tmp.replace(pdf)


def verify_pdf(pdf: Path, spec: dict[str, object]) -> list[str]:
    errors: list[str] = []
    if not pdf.is_file():
        return [f"falta {pdf.name}"]

    doc = pymupdf.open(pdf)
    pages = [page.get_text() for page in doc]
    text = "\n".join(pages)
    normalized = text.lower()

    low, high = spec["pages"]  # type: ignore[misc]
    if not low <= doc.page_count <= high:
        errors.append(f"{pdf.name}: {doc.page_count} páginas, esperado {low}-{high}")

    if min((len(page.strip()) for page in pages), default=0) < 40:
        errors.append(f"{pdf.name}: tiene una página casi vacía")

    for term in spec["terms"]:  # type: ignore[union-attr]
        if term.lower() not in normalized:
            errors.append(f"{pdf.name}: falta el término {term!r}")

    for term in FORBIDDEN:
        if term.lower() in normalized:
            errors.append(f"{pdf.name}: quedó información prohibida {term!r}")

    doc.close()
    return errors


def run_check(out_dir: Path) -> list[str]:
    errors: list[str] = []
    for pdf_name, spec in CHECKS.items():
        errors.extend(verify_pdf(out_dir / pdf_name, spec))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Directorio de salida (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument("--chrome", help="Ruta explícita a chrome.exe")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="No genera PDFs; solo verifica los existentes.",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir.resolve()

    if not args.check_only:
        chrome = find_chrome(args.chrome)
        print(f"Chrome: {chrome}")
        for html_name, pdf_name in SOURCES.items():
            html = SOURCE_DIR / html_name
            output = out_dir / pdf_name
            print(f"Generando {pdf_name}...")
            build_pdf(chrome, html, output)
            set_metadata(output, METADATA[pdf_name])
            print(f"  ok: {output} ({output.stat().st_size} bytes)")

    errors = run_check(out_dir)
    if errors:
        print("\nVerificación fallida:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    print(f"\nVerificación ok: {len(SOURCES)} PDFs en {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
