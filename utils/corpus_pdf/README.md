# Generación de PDFs del corpus

Genera los tres PDFs operativos de `corpus/` desde las fuentes HTML de `sources/`.

## Requisitos

- Google Chrome o Chromium instalado.
- `pymupdf` (ya está en `requirements.txt`).
- Ejecutar con el Python del proyecto:

```powershell
.venv\Scripts\python.exe utils\corpus_pdf\build_pdfs.py
```

Si Chrome no está en una ruta estándar:

```powershell
.venv\Scripts\python.exe utils\corpus_pdf\build_pdfs.py --chrome "C:\ruta\chrome.exe"
```

También se puede definir `CHROME_PATH`.

## Verificar sin regenerar

```powershell
.venv\Scripts\python.exe utils\corpus_pdf\build_pdfs.py --check-only
```

La verificación comprueba:

- Cantidad de páginas esperada.
- Términos clave de cada documento.
- Que no queden anexos de contacto ni emails de ventas, WhatsApp o Instagram.
- Que no haya páginas vacías.

## Salida temporal

Para probar sin pisar `corpus/`:

```powershell
.venv\Scripts\python.exe utils\corpus_pdf\build_pdfs.py --out-dir C:\temp\pdf-test
```

## Después de regenerar

El índice FAISS se construye desde los PDFs. Si cambia el texto:

```powershell
.venv\Scripts\python.exe -m app.services.data_service
.venv\Scripts\python.exe -m pytest tests/integration tests/evals -q
```

El contacto vive en `corpus/contacto.md`; no se repite en los anexos de los PDFs.
