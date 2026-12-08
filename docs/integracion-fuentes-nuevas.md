# Integración de nuevas fuentes al RAG

**Objetivo:** incorporar las nuevas fuentes locales y web, reindexar y dejar la evaluación y la operación listas para probar el RAG.

**Estado global:** 8/8 fases cerradas. Integración completa; brecha de accuracy documentada.

**Regla:** una fase pasa a `Hecho` sólo cuando su criterio de cierre se verifica.

## Estado

| # | Fase | Estado | Alcance | Criterio de cierre |
|---|------|--------|---------|--------------------|
| 1 | Fuentes y configuración | Hecho local | 4 URLs nuevas; 2 Markdown + 3 PDF; PDFs viejos fuera | Archivos y `app/config/config.py` presentes |
| 2 | Ingesta Markdown | Hecho local | Loader UTF-8, despacho `.md`, metadata | Tests pasan y los 2 Markdown quedan listos para indexar |
| 3 | Ingesta web | Hecho | `<main>` con fallback, acordeones de Andreani, esperas | Las 4 URLs aportan contenido útil |
| 4 | Índice y recuperación | Hecho | Rebuild desde cero, verificación de fuentes, commit del índice | 9 fuentes presentes y chunks > 0 |
| 5 | Generación | Hecho | Ajuste mínimo de prompt para fuentes externas | Respuestas correctas sin mezclar marca y organismo |
| 6 | Golden set | Hecho | 30 casos/25/5, fuentes nuevas, OOS revisados | Tests de esquema pasan y cada caso apunta a una fuente existente |
| 7 | Baseline | Hecho | Nueva baseline; la anterior queda como histórico | Reporte comparable generado |
| 8 | Documentación y verificación | Hecho | README, evaluación, comandos, suite completa | Suite verde y operación reproducible |

**Baseline 2026-12-07:** retrieval 100%, accuracy 56%, groundedness 92%, hallucination 4%, abstention 60%; 1 judge error y 6 abstenciones en casos respondibles.

## Diseño

### 1. Fuentes

- Locales: `catalogo.md`, `manual-de-marca.md` y los 3 PDF nuevos.
- Web: botón de arrepentimiento, reclamo ante Defensa del Consumidor, Andreani y Correo Argentino.
- Los PDFs viejos no se recuperan: el índice se reconstruye, no se parchea.
- Sin dependencias nuevas.

### 2. Ingesta local

- Agregar un loader de texto Markdown, lectura UTF-8 y tolerancia a archivos vacíos.
- Despachar `.pdf` y `.md` tanto en directorio como en archivo único, sin duplicar.
- Metadata mínima: `source`, `source_type` (`pdf`/`markdown`), `title`, `page` (`null` para Markdown).
- Tests de carga, filtrado de vacíos y despacho por extensión.

### 3. Ingesta web

- Extraer `<main>` y caer a `body` si no existe, para reducir navegación y footer.
- Expandir los acordeones de Andreani antes de parsear; el resto de las URLs no se toca.
- Mantener la espera actual y aislar la expansión por URL para que un cambio de DOM no rompa todo.
- Metadata: URL exacta, título de página, `source_type=web`.
- Tests de contenido principal, fallback y expansión configurada.

### 4. Índice y recuperación

- Reconstruir `vector_store/huggingface` en una sola pasada; corregir la doble carga del entrypoint de ingesta.
- Mantener `chunk_size=400` y `overlap=200` en esta iteración. Tras el smoke real se subió a `mmr_k=20` y `max_context_length=8000` para incluir respuestas de Andreani.
- Verificar que aparezcan las 9 fuentes y que no queden restos de los PDFs viejos.
- Smoke con una pregunta por tema: catálogo, marca, cuidados, sustentabilidad, envíos, arrepentimiento, reclamo, Andreani y Correo.
- El índice se versiona porque Docker lo copia; no se scrapea en runtime.

### 5. Generación

- Agregar una instrucción mínima: el asistente sigue siendo de Hermanos Jota, pero puede responder sobre arrepentimiento, reclamos y correos usando el contexto y aclarando la fuente.
- Conservar las reglas actuales: sólo contexto, sin inventar, texto plano, tono cordial.
- No cambiar el contrato de la API ni la UI.

### 6. Evaluación

- Golden set v2: 30 casos, 25 respondibles y 5 fuera de alcance.
- Conservar las 16 preguntas de catálogo/marca; sólo cambia `source` a `.md` y `page` a `null`.
- Reasignar los 9 casos web sin aumentar el total: 1 precio, 1 contacto, 1 envío, 1 cuidados, 1 sustentabilidad, 1 arrepentimiento, 1 reclamo, 1 Andreani y 1 Correo.
- Usar categorías existentes salvo `arrepentimiento` y `reclamo`.
- En PDFs, usar `page` sólo si la página se verificó; si no, `null`.
- Reemplazar los 5 OOS por temas realmente ausentes del corpus.
- Generar baseline nueva con Groq/Gemini; conservar `evals/baselines/2026-12-02.json` como histórico.
- Mantener umbrales actuales; no ajustar casos para hacer pasar la métrica.

### 7. Documentación y operación

- Actualizar `README.md`: corpus PDF + Markdown, fuentes web y comando de reindexado.
- Actualizar `docs/evaluacion.md`: fuentes `.md`, URLs nuevas, baseline v2.
- Documentar que el índice se reconstruye localmente y se commitea; CI/Docker no scrapean.
- Commits atómicos por fase: ingesta local, ingesta web, índice, evaluación, prompt, docs.

## Riesgos y decisiones

- Andreani puede cambiar el DOM: la expansión queda configurada por URL y con fallback al contenido visible.
- El scraping web no es determinista ni apto para CI; el índice congelado es la fuente de verdad.
- Los `source` locales son paths absolutos; la evaluación ya los normaliza a basename.
- Los PDFs nuevos solapan con los Markdown en sustentabilidad y cuidados; no se deduplica en esta iteración.
- `manual-de-marca.md` conserva el sitio web histórico de Azure; verificar si sigue vigente, no bloquea la ingesta.
- No se toca retrieval, API ni UI en esta iteración.

## Brechas

- Accuracy 56% (<80%): 6 abstenciones respondibles y 1 error del juez.
- Chunking 400/200 separa nombre de producto y tabla; MiniLM está orientado a inglés.
- El retrieval hit es por fuente: en Markdown, cualquier chunk del archivo cuenta.
- OOS: 2/5 respondieron sin abstenerse; OOS-04 sin respaldo.
- Andreani depende de `main h4`; el scraping no es determinista.
- La API/UI no muestran fuentes ni citas.

## Cierre

Plan ejecutado 8/8. La integración de fuentes está completa; la calidad de respuesta queda por debajo del umbral y se documenta en Brechas.
