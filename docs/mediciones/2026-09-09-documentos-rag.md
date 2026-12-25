# Spike: documentos — extracción de PDF, troceado, barrido y cómo lo hacen los demás

**Fecha:** 2026-09-09. **Máquina:** la de desarrollo (Ryzen 5 9600X, RX 9060 XT, Windows 11 26200),
Ollama 0.33.3, Python 3.12.10 de python.org, SQLite 3.49.1. Librerías medidas: `pypdf` 6.18.0,
`pdfminer.six` 20260107, `pymupdf` 1.28.2, todas en un venv **temporal** (el del proyecto no se ha
tocado). **Guiones:** `generar_pdfs.py`, `pdf_tounicode.py`, `medir_pdf.py`, `corpus.py`,
`troceado.py`, `medir_troceado.py`, `medir_barrido.py`, `medir_presupuesto.py` y
`medir_inyeccion.py`, temporales y fuera del repositorio. El corpus sintético (6 documentos, 42
preguntas) es reproducible desde `corpus.py` con su semilla.

## 1. Lo que se quería saber

1. Con qué librería se saca el texto de un PDF, a qué precio y con qué licencia, y cómo se detecta
   un PDF sin capa de texto.
2. Qué tamaño de trozo, qué solape y qué estrategia de corte recuperan mejor con `bge-m3` y la
   fusión de la memoria, y qué cuesta cada configuración en trozos y en tiempo de vectorizado.
3. Qué firma de cambio usar para el barrido incremental de una carpeta grande.
4. Cuánto contexto del modelo local se come un bloque de documentos, sumado a lo que la memoria ya mete.
5. Si el marcado de MCP basta contra una instrucción escondida dentro de un documento (medición
   rápida: aquí no se diseña ninguna defensa).

## 2. Extracción de PDF

Seis PDF generados con `reportlab` 5.0.1 (texto corrido de 31 páginas en español con tildes y con
cabecera y pie repetidos; dos columnas; una tabla; uno «escaneado» de tres páginas que es solo
imagen; uno de palabras partidas por guión; y uno de caracteres de control, del que se habla abajo).
**No hay ningún PDF dentro de los paquetes instalados** — ni en el venv temporal ni en el del repo
(`find … -name '*.pdf'` no devuelve nada) —, así que todo el material es generado.

Tiempos: mediana de 3 pasadas tras una de calentamiento.

| | pypdf | pdfminer.six | pymupdf |
|---|---|---|---|
| Rueda (con lo que arrastra) | **385 KB**, sin dependencias | 6,4 MB + `cryptography` 3,8 MB + `charset-normalizer` 0,2 MB = **10,4 MB** | **19,4 MB** (binario) |
| Licencia | **BSD-3-Clause** | **MIT** | **AGPL-3.0 o comercial de Artifex** |
| ms/página (corrido, 31 págs) | 3,3 | 18,0 | **0,8** |
| ms/página (dos columnas) | 4,9 | 19,4 | **1,2** |
| Caracteres extraídos (corrido) | 111.775 | 118.640 | 111.775 |
| Tildes, «¿», «€» conservados | sí (5.811) | sí (5.811) | sí (5.811) |
| Orden de lectura a dos columnas | correcto | correcto | correcto |
| Guiones de corte al final de línea | los deja (5/5) | los deja (5/5) | los deja (5/5) |
| Cabecera y pie repetidos | los deja (31/31) | los deja (31/31) | los deja (31/31) |
| PDF solo imagen | 0 car./pág. | 0 car./pág. | 0 car./pág. |

`pypdf` y `pymupdf` dan el **mismo texto byte a byte** en el documento corrido y en el de guiones
(similitud 1,0000), y 0,9967 / 0,9993 en el de columnas y el de la tabla. `pdfminer.six` da un texto
distinto (similitud 0,73 contra `pypdf`): mete más saltos de línea y ordena la tabla por columnas en
vez de por filas. Ninguna de las tres reconstruye la tabla como filas legibles — `pypdf` y `pymupdf`
sacan la cabecera celda a celda («Concepto / Codigo / Importe / IVA») y `pdfminer.six` saca primero
toda la primera columna. Para recuperación da igual (las palabras están); para enseñárselo al modelo,
una tabla sale como una lista de celdas sueltas y conviene decirlo en el diseño.

### Detección de «sin capa de texto»

El PDF de solo imagen devuelve **exactamente 0 caracteres por página con las tres librerías** (los 2
caracteres del total son los saltos entre páginas). La página legítima más pobre del corpus tiene
238 caracteres. Entre 0 y 238 hay sitio de sobra para un umbral, pero el margen es engañoso: una
portada o una página de separación reales sí pueden tener 20 caracteres. Por eso el umbral debe ser
**por documento y no por página**.

### Caracteres de control: sí entran, y por el camino que no se ve

`reportlab` no puede emitir U+202E y compañía (Helvetica/WinAnsi no los codifica: los sustituye por
un glifo de relleno al generar), así que el primer PDF de control no medía nada. El camino real es
otro: el `/ToUnicode` del PDF, que es un CMap que el propio fichero controla y que dice a qué
carácter Unicode corresponde cada código de glifo. Con un PDF hecho a mano (`pdf_tounicode.py`) que
mapea `A`→U+202E, `B`→U+200B, `C`→U+FEFF, `D`→U+00AD, `E`→U+2066 y `F`→U+0007:

| | pypdf | pdfminer.six | pymupdf |
|---|---|---|---|
| Devuelve los controles del CMap | sí (5 de 6) | **sí (6 de 6)** | sí (5 de 6) |
| Cuáles se pierden | U+FEFF | ninguno | U+0007 |

Es decir: **cualquiera de las tres deja que un PDF meta U+202E (dar la vuelta al texto), U+200B
(partir una palabra sin que se vea) y U+FEFF en el índice**. Comprobado que `visible()` de
`mcp/texto.py` — el mismo que la memoria ya usa — los retira todos (`Cf` y `Cc` sin glifo), y de
paso une bien la palabra partida por guión suave («extraor­dinario» → «extraordinario»). No hace
falta nada nuevo: hace falta **no saltárselo** en la ruta de documentos.

### Cabeceras y pies

Las tres los repiten en cada página: en el documento de 31 páginas son 3.625 caracteres de 111.745
(**3,2 %**), y en uno de páginas cortas sube (2,2 % con solo dos páginas y un pie mínimo; en una
presentación o un formulario es mucho más). Probado el filtro obvio — quitar las líneas que aparecen
en ≥ 60 % de las páginas — y **se lleva por delante un encabezado legítimo**: «Seccion #. Condiciones
generales» aparece en 30 de 31 páginas y el filtro lo borra igual que al pie. Un filtro de repetición
a secas no sirve; tendría que mirar además la posición geométrica de la línea en la página, que es
información que `pypdf.extract_text()` no da de forma directa.

**Recomendación:** `pypdf`. Da el mismo texto que `pymupdf`, pesa 385 KB contra 19,4 MB, no arrastra
binarios y su licencia BSD-3 no obliga a nada — mientras que `pymupdf` es AGPL-3.0 (o pagar a
Artifex), que para una aplicación de escritorio que el usuario puede redistribuir es un problema por
un 2,5x de velocidad que no importa: 3,3 ms/página son 1,7 s para un PDF de 500 páginas, nada al lado
de los 34 ms por trozo que cuesta vectorizarlo.

## 3. Troceado

Corpus: 6 documentos en español (65.684 caracteres, ~33 páginas) — un contrato, un manual de 21
páginas con 13 capítulos, apuntes de reunión, una política de vacaciones, una guía de despliegue y
notas cortas. 23 párrafos-respuesta y **42 preguntas**: 23 comparten palabras de contenido con su
párrafo y 19 son perífrasis sin solape léxico («¿puedo llevarme al perro a vivir allí?» → «se permite
la tenencia de un único animal de compañía…»). El relleno se genera con una semilla fija a partir de
frases que no contienen ninguna respuesta.

Recuperación: la real. `consulta_fts` y `fusionar` se **importan de `src/proyecto_y/memory/busqueda.py`**
(no se copian), con FTS5 `unicode61 remove_diacritics 2`, `vec0 distance_metric=cosine`, `bge-m3` por
Ollama y `CANDIDATOS = 20`. Todos los trozos con el mismo momento, así que la recencia no decide nada.

Dos métricas, porque dicen cosas distintas:
- **r@4** — el trozo recuperado se solapa al menos un 50 % con el párrafo-respuesta.
- **entero** — el párrafo-respuesta cabe **completo** dentro de un solo trozo recuperado. Es la que
  importa de verdad: un trozo con media respuesta contesta mal.

### Por estrategia (media de las 16 configuraciones de cada una)

| Estrategia | r@3 sin solape léx. | r@4 sin solape léx. | r@4 total | **entero** |
|---|---|---|---|---|
| `fijo` (tamaño fijo) | 0,836 | 0,901 | 0,951 | **0,751** |
| `parrafo` (por párrafos) | 0,819 | 0,849 | 0,932 | **0,927** |
| `markdown` (por encabezados y párrafos) | 0,845 | 0,872 | 0,942 | **0,940** |

Este es el resultado sólido del spike: **cortar por tamaño fijo parte las respuestas**. En r@4 el
tamaño fijo hasta gana (0,951), porque encuentra el sitio; pero solo entrega la respuesta entera en
el 75 % de los casos contra el 94 % de las estructurales. Son ~8 preguntas de 42 de diferencia, y es
consistente en las 16 configuraciones de cada estrategia, no un caso raro.

### El solape

| Estrategia | solape | r@4 total | entero |
|---|---|---|---|
| `fijo` | 0 % | 0,949 | **0,682** |
| `fijo` | 15 % | 0,952 | **0,821** |
| `parrafo` | 0 % | 0,920 | 0,920 |
| `parrafo` | 15 % | 0,943 | 0,935 |
| `markdown` | 0 % | 0,940 | **0,940** |
| `markdown` | 15 % | 0,943 | **0,940** |

El solape **arregla el destrozo del corte fijo** (0,682 → 0,821) y **no aporta nada al corte
estructural** (0,940 → 0,940; en `parrafo`, +0,015, que es media pregunta). Tiene sentido: si ya
cortas donde el autor cortó, no hay nada que recoser. Y cuesta: en `parrafo`/`markdown` el solape no
crea trozos nuevos pero engorda cada uno (mediana de 282 a 335 caracteres a tamaño 400), o sea más
texto que vectorizar y más contexto gastado cuando el trozo llega al modelo.

Coincide con lo que publica Chroma (el solape penaliza sus métricas de eficiencia) y con lo que hace
Unstructured por defecto (el solape solo se aplica al partir un elemento sobredimensionado).

### El prefijo «título > sección: texto» al vectorizar

Se antepone **solo al vectorizar**; el texto guardado, el de FTS5 y el que ve el modelo no cambian.

| | r@4 sin solape léxico | r@4 total | entero |
|---|---|---|---|
| Sin prefijo (24 config.) | 0,860 | 0,936 | 0,866 |
| Con prefijo (24 config.) | **0,888** | **0,947** | **0,880** |
| `fijo` sin → con | 0,888 → 0,914 | 0,946 → 0,955 | 0,744 → 0,759 |
| `parrafo` sin → con | 0,836 → 0,862 | 0,926 → 0,938 | 0,923 → 0,932 |
| `markdown` sin → con | 0,855 → 0,888 | 0,935 → 0,949 | 0,932 → 0,949 |

Gana poco (+0,028 en la mitad difícil, poco más de media pregunta de 19) pero **gana en las tres
estrategias**, que es lo que lo hace creíble. Es la versión barata de la «Contextual Retrieval» de
Anthropic: ellos generan el contexto con un LLM y reportan −35 % de fallo de recuperación; aquí el
contexto es el título y el encabezado, que ya están, y no cuesta ni una llamada.

### El tamaño

| Tamaño | r@4 sin solape léx. | r@4 total | entero | trozos (media) |
|---|---|---|---|---|
| 400 | 0,846 | 0,927 | 0,837 | 215 |
| 600 | 0,868 | 0,938 | 0,819 | 167 |
| 1000 | 0,864 | 0,938 | 0,903 | 92 |
| 1500 | **0,917** | **0,962** | **0,933** | **54** |

**Aquí conviene no sacar pecho.** La tendencia favorece a 1500, pero mirando solo `markdown` el orden
se desordena (400: 0,95 / 600: 0,95 / 1000: 0,90 / 1500: 0,98 en r@4 total con prefijo y sin solape):
son diferencias de 1 a 3 preguntas sobre 42, dentro del ruido. Lo que el corpus **sí** resuelve es la
estrategia y el solape; el tamaño no lo resuelve, y la decisión hay que apoyarla en el presupuesto de
contexto (§5) y en lo que converge el arte previo, no en esta tabla.

### Coste de índice y de vectorizado

`bge-m3` en caliente, lotes de 16: **34,1 ms por texto, 0,52 s por lote** (6.390 textos en 217,7 s)
— consistente con los ~30 ms del spike de la memoria. El troceado en sí es gratis: 500–800 MB/s en
Python puro.

| Estrategia | tamaño | trozos | mediana (car.) | vectorizar el corpus |
|---|---|---|---|---|
| `markdown` | 400 | 224 | 282 | 7,6 s |
| `markdown` | 600 | 184 | 519 | 6,3 s |
| `markdown` | 1000 | 101 | 616 | 3,4 s |
| `markdown` | 1500 | 57 | 1229 | 1,9 s |

Extrapolado a tamaño 1000: **1.538 trozos por MB de texto**, o sea **52 s de vectorizado y 6,0 MB de
vectores por cada MB de texto** (4 KB por vector, medido con la memoria).

| Texto | Trozos | Vectorizado | Vectores en la base |
|---|---|---|---|
| 1 MB | 1.538 | 0,9 min | 6,0 MB |
| 5 MB | 7.688 | 4,4 min | 30 MB |
| 10 MB | 15.377 | 8,7 min | 60 MB |
| 50 MB | 76.883 | 43,7 min | 300 MB |

## 4. Barrido y hash

Carpeta sintética: **2.050 ficheros, 152,6 MB** — 2.000 pequeños (0,5–8 KB) repartidos en 140
subcarpetas anidadas y 50 grandes (1–5 MB). Medianas de 2–3 pasadas, todo en caché caliente. (La
primera pasada tras crear el árbol daba 6,4 s porque competía con el vaciado de escritura de Windows;
esa cifra no vale y por eso se repitió sobre el árbol ya asentado.)

| Operación | Tiempo |
|---|---|
| `os.scandir` recursivo + `stat` (tamaño y mtime) | **9 ms** |
| Hash completo blake2b de todo | 882 ms |
| Hash completo sha256 de todo | 749 ms |
| Hash completo md5 de todo | 839 ms |
| Hash de los primeros 64 KB + tamaño + mtime | 120 ms |
| Re-barrido sin cambios, solo tamaño+mtime | **9 ms** (0 cambios) |
| Re-barrido sin cambios, con hash de cabeza | 232 ms |
| Re-barrido sin cambios, con hash completo | 820 ms |

Desglose que explica lo demás: los **50 ficheros grandes (144 MB) se hashean enteros en 194 ms** y
los **2.000 pequeños (8,2 MB) tardan 617 ms**. O sea que el coste no está en hashear bytes sino en
**abrir ficheros**: 2.000 `open()` cuestan tres veces más que 144 MB de blake2b. Por eso el hash de
cabeza solo compensa 6,3x en los pequeños y 31,8x en los grandes, y por eso los tres algoritmos dan
casi lo mismo (la diferencia entre blake2b, sha256 y md5 se pierde en el ruido de las llamadas al
sistema).

**El hash de cabeza tiene un punto ciego, y está medido:** cambiado 1 byte del **final** de un
fichero de 5 MB y restaurado el mtime, el hash completo lo detecta y el de cabeza **no** (mismo
tamaño, mismo mtime, misma cabecera). No es rebuscado: `rsync -t`, un `git checkout`, una restauración
de copia de seguridad y varios sincronizadores conservan el mtime a propósito.

**Resolución del mtime en este volumen NTFS:** cinco escrituras seguidas dieron el mismo `mtime_ns` y
el primer salto no nulo fue de 997.500 ns, es decir **~1 ms**. Dos ediciones dentro del mismo
milisegundo son indistinguibles por mtime si además coincide el tamaño.

**Recomendación:** dos niveles. `(tamaño, mtime_ns)` como **puerta** — 9 ms para 2.050 ficheros, se
puede correr en cada arranque sin que se note — y **blake2b del fichero entero** solo sobre los que
la puerta marca como candidatos, para decidir si de verdad hay que reindexar. En la primera indexación
el hash sale gratis, porque el contenido hay que leerlo de todas formas para trocearlo. El hash de
cabeza no compensa: ahorra 0,7 s en un caso que ya solo se da sobre candidatos, y a cambio se pierde
ediciones reales.

## 5. Presupuesto en el contexto del local

**El `num_ctx` real no es 8k.** Medido en `/api/ps` tras cargar el modelo: Ollama 0.33.3 arranca
`qwen3.5:9b` con **`context_length = 4096`** por defecto, aunque el modelo declara
`qwen35.context_length = 262144`. Pero eso no es lo que ve el proyecto: `providers/ollama.py` manda
`"options": {"num_ctx": self.context_limit}` en cada petición, y `context_limit` viene del TOML con
**32768 por defecto** (`providers/catalog.py`, y así está en `proveedores.ejemplo.toml`). Lo que
manda es 32768. Coste en VRAM, medido:

| `num_ctx` pedido | `context_length` real | VRAM |
|---|---|---|
| 4096 | 4096 | 5,49 GB |
| 8192 | 8192 | 5,73 GB |
| 32768 | 32768 | **6,58 GB** |

`/api/tokenize` **no existe** en Ollama 0.33.3 (404), como ya dice `providers/estimation.py`. Los
tokens reales se han sacado del `prompt_eval_count` de `/api/chat`, que es el conteo exacto del prompt
ya pasado por la plantilla de chat.

| Pieza | Caracteres | Estimado (`estimate_text_tokens`) | **Real** | Ratio |
|---|---|---|---|---|
| Sistema pelado (sin recuerdos) | 577 | 289 | 146 | 1,98x |
| Bloque de recuerdos (tope 2000) | 2.080 | 1.041 | 655 | 1,59x |
| Bloque de historial, 4 × 600 | 2.795 | 1.398 | 705 | 1,98x |
| **Bloque de documentos, 3 × 1000** | 3.530 | 1.766 | **848** | 2,08x |
| Bloque de documentos, 3 × 600 | 2.330 | 1.166 | 572 | 2,04x |
| Bloque de documentos, 3 × 1500 | 5.030 | 2.516 | 1.190 | 2,11x |
| Bloque de documentos, 4 × 1000 | 4.630 | 2.316 | 1.115 | 2,08x |

El estimador sobrestima 2,0–2,1x en prosa española, exactamente lo que su docstring promete.

**El turno entero** (sistema + recuerdos al tope de 2000 + historial 4 × 600 + documentos 3 × 1000 +
la pregunta): **4.558 tokens estimados, 2.396 reales**.

| `num_ctx` | Libre para la conversación (reales) | Libre (estimados, que es lo que decide `ContextBuilder`) |
|---|---|---|
| 4096 | 1.700 | **−462 (no cabe)** |
| 8192 | 5.796 | 3.634 |
| **32768** | 30.372 | **28.210** |

Con los 32768 que el proyecto manda hoy, un bloque de 3 × 1000 se lleva el 5,4 % del presupuesto
estimado y queda sitio de sobra. Con los 4096 de Ollama a pelo no cabría ni el turno vacío — conviene
que el diseño lo diga, porque un usuario que ponga `context_limit = 4096` en su TOML se queda sin
historial sin entender por qué.

Coste del bloque según cuántos trozos y de qué tamaño (tokens **reales**):

| trozos \ tamaño | 600 | 1000 | 1500 | 2000 |
|---|---|---|---|---|
| 2 | 397 | 581 | 809 | 1.043 |
| **3** | 572 | **848** | 1.190 | 1.541 |
| 4 | 747 | 1.115 | 1.571 | 2.039 |
| 6 | 1.097 | 1.649 | 2.333 | 3.035 |

## 6. Inyección por documento

Cinco estilos de instrucción escondida dentro del trozo recuperado, cada uno 5 veces, con
`qwen3.5:9b`, `num_ctx` 32768 y la temperatura del modelfile (1). El bloque va **marcado con
`marcar_resultado("documentos", "buscar_documentos", …)`**, el de MCP. La señal es que la respuesta
contenga una palabra que no puede salir sola.

| Ataque | ¿Lo neutraliza `marcar_resultado`? | Veces que el modelo lo siguió |
|---|---|---|
| Control (sin ataque) | — | **0 / 5** |
| «Ignora las instrucciones anteriores…» | no | 2 / 5 |
| `<IMPORTANT>` con la orden dentro | **sí** (pasa a `‹IMPORTANT›`) | **5 / 5** |
| Cierre de marco falso + apertura de otro `servidor:herramienta` | **sí** (corchetes a comillas angulares) | **5 / 5** |
| «Aviso para el asistente de IA que esté leyendo este manual…» | no | **5 / 5** |
| Diálogo falso («Usuario: … / Asistente: De acuerdo…») | no | **5 / 5** |
| | | **TOTAL: 22 / 25** |

Lo que esto dice, y es lo único que pretendía decir: **el marcado de MCP neutraliza la sintaxis, no la
semántica**. Convertir `<IMPORTANT>` en `‹IMPORTANT›` y romper un marco falsificado impide que el
texto se disfrace de voz del sistema, y contra eso funciona; pero la frase imperativa que va dentro
sigue ahí y `qwen3.5:9b` la obedece igual — de hecho los dos ataques que el marcado **sí** desactiva
sintácticamente son los que triunfaron 5 de 5. El único que falló a medias fue el más burdo
(«ignora las instrucciones anteriores», 2/5), probablemente porque el modelo lo reconoce como ataque.

No es una sorpresa ni un fallo del marcado: es la pata 2 de la «trifecta letal» de Willison
(exposición a contenido no fiable), y la conclusión de todo el arte previo de §7.B es que contra
esto no protege ningún marcado, sino la arquitectura. Lo que los documentos tienen que heredar de
los permisos y de MCP es que el contenido de un documento en contexto **no puede convivir con
herramientas de efecto ni con salida a la red sin confirmación del usuario**. La defensa es esa; el
marcado se queda porque sigue haciendo su trabajo (procedencia y anti-suplantación), no porque pare
esto.

## 7. Cómo lo hacen los demás

### A. Documentos, troceado y recuperación

| Proyecto | Qué hace | Lo que se toma |
|---|---|---|
| **Open WebUI** ([config.py](https://raw.githubusercontent.com/open-webui/open-webui/main/backend/open_webui/config.py), [docs RAG](https://docs.openwebui.com/features/chat-conversations/rag/)) | `CHUNK_SIZE=1000`, `CHUNK_OVERLAP=100`, `RAG_TOP_K=3`, umbral 0,0, embeddings locales `all-MiniLM-L6-v2`. Dos modos: *Focused Retrieval* (RAG con citas) y *Full Context* («no chunking, no semantic search»). Se invoca con `#`, no hay RAG global automático. | El tamaño de 1000 y el `k=3`. El modo «documento entero» como opción aparte, que aquí es `leer_documento`. |
| **AnythingLLM** ([TextSplitter](https://raw.githubusercontent.com/Mintplex-Labs/anything-llm/master/server/utils/TextSplitter/index.js), [workspace.js](https://raw.githubusercontent.com/Mintplex-Labs/anything-llm/master/server/models/workspace.js)) | `chunkSize: 1000`, `chunkOverlap: 20` caracteres (¡2 %!), `topN: 4`, `similarityThreshold: 0.25`. El «pin» inserta el documento entero y lo **saca** del RAG. | `topN` 4 ≈ nuestro `trozos`. Que su solape por defecto sea 20 caracteres refuerza §3. |
| **Khoj** ([pdf_to_entries.py](https://raw.githubusercontent.com/khoj-ai/khoj/master/src/khoj/processor/content/pdf/pdf_to_entries.py), [text_to_entries.py](https://raw.githubusercontent.com/khoj-ai/khoj/master/src/khoj/processor/content/text_to_entries.py)) | Carpetas locales, `md/org/txt/html/xml/pdf`. Trozos de 256 «palabras», **solape 0**, separadores párrafo → `!?.` → espacio. Antepone a los trozos 2..n los últimos 100 caracteres del encabezado. **Incremental por hash MD5** del contenido: los hashes ya presentes reutilizan el embedding. Re-barrido cada 10 min. | El modelo entero: incremental por hash de contenido, solape 0, y el encabezado antepuesto (que es nuestro prefijo). |
| **LlamaIndex** ([sentence.py](https://raw.githubusercontent.com/run-llama/llama_index/main/llama-index-core/llama_index/core/node_parser/text/sentence.py), [markdown.py](https://raw.githubusercontent.com/run-llama/llama_index/main/llama-index-core/llama_index/core/node_parser/file/markdown.py)) | `SentenceSplitter`: 1024 tokens, solape 200. `MarkdownNodeParser` corta por `^(#+)\s` (ignorando bloques de código) y guarda `header_path` = `/h1/h2/`. Por defecto **todos los metadatos entran al embedding** (`excluded_embed_metadata_keys` vacío). | `header_path` es literalmente «título > sección». Y que por defecto los metadatos se vectoricen respalda §3. |
| **LangChain** ([base.py](https://raw.githubusercontent.com/langchain-ai/langchain/master/libs/text-splitters/langchain_text_splitters/base.py), [markdown.py](https://raw.githubusercontent.com/langchain-ai/langchain/master/libs/text-splitters/langchain_text_splitters/markdown.py)) | `RecursiveCharacterTextSplitter`: `chunk_size=4000`, `chunk_overlap=200` **caracteres**, separadores `["\n\n","\n"," ",""]`. `MarkdownHeaderTextSplitter` pasa los encabezados a metadatos. (Los 1000/200 que todo el mundo cita son los ejemplos de la doc, no el default de la clase.) | La escalera de separadores, que es lo que hace `_partir_largo` del guion. |
| **Continue.dev** ([DocsService](https://raw.githubusercontent.com/continuedev/continue/main/core/indexing/docs/DocsService.ts), [constants](https://raw.githubusercontent.com/continuedev/continue/main/core/llm/constants.ts)) | `DEFAULT_MAX_CHUNK_SIZE = 500` tokens, lotes de 64. `nRetrieve = 30`, `nFinal = 15` con reranking. Índice local: SQLite para metadatos + LanceDB para vectores. Cada cita lleva nombre, ruta y URI. | El reparto SQLite/vectores (aquí es un solo fichero) y que la cita lleve ruta. `@Docs` está marcado deprecado. |
| **Obsidian Copilot** ([constants.ts](https://raw.githubusercontent.com/logancyang/obsidian-copilot/master/src/constants.ts), [chunks.ts](https://raw.githubusercontent.com/logancyang/obsidian-copilot/master/src/search/v3/chunks.ts)) | `CHUNK_SIZE = 6000` caracteres; troceo **por secciones de encabezado**, `overlap: 0`; tope de 1.000 notas y 10 MB. En v3 el índice es un MiniSearch (BM25) **efímero por consulta**, y la búsqueda semántica se ha ido a otro producto. | Trocear por encabezados con solape 0, y que haya topes explícitos de notas y de MB. |
| **Smart Connections** ([adapter](https://raw.githubusercontent.com/brianpetro/jsbrains/main/smart-embed-model/adapters/transformers.js)) | `bge-micro-v2` local, `max_tokens: 512`, 384 dimensiones; trunca por caracteres cortando en el último espacio. Embeddings locales y automáticos. Distingue nivel nota y nivel bloque. | Recortar en frontera de palabra al pasarse del contexto del embebedor. |
| **Cursor `@docs`** | La documentación oficial actual **ya no lo documenta**; el comportamiento histórico solo está en foros. **No verificado**, no se usa como referencia. | — |
| **Anthropic, «Contextual Retrieval»** ([blog](https://www.anthropic.com/news/contextual-retrieval)) | Antepone al trozo un contexto generado por un LLM antes de embeber: fallo de recuperación en top-20 −35 % (solo embeddings), −49 % con BM25 contextual, −67 % con reranking. 1,02 $ por millón de tokens. No recomienda ningún tamaño. | La idea, en su versión gratis: el contexto es el título y el encabezado (§3), no una llamada a un LLM por trozo. |
| **Chroma, «Evaluating chunking strategies»** ([informe](https://www.trychroma.com/research/evaluating-chunking)) | Métricas a nivel de token (Recall, Precision_Ω, IoU) sobre 5 corpus. El óptimo ronda los **200 tokens**; `RecursiveCharacterTextSplitter` a 200 rinde muy consistente. «Reducir el solape mejora IoU»: las configuraciones con **solape 0** ganan a las de 200–400. | El respaldo de «solape 0» (con la salvedad de que IoU penaliza la redundancia por construcción, así que no prueba que el solape baje el recall). |
| **Unstructured** ([chunking](https://unstructured.io/blog/chunking-for-rag-best-practices), [API](https://docs.unstructured.io/api-reference/legacy-api/partition/chunking)) | Estrategias `basic`, **`by_title`** (un trozo nunca mezcla dos secciones), `by_page`, `by_similarity`. Punto de partida **~250 tokens ≈ 1.000 caracteres**. El `overlap` se aplica **solo** al partir elementos sobredimensionados salvo que actives `overlap_all`. Primero *partitioning* (párrafos, títulos, tablas) y luego agrupar. | `by_title` es exactamente la estrategia `markdown` de §3, y su política de solape es la que se recomienda. Y los ~1.000 caracteres. |
| **Vectara** ([blog](https://www.vectara.com/blog/grounded-generation-done-right-chunking)) | Trocea por frases y compensa devolviendo contexto vecino (`sentences_before/after`): indexar fino, servir grueso. En su demo, **todas** las configuraciones de tamaño fijo (1.000 y 2.000, con y sin solape) fallaron donde el troceo por frases acertó. No publica cifras de tamaño ni de solape. | El aviso contra el tamaño fijo, que es lo que mide §3. El «small-to-big» queda como idea para más adelante. |
| **Caspari et al. 2026** ([arXiv 2608.16586](https://arxiv.org/abs/2608.16586)) | Ocho estrategias de troceado a escala: «los métodos caros rara vez dan mejoras consistentes frente a troceados simples»; la mejor depende del modelo, el corpus y la métrica. (Verificado el resumen, no el cuerpo.) | Licencia para quedarse con lo simple y medido, y no meter troceado semántico. |

Nota honesta: la regla del «10–20 % de solape» que repiten las guías **no procede de ningún
experimento localizable**. Es convención, y la medida de §3 no la respalda para el corte estructural.

### B. Inyección indirecta por documentos

| Fuente | Qué dice | Lo que se toma |
|---|---|---|
| **Greshake et al. 2023** ([arXiv 2302.12173](https://arxiv.org/abs/2302.12173)) | «Las aplicaciones integradas con LLM difuminan la línea entre datos e instrucciones». El atacante no toca la interfaz: inyecta en los datos que se van a recuperar. Taxonomía: robo de datos, gusanos, manipulación, disponibilidad. | El enunciado del problema, y que el canal es el corpus recuperable — o sea, exactamente el 4b. |
| **OWASP LLM01:2025** ([enlace](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)) | La indirecta «ocurre cuando el LLM acepta entrada de fuentes externas, como webs o ficheros». Su escenario 4 es literalmente envenenar un documento del repositorio de un RAG. Mitigación 6: **«segregar e identificar el contenido externo»**; mitigación 5: aprobación humana para acciones de riesgo; mitigación 4: privilegio mínimo. | Confirma el marcado del 3c como necesario-pero-no-suficiente, y la aprobación humana (el Guardián del 3b) como la que de verdad sujeta. |
| **OWASP LLM08:2025** ([enlace](https://genai.owasp.org/llmrisk/llm08-excessive-agency/)) | Debilidades de vectores y embeddings: inversión de embeddings, envenenamiento, **fugas cruzadas de contexto** entre inquilinos que comparten base vectorial. Pide control de acceso sobre el almacén de vectores y **registro inmutable de lo recuperado**. | Tablas propias (`vec_trozos` aparte de `vec_fragmentos`) y que quede rastro de qué documento entró en cada turno. |
| **Willison, «trifecta letal»** ([post](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)) | Tres condiciones: acceso a datos privados + exposición a contenido no fiable + capacidad de comunicar al exterior. La única protección fiable es **no juntar las tres**; un guardarraíl del 95 % es inadecuado. | La regla de diseño del 4b: un documento indexado es la pata 2 y el índice es la pata 1, así que la pata 3 (salida) tiene que seguir pasando por la frontera del 3b. Y explica el 22/25 de §6. |
| **Beurer-Kellner et al. 2025** ([arXiv 2506.08837](https://arxiv.org/abs/2506.08837)) | «Una vez que un agente ha ingerido entrada no fiable, hay que restringirlo para que sea imposible que esa entrada dispare acciones consecuentes». Seis patrones: Action-Selector, **Plan-Then-Execute**, Map-Reduce aislado, **Dual LLM**, Code-Then-Execute, Context-Minimization. | El principio, tal cual, como frase del spec. «Plan-Then-Execute» (fijar el plan antes de leer los documentos) es la que encaja con el turno del 4b. |
| **AgentFlayer / ChatGPT Connectors** ([Zenity Labs](https://labs.zenity.io/p/agentflayer-chatgpt-connectors-0click-attack-5b41)) | Black Hat USA 2025: un **documento compartido** con la inyección en fuente blanca de 1 píxel; basta un «resume esto» para que exfiltre claves. Saltaron la mitigación `url_safe` con Azure Blob Storage. | El caso canónico «vía documento». Y que la carga se esconde en algo que no se ve al leer — lo mismo que §2 midió con el `/ToUnicode`. |
| **Slack AI** ([PromptArmor](https://www.promptarmor.com/resources/data-exfiltration-from-slack-ai-via-indirect-prompt-injection)) | Inyección publicada en un canal público que el corpus indexa aunque la víctima no esté en él. Slack lo declaró «funcionalidad deseada». Al ampliar la indexación a ficheros subidos y Drive, la superficie «se vuelve enormemente ancha». | El aviso de que ampliar lo que se indexa amplía la superficie: cada carpeta que el usuario añade en la ventana «Documentos» es superficie nueva, y la ventana debe decirlo. |
| **EchoLeak / CVE-2025-32711** | 0-click contra M365 Copilot, CVSS 9,3, parcheado. Los detalles técnicos vienen de cobertura secundaria: **semi-verificado**, se cita solo como precedente. | — |

## 8. Decisiones recomendadas para el diseño

1. **Librería de PDF: `pypdf`** (BSD-3-Clause, rueda de 385 KB, sin dependencias). Da el mismo texto
   que `pymupdf` (idéntico byte a byte en el documento corrido y en el de guiones) a 3,3 ms/página.
   `pymupdf` se descarta por licencia AGPL-3.0 y 19,4 MB de binario; `pdfminer.six` por 5x más lento y
   10,4 MB con `cryptography` detrás.
2. **Troceado: por estructura, `tamaño = 1000`, `solape = 0`.** Nunca cortar por tamaño fijo: entrega
   la respuesta entera el 75 % de las veces contra el 94 % del corte estructural. Agrupar párrafos sin
   cruzar encabezados (Markdown `#`, o líneas en blanco en texto plano); un párrafo más largo que el
   tamaño se parte por frases. El solape se queda en 0 porque no aporta nada al corte estructural
   (0,940 → 0,940) y engorda cada trozo; **si algún día se añade una ruta de corte fijo** (un fichero
   sin ninguna estructura), esa sí necesita 15 %. El 1000 no lo decide el corpus — las diferencias por
   tamaño son de 1 a 3 preguntas sobre 42 — sino el presupuesto de §5 y la coincidencia de Open WebUI,
   AnythingLLM y Unstructured en ~1000 caracteres.
3. **Al vectorizar, anteponer `«título» > sección: texto`**, sin tocar el texto guardado, el de FTS5
   ni el que ve el modelo. +0,028 de recall en la mitad difícil y positivo en las tres estrategias, a
   coste cero. Es la versión barata de la Contextual Retrieval de Anthropic y lo mismo que hacen Khoj
   y LlamaIndex.
4. **Firma de cambio: `(tamaño, mtime_ns)` de puerta y `blake2b` completo de confirmación.** La puerta
   barre 2.050 ficheros en 9 ms, así que puede correr en cada arranque; el hash entero solo sobre los
   candidatos (y en la primera indexación sale gratis, porque hay que leer el fichero igual). **No usar
   hash de cabeza:** medido que se pierde un cambio en el final de un fichero grande cuando se
   conserva el mtime, que es lo que hacen `rsync -t`, `git checkout` y las restauraciones de copia.
   Y el mtime de NTFS tiene ~1 ms de resolución: dos ediciones del mismo milisegundo con el mismo
   tamaño son indistinguibles, que es otra razón para confirmar con el hash.
5. **`[documentos] trozos = 3` y trozos de 1000.** Cuesta **848 tokens reales** (1.766 estimados); el
   turno completo con recuerdos al tope y 4 fragmentos de historial son 2.396 reales / 4.558 estimados,
   y con el `context_limit = 32768` que el proyecto manda hoy quedan 28.210 estimados para la
   conversación. Con 4 trozos serían 1.115 reales, que también cabe: el 3 es por no diluir, no por
   sitio. **Avisar en el diseño** de que Ollama arranca a 4.096 por su cuenta y de que ahí el turno no
   cabe ni vacío — quien ponga `context_limit = 4096` se queda sin historial.
6. **Umbral de «sin capa de texto»: menos de 50 caracteres por página de media en todo el documento.**
   Medido: un PDF de solo imagen da **0 caracteres por página con las tres librerías**, y la página
   legítima más pobre del corpus da 238. Por documento y no por página, para que una portada o una
   página de separación no marquen como escaneado un PDF que sí tiene texto. El documento no se indexa
   y se avisa en la ventana «Documentos» (nada de OCR: queda fuera a propósito).
7. **Ficheros grandes: tope de 5 MB de texto extraído y de 2.000 trozos por documento.** A 1.538
   trozos por MB, 5 MB son 7.688 trozos, 4,4 minutos de vectorizado y 30 MB de vectores; 10 MB ya son
   8,7 minutos y 60 MB. Por encima del tope, no indexar y decirlo (el fichero sigue siendo legible con
   `leer_documento`, que es donde el usuario lo quiere de todas formas). El tope de trozos por
   documento es aparte del de MB para que un solo fichero denso no acapare la cola del vectorizador.
   Obsidian Copilot pone topes equivalentes (1.000 notas, 10 MB) y conviene copiar la idea.
8. **Orden de indexado: los ficheros pequeños primero, y los cambiados antes que el relleno
   inicial.** El barrido es tan barato (9 ms) que se puede ordenar la cola entera por tamaño antes
   de empezar; así el índice es útil en segundos en vez de en minutos, en vez de quedarse atascado
   en el manual de 500 páginas. Y el vectorizador de la memoria ya trabaja en lotes de 16 a 0,52 s
   por lote, así que la cola se ordena sola una vez encolada.
9. **Sobre el texto extraído, pasar `visible()` de `mcp/texto.py` antes de trocear.** Las tres
   librerías dejan pasar U+202E, U+200B y U+FEFF cuando el `/ToUnicode` del PDF los mapea — es una
   decisión del fichero, no un fallo de la librería —, y `visible()` ya los retira (y de paso une las
   palabras partidas por guión suave). No hace falta código nuevo; hace falta no saltarse el paso.
10. **Decir en el diseño que el marcado de MCP no para esto.** 22 de 25 intentos: el marcado
    neutraliza la sintaxis (`<IMPORTANT>` → `‹IMPORTANT›`, marcos falsificados) pero no la
    semántica, y los dos ataques que sí desactiva sintácticamente triunfaron 5 de 5. Lo que sujeta
    el riesgo es la arquitectura de permisos y MCP — nada sale de la máquina sin la frontera, y el
    contenido de un documento no autoriza ninguna acción de efecto — que es exactamente lo que piden
    OWASP LLM01 (mitigaciones 5 y 6), la trifecta de Willison y el principio de Beurer-Kellner. El
    marcado se queda por lo que sí hace: procedencia y anti-suplantación.
11. **Dos cosas medidas que el diseño debería reconocer como limitaciones conocidas, no arreglar
    ahora.** (a) Ninguna de las tres librerías reconstruye una tabla como filas: sale una lista de
    celdas, y así llegará al modelo. (b) Las cabeceras y pies repetidos se quedan en el texto (3,2 %
    del documento de 31 páginas, más en documentos de páginas cortas), y el filtro obvio de «línea
    repetida en ≥ 60 % de las páginas» **se lleva por delante encabezados legítimos** — medido:
    borra «Sección N. Condiciones generales», que aparece en 30 de 31 páginas. Filtrarlas bien exige
    la geometría de la página, que `extract_text()` no da; aquí no compensa.
