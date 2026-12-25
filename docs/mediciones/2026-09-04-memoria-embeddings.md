# Spike: embeddings locales, `sqlite-vec` y cómo hacen memoria los demás

**Fecha:** 2026-09-04. **Máquina:** la de desarrollo (Ryzen 5 9600X, RX 9060 XT, Windows 11 26200),
Ollama 0.33.3, Python 3.12.10 de python.org, SQLite 3.49.1 con `enable_load_extension`.
**Guiones:** `medir_embeddings.py`, `diagnostico_latencia.py` y `medir_vec0.py` (temporales, no
están en el repositorio; el corpus de 36 rondas y las 28 consultas se reproducen en la prueba de
integración de la memoria).

## 1. Lo que se quería saber

1. Si `sqlite-vec` carga en este Python y qué cuesta un KNN sobre un historial grande.
2. Qué modelo de embeddings de Ollama va bien en español para rondas de conversación, y a qué
   precio en tiempo y VRAM.
3. Cómo resuelven la memoria persistente los asistentes y las librerías comparables, y qué ataques
   hay contra ella.

## 2. `sqlite-vec` en esta máquina

`pip install sqlite-vec` (0.1.9, rueda de 1 MB) y `sqlite_vec.load(con)` entre `enable_load_extension`.
Una tabla `vec0` con clave primaria entera, columna de metadato entera y `float[4]
distance_metric=cosine` acepta KNN con `k` y filtro por metadato en el mismo `WHERE`. FTS5 con
`tokenize="unicode61 remove_diacritics 2"` encuentra «medico malaga» en «El médico llegó a Málaga».

| Medida | Resultado |
|---|---|
| Insertar 20.000 vectores de 1024 dimensiones | 6,9 s |
| KNN k=5 con filtro de metadato sobre 20.000 | 86 ms mediana, 97 ms máximo |
| Tamaño del fichero | 85 MB (≈ 4 KB por vector) |

`sqlite-vec` es fuerza bruta: con decenas de miles de rondas sigue por debajo de los 100 ms, que es
menos que vectorizar la consulta en frío.

## 3. Tres modelos de embeddings, medidos

Corpus: 36 rondas literales («[fecha] Usuario: ... / Asistente: ...») de conversaciones ficticias en
español, con preferencias, hechos personales y jerga del proyecto. 18 consultas normales y 10
difíciles sin solape léxico con la ronda («¿qué motor de persistencia acordamos?» → «vamos con
SQLite»). Recall@k = la ronda relevante está entre las k primeras. Cliente `httpx` reutilizado.

| | bge-m3 | qwen3-embedding:0.6b | embeddinggemma |
|---|---|---|---|
| Consulta en caliente | 30 ms | 20 ms | 28 ms |
| Carga en frío | 2,9 s | 2,2 s | 2,4 s |
| Indexar 36 rondas en un lote | 4,4 s | 2,6 s | 3,1 s |
| VRAM (`ollama ps`) | 664 MB | 2,4 GB | 681 MB |
| Dimensiones / contexto | 1024 / 8k | 1024 / 32k | 768 / 2k |
| Prefijos | ninguno | instrucción en la consulta | obligatorios en consulta y documento |
| Licencia | MIT | Apache-2 | términos Gemma |
| Normales, denso, recall@1 | 1,00 | 1,00 | 1,00 |
| Difíciles, denso, recall@1 / @3 | 0,70 / 0,80 | 0,70 / 0,80 | 0,80 / 1,00 |

FTS5 solo: 0,94 en las normales (falla «¿por qué no usamos PyQt?», donde «usamos» coincide en
otra ronda). Híbrido RRF (k=60, pesos iguales): 0,94 con los tres modelos, porque la fusión
arrastra ese mismo error léxico. Con diez consultas difíciles la diferencia entre modelos es ruido.

**Decisión:** `bge-m3` por defecto (MIT, sin prefijos, 8k de contexto, 664 MB) y el modelo
configurable. La VRAM de `qwen3-embedding` es el contexto de 32k que Ollama reserva por defecto, no
el modelo.

### Un falso positivo que conviene dejar escrito

La primera pasada midió 2,25 s por consulta en los tres modelos, con `total_duration` interno de
Ollama de 20 a 50 ms. La causa era del guion: `localhost` resuelve primero a `::1`, Ollama solo
escucha en IPv4 y cada conexión nueva pagaba un intento fallido de 2 s. Con `127.0.0.1`, 200 ms por
conexión nueva; con un cliente reutilizado, 30 ms. El proveedor Ollama del proyecto ya usa
`127.0.0.1` y un `AsyncClient` compartido, así que el chat no lo sufre.

## 4. Cómo lo hacen los demás

| Proyecto | Qué hace | Lo que se toma |
|---|---|---|
| **ChatGPT** ([OpenAI](https://openai.com/index/memory-and-new-controls-for-chatgpt/), [análisis de Rehberger](https://embracethered.com/blog/posts/2025/chatgpt-how-does-chat-history-memory-preferences-work/)) | Herramienta `bio` que guarda memorias con fecha inyectadas en el sistema; «historial» que no busca: resume unas 40 conversaciones recientes y un perfil no inspeccionable. Chats temporales. | El indicador visible de cada escritura. Lo contrario en el historial: búsqueda literal e inspeccionable. |
| **SpAIware** ([Rehberger 2024](https://embracethered.com/blog/posts/2024/chatgpt-macos-app-persistent-data-exfiltration/)) | Una web inyectó una memoria persistente de exfiltración; la única pista fue «Memory updated». | Escrituras solo en turnos sin texto ajeno, eco en el chat y deshacer. |
| **Claude** ([Anthropic](https://claude.com/blog/memory)) | De un resumen editable a entradas individuales; memoria por proyecto; incógnito. | Entradas, no resumen. Conversaciones privadas. |
| **Open WebUI** ([docs](https://docs.openwebui.com/features/chat-conversations/memory/), [issue](https://github.com/open-webui/open-webui/issues/10895)) | Inyecta todas las memorias en el sistema con tope de 2000 caracteres; los usuarios lo prefieren a recuperar por similitud. Revisión automática cada 10 turnos, apagada por defecto. | Memoria entera con tope; nada automático. |
| **Letta / MemGPT** ([Letta](https://www.letta.com/blog/agent-memory/)) | Bloques en contexto con tope que el agente edita por herramientas; historial buscable; archivo vectorial. | El reparto: memoria = bloque siempre presente; historial = búsqueda; documentos = aparte. |
| **mem0** ([paper](https://arxiv.org/abs/2504.19413)) | Extrae hechos con LLM y los compara con los 10 más parecidos para añadir, actualizar, borrar o nada. | Comparar con los parecidos antes de guardar (sin LLM: umbral de coseno). |
| **Verbatim chunks** ([ablación 2026](https://arxiv.org/abs/2601.00821)) | Guardar turnos literales gana por 16-22 puntos frente a hechos extraídos; la pérdida está en la destilación. | Rondas literales, no resúmenes. |
| **LongMemEval** ([paper](https://arxiv.org/abs/2410.10813)) | Indexar por ronda y con fecha mejora recuperación y respuesta. | Ronda = pregunta + respuesta, con fecha. |
| **Agentes generativos** (Park 2023) | Recuperación por relevancia + recencia + importancia. | Relevancia y recencia con decaimiento; la importancia necesita otro LLM. |
| **Búsqueda híbrida en SQLite** ([Alex Garcia](https://alexgarcia.xyz/blog/2024/sqlite-vec-hybrid-search/index.html)) | `vec0` + FTS5 fusionados por RRF. | La receta tal cual, con la fusión en Python. |
| **Microsoft, envenenamiento de memoria** ([catálogo](https://learn.microsoft.com/en-us/security/zero-trust/catalog-ai-attack-techniques/ai-memory-context-poisoning)) | Escrituras como operación privilegiada, procedencia, registro, deshacer, sin texto libre de terceros, aislamiento. | Todo menos el «trust scoring». |
| **MPBench** ([paper](https://arxiv.org/abs/2606.04329)) | Cuatro canales de escritura, seis clases de ataque; los agentes que escriben con más agresividad son más explotables; los filtros de inyección no cubren los ataques sin señal sintáctica. | Política de escritura mínima; no fiarse de un clasificador. |
| **OWASP LLM08:2025** ([OWASP](https://genai.owasp.org/llmrisk/llm082025-vector-and-embedding-weaknesses/)) | Inversión de embeddings, envenenamiento, fugas entre contextos. | Vectores en la misma base local; privadas sin vectores. |
| **Ollama `/api/embed`** ([docs](https://docs.ollama.com/capabilities/embeddings), [api.md](https://github.com/ollama/ollama/blob/main/docs/api.md)) | Lote, `truncate` por defecto, `keep_alive`, `dimensions`; vectores normalizados. | Lotes de 16, `keep_alive` de 30 min. |
| **Fichas de modelo** ([Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), [EmbeddingGemma](https://huggingface.co/google/embeddinggemma-300m), [bge-m3](https://huggingface.co/BAAI/bge-m3)) | Prefijos y dimensiones de cada uno. | La tabla de prefijos por familia. |
