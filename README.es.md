[English](README.md) | Español

# Proyecto Y

Asistente personal de escritorio para Windows. Conversa con un modelo local (Ollama) o con modelos
remotos (Anthropic, OpenAI y compatibles), recuerda, consulta tus documentos, usa herramientas por
MCP y habla. La idea central es la privacidad: **nada sale de tu PC sin quedar registrado**.

Python 3.12 · PySide6 · asyncio · SQLite · Ollama · MCP

![Proyecto Y responde una pregunta sobre un documento de ejemplo con un modelo local y muestra el archivo y las líneas de donde salió la respuesta](docs/demo.gif)

## Qué hace

- **Chat** con respuestas en streaming, cancelación y cambio de modelo a mitad de conversación. El
  historial se guarda en SQLite y se comparte entre la ventana y la terminal.
- **Frontera de privacidad.** Antes de enviar algo a un modelo remoto, revisa todo el contexto:
  primero con patrones que validan dígitos de control (DNI, NIE, IBAN y tarjetas) y después con un
  clasificador local. Si encuentra algo sensible, te pregunta. Si no contestas, no se envía.
- **Herramientas con permisos.** El modelo local puede leer archivos, pero cada carpeta necesita tu
  permiso. Los archivos de credenciales (`.env`, llaves, gestores de contraseñas) están protegidos.
- **Servidores MCP.** El permiso se asocia a la huella del servidor (su comando y sus herramientas),
  no a su nombre: si el servidor cambia, vuelve a preguntar. Sus resultados se tratan como datos no
  confiables para reducir el riesgo de *prompt injection*.
- **Documentos (RAG).** Indexa carpetas con texto, Markdown, código y PDF. Combina búsqueda por
  vectores (`sqlite-vec`) y por texto (FTS5), y cita el archivo y la página o las líneas.
- **Memoria.** Guarda recuerdos que puedes ver, editar y borrar, y busca en conversaciones
  anteriores. Las conversaciones privadas no se indexan.
- **Voz.** Pulsar para hablar, con transcripción y lectura locales (Whisper, Piper, Kokoro o las
  voces de Windows). Es opcional.
- **Recordatorios y vigilancia de carpetas**, con avisos de Windows.

La memoria y los documentos solo los usa el modelo local: nunca se envían a un proveedor remoto.

## Cómo está diseñado

```
src/proyecto_y/
├── domain/         tipos puros: mensajes, errores y eventos de streaming
├── providers/      Ollama, Anthropic y APIs compatibles con OpenAI
├── orchestration/  conversación, contexto, enrutado y política de salida
├── boundary/       qué datos pueden salir de la PC
├── permissions/    qué carpetas puede tocar el modelo
├── tools/          herramientas locales
├── mcp/            cliente MCP y sus permisos
├── memory/         recuerdos y búsqueda híbrida en el historial
├── documents/      extracción, troceado, índice y vigilancia de carpetas
├── events/         recordatorios y vigilancias
├── voice/          motores de voz
├── storage/        SQLite: historial y auditoría
├── config/         configuración y claves
├── state/          qué está haciendo el asistente en cada momento
├── appearance/     catálogo de temas
└── app/            ventana PySide6
```

Algunas decisiones:

| Decisión | Por qué |
|---|---|
| El usuario elige cuándo usar un modelo remoto | En las mediciones, el modelo local sabía si algo era privado, pero no si una tarea lo superaba: 0 delegaciones útiles en 15 intentos |
| Si la revisión de privacidad falla, no se envía | Un fallo del clasificador no debe convertirse en una fuga |
| Capas verificadas con pruebas | Una prueba lee los `import` con `ast` y falla si, por ejemplo, `domain/` importa de otra capa |
| asyncio en su propio hilo, con un puente de señales a Qt | La ventana no se congela mientras el modelo responde |
| Claves en el Administrador de credenciales de Windows | Nunca se guardan en archivos de configuración |

Las mediciones están en [`docs/mediciones`](docs/mediciones): modelos locales en una GPU AMD,
embeddings, voz y búsqueda en documentos.

## Instalación

Necesitas Windows 11, Python 3.12 y, para el modelo local, [Ollama](https://ollama.com) y una GPU con
8 GB de VRAM o más. Sin GPU funciona con proveedores remotos.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"            # agrega ,voz dentro de los corchetes para usar la voz

ollama pull qwen3.5:9b             # modelo de chat
ollama pull bge-m3                 # búsqueda por parecido en memoria y documentos

python scripts/chat.py --crear-config
python scripts/keys.py poner anthropic    # solo si usas un proveedor remoto
proyecto-y
```

`--crear-config` crea `proveedores.toml` en `%LOCALAPPDATA%\proyecto_y`. Ahí se configuran los modelos,
la voz, la memoria, los documentos y los servidores MCP; el archivo trae cada opción comentada. El
primer proveedor de la lista es el que se usa por defecto.

También hay una versión para la terminal: `python scripts/chat.py`.

## Pruebas

```powershell
pytest                    # no necesita GPU, red ni micrófono
pytest -m integration     # usa Ollama o las claves guardadas
ruff check .
mypy
```

## Limitaciones

- Solo funciona en Windows.
- No lee documentos de Office ni PDF escaneados: no hay OCR.
- De los PDF se extrae el texto, pero las tablas no se reconstruyen.

## Uso de IA en el desarrollo

Desarrollé este proyecto con ayuda de Claude Code. La mayor parte del código se escribió así, a partir
de especificaciones, mediciones y pruebas.

## Licencia

[MIT](LICENSE).

Los iconos son de [Lucide](https://lucide.dev) (ISC) y algunos derivan de Feather (MIT); los avisos están
en [`LICENCIA.txt`](src/proyecto_y/app/icons/LICENCIA.txt).
