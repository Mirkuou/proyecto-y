English | [Español](README.es.md)

# Proyecto Y

A personal desktop assistant for Windows. It chats with a local model (Ollama) or with remote ones
(Anthropic, OpenAI and compatible APIs), remembers things, searches your documents, uses tools over MCP
and speaks. The core idea is privacy: **nothing leaves your PC without being logged**.

Python 3.12 · PySide6 · asyncio · SQLite · Ollama · MCP

The interface, the code comments and the measurement notes are in Spanish.

![Proyecto Y answers, in Spanish, a question about a sample document using a local model, and shows the file and lines the answer came from](docs/demo.gif)

## What it does

- **Chat** with streaming answers, cancellation and model switching mid-conversation. The history is
  stored in SQLite and shared between the desktop window and the terminal.
- **Privacy boundary.** Before anything goes to a remote model, the whole context is checked: first with
  patterns that validate check digits (Spanish DNI and NIE, IBAN and card numbers), then with a local
  classifier. If something looks sensitive, it asks you. If you don't answer, nothing is sent.
- **Tools with permissions.** The local model can read files, but every folder needs your permission.
  Credential files (`.env`, keys, password managers) are protected.
- **MCP servers.** Permission is tied to the server's fingerprint (its command and its tools), not to its
  name: if the server changes, it asks again. Server results are treated as untrusted data to reduce the
  risk of prompt injection.
- **Documents (RAG).** Indexes folders with text, Markdown, code and PDF files. It combines vector search
  (`sqlite-vec`) with full-text search (FTS5), and cites the file and the page or lines.
- **Memory.** Stores memories you can view, edit and delete, and searches past conversations. Private
  conversations are not indexed.
- **Voice.** Push-to-talk, with local transcription and speech (Whisper, Piper, Kokoro or the Windows
  voices). Optional.
- **Reminders and folder watching**, with Windows notifications.

Only the local model uses memory and documents: they are never sent to a remote provider.

## How it is designed

```
src/proyecto_y/
├── domain/         pure types: messages, errors and streaming events
├── providers/      Ollama, Anthropic and OpenAI-compatible APIs
├── orchestration/  conversation, context, routing and egress policy
├── boundary/       which data may leave the PC
├── permissions/    which folders the model may touch
├── tools/          local tools
├── mcp/            MCP client and its permissions
├── memory/         memories and hybrid search over the history
├── documents/      extraction, chunking, indexing and folder watching
├── events/         reminders and watches
├── voice/          speech engines
├── storage/        SQLite: history and audit log
├── config/         settings and keys
├── state/          what the assistant is doing at each moment
├── appearance/     theme catalogue
└── app/            PySide6 window
```

Some decisions:

| Decision | Why |
|---|---|
| The user chooses when to use a remote model | In the measurements, the local model knew whether something was private, but not whether a task was beyond it: 0 useful delegations in 15 attempts |
| If the privacy check fails, nothing is sent | A classifier failure must not turn into a leak |
| Layers verified by tests | A test reads the `import` statements with `ast` and fails if, for example, `domain/` imports from another layer |
| asyncio on its own thread, with a signal bridge to Qt | The window does not freeze while the model is answering |
| Keys in Windows Credential Manager | They are never written to configuration files |

The measurements are in [`docs/mediciones`](docs/mediciones) (in Spanish): local models on an AMD GPU,
embeddings, voice and document search.

## Installation

You need Windows 11, Python 3.12 and, for the local model, [Ollama](https://ollama.com) and a GPU with
8 GB of VRAM or more. Without a GPU it works with remote providers.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"            # add ,voz inside the brackets to use voice

ollama pull qwen3.5:9b             # chat model
ollama pull bge-m3                 # similarity search in memory and documents

python scripts/chat.py --crear-config
python scripts/keys.py poner anthropic    # only if you use a remote provider
proyecto-y
```

`--crear-config` creates `proveedores.toml` in `%LOCALAPPDATA%\proyecto_y`. Models, voice, memory,
documents and MCP servers are configured there; every option comes with a comment. The first provider in
the list is the default.

There is also a terminal version: `python scripts/chat.py`.

## Tests

```powershell
pytest                    # needs no GPU, network or microphone
pytest -m integration     # uses Ollama or the stored keys
ruff check .
mypy
```

## Limitations

- It only runs on Windows.
- It does not read Office documents or scanned PDFs: there is no OCR.
- Text is extracted from PDFs, but tables are not reconstructed.

## Use of AI in development

I built this project with the help of Claude Code. Most of the code was written that way, from
specifications, measurements and tests.

## License

[MIT](LICENSE).

The icons come from [Lucide](https://lucide.dev) (ISC), and some derive from Feather (MIT); the notices are
in [`LICENCIA.txt`](src/proyecto_y/app/icons/LICENCIA.txt).
