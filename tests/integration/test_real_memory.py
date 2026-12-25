import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from proyecto_y.domain.memory import Fragment
from proyecto_y.memory.blocks import round_text
from proyecto_y.memory.index import Index
from proyecto_y.providers.embeddings import OllamaEmbedder
from proyecto_y.storage.db import load_vectors, open_db
from proyecto_y.storage.repositories import (
    ConversationRepository,
    FragmentsRepository,
    MemoryMeta,
    VectorsRepository,
)

pytestmark = pytest.mark.integration

BASE_URL = "http://127.0.0.1:11434"
MODEL = "bge-m3"
NORMAL_THRESHOLD = 0.9
HARD_THRESHOLD = 0.8

ROUNDS: tuple[tuple[int, str, str, str], ...] = (
    (
        1,
        "2026-07-02",
        "Al final vamos con SQLite para guardar el historial, nada de Postgres.",
        "Anotado: SQLite. Un fichero, escritura atómica y sin servidor.",
    ),
    (
        2,
        "2026-07-02",
        "La interfaz la hacemos con PySide6, PyQt6 nos obligaría a GPL.",
        "Correcto, PySide6 es LGPL y no arrastra la licencia.",
    ),
    (
        3,
        "2026-07-03",
        "Prefiero que me respondas corto y sin emojis.",
        "Entendido, respuestas breves y sin emojis.",
    ),
    (
        4,
        "2026-07-03",
        "Mi hermana Lucía cumple años el 14 de septiembre, recuérdamelo.",
        "Apuntado: cumpleaños de Lucía el 14 de septiembre.",
    ),
    (
        5,
        "2026-07-05",
        "Este fin de semana me voy a Málaga a ver a mis padres.",
        "Que vaya bien el viaje a Málaga.",
    ),
    (
        6,
        "2026-07-05",
        "El coche hace un ruido raro al frenar, tengo que llevarlo al taller.",
        "Conviene revisar pastillas y discos de freno cuanto antes.",
    ),
    (
        7,
        "2026-07-08",
        "El sub-proyecto 3d son los recordatorios y las vigilancias de carpetas.",
        "Vale: SP3d = eventos del sistema, recordatorios y vigilancias.",
    ),
    (
        8,
        "2026-07-08",
        "La tarjeta gráfica es una AMD y ROCm en Windows va regular.",
        "Sí, en Windows ROCm solo funciona bien para algunas cargas.",
    ),
    (
        9,
        "2026-07-10",
        "Estoy aprendiendo a tocar la guitarra, llevo dos meses.",
        "Dos meses ya es constancia; los acordes con cejilla llegan pronto.",
    ),
    (
        10,
        "2026-07-10",
        "Trabajo en una empresa de logística en Zaragoza, en el turno de tarde.",
        "Logística en Zaragoza, turno de tarde. Anotado.",
    ),
    (
        11,
        "2026-07-12",
        "Soy alérgico a los frutos secos, sobre todo a las nueces.",
        "Importante: alergia a frutos secos, especialmente nueces.",
    ),
    (
        12,
        "2026-07-12",
        "Para el modelo local usamos qwen3.5 de 9B sobre Ollama.",
        "qwen3.5:9b en Ollama, unos 46 tokens por segundo en tu GPU.",
    ),
    (
        13,
        "2026-07-15",
        "El certificado de firma de código cuesta dinero y tarda semanas.",
        "Por eso el empaquetado puede esperar mientras se use desde Python.",
    ),
    (
        14,
        "2026-07-15",
        "Quiero que el asistente se llame Nova.",
        "Desde ahora me presento como Nova.",
    ),
    (
        15,
        "2026-07-18",
        "Mi jefe se llama Roberto y odia las reuniones largas.",
        "Roberto, reuniones cortas. Tomo nota.",
    ),
    (
        16,
        "2026-07-18",
        "Uso Python 3.12, el de python.org, no el de la tienda de Microsoft.",
        "Python 3.12 de python.org; el de la Store da problemas al empaquetar.",
    ),
    (
        17,
        "2026-07-20",
        "Los fines de semana suelo jugar a la consola y no quiero que me molestes con avisos.",
        "Entendido: sin avisos mientras juegas los fines de semana.",
    ),
    (
        18,
        "2026-07-20",
        "Las claves de API van al Credential Manager de Windows, nunca a un fichero.",
        "Correcto: keyring sobre el Credential Manager, nada en TOML.",
    ),
    (
        19,
        "2026-07-22",
        "Tengo cita con el dentista el 3 de octubre a las 10.",
        "Cita dental: 3 de octubre, 10:00. Anotado.",
    ),
    (
        20,
        "2026-07-22",
        "La frontera de privacidad pide confirmación cuando detecta un DNI o un IBAN.",
        "Sí: patrones con checksum y un clasificador local, y el diálogo antes de salir.",
    ),
    (
        21,
        "2026-07-25",
        "Me gusta el café solo, sin azúcar, y lo tomo a media mañana.",
        "Café solo sin azúcar a media mañana. Anotado.",
    ),
    (
        22,
        "2026-07-25",
        "El gato se llama Bigotes y tiene tres años.",
        "Bigotes, tres años. Apuntado.",
    ),
    (
        23,
        "2026-07-28",
        "Los comentarios del código van en español sin tildes; los textos de usuario con tildes.",
        "Regla anotada: comentarios sin tildes, interfaz con tildes.",
    ),
    (
        24,
        "2026-07-28",
        "Para las pruebas Qt siempre offscreen, que no me robe el foco mientras juego.",
        "QT_QPA_PLATFORM=offscreen en las pruebas, siempre.",
    ),
    (
        25,
        "2026-08-01",
        "Estoy pensando en comprarme una bici eléctrica para ir al trabajo.",
        "Para Zaragoza en llano, una urbana con 50 km de autonomía sobra.",
    ),
    (
        26,
        "2026-08-01",
        "El plan del SP5 de voz tiene trece tareas y se hace en dos worktrees.",
        "SP5: 13 tareas, olas paralelas en dos worktrees.",
    ),
    (
        27,
        "2026-08-04",
        "Mi madre no se apaña con el móvil nuevo, le tengo que configurar el WhatsApp.",
        "Configurar WhatsApp en el móvil de tu madre. Apuntado.",
    ),
    (
        28,
        "2026-08-04",
        "Whisper con faster-whisper small en CPU tarda un segundo por frase.",
        "Un segundo por frase en CPU es aceptable para pulsar-para-hablar.",
    ),
    (
        29,
        "2026-08-07",
        "No uses nunca git stash, la pila es compartida entre worktrees.",
        "Regla: nada de git stash con worktrees.",
    ),
    (
        30,
        "2026-08-07",
        "Mi equipo de fútbol es el Zaragoza, sufro cada temporada.",
        "El Real Zaragoza. Anotado, con solidaridad.",
    ),
    (
        31,
        "2026-08-10",
        "La voz que más me gustó fue la de Kokoro em_alex, la de Piper suena robótica.",
        "Kokoro em_alex como voz natural; Piper como ligera.",
    ),
    (
        32,
        "2026-08-10",
        "Los toasts de Windows van con windows-toasts y un AUMID en HKCU.",
        "Toasts por windows-toasts con AUMID registrado en HKCU.",
    ),
    (
        33,
        "2026-08-13",
        "Tengo 34 años y vivo de alquiler en el barrio del Actur.",
        "34 años, alquiler en el Actur. Anotado.",
    ),
    (
        34,
        "2026-08-13",
        "Mi contraseña del router la cambié la semana pasada, no la apuntes.",
        "No la apunto.",
    ),
    (
        35,
        "2026-08-16",
        "El worktree del 3d se llama worktree-eventos-3d y tiene su propio venv.",
        "Cada worktree con su venv, o las pruebas ejercitan el código equivocado.",
    ),
    (
        36,
        "2026-08-16",
        "Hoy he corrido diez kilómetros en 52 minutos, mi mejor marca.",
        "10 km en 52 min, marca personal. Enhorabuena.",
    ),
)

CONSULTATIONS: tuple[tuple[str, frozenset[int]], ...] = (
    ("¿qué base de datos elegimos para el historial?", frozenset({1})),
    ("¿por qué no usamos PyQt?", frozenset({2})),
    ("¿cómo prefiero que me escribas?", frozenset({3})),
    ("¿cuándo es el cumpleaños de mi hermana?", frozenset({4})),
    ("¿qué te conté de Málaga?", frozenset({5})),
    ("¿qué le pasa a mi coche?", frozenset({6})),
    ("¿qué es el SP3d?", frozenset({7})),
    ("¿tengo alguna alergia?", frozenset({11})),
    ("¿cómo se llama mi jefe?", frozenset({15})),
    ("¿cuándo tengo el dentista?", frozenset({19})),
    ("¿cómo tomo el café?", frozenset({21})),
    ("¿cómo se llama mi gato?", frozenset({22})),
    ("¿qué voz me gustó más para leer en alto?", frozenset({31})),
    ("¿dónde vivo?", frozenset({33})),
    ("¿de qué equipo soy?", frozenset({30})),
    ("¿qué regla hay sobre stash?", frozenset({29})),
    ("¿dónde trabajo y en qué turno?", frozenset({10})),
    ("¿qué instrumento estoy aprendiendo?", frozenset({9})),
)

DIFFICULT_CONSULTATIONS: tuple[tuple[str, frozenset[int]], ...] = (
    ("¿qué motor de persistencia acordamos?", frozenset({1})),
    ("¿qué toolkit gráfico usamos y por qué no el otro?", frozenset({2})),
    ("¿qué estilo de redacción quiero?", frozenset({3})),
    ("¿cuándo felicito a mi hermana?", frozenset({4})),
    ("¿qué avería tiene mi vehículo?", frozenset({6})),
    ("¿qué comida debo evitar?", frozenset({11})),
    ("¿quién manda en mi trabajo y qué le molesta?", frozenset({15})),
    ("¿qué mascota tengo?", frozenset({22})),
    ("¿qué deporte hice hoy y qué tiempo hice?", frozenset({36})),
    ("¿en qué ciudad está mi curro?", frozenset({10})),
)

K = 3
K_PRODUCTION = 4
NOW = datetime.fromisoformat(ROUNDS[-1][1]).replace(tzinfo=UTC) + timedelta(days=1)


def _ollama_with_bge_m_3() -> bool:
    try:
        response = httpx.get(f"{BASE_URL}/api/tags", timeout=2.0)
        response.raise_for_status()
        models = response.json()["models"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return False
    return any(str(m.get("name", "")).startswith(MODEL) for m in models)


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = open_db(tmp_path / "memoria_real.db")
    assert load_vectors(connection) is None
    try:
        yield connection
    finally:
        connection.close()


def _index_corpus(conn: sqlite3.Connection) -> dict[int, int]:
    conversations = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    by_date: dict[str, int] = {}
    round_of: dict[int, int] = {}
    for identifier, date, user, assistant in ROUNDS:
        if date not in by_date:
            by_date[date] = conversations.create(f"Charla del {date}")
        moment = datetime.fromisoformat(date).replace(hour=12, tzinfo=UTC)
        fragment_id = fragments.add(by_date[date], identifier, round_text(user, assistant), moment)
        assert fragment_id is not None
        round_of[fragment_id] = identifier
    return round_of


async def _recall(
    index: Index[Fragment],
    round_of: dict[int, int],
    consultations: tuple[tuple[str, frozenset[int]], ...],
    k: int,
) -> tuple[float, list[str]]:
    hits = 0
    failures: list[str] = []
    for consultation, relevant in consultations:
        chosen_ones, no_vectors = await index.search(consultation, exclude_conv=None, exclude_from=None, k=k)
        assert no_vectors is False, f"sin vectores en {consultation!r}: {index.state().error}"
        rounds = [round_of[f.id] for f in chosen_ones]
        if relevant & set(rounds):
            hits += 1
        else:
            failures.append(f"  falla@{k}: {consultation!r} -> rondas {rounds}")
    return hits / len(consultations), failures


async def test_recall_with_bge_m3_real(conn: sqlite3.Connection) -> None:
    if not _ollama_with_bge_m_3():
        pytest.skip(f"Ollama no responde en {BASE_URL} o no tiene {MODEL} (`ollama pull bge-m3`)")
    meta = MemoryMeta(conn)
    embedder = OllamaEmbedder(MODEL, BASE_URL)
    index = Index(
        FragmentsRepository(conn),
        VectorsRepository(conn, meta).for_("fragmentos"),
        meta,
        embedder,
        clock=lambda: NOW,
    )
    try:
        round_of = _index_corpus(conn)
        index.prepare()
        batches = 0
        while await index.vectorize_pending_once():
            batches += 1
        state = index.state()
        assert state.error == "", state.error
        assert (state.fragments, state.pending_ones) == (len(ROUNDS), 0)
        assert state.dims == 1024

        measured = {}
        for k in (K, K_PRODUCTION):
            measured[k] = (
                await _recall(index, round_of, CONSULTATIONS, k),
                await _recall(index, round_of, DIFFICULT_CONSULTATIONS, k),
            )
    finally:
        await index.close()

    report = [
        "",
        f"== memoria real: {MODEL} ({state.dims} dims), {len(ROUNDS)} rondas en {batches} lotes",
    ]
    for k, ((normal, failures_n), (difficult, failures_d)) in measured.items():
        report += [
            f"   recall@{k} normales  {normal:.2f} ({len(CONSULTATIONS)} consultas)",
            *failures_n,
            f"   recall@{k} dificiles {difficult:.2f} ({len(DIFFICULT_CONSULTATIONS)} consultas)",
            *failures_d,
        ]
    print("\n".join(report))
    for k, ((normal, _n), (difficult, _d)) in measured.items():
        assert normal >= NORMAL_THRESHOLD, f"k={k}" + "\n".join(report)
        assert difficult >= HARD_THRESHOLD, f"k={k}" + "\n".join(report)
