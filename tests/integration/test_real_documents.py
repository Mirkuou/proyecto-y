import io
import sqlite3
from collections.abc import Iterator, Sequence
from pathlib import Path

import httpx
import pytest

from proyecto_y.config.documents import DocumentsConfig
from proyecto_y.documents.documents import Documents
from proyecto_y.documents.sweeper import FolderState, Sweeper
from proyecto_y.domain.documents import Chunk
from proyecto_y.memory.index import Index
from proyecto_y.providers.embeddings import OllamaEmbedder
from proyecto_y.storage.db import load_vectors, open_db
from proyecto_y.storage.repositories import (
    ChunksRepository,
    DocumentsRepository,
    MemoryMeta,
    VectorsRepository,
)

pytestmark = pytest.mark.integration

BASE_URL = "http://127.0.0.1:11434"
MODEL = "bge-m3"

K = 3
HARD_THRESHOLD = 0.85
NORMAL_THRESHOLD = 1.0


CONTRACT = """# Contrato de arrendamiento de vivienda

## Fianza

La fianza pactada equivale a dos mensualidades de renta y se deposita en el
organismo autonómico correspondiente. Se devuelve en el plazo de un mes desde
la entrega de llaves, descontando los desperfectos que no sean del uso normal.

## Animales

Se permite la tenencia de un único animal de compañía de menos de quince kilos,
siempre que esté censado y no cause molestias acreditadas al vecindario.

## Obras

El arrendatario no puede realizar obras que modifiquen la configuración de la
vivienda sin consentimiento escrito del arrendador. Pintar las paredes de un
color distinto del blanco exige devolverlas a su estado original al terminar.

## Duración

El arrendamiento se pacta por tres años, prorrogables tácitamente por anualidades
hasta un máximo de cinco, salvo preaviso de treinta días.
"""

VACATIONS = """# Política de vacaciones

## Días disponibles

Cada persona dispone de veintitrés días laborables al año, que se devengan
proporcionalmente desde la fecha de incorporación.

## Cómo se solicitan

Las vacaciones se solicitan con quince días naturales de antelación a través de
la herramienta interna. La respuesta llega en un máximo de cinco días hábiles.

## Cómputo y caducidad

Los días no disfrutados se pueden trasladar hasta el treinta y uno de marzo del
año siguiente. Pasada esa fecha se pierden sin compensación económica.
"""

PRINTER = """# Manual de la impresora

## Atasco de papel

Abra la tapa frontal y retire el papel tirando siempre en el sentido de avance.
Tirar hacia atrás rompe la hoja y deja restos en el rodillo, que hay que sacar
con unas pinzas.

## Cambio de tóner

Cuando el indicador parpadea en ámbar quedan unas doscientas páginas. Retire el
cartucho agotado, agite el nuevo horizontalmente cinco veces y encájelo hasta
oír el clic.

## Conexión inalámbrica

Mantenga pulsado el botón de red seis segundos hasta que la luz azul parpadee y
elija la red desde el asistente del ordenador. No admite redes de cinco
gigahercios.
"""

DEPLOYMENT = """# Guía de despliegue

## Requisitos previos

Antes de empezar hay que tener acceso al almacén de artefactos y la variable de
entorno del entorno de destino escrita en el fichero local.

## Copia de seguridad

Se hace una copia completa de la base antes de aplicar ninguna migración. La
copia se guarda fuera de la máquina que se va a actualizar.

## Reversión

Si la comprobación posterior falla, se vuelve a la versión anterior con el
artefacto guardado y se restaura la copia. El tiempo objetivo es de quince
minutos.
"""

NOTES = """# Notas de la reunión del martes

Se acordó que la facturación del trimestre la revisa Marta antes del día diez.

El presupuesto de formación queda congelado hasta que cierre el ejercicio.

La sala pequeña se reserva por defecto para las entrevistas de la tarde.
"""

SECURE_PDF = (
    "Poliza de seguro del hogar",
    "Cobertura de danos por agua",
    "La poliza cubre las roturas de tuberias empotradas y los danos que",
    "causen en el propio domicilio y en los colindantes, con un limite de",
    "treinta mil euros por siniestro y una franquicia de ciento cincuenta.",
    "",
    "Quedan excluidas las humedades por condensacion y las filtraciones por",
    "terrazas y cubiertas que no se hayan mantenido.",
    "",
    "Robo fuera del domicilio",
    "Los objetos personales sustraidos fuera de la vivienda quedan cubiertos",
    "hasta seiscientos euros, siempre que se denuncie en las cuarenta y ocho",
    "horas siguientes.",
)

DOCUMENTS: dict[str, str] = {
    "contrato-alquiler.md": CONTRACT,
    "politica-vacaciones.md": VACATIONS,
    "manual-impresora.md": PRINTER,
    "guia-despliegue.md": DEPLOYMENT,
    "notas/reunion-martes.md": NOTES,
}

CONSULTATIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("¿cuánto es la fianza del alquiler?", ("fianza", "dos mensualidades")),
    ("¿cuántos días de vacaciones tengo al año?", ("veintitrés días",)),
    ("¿cómo se solicitan las vacaciones?", ("quince días naturales",)),
    ("¿qué hago si hay un atasco de papel?", ("atasco", "tapa frontal")),
    ("¿cómo cambio el tóner de la impresora?", ("tóner", "cartucho")),
    ("¿cuánto dura el arrendamiento?", ("tres años",)),
    ("¿qué cubre la póliza por daños por agua?", ("tuberias",)),
    ("¿qué pasa con los días de vacaciones que no gasto?", ("treinta y uno de marzo",)),
)

DIFFICULT: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("¿puedo llevarme al perro a vivir allí?", ("animal de compañía",)),
    ("¿puedo dejar el salón de otro tono sin pedir permiso al dueño?", ("Pintar las paredes",)),
    ("la impresora no encuentra mi router", ("cinco\ngigahercios", "botón de red")),
    ("¿cómo evito perder la información si el cambio sale mal?", ("copia completa",)),
    ("se ha ido todo al traste, ¿cómo vuelvo atrás?", ("versión anterior",)),
    ("¿quién se ocupa de comprobar lo que hemos cobrado?", ("Marta",)),
    ("me han robado la cartera en la calle, ¿lo pagan?", ("seiscientos euros",)),
    ("¿y si la humedad viene del techo de la terraza?", ("terrazas y cubiertas",)),
)


def _pdf(lines: Sequence[str]) -> bytes:
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    orders = ["BT", "/F1 12 Tf", "14 TL", "72 720 Td"]
    for line in lines:
        orders += [f"({line}) Tj", "T*"]
    orders.append("ET")
    stream = DecodedStreamObject()
    stream.set_data("\n".join(orders).encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    source = DictionaryObject()
    source[NameObject("/Type")] = NameObject("/Font")
    source[NameObject("/Subtype")] = NameObject("/Type1")
    source[NameObject("/BaseFont")] = NameObject("/Helvetica")
    sources = DictionaryObject()
    sources[NameObject("/F1")] = writer._add_object(source)
    resources = DictionaryObject()
    resources[NameObject("/Font")] = sources
    page[NameObject("/Resources")] = resources
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def _ollama_with_bge_m_3() -> bool:
    try:
        response = httpx.get(f"{BASE_URL}/api/tags", timeout=2.0)
        response.raise_for_status()
        models = response.json()["models"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return False
    return any(str(m.get("name", "")).startswith(MODEL) for m in models)


class _AllGranted:
    def reason_not_to_read(self, raw_text: str) -> str:
        return ""

    def reason_not_to_sweep(self, raw_text: str) -> str:
        return ""


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    root = tmp_path / "papeles"
    root.mkdir()
    for name, text in DOCUMENTS.items():
        destination = root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")
    (root / "poliza-hogar.pdf").write_bytes(_pdf(SECURE_PDF))
    return root


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = open_db(tmp_path / "documentos_real.db")
    assert load_vectors(connection) is None
    try:
        yield connection
    finally:
        connection.close()


def _recall(
    found_items: dict[str, list[Chunk]],
    consultations: tuple[tuple[str, tuple[str, ...]], ...],
) -> tuple[float, list[str]]:
    hits = 0
    failures: list[str] = []
    for question, expected_items in consultations:
        chunks = found_items[question]
        together = "\n".join(f"{t.section}\n{t.text}" for t in chunks).lower()
        if all(word.lower() in together for word in expected_items):
            hits += 1
        else:
            where = [f"{t.path}#{t.order}" for t in chunks]
            failures.append(f"  falla@{K}: {question!r} -> {where}")
    return hits / len(consultations), failures


async def test_recall_on_real_documents_with_bge_m_3(conn: sqlite3.Connection, folder: Path) -> None:
    if not _ollama_with_bge_m_3():
        pytest.skip(f"Ollama no responde en {BASE_URL} o no tiene {MODEL} (`ollama pull bge-m3`)")
    meta = MemoryMeta(conn)
    documents_repo_of = DocumentsRepository(conn)
    chunks_repo = ChunksRepository(conn)
    vectors = VectorsRepository(conn, meta)
    config = DocumentsConfig(folders=(folder,))
    embedder = OllamaEmbedder(MODEL, BASE_URL)
    index = Index(
        chunks_repo,
        vectors.for_("trozos"),
        meta,
        embedder,
        excludes_conversation=False,
    )
    facade = Documents(
        config,
        documents_repo_of,
        index,
        Sweeper(
            documents_repo_of,
            chunks_repo,
            vectors.for_("trozos"),
            config,
            index,
            permission=_AllGranted(),
        ),
        permission=_AllGranted(),
    )
    try:
        result = await facade.sweep(folder)
        assert result.state is FolderState.SWEPT, result
        assert result.failed_items == 0, result.errors

        index.prepare()
        batches = 0
        while await index.vectorize_pending_once():
            batches += 1
        state = index.state()
        assert state.error == "", state.error
        assert state.pending_ones == 0
        assert state.dims == 1024

        by_document = dict(
            conn.execute(
                "SELECT d.ruta, COUNT(*) FROM trozos t JOIN documentos d ON d.id = t.documento_id"
                " GROUP BY d.ruta ORDER BY d.ruta"
            ).fetchall()
        )
        found_items = {question: list(await facade.search(question, k=K)) for question, _ in CONSULTATIONS + DIFFICULT}
    finally:
        await index.close()

    normal, failures_n = _recall(found_items, CONSULTATIONS)
    difficult, failures_d = _recall(found_items, DIFFICULT)
    report = [
        "",
        f"== documentos reales: {MODEL} ({state.dims} dims),"
        f" {len(by_document)} documentos, {state.fragments} trozos en {batches} lotes",
        *(f"   {path}: {how_many} trozos" for path, how_many in by_document.items()),
        f"   recall@{K} normales  {normal:.2f} ({len(CONSULTATIONS)} consultas)",
        *failures_n,
        f"   recall@{K} difíciles {difficult:.2f} ({len(DIFFICULT)} consultas)",
        *failures_d,
    ]
    print("\n".join(report))
    assert len(by_document) == len(DOCUMENTS) + 1, report
    assert normal >= NORMAL_THRESHOLD, "\n".join(report)
    assert difficult >= HARD_THRESHOLD, "\n".join(report)


async def test_the_truth_pdf_is_extracted_by_pages(conn: sqlite3.Connection, folder: Path) -> None:
    documents_repo_of = DocumentsRepository(conn)
    chunks_repo = ChunksRepository(conn)
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    config = DocumentsConfig(folders=(folder,))

    class _Asleep:
        def wake(self) -> None: ...

    sweeper = Sweeper(
        documents_repo_of,
        chunks_repo,
        vectors.for_("trozos"),
        config,
        _Asleep(),
        permission=_AllGranted(),
    )
    await sweeper.sweep(folder)

    [(state, pages)] = conn.execute("SELECT estado, paginas FROM documentos WHERE ruta = 'poliza-hogar.pdf'").fetchall()
    assert (state, pages) == ("indexado", 1)
    dondes = [
        row[0]
        for row in conn.execute(
            "SELECT t.donde FROM trozos t JOIN documentos d ON d.id = t.documento_id WHERE d.ruta = 'poliza-hogar.pdf'"
        ).fetchall()
    ]
    assert dondes and all(d == "p. 1" for d in dondes), dondes


def test_without_ollama_corpus_remains_reproducible(folder: Path) -> None:
    assert sorted(p.name for p in folder.rglob("*") if p.is_file()) == [
        "contrato-alquiler.md",
        "guia-despliegue.md",
        "manual-impresora.md",
        "politica-vacaciones.md",
        "poliza-hogar.pdf",
        "reunion-martes.md",
    ]
    assert (folder / "poliza-hogar.pdf").read_bytes().startswith(b"%PDF-")
