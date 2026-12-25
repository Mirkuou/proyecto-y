from collections.abc import Iterator
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from proyecto_y.app.bridge import Engine
from proyecto_y.app.main_window import MainWindow
from proyecto_y.boundary.config import BoundaryConfig, boundary_config
from proyecto_y.boundary.policy import ConfirmationResponse, UserDecision
from proyecto_y.providers.catalog import ProviderCatalog
from proyecto_y.providers.fake import FakeProvider

ONLY_LOCAL = """
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
context_limit = 32768
"""

DNI = "mi dni es 12345678Z"


@pytest.fixture
def engine(tmp_path: Path, qapp: object) -> Iterator[Engine]:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)
    m.start_up()
    yield m
    m.shut_down()


def _install(
    engine: Engine,
    config: BoundaryConfig,
    *,
    house_deltas: tuple[str, ...] = ("respuesta local",),
    cloud_deltas: tuple[str, ...] = ("respuesta remota",),
) -> tuple[FakeProvider, FakeProvider]:
    home = FakeProvider(name="casa", is_remote=False, deltas=list(house_deltas), delta_delay=0.01)
    cloud = FakeProvider(name="nube", is_remote=True, deltas=list(cloud_deltas), delta_delay=0.01)
    catalog = ProviderCatalog({"casa": home, "nube": cloud})
    engine._on_engine(lambda: engine.services.use_catalog(catalog, config))
    return home, cloud


def _egresses(engine: Engine, conv: int) -> list[dict[str, object]]:
    return engine._on_engine(lambda: [dict(row) for row in engine.services._audit.for_conversation(conv)])


def test_builtin_observation_does_not_interrupt_and_leaves_its_trace(
    qtbot: QtBot, engine: Engine, qapp: object
) -> None:
    home, cloud = _install(engine, BoundaryConfig())
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None
    window.composer.selector.setCurrentIndex(window.composer.selector.findData("nube"))
    window.composer.box.setPlainText(DNI)

    requested_items: list[int] = []
    engine.requested_confirmation.connect(lambda c, _s: requested_items.append(c))
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        window.composer.button.click()

    assert requested_items == [], "en observar nada se interrumpe: no hay dialogo"
    assert cloud.calls == 1, "y el turno SALE de verdad, que es la contrapartida"
    assert home.calls == 0, "los patrones ya decidieron: no se paga el clasificador"

    row = engine.boundary_rows()[0]
    assert row["decision"] == "observado"
    assert row["modo"] == "observar"
    assert row["destino"] == "nube"
    assert row["disparador"] == "selector"
    assert "dni" in str(row["marcas"])
    assert "12345" in str(row["extracto"]) and "12345678Z" not in str(row["extracto"]), (
        "el extracto viaja TAPADO: esta tabla no guarda el dato crudo"
    )

    history = engine.history(conv)
    assert [m.provider for m in history] == [None, "nube"]

    egresses = _egresses(engine, conv)
    assert [f["proveedor"] for f in egresses] == ["nube"]
    tokens = egresses[0]["tokens_entrada"]
    assert isinstance(tokens, int) and tokens > 0
    assert engine.spending(conv_id=conv) == 0.0

    window.boundary_button.click()
    assert window.boundary.isVisible()
    assert window.boundary.table.rowCount() == 1
    window.boundary.chips["habria preguntado"].click()
    assert window.boundary.table.rowCount() == 1
    window.boundary.chips["se quedo"].click()
    assert window.boundary.table.rowCount() == 0, "en observar el contexto SI salio"


def test_active_respond_locally_reroutes_and_persists_with_provider(qtbot: QtBot, engine: Engine) -> None:
    config = boundary_config(
        {
            "delegacion": {"modo": "activo"},
            "regla": [
                {
                    "nombre": "revisiones al grande",
                    "si_contiene": ["revisa este codigo"],
                    "proveedor": "nube",
                }
            ],
        }
    )
    home, cloud = _install(engine, config)
    conv = engine.create_conversation("frontera")

    rerouted: list[tuple[int, str]] = []
    engine.rerouted.connect(lambda c, m: rerouted.append((c, m)))

    with qtbot.waitSignal(engine.requested_confirmation, timeout=5000) as captured:
        engine.send(conv, f"revisa este codigo, {DNI}", None)
    _conv_id, request = captured.args
    assert request.destination == "nube"
    assert cloud.calls == 0, "nada sale mientras se pregunta"

    with qtbot.waitSignals([engine.rerouted, engine.is_finished], timeout=5000):
        engine.answer_confirmation(conv, ConfirmationResponse(UserDecision.LOCAL))

    assert len(rerouted) == 1
    assert "local" in rerouted[0][1]
    assert cloud.calls == 0, "el turno no llego a cruzar la frontera"
    assert home.calls == 1

    history = engine.history(conv)
    assert [(m.role.value, m.provider) for m in history] == [
        ("user", None),
        ("assistant", "casa"),
    ]
    assert history[-1].plain_text() == "respuesta local"

    rows = engine.boundary_rows()
    assert len(rows) == 1, "el turno reencaminado al local no vuelve a cruzar la puerta"
    assert rows[0]["decision"] == "local"
    assert rows[0]["disparador"] == "regla:revisiones al grande"
    assert _egresses(engine, conv) == [], "no salio nada, asi que no hay salida que auditar"


def test_two_rules_with_different_destinations_first_wins_and_tie_is_recorded(qtbot: QtBot, engine: Engine) -> None:
    config = boundary_config(
        {
            "delegacion": {"modo": "activo"},
            "regla": [
                {
                    "nombre": "revisiones al grande",
                    "si_contiene": ["revisa este codigo"],
                    "proveedor": "nube",
                },
                {"nombre": "todo a casa", "si_contiene": ["revisa"], "proveedor": "casa"},
            ],
        }
    )
    home, cloud = _install(engine, config, house_deltas=("NO",))
    conv = engine.create_conversation("empate")

    requested_items: list[int] = []
    engine.requested_confirmation.connect(lambda c, _s: requested_items.append(c))
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.send(conv, "revisa este codigo por favor", None)

    assert requested_items == [], "nada que marcar: el turno limpio no pregunta"
    assert cloud.calls == 1, "gana la PRIMERA regla declarada, no la ultima"
    assert home.calls == 1, "y el clasificador se pago exactamente una vez (un mensaje)"

    row = engine.boundary_rows()[0]
    assert row["decision"] == "enviado"
    assert row["disparador"] == "regla:revisiones al grande | empate: todo a casa", (
        "el empate no se elige en silencio: viaja a la auditoria con el nombre de la regla que tambien coincidia"
    )
    assert engine.history(conv)[-1].provider == "nube"


def test_an_own_regex_with_deny_reroutes_without_asking(qtbot: QtBot, engine: Engine) -> None:
    config = boundary_config(
        {
            "delegacion": {"modo": "activo"},
            "marcado": [
                {
                    "nombre": "cosas del trabajo",
                    "regex": "ProyectoSecreto",
                    "accion": "denegar",
                }
            ],
        }
    )
    home, cloud = _install(engine, config)
    conv = engine.create_conversation("denegado")

    requested_items: list[int] = []
    engine.requested_confirmation.connect(lambda c, _s: requested_items.append(c))
    reasons: list[str] = []
    engine.rerouted.connect(lambda _c, m: reasons.append(m))

    with qtbot.waitSignals([engine.rerouted, engine.is_finished], timeout=5000):
        engine.send(conv, "resume el estado de ProyectoSecreto", "nube")

    assert requested_items == [], "denegar no pregunta: reencamina y se acabo"
    assert cloud.calls == 0
    assert home.calls == 1
    assert reasons and "nego" in reasons[0]

    row = engine.boundary_rows()[0]
    assert row["decision"] == "denegado"
    assert row["disparador"] == "selector", "el selector enruto, pero no consintio"
    assert "regex:cosas del trabajo->denegar" in str(row["marcas"])
    assert engine.history(conv)[-1].provider == "casa"


def test_choose_remote_by_hand_does_not_avoid_dialogue(qtbot: QtBot, engine: Engine, qapp: object) -> None:
    home, cloud = _install(engine, boundary_config({"delegacion": {"modo": "activo"}}))
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None
    window.composer.selector.setCurrentIndex(window.composer.selector.findData("nube"))
    window.composer.box.setPlainText(DNI)

    with qtbot.waitSignal(engine.requested_confirmation, timeout=5000):
        window.composer.button.click()
    qtbot.waitUntil(lambda: window._boundary_dialog is not None, timeout=5000)
    assert window._boundary_dialog is not None
    _dialog_conv, dialog = window._boundary_dialog
    assert "nube" in dialog.windowTitle()
    assert cloud.calls == 0

    with qtbot.waitSignals([engine.rerouted, engine.is_finished], timeout=5000):
        dialog.local_button.click()

    assert cloud.calls == 0, "el boton por defecto del dialogo nunca envia"
    assert home.calls == 1
    row = engine.boundary_rows()[0]
    assert row["decision"] == "local"
    assert row["disparador"] == "selector"
    assert engine.history(conv)[-1].provider == "casa"
