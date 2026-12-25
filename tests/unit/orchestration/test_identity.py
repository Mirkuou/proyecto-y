from datetime import UTC, datetime

from proyecto_y.config.assistant import AssistantConfig
from proyecto_y.domain.messages import Role
from proyecto_y.orchestration.identity import Identity, local_message, remote_message
from proyecto_y.providers.estimation import estimate_tokens
from proyecto_y.providers.fake import FakeProvider

NOW = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)
CONFIG = AssistantConfig(name="Nova", tone="directo")
PROVIDERS = [("local", False), ("anthropic", True), ("openai", True)]


def test_local_receives_full_block() -> None:
    message = local_message(CONFIG, PROVIDERS, has_consultation=True, now=NOW)
    assert message.role is Role.SYSTEM
    text = message.plain_text()
    assert "Nova" in text and "directo" in text
    assert "anthropic" in text
    assert "confirmación" in text or "confirmacion" in text
    assert "consultar" in text


def test_no_consultation_mentioned() -> None:
    text = local_message(CONFIG, PROVIDERS, has_consultation=False, now=NOW).plain_text()
    assert "consultar" not in text


def test_remote_receives_only_minimum() -> None:
    text = remote_message(CONFIG).plain_text()
    assert "Nova" in text
    assert "anthropic" not in text and "openai" not in text and "local" not in text
    assert "frontera" not in text.lower() and "confirma" not in text.lower()
    assert "proveedor" not in text.lower()


def test_local_text_preserves_each_sentence_of_paragraph_s_4() -> None:
    text = local_message(CONFIG, PROVIDERS, has_consultation=True, now=NOW).plain_text()
    for fragment in (
        "en el ordenador",
        "tus propios conocimientos",
        "Por si te preguntan",
        "decide qué modelo atiende",
        "No sabes más detalles",
        "puede pedirle confirmación",
        "salvo que te pregunten",
        "fuera de ti",
    ):
        assert fragment in text
    assert "(remoto)" in text


def test_remote_text_preserves_tone_and_closing() -> None:
    text = remote_message(CONFIG).plain_text()
    assert "directo" in text
    assert "en el idioma de la pregunta" in text


def test_now_past_used_as_created_at() -> None:
    message = local_message(CONFIG, PROVIDERS, has_consultation=True, now=NOW)
    assert message.created_at == NOW


LIMIT_NAME = ("palabra " * 8)[:60].strip()

LIMIT_FIELD = ("palabra " * 25)[:200].strip()


def test_nominal_budget() -> None:
    message = local_message(CONFIG, PROVIDERS, has_consultation=True, now=NOW)
    assert estimate_tokens([message]) <= 340


def test_token_budget() -> None:
    config = AssistantConfig(name=LIMIT_NAME, tone=LIMIT_FIELD)
    items = [(f"proveedor-{i}", True) for i in range(8)] + [("local", False)]
    message = local_message(config, items, has_consultation=True, now=NOW)
    assert estimate_tokens([message]) <= 480
    assert estimate_tokens([remote_message(config)]) <= 270


def test_budget_with_adversarial_density_does_not_exploit() -> None:
    config = AssistantConfig(name="x" * 200, tone="y" * 200)
    items = [(f"proveedor-{i}", True) for i in range(8)] + [("local", False)]
    message = local_message(config, items, has_consultation=True, now=NOW)
    assert estimate_tokens([message]) <= 700


def test_inventory_resumes_after_limit() -> None:
    items = [(f"proveedor-{i}", True) for i in range(9)]
    text = local_message(CONFIG, items, has_consultation=True, now=NOW).plain_text()
    for i in range(6):
        assert f"proveedor-{i}" in text
    for i in range(6, 9):
        assert f"proveedor-{i}" not in text
    assert "y 3 más" in text


def test_empty_inventory_does_not_allow_broken_prosa() -> None:
    text = local_message(CONFIG, [], has_consultation=False).plain_text()
    assert "Por si te preguntan" not in text
    assert "son ." not in text


def test_date_goes_to_end() -> None:
    text = local_message(CONFIG, PROVIDERS, has_consultation=True, now=NOW).plain_text()
    assert text.rstrip().endswith("01/09/2026")


def test_nothing_operative_in_the_prompt() -> None:
    text = local_message(CONFIG, PROVIDERS, has_consultation=True, now=NOW).plain_text()
    for forbidden in ("observar", "activo", "denegar", "marcado", "si_contiene", "120"):
        assert forbidden not in text


def test_identity_for_local_gives_full_block() -> None:
    identity = Identity(config=CONFIG, providers=tuple(PROVIDERS), has_consultation=True)
    text = identity.for_(FakeProvider(is_remote=False)).plain_text()
    assert "Nova" in text and "directo" in text
    assert "anthropic" in text
    assert "confirmación" in text or "confirmacion" in text
    assert "consultar" in text


def test_identity_for_remote_gives_minimum() -> None:
    identity = Identity(config=CONFIG, providers=tuple(PROVIDERS), has_consultation=True)
    text = identity.for_(FakeProvider(is_remote=True)).plain_text()
    assert "Nova" in text
    assert "anthropic" not in text and "openai" not in text and "local" not in text
    assert "frontera" not in text.lower() and "confirma" not in text.lower()
    assert "proveedor" not in text.lower()


BLOCK = "[resultado de memoria:recuerdos]\n- #7 (tú, 12/07/2026) algo\n[fin]"


def test_memory_block_comes_after_block_and_before_date() -> None:
    text = local_message(CONFIG, (), has_consultation=False, now=NOW, memory_block=BLOCK).plain_text()
    assert f"salvo que te pregunten.\n{BLOCK}\nFecha de hoy: " in text


def test_no_memory_block_text_is_always_the_same() -> None:
    no_parameter = local_message(CONFIG, PROVIDERS, has_consultation=True, now=NOW).plain_text()
    empty = local_message(CONFIG, PROVIDERS, has_consultation=True, now=NOW, memory_block="").plain_text()
    assert no_parameter == empty
    assert no_parameter.endswith("salvo que te pregunten. Fecha de hoy: 01/09/2026")


def test_identity_for_remote_does_not_pass_block_to_a_remote() -> None:
    identity = Identity(config=CONFIG, providers=tuple(PROVIDERS), has_consultation=True)
    assert BLOCK not in identity.for_(FakeProvider(is_remote=True), block=BLOCK).plain_text()
    assert BLOCK in identity.for_(FakeProvider(is_remote=False), block=BLOCK).plain_text()


def test_identity_for_no_block_continues_giving_always_text() -> None:
    identity = Identity(config=CONFIG, providers=tuple(PROVIDERS), has_consultation=True)
    local = FakeProvider(is_remote=False)
    assert identity.for_(local).plain_text() == identity.for_(local, block="").plain_text()
