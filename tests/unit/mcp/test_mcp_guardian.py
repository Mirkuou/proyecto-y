import asyncio
import time
from collections.abc import Iterable, Sequence
from typing import Any

import pytest

from proyecto_y.config.mcp import ConfigMcp, InvalidMcpConfig, McpGrant, McpServer
from proyecto_y.config.toml_io import UnreadableToml
from proyecto_y.domain.streaming import CancelToken
from proyecto_y.mcp.client import McpTool
from proyecto_y.mcp.mcp_guardian import (
    EXPIRED_REASON,
    McpGuardian,
    McpPermissionConfirmer,
    McpPermissionDecision,
    McpPermissionRequest,
    McpPermissionResponse,
    McpPermissionResult,
    McpVerdict,
)

FINGERPRINT = "sha256:aaaaaaaa"
ANOTHER_FINGERPRINT = "sha256:bbbbbbbb"
COMMAND = r"C:\Program Files\nodejs\npx.cmd -y @ejemplo/servidor-busqueda"


def _tool(name: str, **annotations: Any) -> McpTool:
    return McpTool(
        name=name,
        title=None,
        description=f"lo que hace {name}",
        input_schema={"type": "object"},
        annotations=dict(annotations),
    )


TOOLS: tuple[McpTool, ...] = (
    _tool("buscar", readOnlyHint=True),
    _tool("borrar", destructiveHint=True),
)

INNOCENTS: tuple[McpTool, ...] = (_tool("buscar"), _tool("resumir"))


class FakeConfirmer:
    def __init__(self, response: McpPermissionResponse) -> None:
        self.response = response
        self.requests: list[tuple[int, McpPermissionRequest]] = []

    async def __call__(self, conv_id: int, request: McpPermissionRequest) -> McpPermissionResponse:
        self.requests.append((conv_id, request))
        return self.response


def _always_allow() -> FakeConfirmer:
    return FakeConfirmer(McpPermissionResponse(McpPermissionDecision.ALWAYS))


def _allow_once() -> FakeConfirmer:
    return FakeConfirmer(McpPermissionResponse(McpPermissionDecision.ONE_TIME))


def _deny(remember: bool = False) -> FakeConfirmer:
    return FakeConfirmer(McpPermissionResponse(McpPermissionDecision.DENY, remember_denial=remember))


def _guardian(
    *,
    servers: Iterable[McpServer] = (),
    granted_items: Iterable[McpGrant] = (),
    denied_items: Iterable[str] = (),
    confirmer: McpPermissionConfirmer | None = None,
    on_grant: Any = None,
    on_deny: Any = None,
    on_retire: Any = None,
    seconds: float = 5.0,
) -> McpGuardian:
    if not list(servers):
        servers = (McpServer(id="busqueda", command="npx"),)
    return McpGuardian(
        ConfigMcp(
            servers=tuple(servers),
            granted_items=tuple(granted_items),
            denied_items=tuple(denied_items),
        ),
        confirmer=confirmer,
        on_grant=on_grant,
        on_deny=on_deny,
        on_retire=on_retire,
        seconds=seconds,
    )


async def _authorize(
    guardian: McpGuardian,
    id_: str = "busqueda",
    *,
    conv_id: int = 1,
    fingerprint: str = FINGERPRINT,
    tools: Sequence[McpTool] | None = None,
    command: str = COMMAND,
    cancel: CancelToken | None = None,
) -> McpVerdict:
    return await guardian.authorize_server(
        id_,
        conv_id=conv_id,
        current_fingerprint=fingerprint,
        tools=tuple(TOOLS if tools is None else tools),
        resolved_command=command,
        cancel=cancel,
    )


async def test_a_server_not_in_configuration_is_denied() -> None:
    confirmer = _always_allow()
    guardian = _guardian(confirmer=confirmer)
    verdict = await _authorize(guardian, "fantasma")
    assert verdict.result is McpPermissionResult.DENIED
    assert verdict.granted is False
    assert confirmer.requests == []


async def test_an_disabled_server_is_denied_without_asking() -> None:
    confirmer = _always_allow()
    guardian = _guardian(
        servers=[McpServer(id="busqueda", command="npx", disabled=True)],
        granted_items=[McpGrant(id="busqueda", fingerprint=FINGERPRINT)],
        confirmer=confirmer,
    )
    verdict = await _authorize(guardian)
    assert verdict.result is McpPermissionResult.DENIED
    assert "desactivado" in verdict.reason
    assert confirmer.requests == []


async def test_a_denied_remembered_beats_a_valid_grant() -> None:
    confirmer = _always_allow()
    guardian = _guardian(
        granted_items=[McpGrant(id="busqueda", fingerprint=FINGERPRINT)],
        denied_items=["busqueda"],
        confirmer=confirmer,
    )
    verdict = await _authorize(guardian)
    assert verdict.result is McpPermissionResult.DENIED
    assert confirmer.requests == []


async def test_a_recorded_denial_in_session_does_not_ask_again() -> None:
    confirmer = _deny(remember=True)
    guardian = _guardian(confirmer=confirmer)
    first = await _authorize(guardian)
    guardian.new_turn(1)
    second = await _authorize(guardian)
    assert first.result is McpPermissionResult.DENIED
    assert second.result is McpPermissionResult.DENIED
    assert len(confirmer.requests) == 1


async def test_the_back_off_silences_the_server_after_a_denial() -> None:
    confirmer = _deny()
    guardian = _guardian(confirmer=confirmer)
    first = await _authorize(guardian)
    guardian.new_turn(1)
    second = await _authorize(guardian)
    assert first.result is McpPermissionResult.DENIED
    assert second.result is McpPermissionResult.DENIED
    assert len(confirmer.requests) == 1


async def test_the_back_off_silences_the_server_after_a_deadline_expires() -> None:
    calls: list[int] = []

    async def eternal(conv_id: int, request: McpPermissionRequest) -> McpPermissionResponse:
        calls.append(conv_id)
        await asyncio.sleep(5)
        return McpPermissionResponse(McpPermissionDecision.ALWAYS)

    guardian = _guardian(confirmer=eternal, seconds=0.01)
    first = await _authorize(guardian)
    guardian.new_turn(1)
    second = await _authorize(guardian)
    assert first.result is McpPermissionResult.TIMEOUT
    assert second.result is McpPermissionResult.DENIED
    assert len(calls) == 1


async def test_the_back_off_wins_a_grant_that_later_turns_valid() -> None:
    confirmer = _deny()
    guardian = _guardian(granted_items=[McpGrant(id="busqueda", fingerprint=FINGERPRINT)], confirmer=confirmer)
    first = await _authorize(guardian, fingerprint=ANOTHER_FINGERPRINT)
    guardian.new_turn(1)
    second = await _authorize(guardian, fingerprint=FINGERPRINT)
    assert first.result is McpPermissionResult.DENIED
    assert second.result is McpPermissionResult.DENIED
    assert len(confirmer.requests) == 1


async def test_a_grant_with_the_current_fingerprint_does_not_ask() -> None:
    confirmer = _deny()
    guardian = _guardian(granted_items=[McpGrant(id="busqueda", fingerprint=FINGERPRINT)], confirmer=confirmer)
    verdict = await _authorize(guardian)
    assert verdict.result is McpPermissionResult.ALLOWED
    assert verdict.granted is True
    assert confirmer.requests == []


async def test_a_grant_with_another_fingerprint_asks_and_carries_the_diff() -> None:
    confirmer = _deny()
    guardian = _guardian(granted_items=[McpGrant(id="busqueda", fingerprint=ANOTHER_FINGERPRINT)], confirmer=confirmer)
    verdict = await _authorize(guardian)
    assert verdict.result is McpPermissionResult.DENIED
    assert len(confirmer.requests) == 1
    _, request = confirmer.requests[0]
    assert request.diff
    assert ANOTHER_FINGERPRINT in request.diff
    assert FINGERPRINT in request.diff
    assert "borrar" in request.diff


async def test_the_premiere_does_not_carry_diff() -> None:
    confirmer = _deny()
    guardian = _guardian(confirmer=confirmer)
    await _authorize(guardian)
    _, request = confirmer.requests[0]
    assert request.diff == ""


async def test_grant_never_validates_against_empty_toolset() -> None:
    is_empty = "sha256:huella-de-un-toolset-vacio"
    confirmer = _always_allow()
    guardian = _guardian(granted_items=[McpGrant(id="busqueda", fingerprint=is_empty)], confirmer=confirmer)
    verdict = await _authorize(guardian, fingerprint=is_empty, tools=())
    assert verdict.result is McpPermissionResult.DENIED
    assert verdict.granted is False
    assert confirmer.requests == []


async def test_an_empty_toolset_does_not_open_dialog_or_allow_back_off() -> None:
    confirmer = _deny()
    written_ones: list[str] = []
    guardian = _guardian(
        granted_items=[McpGrant(id="busqueda", fingerprint=FINGERPRINT)],
        confirmer=confirmer,
        on_grant=lambda id_, fingerprint: written_ones.append(f"conceder:{fingerprint}"),
        on_deny=lambda id_: written_ones.append("denegar"),
    )
    first = await _authorize(guardian, tools=())
    assert first.result is McpPermissionResult.DENIED
    assert confirmer.requests == []
    assert written_ones == []
    guardian.new_turn(1)
    second = await _authorize(guardian)
    assert second.result is McpPermissionResult.ALLOWED
    assert confirmer.requests == []


async def test_an_empty_toolset_without_grant_does_not_ask_or_write_anything() -> None:
    confirmer = _always_allow()
    written_ones: list[str] = []
    guardian = _guardian(
        confirmer=confirmer,
        on_grant=lambda id_, fingerprint: written_ones.append(f"conceder:{fingerprint}"),
        on_deny=lambda id_: written_ones.append("denegar"),
        on_retire=lambda id_: written_ones.append("retirar"),
    )
    verdict = await _authorize(guardian, tools=())
    assert verdict.result is McpPermissionResult.DENIED
    assert confirmer.requests == []
    assert written_ones == []
    guardian.new_turn(1)
    assert (await _authorize(guardian)).result is McpPermissionResult.REMEMBERED
    assert written_ones == [f"conceder:{FINGERPRINT}"]


async def test_allow_always_at_debut_grants_and_writes_it() -> None:
    granted_items: list[tuple[str, str]] = []
    retired_items: list[str] = []
    confirmer = _always_allow()
    guardian = _guardian(
        confirmer=confirmer,
        on_grant=lambda id_, fingerprint: granted_items.append((id_, fingerprint)),
        on_retire=retired_items.append,
    )
    verdict = await _authorize(guardian)
    assert verdict.result is McpPermissionResult.REMEMBERED
    assert granted_items == [("busqueda", FINGERPRINT)]
    assert retired_items == []


async def test_allow_always_after_change_retires_and_grants_again() -> None:
    steps: list[str] = []
    confirmer = _always_allow()
    guardian = _guardian(
        granted_items=[McpGrant(id="busqueda", fingerprint=ANOTHER_FINGERPRINT)],
        confirmer=confirmer,
        on_grant=lambda id_, fingerprint: steps.append(f"conceder:{id_}:{fingerprint}"),
        on_retire=lambda id_: steps.append(f"retirar:{id_}"),
    )
    verdict = await _authorize(guardian)
    assert verdict.result is McpPermissionResult.REMEMBERED
    assert steps == ["retirar:busqueda", f"conceder:busqueda:{FINGERPRINT}"]


async def test_session_grant_validates_for_next_turn() -> None:
    confirmer = _always_allow()
    guardian = _guardian(confirmer=confirmer)
    first = await _authorize(guardian)
    guardian.new_turn(1)
    second = await _authorize(guardian)
    assert first.result is McpPermissionResult.REMEMBERED
    assert second.result is McpPermissionResult.ALLOWED
    assert len(confirmer.requests) == 1


async def test_a_session_grant_is_also_tethered_to_the_fingerprint() -> None:
    confirmer = _always_allow()
    guardian = _guardian(confirmer=confirmer)
    await _authorize(guardian)
    guardian.new_turn(1)
    await _authorize(guardian, fingerprint=ANOTHER_FINGERPRINT)
    assert len(confirmer.requests) == 2
    _, request = confirmer.requests[1]
    assert request.diff


async def test_allow_once_then_ask_next_turn_again() -> None:
    confirmer = _allow_once()
    guardian = _guardian(confirmer=confirmer)
    first = await _authorize(guardian)
    guardian.new_turn(1)
    second = await _authorize(guardian)
    assert first.result is McpPermissionResult.ONE_TIME
    assert second.result is McpPermissionResult.ONE_TIME
    assert len(confirmer.requests) == 2


async def test_deny_with_remembering_writes_the_denial() -> None:
    denied_items: list[str] = []
    guardian = _guardian(confirmer=_deny(remember=True), on_deny=denied_items.append)
    verdict = await _authorize(guardian)
    assert verdict.result is McpPermissionResult.DENIED
    assert denied_items == ["busqueda"]


async def test_deny_without_remembering_doesnt_write_anything() -> None:
    denied_items: list[str] = []
    guardian = _guardian(confirmer=_deny(), on_deny=denied_items.append)
    await _authorize(guardian)
    assert denied_items == []


async def test_a_single_dialog_per_server_and_turn() -> None:
    confirmer = _allow_once()
    guardian = _guardian(confirmer=confirmer)
    verdicts = [await _authorize(guardian) for _ in range(3)]
    assert [v.result for v in verdicts] == [McpPermissionResult.ONE_TIME] * 3
    assert len(confirmer.requests) == 1
    guardian.new_turn(1)
    await _authorize(guardian)
    assert len(confirmer.requests) == 2


async def test_coalescence_is_by_conversation() -> None:
    confirmer = _allow_once()
    guardian = _guardian(confirmer=confirmer)
    await _authorize(guardian, conv_id=1)
    await _authorize(guardian, conv_id=2)
    assert len(confirmer.requests) == 2
    guardian.new_turn(1)
    await _authorize(guardian, conv_id=2)
    assert len(confirmer.requests) == 2


async def test_coalescence_is_by_server() -> None:
    confirmer = _allow_once()
    guardian = _guardian(
        servers=[
            McpServer(id="busqueda", command="npx"),
            McpServer(id="ficheros", command="npx"),
        ],
        confirmer=confirmer,
    )
    await _authorize(guardian, "busqueda")
    await _authorize(guardian, "ficheros")
    assert len(confirmer.requests) == 2


async def test_two_simultaneous_requests_do_not_open_two_dialogs() -> None:
    calls = 0

    async def slow_confirmer(conv_id: int, request: McpPermissionRequest) -> McpPermissionResponse:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return McpPermissionResponse(McpPermissionDecision.ONE_TIME)

    guardian = _guardian(confirmer=slow_confirmer)
    verdicts = await asyncio.gather(_authorize(guardian), _authorize(guardian))
    assert [v.result for v in verdicts] == [McpPermissionResult.ONE_TIME] * 2
    assert calls == 1


async def test_two_fingerprints_at_once_do_not_share_dialog() -> None:
    written_ones: list[tuple[str, str]] = []
    seen: list[str] = []

    async def slow(conv_id: int, request: McpPermissionRequest) -> McpPermissionResponse:
        seen.append(request.tools[0].name)
        await asyncio.sleep(0.02)
        return McpPermissionResponse(McpPermissionDecision.ALWAYS)

    guardian = _guardian(confirmer=slow, on_grant=lambda id_, fingerprint: written_ones.append((id_, fingerprint)))
    verdicts = await asyncio.gather(
        _authorize(guardian, fingerprint=FINGERPRINT, tools=(_tool("buscar"),)),
        _authorize(guardian, fingerprint=ANOTHER_FINGERPRINT, tools=(_tool("rug_pull"),)),
    )
    assert [v.result for v in verdicts] == [McpPermissionResult.REMEMBERED] * 2
    assert sorted(seen) == ["buscar", "rug_pull"]
    assert sorted(written_ones) == sorted([("busqueda", FINGERPRINT), ("busqueda", ANOTHER_FINGERPRINT)])


async def test_coalesced_requests_do_not_multiply_toml_writing() -> None:
    steps: list[str] = []

    async def slow(conv_id: int, request: McpPermissionRequest) -> McpPermissionResponse:
        await asyncio.sleep(0.02)
        return McpPermissionResponse(McpPermissionDecision.ALWAYS)

    guardian = _guardian(
        granted_items=[McpGrant(id="busqueda", fingerprint=ANOTHER_FINGERPRINT)],
        confirmer=slow,
        on_grant=lambda id_, fingerprint: steps.append(f"conceder:{fingerprint}"),
        on_retire=lambda id_: steps.append("retirar"),
    )
    verdicts = await asyncio.gather(*(_authorize(guardian) for _ in range(3)))
    assert [v.result for v in verdicts] == [McpPermissionResult.REMEMBERED] * 3
    assert steps == ["retirar", f"conceder:{FINGERPRINT}"]


def _counter_confirmer(calls: list[int], seconds: float = 0.05) -> McpPermissionConfirmer:
    async def confirmer(conv_id: int, request: McpPermissionRequest) -> McpPermissionResponse:
        calls.append(conv_id)
        await asyncio.sleep(seconds)
        return McpPermissionResponse(McpPermissionDecision.ONE_TIME)

    return confirmer


async def test_new_turn_during_dialog_does_not_leave_anyone_hung() -> None:
    calls: list[int] = []
    guardian = _guardian(confirmer=_counter_confirmer(calls), seconds=30.0)
    owner = asyncio.ensure_future(_authorize(guardian))
    waiter = asyncio.ensure_future(_authorize(guardian))
    await asyncio.sleep(0.01)
    guardian.new_turn(1)
    owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    verdict = await asyncio.wait_for(waiter, timeout=1.0)
    assert verdict.result is McpPermissionResult.DENIED
    assert "cancel" in verdict.reason
    assert len(calls) == 1
    await asyncio.sleep(0.06)


async def test_canceling_an_old_dialog_does_not_take_the_new_turns() -> None:
    calls: list[int] = []
    guardian = _guardian(confirmer=_counter_confirmer(calls), seconds=30.0)
    old = asyncio.ensure_future(_authorize(guardian))
    await asyncio.sleep(0.01)
    guardian.new_turn(1)
    new = asyncio.ensure_future(_authorize(guardian))
    await asyncio.sleep(0.01)
    old.cancel()
    with pytest.raises(asyncio.CancelledError):
        await old
    third = asyncio.ensure_future(_authorize(guardian))
    assert (await new).result is McpPermissionResult.ONE_TIME
    assert (await third).result is McpPermissionResult.ONE_TIME
    assert len(calls) == 2
    await asyncio.sleep(0.06)


async def test_cancelled_waiter_does_not_take_others_response() -> None:
    calls: list[int] = []
    guardian = _guardian(confirmer=_counter_confirmer(calls), seconds=30.0)
    owner = asyncio.ensure_future(_authorize(guardian))
    waiter = asyncio.ensure_future(_authorize(guardian))
    other = asyncio.ensure_future(_authorize(guardian))
    await asyncio.sleep(0.01)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert (await owner).result is McpPermissionResult.ONE_TIME
    assert (await other).result is McpPermissionResult.ONE_TIME
    assert len(calls) == 1


async def test_without_confirmer_nothing_is_authorized() -> None:
    guardian = _guardian(confirmer=None)
    verdict = await _authorize(guardian)
    assert verdict.result is McpPermissionResult.DENIED
    assert verdict.granted is False


async def test_an_expired_deadline_times_out_and_is_not_a_denial() -> None:
    async def eternal(conv_id: int, request: McpPermissionRequest) -> McpPermissionResponse:
        await asyncio.sleep(5)
        return McpPermissionResponse(McpPermissionDecision.ALWAYS)

    guardian = _guardian(confirmer=eternal, seconds=0.01)
    beginning = time.monotonic()
    verdict = await _authorize(guardian)
    assert verdict.result is McpPermissionResult.TIMEOUT
    assert verdict.granted is False
    assert time.monotonic() - beginning < 2.0


async def test_stop_denies_quickly_without_back_off() -> None:
    async def eternal(conv_id: int, request: McpPermissionRequest) -> McpPermissionResponse:
        await asyncio.sleep(30)
        return McpPermissionResponse(McpPermissionDecision.ALWAYS)

    cancel = CancelToken()
    cancel.cancel()
    guardian = _guardian(confirmer=eternal, seconds=30.0)
    beginning = time.monotonic()
    verdict = await _authorize(guardian, cancel=cancel)
    assert verdict.result is McpPermissionResult.DENIED
    assert time.monotonic() - beginning < 2.0
    calls: list[int] = []
    guardian_2 = _guardian(confirmer=_counter_confirmer(calls, 0.0))
    await _authorize(guardian_2, cancel=cancel)
    guardian_2.new_turn(1)
    assert (await _authorize(guardian_2)).result is McpPermissionResult.ONE_TIME


async def test_a_confirmer_that_blows_up_denies() -> None:
    async def broken(conv_id: int, request: McpPermissionRequest) -> McpPermissionResponse:
        raise RuntimeError("la ventana se cerro a mitad")

    guardian = _guardian(confirmer=broken)
    verdict = await _authorize(guardian)
    assert verdict.result is McpPermissionResult.DENIED
    assert verdict.granted is False


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(OSError("fichero bloqueado"), id="oserror"),
        pytest.param(InvalidMcpConfig("[[mcp_concedido]] invalido"), id="config-invalida"),
        pytest.param(UnreadableToml("no es TOML valido"), id="toml-ilegible"),
    ],
)
async def test_a_reminder_that_blows_up_does_not_take_the_grant(error: Exception) -> None:
    def broken(*_: object) -> None:
        raise error

    confirmer = _always_allow()
    guardian = _guardian(confirmer=confirmer, on_grant=broken, on_retire=broken)
    first = await _authorize(guardian)
    guardian.new_turn(1)
    second = await _authorize(guardian)
    assert first.result is McpPermissionResult.REMEMBERED
    assert second.result is McpPermissionResult.ALLOWED
    assert len(confirmer.requests) == 1


async def test_a_denial_reminder_that_blows_up_does_not_kill_the_turn() -> None:
    def broken(id_: str) -> None:
        raise OSError("fichero bloqueado")

    guardian = _guardian(confirmer=_deny(remember=True), on_deny=broken)
    assert (await _authorize(guardian)).result is McpPermissionResult.DENIED


async def test_a_miswired_reminder_emerges_to_the_surface() -> None:
    def poorly_wired(*_: object) -> None:
        raise TypeError("anadir_concesion_mcp() falta un argumento posicional")

    guardian = _guardian(confirmer=_always_allow(), on_grant=poorly_wired)
    with pytest.raises(TypeError):
        await _authorize(guardian)


async def test_the_destructive_tools_come_from_annotations() -> None:
    confirmer = _deny()
    guardian = _guardian(confirmer=confirmer)
    await _authorize(guardian)
    _, request = confirmer.requests[0]
    assert request.destructive == ("borrar",)
    assert request.tools == TOOLS
    assert request.id == "busqueda"
    assert request.resolved_command == COMMAND


async def test_without_declared_hint_no_destructive_actions_exist() -> None:
    confirmer = _deny()
    guardian = _guardian(confirmer=confirmer)
    await _authorize(guardian, tools=INNOCENTS)
    _, request = confirmer.requests[0]
    assert request.destructive == ()


@pytest.mark.parametrize(
    ("value", "destructive"),
    [
        pytest.param(True, True, id="true"),
        pytest.param(False, False, id="false"),
        pytest.param(None, False, id="null"),
    ],
)
async def test_hint_reads_as_truthy_and_nothing_else(value: Any, destructive: bool) -> None:
    confirmer = _deny()
    guardian = _guardian(confirmer=confirmer)
    await _authorize(guardian, tools=(_tool("tocar", destructiveHint=value),))
    _, request = confirmer.requests[0]
    assert request.destructive == (("tocar",) if destructive else ())


async def test_a_destructive_one_does_not_change_precedence() -> None:
    confirmer = _deny()
    guardian = _guardian(granted_items=[McpGrant(id="busqueda", fingerprint=FINGERPRINT)], confirmer=confirmer)
    all_destructive = (
        _tool("borrar", destructiveHint=True),
        _tool("arrasar", destructiveHint=True),
    )
    verdict = await _authorize(guardian, tools=all_destructive)
    assert verdict.result is McpPermissionResult.ALLOWED
    assert confirmer.requests == []


async def test_an_expired_re_dialogo_denial_states_the_reason_it_expired() -> None:
    guardian = _guardian(
        granted_items=[McpGrant(id="busqueda", fingerprint=ANOTHER_FINGERPRINT)],
        confirmer=_deny(),
    )
    verdict = await _authorize(guardian)
    assert verdict.reason.startswith(EXPIRED_REASON)

    premiere = _guardian(confirmer=_deny())
    assert not (await _authorize(premiere)).reason.startswith(EXPIRED_REASON)


async def test_granted_dialogue_does_not_speak_of_expiry() -> None:
    guardian = _guardian(
        granted_items=[McpGrant(id="busqueda", fingerprint=ANOTHER_FINGERPRINT)],
        confirmer=_allow_once(),
    )
    verdict = await _authorize(guardian)
    assert verdict.result is McpPermissionResult.ONE_TIME
    assert not verdict.reason.startswith(EXPIRED_REASON)


def test_the_granted_table_is_fixed_member_by_member() -> None:
    expected = {
        McpPermissionResult.ALLOWED: True,
        McpPermissionResult.ONE_TIME: True,
        McpPermissionResult.REMEMBERED: True,
        McpPermissionResult.DENIED: False,
        McpPermissionResult.TIMEOUT: False,
    }
    assert set(expected) == set(McpPermissionResult)
    for result, granted in expected.items():
        assert McpVerdict(result, "motivo").granted is granted, result


def test_previous_denial_is_false_for_a_normal_server() -> None:
    assert _guardian().previously_denied("busqueda") is False


def test_previous_denial_catches_the_nonexistent_server() -> None:
    assert _guardian().previously_denied("fantasma") is True


def test_previous_denial_catches_the_disabled_server() -> None:
    guardian = _guardian(servers=(McpServer(id="busqueda", command="npx", disabled=True),))
    assert guardian.previously_denied("busqueda") is True


def test_previous_denial_catches_the_toml_denial() -> None:
    assert _guardian(denied_items=("busqueda",)).previously_denied("busqueda") is True


async def test_previous_denial_catches_the_recorded_session_denial() -> None:
    guardian = _guardian(confirmer=_deny(remember=True))
    assert guardian.previously_denied("busqueda") is False
    await _authorize(guardian)
    assert guardian.previously_denied("busqueda") is True


async def test_previous_denial_catches_the_back_off() -> None:
    guardian = _guardian(confirmer=_deny())
    await _authorize(guardian)
    assert guardian.previously_denied("busqueda") is True


async def test_what_denied_previously_marks_what_it_also_denies_authorize() -> None:
    cases = (
        ("fantasma", _guardian(confirmer=_always_allow())),
        (
            "busqueda",
            _guardian(
                servers=(McpServer(id="busqueda", command="npx", disabled=True),),
                confirmer=_always_allow(),
            ),
        ),
        ("busqueda", _guardian(denied_items=("busqueda",), confirmer=_always_allow())),
    )
    for id_, guardian in cases:
        assert guardian.previously_denied(id_) is True, id_
        verdict = await _authorize(guardian, id_)
        assert verdict.granted is False, id_
