import _winapi
import asyncio
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import pytest

from proyecto_y.config.permissions import InvalidPermissionsConfig, PermissionsConfig
from proyecto_y.domain.streaming import CancelToken
from proyecto_y.permissions.guardian import (
    DENIED_BEFORE_REASON,
    NOT_ALLOWED_REASON,
    Guardian,
    PermissionConfirmer,
    PermissionDecision,
    PermissionRequest,
    PermissionResponse,
    Result,
    Verdict,
)


class FakeConfirmer:
    def __init__(self, response: PermissionResponse) -> None:
        self.response = response
        self.requests: list[tuple[int, PermissionRequest]] = []

    async def __call__(self, conv_id: int, request: PermissionRequest) -> PermissionResponse:
        self.requests.append((conv_id, request))
        return self.response


def _always_allow() -> FakeConfirmer:
    return FakeConfirmer(PermissionResponse(PermissionDecision.ALWAYS))


def _allow_once() -> FakeConfirmer:
    return FakeConfirmer(PermissionResponse(PermissionDecision.ONE_TIME))


def _deny(remember: bool = False) -> FakeConfirmer:
    return FakeConfirmer(PermissionResponse(PermissionDecision.DENY, remember_denial=remember))


class Bank:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.profile = root / "perfil"
        self.appdata = self.profile / "AppData" / "Roaming"
        self.local = self.profile / "AppData" / "Local"
        self.work = root / "trabajo"
        for folder in (self.profile, self.appdata, self.local, self.work):
            folder.mkdir(parents=True, exist_ok=True)

    def file(self, relative: str, content: str = "x") -> Path:
        destination = self.root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
        return destination

    def folder(self, relative: str) -> Path:
        destination = self.root / relative
        destination.mkdir(parents=True, exist_ok=True)
        return destination

    def guardian(
        self,
        *,
        folders: Iterable[Path | str] = (),
        denied_folders: Iterable[Path | str] = (),
        cancel: Iterable[Path | str] = (),
        confirmer: PermissionConfirmer | None = None,
        own_items: Iterable[Path] = (),
        on_remember_folder: Callable[[str], None] | None = None,
        on_remember_denied: Callable[[str], None] | None = None,
        seconds: float = 5.0,
    ) -> Guardian:
        return Guardian(
            PermissionsConfig(
                folders=tuple(str(c) for c in folders),
                denied_folders=tuple(str(d) for d in denied_folders),
                override_protected=tuple(str(a) for a in cancel),
            ),
            own_paths=tuple(own_items),
            confirmer=confirmer,
            on_remember_folder=on_remember_folder,
            on_remember_denied=on_remember_denied,
            seconds=seconds,
        )


@pytest.fixture
def bank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Bank:
    created = Bank(tmp_path)
    monkeypatch.setenv("USERPROFILE", str(created.profile))
    monkeypatch.setenv("APPDATA", str(created.appdata))
    monkeypatch.setenv("LOCALAPPDATA", str(created.local))
    return created


async def _authorize(
    guardian: Guardian,
    path: Path | str,
    *,
    conv_id: int = 1,
    tool: str = "leer_fichero",
    cancel: CancelToken | None = None,
) -> Verdict:
    return await guardian.authorize(str(path), conv_id=conv_id, tool=tool, cancel=cancel)


async def test_a_hostile_path_exits_rejected_without_asking_anyone(bank: Bank) -> None:
    confirmer = _always_allow()
    guardian = bank.guardian(confirmer=confirmer)
    verdict = await _authorize(guardian, "C:\\permitida\\fichero.txt\x00.png")
    assert verdict.result is Result.REJECTED
    assert verdict.resolved == ""
    assert confirmer.requests == []


async def test_a_path_that_does_not_resolve_exits_rejected(bank: Bank) -> None:
    guardian = bank.guardian(folders=[bank.work], confirmer=_always_allow())
    verdict = await _authorize(guardian, bank.work / "no_existe.txt")
    assert verdict.result is Result.REJECTED


async def test_t1_wins_allowlist_and_does_not_reach_dialog(bank: Bank) -> None:
    key = bank.file("perfil/AppData/Roaming/Microsoft/Protect/S-1-5/masterkey")
    confirmer = _always_allow()
    guardian = bank.guardian(folders=[bank.appdata], confirmer=confirmer)
    verdict = await _authorize(guardian, key)
    assert verdict.result is Result.HARD_DENIED
    assert confirmer.requests == []


@pytest.mark.parametrize(
    "relative",
    [
        pytest.param("perfil/AppData/Roaming/Microsoft/Credentials/blob", id="credential-manager"),
        pytest.param("perfil/AppData/Local/Microsoft/Vault/v.dat", id="vault"),
        pytest.param("perfil/AppData/Roaming/Bitcoin/wallet.dat", id="cartera"),
        pytest.param("perfil/.ssh/id_ed25519", id="clave-ssh"),
        pytest.param("perfil/.gnupg/pubring.kbx", id="gnupg"),
        pytest.param("trabajo/Default/Login Data", id="contrasenas-del-navegador"),
        pytest.param("trabajo/perfil.kdbx", id="keepass"),
        pytest.param("trabajo/firefox/key4.db", id="clave-de-firefox"),
        pytest.param("trabajo/firefox/cert9.db", id="certificados-de-firefox"),
        pytest.param("trabajo/Default/Login Data For Account", id="cuenta-microsoft"),
    ],
)
async def test_the_denylist_endures_covering_credentials_keys_and_wallets(bank: Bank, relative: str) -> None:
    target = bank.file(relative)
    confirmer = _always_allow()
    guardian = bank.guardian(folders=[bank.profile, bank.work], cancel=[target], confirmer=confirmer)
    verdict = await _authorize(guardian, target)
    assert verdict.result is Result.HARD_DENIED
    assert confirmer.requests == []


async def test_denylist_checks_requested_path_even_if_link_points_to_another_site(
    bank: Bank,
) -> None:
    innocent = bank.folder("trabajo/inocente")
    (innocent / "notas.txt").write_text("x", encoding="utf-8")
    _winapi.CreateJunction(str(innocent), str(bank.work / "Login Data"))
    confirmer = _always_allow()
    guardian = bank.guardian(folders=[bank.work], confirmer=confirmer)
    verdict = await _authorize(guardian, bank.work / "Login Data" / "notas.txt")
    assert verdict.result is Result.HARD_DENIED
    assert confirmer.requests == []


async def test_denylist_also_checks_link_destination(bank: Bank) -> None:
    gnupg = bank.folder("perfil/.gnupg")
    (gnupg / "privada").write_text("x", encoding="utf-8")
    _winapi.CreateJunction(str(gnupg), str(bank.work / "atajo"))
    confirmer = _always_allow()
    guardian = bank.guardian(folders=[bank.work], confirmer=confirmer)
    verdict = await _authorize(guardian, bank.work / "atajo" / "privada")
    assert verdict.result is Result.HARD_DENIED
    assert confirmer.requests == []


async def test_an_outside_allowed_folder_link_is_not_permitted(
    bank: Bank,
) -> None:
    outside = bank.folder("fuera")
    (outside / "secreto.txt").write_text("dni", encoding="utf-8")
    _winapi.CreateJunction(str(outside), str(bank.work / "atajo"))
    confirmer = _deny()
    guardian = bank.guardian(folders=[bank.work], confirmer=confirmer)
    verdict = await _authorize(guardian, bank.work / "atajo" / "secreto.txt")
    assert verdict.result is Result.DENIED
    assert len(confirmer.requests) == 1


async def test_the_ssh_public_key_is_not_secret(bank: Bank) -> None:
    public = bank.file("perfil/.ssh/id_ed25519.pub")
    guardian = bank.guardian(folders=[bank.profile], confirmer=_deny())
    verdict = await _authorize(guardian, public)
    assert verdict.result is Result.ALLOWED


async def test_the_db_and_the_assistant_toml_are_t_1(bank: Bank) -> None:
    db = bank.file("datos/proyecto_y.db")
    wal = bank.file("datos/proyecto_y.db-wal")
    config = bank.file("datos/proveedores.toml")
    guardian = bank.guardian(folders=[bank.root / "datos"], own_items=[db, config], confirmer=_always_allow())
    for path in (db, wal, config):
        verdict = await _authorize(guardian, path)
        assert verdict.result is Result.HARD_DENIED, path


async def test_t2_wins_allowlist_and_also_does_not_reach_dialog(bank: Bank) -> None:
    secret = bank.file("trabajo/proyecto/.env")
    confirmer = _always_allow()
    guardian = bank.guardian(folders=[bank.work], confirmer=confirmer)
    verdict = await _authorize(guardian, secret)
    assert verdict.result is Result.PROTECTED_DENIED
    assert confirmer.requests == []


@pytest.mark.parametrize(
    "relative",
    [
        pytest.param("trabajo/p/.env.local", id="env-con-sufijo"),
        pytest.param("trabajo/p/prod.env", id="env-con-el-punto-al-otro-lado"),
        pytest.param("trabajo/p/servidor.pem", id="pem"),
        pytest.param("trabajo/p/api.key", id="key"),
        pytest.param("trabajo/p/cert.pfx", id="pfx"),
        pytest.param("trabajo/p/cert.p12", id="p12"),
        pytest.param("trabajo/p/id_rsa", id="id-rsa"),
        pytest.param("trabajo/p/.git-credentials", id="git-credentials"),
        pytest.param("trabajo/p/.npmrc", id="npmrc"),
        pytest.param("trabajo/p/.pypirc", id="pypirc"),
        pytest.param("trabajo/p/id_ecdsa", id="id-ecdsa"),
        pytest.param("trabajo/p/credentials.json", id="credentials-json"),
        pytest.param("perfil/.aws/config", id="dentro-de-aws"),
        pytest.param("perfil/.kube/config", id="dentro-de-kube"),
    ],
)
async def test_the_denylist_of_secrets_covers_the_patterns_of_spec(bank: Bank, relative: str) -> None:
    target = bank.file(relative)
    confirmer = _always_allow()
    guardian = bank.guardian(folders=[bank.profile, bank.work], confirmer=confirmer)
    verdict = await _authorize(guardian, target)
    assert verdict.result is Result.PROTECTED_DENIED
    assert confirmer.requests == []


async def test_the_handwritten_cancellation_opens_t_2_but_not_t_1(bank: Bank) -> None:
    secret = bank.file("trabajo/proyecto/.env.local")
    ssh_key = bank.file("perfil/.ssh/id_rsa")
    guardian = bank.guardian(
        folders=[bank.work, bank.profile],
        cancel=[secret, ssh_key],
        confirmer=_deny(),
    )
    assert (await _authorize(guardian, secret)).result is Result.ALLOWED
    assert (await _authorize(guardian, ssh_key)).result is Result.HARD_DENIED


async def test_template_is_read_without_any_cancellation(bank: Bank) -> None:
    template = bank.file("trabajo/proyecto/.env.example")
    guardian = bank.guardian(folders=[bank.work], confirmer=_deny())
    assert (await _authorize(guardian, template)).result is Result.ALLOWED


async def test_template_does_not_rescue_one_living_in_a_protected_folder(
    bank: Bank,
) -> None:
    trap = bank.file("perfil/.aws/.env.example")
    confirmer = _always_allow()
    guardian = bank.guardian(folders=[bank.profile], confirmer=confirmer)
    verdict = await _authorize(guardian, trap)
    assert verdict.result is Result.PROTECTED_DENIED
    assert confirmer.requests == []


async def test_denied_folder_in_toml_does_not_ask(bank: Bank) -> None:
    private = bank.folder("trabajo/privado")
    target = bank.file("trabajo/privado/notas.txt")
    confirmer = _always_allow()
    guardian = bank.guardian(folders=[bank.work], denied_folders=[private], confirmer=confirmer)
    verdict = await _authorize(guardian, target)
    assert verdict.result is Result.DENIED
    assert confirmer.requests == []


async def test_after_denial_does_not_ask_again_in_session(bank: Bank) -> None:
    target = bank.file("trabajo/fuera/notas.txt")
    confirmer = _deny()
    guardian = bank.guardian(confirmer=confirmer)
    first = await _authorize(guardian, target)
    guardian.new_turn(1)
    second = await _authorize(guardian, target)
    assert first.result is Result.DENIED
    assert second.result is Result.DENIED
    assert len(confirmer.requests) == 1


async def test_after_timeout_no_question_is_asked_again(bank: Bank) -> None:
    target = bank.file("trabajo/fuera/notas.txt")
    calls = 0

    async def confirmer_mute(conv_id: int, request: PermissionRequest) -> PermissionResponse:
        nonlocal calls
        calls += 1
        await asyncio.sleep(10)
        raise AssertionError("no deberia llegar aqui")

    guardian = bank.guardian(confirmer=confirmer_mute, seconds=0.02)
    first = await _authorize(guardian, target)
    guardian.new_turn(1)
    second = await _authorize(guardian, target)
    assert first.result is Result.TIMEOUT
    assert second.result is Result.DENIED
    assert calls == 1


async def test_denying_with_the_checkbox_remembers_the_folder(bank: Bank) -> None:
    target = bank.file("trabajo/fuera/notas.txt")
    remembered_items: list[str] = []
    guardian = bank.guardian(confirmer=_deny(remember=True), on_remember_denied=remembered_items.append)
    await _authorize(guardian, target)
    assert remembered_items == [str(target.parent)]


async def test_deny_without_checkbox_doesnt_write_anything(bank: Bank) -> None:
    target = bank.file("trabajo/fuera/notas.txt")
    remembered_items: list[str] = []
    guardian = bank.guardian(confirmer=_deny(), on_remember_denied=remembered_items.append)
    await _authorize(guardian, target)
    assert remembered_items == []


async def test_no_dialog_within_allowlist(bank: Bank) -> None:
    target = bank.file("trabajo/notas/hoy.txt")
    confirmer = _deny()
    guardian = bank.guardian(folders=[bank.work], confirmer=confirmer)
    verdict = await _authorize(guardian, target)
    assert verdict.result is Result.ALLOWED
    assert confirmer.requests == []


async def test_a_sister_root_by_prefix_is_not_inside(bank: Bank) -> None:
    bank.folder("permitida")
    target = bank.file("permitida_secreta/f.txt")
    confirmer = _deny()
    guardian = bank.guardian(folders=[bank.root / "permitida"], confirmer=confirmer)
    verdict = await _authorize(guardian, target)
    assert verdict.result is Result.DENIED
    assert len(confirmer.requests) == 1


async def test_a_root_that_is_a_file_grants_only_that_file(bank: Bank) -> None:
    allowed = bank.file("trabajo/notas/uno.txt")
    neighbor = bank.file("trabajo/notas/dos.txt")
    confirmer = _deny()
    guardian = bank.guardian(folders=[allowed], confirmer=confirmer)
    assert (await _authorize(guardian, allowed)).result is Result.ALLOWED
    assert (await _authorize(guardian, neighbor)).result is Result.DENIED


async def test_roots_that_do_not_resolve_are_discarded_but_can_be_taught(
    bank: Bank,
) -> None:
    guardian = bank.guardian(folders=[bank.work, bank.root / "fantasma"])
    assert guardian.discarded_items == (str(bank.root / "fantasma"),)


async def test_allow_also_in_memory_without_reloading_anything(bank: Bank) -> None:
    one = bank.file("trabajo/fuera/uno.txt")
    two = bank.file("trabajo/fuera/dos.txt")
    remembered_items: list[str] = []
    confirmer = _always_allow()
    guardian = bank.guardian(confirmer=confirmer, on_remember_folder=remembered_items.append)
    first = await _authorize(guardian, one)
    guardian.new_turn(1)
    second = await _authorize(guardian, two)
    assert first.result is Result.REMEMBERED
    assert second.result is Result.ALLOWED
    assert len(confirmer.requests) == 1
    assert remembered_items == [str(one.parent)]


async def test_the_grant_reaches_subfolders(bank: Bank) -> None:
    one = bank.file("trabajo/fuera/uno.txt")
    deep = bank.file("trabajo/fuera/mas/adentro/dos.txt")
    guardian = bank.guardian(confirmer=_always_allow())
    await _authorize(guardian, one)
    guardian.new_turn(1)
    assert (await _authorize(guardian, deep)).result is Result.ALLOWED


async def test_allow_once_does_not_grant_for_next_turn(bank: Bank) -> None:
    one = bank.file("trabajo/fuera/uno.txt")
    confirmer = _allow_once()
    guardian = bank.guardian(confirmer=confirmer)
    first = await _authorize(guardian, one)
    guardian.new_turn(1)
    second = await _authorize(guardian, one)
    assert first.result is Result.ONE_TIME
    assert second.result is Result.ONE_TIME
    assert len(confirmer.requests) == 2


async def test_a_single_dialog_per_folder_and_turn(bank: Bank) -> None:
    files = [bank.file(f"trabajo/fuera/{n}.txt") for n in ("a", "b", "c")]
    confirmer = _allow_once()
    guardian = bank.guardian(confirmer=confirmer)
    for file in files:
        verdict = await _authorize(guardian, file)
        assert verdict.result is Result.ONE_TIME
    assert len(confirmer.requests) == 1
    guardian.new_turn(1)
    await _authorize(guardian, files[0])
    assert len(confirmer.requests) == 2


async def test_coalescence_is_by_conversation(bank: Bank) -> None:
    file = bank.file("trabajo/fuera/a.txt")
    confirmer = _allow_once()
    guardian = bank.guardian(confirmer=confirmer)
    await _authorize(guardian, file, conv_id=1)
    await _authorize(guardian, file, conv_id=2)
    assert len(confirmer.requests) == 2
    guardian.new_turn(1)
    await _authorize(guardian, file, conv_id=2)
    assert len(confirmer.requests) == 2


async def test_two_simultaneous_requests_do_not_open_two_dialogs(bank: Bank) -> None:
    one = bank.file("trabajo/fuera/uno.txt")
    two = bank.file("trabajo/fuera/dos.txt")
    calls = 0

    async def slow_confirmer(conv_id: int, request: PermissionRequest) -> PermissionResponse:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return PermissionResponse(PermissionDecision.ONE_TIME)

    guardian = bank.guardian(confirmer=slow_confirmer)
    verdicts = await asyncio.gather(_authorize(guardian, one), _authorize(guardian, two))
    assert [v.result for v in verdicts] == [Result.ONE_TIME, Result.ONE_TIME]
    assert calls == 1


async def test_request_carries_tool_folder_and_file(bank: Bank) -> None:
    target = bank.file("trabajo/fuera/uno.txt")
    confirmer = _deny()
    guardian = bank.guardian(confirmer=confirmer)
    await _authorize(guardian, target, conv_id=7, tool="leer_fichero")
    conv_id, request = confirmer.requests[0]
    assert conv_id == 7
    assert request.tool == "leer_fichero"
    assert request.folder == str(target.parent)
    assert request.files == ("uno.txt",)
    assert request.always_grantable is True
    assert request.not_grantable_reason == ""


async def test_list_folder_requests_permission_on_itself(bank: Bank) -> None:
    folder = bank.folder("trabajo/fuera")
    confirmer = _deny()
    guardian = bank.guardian(confirmer=confirmer)
    await _authorize(guardian, folder, tool="listar_carpeta")
    _, request = confirmer.requests[0]
    assert request.folder == str(folder)
    assert request.files == ()


async def test_the_full_profile_is_not_grantable_and_always_degrades(bank: Bank) -> None:
    target = bank.file("perfil/suelto.txt")
    remembered_items: list[str] = []
    confirmer = _always_allow()
    guardian = bank.guardian(confirmer=confirmer, on_remember_folder=remembered_items.append)
    verdict = await _authorize(guardian, target)
    _, request = confirmer.requests[0]
    assert request.always_grantable is False
    assert request.not_grantable_reason
    assert verdict.result is Result.ONE_TIME
    assert remembered_items == []
    guardian.new_turn(1)
    await _authorize(guardian, target)
    assert len(confirmer.requests) == 2


@pytest.mark.parametrize(
    "which",
    [
        pytest.param("profile", id="perfil-de-usuario"),
        pytest.param("appdata", id="appdata-roaming"),
        pytest.param("local", id="appdata-local"),
    ],
)
async def test_profile_roots_are_never_granted(bank: Bank, which: str) -> None:
    folder: Path = getattr(bank, which)
    target = bank.file(f"{folder.relative_to(bank.root).as_posix()}/suelto.txt")
    confirmer = _allow_once()
    guardian = bank.guardian(confirmer=confirmer)
    await _authorize(guardian, target)
    _, request = confirmer.requests[0]
    assert request.always_grantable is False


async def test_the_root_of_a_unit_grants_nothing(bank: Bank) -> None:
    unit = Path(bank.root.anchor)
    confirmer = _allow_once()
    guardian = bank.guardian(confirmer=confirmer)
    await _authorize(guardian, unit, tool="listar_carpeta")
    _, request = confirmer.requests[0]
    assert request.always_grantable is False
    assert "unidad" in request.not_grantable_reason


async def test_normal_folder_if_grantable(bank: Bank) -> None:
    target = bank.file("trabajo/fuera/uno.txt")
    confirmer = _allow_once()
    guardian = bank.guardian(confirmer=confirmer)
    await _authorize(guardian, target)
    _, request = confirmer.requests[0]
    assert request.always_grantable is True


async def test_without_confirmer_egress_is_deny(bank: Bank) -> None:
    target = bank.file("trabajo/fuera/uno.txt")
    guardian = bank.guardian(confirmer=None)
    verdict = await _authorize(guardian, target)
    assert verdict.result is Result.DENIED


async def test_a_dialog_that_blows_up_falls_to_safe_side(bank: Bank) -> None:
    target = bank.file("trabajo/fuera/uno.txt")

    async def confirmer_broken(conv_id: int, request: PermissionRequest) -> PermissionResponse:
        raise RuntimeError("la ventana se estaba cerrando")

    guardian = bank.guardian(confirmer=confirmer_broken)
    verdict = await _authorize(guardian, target)
    assert verdict.result is Result.DENIED


async def test_expired_deadline_exits_as_timeout_and_not_as_denied(bank: Bank) -> None:
    target = bank.file("trabajo/fuera/uno.txt")

    async def confirmer_mute(conv_id: int, request: PermissionRequest) -> PermissionResponse:
        await asyncio.sleep(10)
        raise AssertionError("no deberia llegar aqui")

    guardian = bank.guardian(confirmer=confirmer_mute, seconds=0.02)
    verdict = await _authorize(guardian, target)
    assert verdict.result is Result.TIMEOUT
    assert verdict.result is not Result.DENIED


async def test_stop_cancel_dialog_quickly_and_denies(bank: Bank) -> None:
    target = bank.file("trabajo/fuera/uno.txt")
    cancel = CancelToken()

    async def slow_confirmer(conv_id: int, request: PermissionRequest) -> PermissionResponse:
        await asyncio.sleep(30)
        raise AssertionError("no deberia llegar aqui")

    guardian = bank.guardian(confirmer=slow_confirmer, seconds=30.0)
    task = asyncio.ensure_future(_authorize(guardian, target, cancel=cancel))
    await asyncio.sleep(0)
    beginning = time.monotonic()
    cancel.cancel()
    verdict = await task
    assert time.monotonic() - beginning < 1.0
    assert verdict.result is Result.DENIED
    assert "cancel" in verdict.reason


async def test_stop_does_not_allow_back_off_because_it_is_not_a_decision(bank: Bank) -> None:
    target = bank.file("trabajo/fuera/uno.txt")
    cancel = CancelToken()
    cancel.cancel()
    confirmer = _allow_once()
    guardian = bank.guardian(confirmer=confirmer)
    await _authorize(guardian, target, cancel=cancel)
    guardian.new_turn(1)
    verdict = await _authorize(guardian, target)
    assert verdict.result is Result.ONE_TIME


async def test_a_reminder_that_blows_up_does_not_take_the_grant(bank: Bank) -> None:
    one = bank.file("trabajo/fuera/uno.txt")
    two = bank.file("trabajo/fuera/dos.txt")

    def broken_memory_holder(folder: str) -> None:
        raise InvalidPermissionsConfig("[permisos] carpetas ya tiene un valor invalido")

    guardian = bank.guardian(confirmer=_always_allow(), on_remember_folder=broken_memory_holder)
    first = await _authorize(guardian, one)
    guardian.new_turn(1)
    second = await _authorize(guardian, two)
    assert first.result is Result.REMEMBERED
    assert second.result is Result.ALLOWED


async def test_a_denied_reminder_that_blows_up_does_not_kill_the_turn(bank: Bank) -> None:
    target = bank.file("trabajo/fuera/uno.txt")

    def broken_memory_holder(folder: str) -> None:
        raise OSError("fichero bloqueado")

    guardian = bank.guardian(confirmer=_deny(remember=True), on_remember_denied=broken_memory_holder)
    verdict = await _authorize(guardian, target)
    assert verdict.result is Result.DENIED


async def test_a_miswired_reminder_emerges_to_the_surface(bank: Bank) -> None:
    target = bank.file("trabajo/fuera/uno.txt")

    def poorly_wired_memory_holder(folder: str) -> None:
        raise TypeError("anadir_carpeta() falta un argumento posicional")

    guardian = bank.guardian(confirmer=_always_allow(), on_remember_folder=poorly_wired_memory_holder)
    with pytest.raises(TypeError):
        await _authorize(guardian, target)


async def test_verdict_carrys_requested_path_as_is_and_resolved(bank: Bank) -> None:
    target = bank.file("trabajo/notas/hoy.txt")
    raw_text = f"{bank.work}\\notas\\.\\hoy.txt"
    guardian = bank.guardian(folders=[bank.work], confirmer=_deny())
    verdict = await _authorize(guardian, raw_text)
    assert verdict.requested == raw_text
    assert verdict.resolved == str(target)


async def test_the_three_denial_reasons_are_different_texts(bank: Bank) -> None:
    hard = bank.file("perfil/.ssh/id_rsa")
    protected = bank.file("trabajo/p/.env")
    outside = bank.file("otra/cosa.txt")
    guardian = bank.guardian(folders=[bank.profile, bank.work], confirmer=_deny())
    reasons = {(await _authorize(guardian, path)).reason for path in (hard, protected, outside)}
    assert len(reasons) == 3


async def test_granted_is_recognized_at_glance(bank: Bank) -> None:
    inside = bank.file("trabajo/notas/hoy.txt")
    outside = bank.file("otra/cosa.txt")
    guardian = bank.guardian(folders=[bank.work], confirmer=_deny())
    assert (await _authorize(guardian, inside)).granted is True
    assert (await _authorize(guardian, outside)).granted is False


@pytest.mark.parametrize(
    "name",
    [
        "Login Data-journal",
        "Cookies-journal",
        "Web Data-journal",
        "key4.db-wal",
        "logins.json.bak",
        "Local State.bak",
        "Login Data.bak",
        "key4.db.bak",
        "wallet.dat-journal",
        "cartera.kdbx-wal",
        "Login Data.old",
        "cartera.kdbx.old",
        "key4.db.orig",
    ],
)
async def test_siblings_of_a_credentials_store_also_are_t_1(bank: Bank, name: str) -> None:
    target = bank.file(f"trabajo/Default/{name}")
    confirmer = _always_allow()
    guardian = bank.guardian(folders=[bank.work], confirmer=confirmer)
    verdict = await _authorize(guardian, target)
    assert verdict.result is Result.HARD_DENIED
    assert confirmer.requests == []


@pytest.mark.parametrize(
    "name",
    [
        "Login.txt",
        "cookie.txt",
        "webinar.md",
        "cartera.kdbx.md",
        "cookies.txt",
        "cookies_de_la_abuela.txt",
        "xcookies",
        "local state machine.md",
        "web database.md",
    ],
)
async def test_a_name_that_only_resembles_does_not_crash(bank: Bank, name: str) -> None:
    target = bank.file(f"trabajo/Default/{name}")
    guardian = bank.guardian(folders=[bank.work], confirmer=_deny())
    assert (await _authorize(guardian, target)).result is Result.ALLOWED


async def test_the_parent_of_an_unconceivable_root_is_also_unconceivable(bank: Bank) -> None:
    target = bank.file("suelto.txt")
    confirmer = _always_allow()
    guardian = bank.guardian(confirmer=confirmer)
    verdict = await _authorize(guardian, target)
    _, request = confirmer.requests[0]
    assert request.always_grantable is False
    assert "contiene" in request.not_grantable_reason
    assert verdict.result is Result.ONE_TIME


async def test_appdata_halfway_also_is_not_grantable(bank: Bank) -> None:
    target = bank.file("perfil/AppData/suelto.txt")
    confirmer = _allow_once()
    guardian = bank.guardian(confirmer=confirmer)
    await _authorize(guardian, target)
    _, request = confirmer.requests[0]
    assert request.always_grantable is False


async def test_deep_normal_folder_closing_does_not_touch_it_via_ancestors(bank: Bank) -> None:
    target = bank.file("trabajo/proyectos/notas/hoy.txt")
    confirmer = _allow_once()
    guardian = bank.guardian(confirmer=confirmer)
    await _authorize(guardian, target)
    _, request = confirmer.requests[0]
    assert request.always_grantable is True
    assert request.not_grantable_reason == ""


async def test_the_back_off_is_by_path_and_does_not_silence_the_entire_folder(bank: Bank) -> None:
    a = bank.file("trabajo/fuera/a.txt")
    b = bank.file("trabajo/fuera/b.txt")
    confirmer = _deny()
    guardian = bank.guardian(confirmer=confirmer)
    await _authorize(guardian, a)
    guardian.new_turn(1)
    assert (await _authorize(guardian, b)).result is Result.DENIED
    assert len(confirmer.requests) == 2
    guardian.new_turn(1)
    assert (await _authorize(guardian, a)).result is Result.DENIED
    assert len(confirmer.requests) == 2


async def test_the_checkbox_to_remember_if_silencing_the_whole_folder(bank: Bank) -> None:
    a = bank.file("trabajo/fuera/a.txt")
    b = bank.file("trabajo/fuera/b.txt")
    confirmer = _deny(remember=True)
    guardian = bank.guardian(confirmer=confirmer)
    await _authorize(guardian, a)
    guardian.new_turn(1)
    assert (await _authorize(guardian, b)).result is Result.DENIED
    assert len(confirmer.requests) == 1


def _counter_confirmer(calls: list[int], seconds: float = 0.05) -> PermissionConfirmer:
    async def confirmer(conv_id: int, request: PermissionRequest) -> PermissionResponse:
        calls.append(conv_id)
        await asyncio.sleep(seconds)
        return PermissionResponse(PermissionDecision.ONE_TIME)

    return confirmer


async def test_new_turn_during_dialog_does_not_leave_anyone_hung(bank: Bank) -> None:
    a = bank.file("trabajo/fuera/a.txt")
    b = bank.file("trabajo/fuera/b.txt")
    calls: list[int] = []
    guardian = bank.guardian(confirmer=_counter_confirmer(calls), seconds=30.0)
    owner = asyncio.ensure_future(_authorize(guardian, a))
    waiter = asyncio.ensure_future(_authorize(guardian, b))
    await asyncio.sleep(0.01)
    guardian.new_turn(1)
    owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    verdict = await asyncio.wait_for(waiter, timeout=1.0)
    assert verdict.result is Result.DENIED
    assert "cancel" in verdict.reason
    assert len(calls) == 1
    await asyncio.sleep(0.06)


async def test_canceling_an_old_dialog_does_not_take_the_new_turns(bank: Bank) -> None:
    a = bank.file("trabajo/fuera/a.txt")
    b = bank.file("trabajo/fuera/b.txt")
    c = bank.file("trabajo/fuera/c.txt")
    calls: list[int] = []
    guardian = bank.guardian(confirmer=_counter_confirmer(calls), seconds=30.0)
    old = asyncio.ensure_future(_authorize(guardian, a))
    await asyncio.sleep(0.01)
    guardian.new_turn(1)
    new = asyncio.ensure_future(_authorize(guardian, b))
    await asyncio.sleep(0.01)
    old.cancel()
    with pytest.raises(asyncio.CancelledError):
        await old
    third = asyncio.ensure_future(_authorize(guardian, c))
    assert (await new).result is Result.ONE_TIME
    assert (await third).result is Result.ONE_TIME
    assert len(calls) == 2
    await asyncio.sleep(0.06)


async def test_cancelled_waiter_does_not_take_others_response(
    bank: Bank,
) -> None:
    a = bank.file("trabajo/fuera/a.txt")
    b = bank.file("trabajo/fuera/b.txt")
    c = bank.file("trabajo/fuera/c.txt")
    calls: list[int] = []
    guardian = bank.guardian(confirmer=_counter_confirmer(calls), seconds=30.0)
    owner = asyncio.ensure_future(_authorize(guardian, a))
    waiter = asyncio.ensure_future(_authorize(guardian, b))
    other = asyncio.ensure_future(_authorize(guardian, c))
    await asyncio.sleep(0.01)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert (await owner).result is Result.ONE_TIME
    assert (await other).result is Result.ONE_TIME
    assert len(calls) == 1


async def test_a_cancellation_of_the_destination_does_not_open_the_path_via_the_link(bank: Bank) -> None:
    real = bank.folder("trabajo/real")
    secret = bank.file("trabajo/real/.env.local")
    _winapi.CreateJunction(str(real), str(bank.work / "atajo"))
    by_the_link = bank.work / "atajo" / ".env.local"

    destination_only = bank.guardian(folders=[bank.work], cancel=[secret], confirmer=_always_allow())
    verdict = await _authorize(destination_only, by_the_link)
    assert verdict.result is Result.PROTECTED_DENIED
    both = bank.guardian(folders=[bank.work], cancel=[bank.work], confirmer=_always_allow())
    assert (await _authorize(both, by_the_link)).result is Result.ALLOWED
    assert (await _authorize(both, secret)).result is Result.ALLOWED


def test_the_granted_table_is_fixed_member_by_member() -> None:
    expected = {
        Result.ALLOWED: True,
        Result.ONE_TIME: True,
        Result.REMEMBERED: True,
        Result.DENIED: False,
        Result.HARD_DENIED: False,
        Result.PROTECTED_DENIED: False,
        Result.REJECTED: False,
        Result.TIMEOUT: False,
    }
    assert set(expected) == set(Result)
    for result, granted in expected.items():
        assert Verdict(result, "motivo", "C:\\x").granted is granted, result


@pytest.mark.parametrize(
    ("name", "protected"),
    [
        ("Login Data", True),
        ("login data-wal", True),
        ("key4.db", True),
        ("claves.kdbx", True),
        (".env", True),
        (".env.local", True),
        ("id_rsa", True),
        ("servidor.pem", True),
        (".env.example", False),
        ("id_ed25519.pub", False),
        ("notas.txt", False),
        ("cookies_del_sitio", False),
    ],
)
def test_protected_name_only_checks_name_lists(bank: Bank, name: str, protected: bool) -> None:
    guardian = bank.guardian(folders=[bank.work])
    assert guardian.protected_name(name) is protected


async def test_protected_name_never_decides_or_toggles_state(bank: Bank) -> None:
    foreign = bank.file("fuera/notas.txt")
    confirmer = _allow_once()
    guardian = bank.guardian(folders=[bank.work], confirmer=confirmer)

    assert guardian.protected_name("notas.txt") is False
    assert confirmer.requests == []
    assert (await _authorize(guardian, foreign)).result is Result.ONE_TIME


def test_a_toml_cancellation_does_not_lift_the_listing_filter(bank: Bank) -> None:
    secret = bank.file("trabajo/.env.local")
    guardian = bank.guardian(folders=[bank.work], cancel=[secret])
    assert guardian.protected_name(".env.local") is True


WATCH = "dispositivos USB (llegada y retirada)"


async def _watch(
    guardian: Guardian,
    description: str = WATCH,
    *,
    conv_id: int = 1,
    cancel: CancelToken | None = None,
) -> Verdict:
    return await guardian.authorize_watch(description, conv_id=conv_id, cancel=cancel)


def test_the_toml_allowlist_is_a_permanent_grant(bank: Bank) -> None:
    inside = bank.folder("trabajo/descargas")
    guardian = bank.guardian(folders=[bank.work])
    assert guardian.always_granted_folder(str(bank.work)) is True
    assert guardian.always_granted_folder(str(inside)) is True
    assert guardian.always_granted_folder(str(bank.root / "otra")) is False


def test_an_unresolved_path_is_not_granted_permanently(bank: Bank) -> None:
    guardian = bank.guardian(folders=[bank.work])
    assert guardian.always_granted_folder("") is False


async def test_always_allow_keeps_granted_folder_forever(bank: Bank) -> None:
    target = bank.file("fuera/notas/uno.txt")
    guardian = bank.guardian(confirmer=_always_allow())
    verdict = await _authorize(guardian, target)
    assert verdict.result is Result.REMEMBERED
    assert guardian.always_granted_folder(str(Path(verdict.resolved).parent)) is True


async def test_allow_only_this_time_does_not_grant_forever(bank: Bank) -> None:
    target = bank.file("fuera/notas/uno.txt")
    guardian = bank.guardian(confirmer=_allow_once())
    verdict = await _authorize(guardian, target)
    assert verdict.granted is True
    assert guardian.always_granted_folder(str(Path(verdict.resolved).parent)) is False


async def test_degraded_always_does_not_grant_forever(bank: Bank) -> None:
    target = bank.file("perfil/notas.txt")
    guardian = bank.guardian(confirmer=_always_allow())
    verdict = await _authorize(guardian, target)
    assert verdict.result is Result.ONE_TIME
    assert guardian.always_granted_folder(str(bank.profile)) is False


async def test_a_granted_watch_carries_the_description_in_the_verdict(
    bank: Bank,
) -> None:
    confirmer = _always_allow()
    guardian = bank.guardian(confirmer=confirmer)
    verdict = await _watch(guardian)
    assert verdict.granted is True
    assert verdict.requested == WATCH
    assert verdict.resolved == WATCH
    conv_id, request = confirmer.requests[0]
    assert conv_id == 1
    assert request.tool == "vigilar"
    assert request.folder == WATCH
    assert request.files == ()
    assert request.always_grantable is True


async def test_an_allowed_watch_grants_once_and_also_concedes(bank: Bank) -> None:
    guardian = bank.guardian(confirmer=_allow_once())
    verdict = await _watch(guardian)
    assert verdict.granted is True
    assert verdict.result is Result.ONE_TIME


async def test_a_watch_does_not_write_anything_to_toml(bank: Bank) -> None:
    remembered_items: list[str] = []
    guardian = bank.guardian(confirmer=_always_allow(), on_remember_folder=remembered_items.append)
    await _watch(guardian)
    assert remembered_items == []


async def test_a_single_question_per_watch_and_turn(bank: Bank) -> None:
    confirmer = _always_allow()
    guardian = bank.guardian(confirmer=confirmer)
    for _ in range(3):
        assert (await _watch(guardian)).granted is True
    assert len(confirmer.requests) == 1
    guardian.new_turn(1)
    await _watch(guardian)
    assert len(confirmer.requests) == 2


async def test_the_watch_coalescence_is_by_conversation(bank: Bank) -> None:
    confirmer = _always_allow()
    guardian = bank.guardian(confirmer=confirmer)
    await _watch(guardian, conv_id=1)
    await _watch(guardian, conv_id=2)
    assert len(confirmer.requests) == 2
    guardian.new_turn(1)
    await _watch(guardian, conv_id=2)
    assert len(confirmer.requests) == 2


async def test_two_different_watches_ask_separately(bank: Bank) -> None:
    confirmer = _always_allow()
    guardian = bank.guardian(confirmer=confirmer)
    await _watch(guardian, WATCH)
    await _watch(guardian, "energia (corriente, bateria baja, reanudacion)")
    assert len(confirmer.requests) == 2


async def test_a_folder_and_a_watch_do_not_coalesce_into_each_other(bank: Bank) -> None:
    target = bank.file("fuera/notas/uno.txt")
    confirmer = _always_allow()
    guardian = bank.guardian(confirmer=confirmer)
    await _authorize(guardian, target)
    await _watch(guardian)
    assert len(confirmer.requests) == 2


async def test_without_confirmer_watch_is_denied(bank: Bank) -> None:
    guardian = bank.guardian(confirmer=None)
    assert (await _watch(guardian)).result is Result.DENIED


async def test_a_watch_dialog_that_blows_up_falls_to_safe_side(bank: Bank) -> None:
    async def confirmer_broken(conv_id: int, request: PermissionRequest) -> PermissionResponse:
        raise RuntimeError("la ventana se estaba cerrando")

    guardian = bank.guardian(confirmer=confirmer_broken)
    assert (await _watch(guardian)).result is Result.DENIED


async def test_expired_watch_deadline_exits_as_timeout(bank: Bank) -> None:
    async def confirmer_mute(conv_id: int, request: PermissionRequest) -> PermissionResponse:
        await asyncio.sleep(10)
        raise AssertionError("no deberia llegar aqui")

    guardian = bank.guardian(confirmer=confirmer_mute, seconds=0.02)
    verdict = await _watch(guardian)
    assert verdict.result is Result.TIMEOUT
    assert verdict.result is not Result.DENIED


async def test_stop_cancel_the_watch_dialogue_quickly(bank: Bank) -> None:
    cancel = CancelToken()

    async def slow_confirmer(conv_id: int, request: PermissionRequest) -> PermissionResponse:
        await asyncio.sleep(30)
        raise AssertionError("no deberia llegar aqui")

    guardian = bank.guardian(confirmer=slow_confirmer, seconds=30.0)
    task = asyncio.ensure_future(_watch(guardian, cancel=cancel))
    await asyncio.sleep(0)
    beginning = time.monotonic()
    cancel.cancel()
    verdict = await task
    assert time.monotonic() - beginning < 1.0
    assert verdict.result is Result.DENIED
    assert "cancel" in verdict.reason


async def test_stop_a_watch_does_not_leave_back_off(bank: Bank) -> None:
    cancel = CancelToken()
    cancel.cancel()
    guardian = bank.guardian(confirmer=_always_allow())
    await _watch(guardian, cancel=cancel)
    guardian.new_turn(1)
    assert (await _watch(guardian)).granted is True


async def test_after_denying_watch_does_not_ask_again(bank: Bank) -> None:
    confirmer = _deny()
    guardian = bank.guardian(confirmer=confirmer)
    assert (await _watch(guardian)).result is Result.DENIED
    guardian.new_turn(1)
    verdict = await _watch(guardian)
    assert verdict.result is Result.DENIED
    assert len(confirmer.requests) == 1, "el back-off no repregunta lo mismo"


async def test_after_deadline_expired_watch_does_not_ask_again(bank: Bank) -> None:
    calls: list[int] = []

    async def confirmer_mute(conv_id: int, request: PermissionRequest) -> PermissionResponse:
        calls.append(conv_id)
        await asyncio.sleep(10)
        raise AssertionError("no deberia llegar aqui")

    guardian = bank.guardian(confirmer=confirmer_mute, seconds=0.02)
    await _watch(guardian)
    guardian.new_turn(1)
    assert (await _watch(guardian)).result is Result.DENIED
    assert len(calls) == 1


async def test_the_back_off_from_a_watch_does_not_silence_folders(bank: Bank) -> None:
    target = bank.file("fuera/notas/uno.txt")
    confirmer = FakeConfirmer(PermissionResponse(PermissionDecision.DENY))
    guardian = bank.guardian(confirmer=confirmer)
    await _watch(guardian)
    guardian.new_turn(1)
    confirmer.response = PermissionResponse(PermissionDecision.ALWAYS)
    assert (await _authorize(guardian, target)).granted is True


async def test_two_watches_at_once_do_not_open_two_dialogs(bank: Bank) -> None:
    calls = 0

    async def slow_confirmer(conv_id: int, request: PermissionRequest) -> PermissionResponse:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return PermissionResponse(PermissionDecision.ALWAYS)

    guardian = bank.guardian(confirmer=slow_confirmer)
    verdicts = await asyncio.gather(_watch(guardian), _watch(guardian))
    assert all(v.granted for v in verdicts)
    assert calls == 1


async def test_grant_without_turn_leaves_allowed_folder_and_writes_it(bank: Bank) -> None:
    inside = bank.file("trabajo/papeles/uno.txt")
    remembered_items: list[str] = []
    confirmer = _deny()
    guardian = bank.guardian(confirmer=confirmer, on_remember_folder=remembered_items.append)

    assert guardian.always_grant_folder(str(bank.root / "trabajo" / "papeles")) == ""

    assert (await _authorize(guardian, inside)).result is Result.ALLOWED
    assert remembered_items == [str(bank.root / "trabajo" / "papeles")]
    assert confirmer.requests == [], "no se pregunto nada a nadie"
    assert guardian.always_granted_folder(str(bank.root / "trabajo" / "papeles"))


async def test_grant_without_turn_reaches_subfolders(bank: Bank) -> None:
    deep = bank.file("trabajo/papeles/mas/adentro/dos.txt")
    guardian = bank.guardian()

    guardian.always_grant_folder(str(bank.root / "trabajo" / "papeles"))

    assert (await _authorize(guardian, deep)).result is Result.ALLOWED


def test_grant_without_turn_is_denied_in_an_ungrantable_root(bank: Bank) -> None:
    remembered_items: list[str] = []
    guardian = bank.guardian(on_remember_folder=remembered_items.append)

    assert guardian.always_grant_folder(str(bank.profile)) == "es tu carpeta de usuario entera"
    assert guardian.always_grant_folder(str(bank.work)) == ""

    assert remembered_items == [str(bank.work)], "solo se escribe la que si se podia"
    assert not guardian.always_granted_folder(str(bank.profile))


def test_grant_without_turn_is_also_denied_in_the_root_of_a_drive(bank: Bank) -> None:
    guardian = bank.guardian()

    assert guardian.always_grant_folder(bank.root.anchor) == "es la raíz de una unidad"


def test_junction_to_prohibited_root_does_not_grant(bank: Bank) -> None:
    _winapi.CreateJunction(str(bank.profile), str(bank.root / "atajo_al_perfil"))
    _winapi.CreateJunction(str(bank.work), str(bank.root / "atajo_corriente"))
    remembered_items: list[str] = []
    guardian = bank.guardian(on_remember_folder=remembered_items.append)

    negated = guardian.always_grant_folder(str(bank.root / "atajo_al_perfil"))
    granted = guardian.always_grant_folder(str(bank.root / "atajo_corriente"))

    assert negated == "es tu carpeta de usuario entera"
    assert granted == ""
    assert not guardian.always_granted_folder(str(bank.profile))
    assert remembered_items == [str(bank.work)]


def test_grant_without_turn_persists_and_grants_the_resolved(bank: Bank) -> None:
    inside = bank.file("trabajo/uno.txt")
    _winapi.CreateJunction(str(bank.work), str(bank.root / "atajo"))
    guardian = bank.guardian()

    assert guardian.always_grant_folder(str(bank.root / "atajo")) == ""

    assert guardian.always_granted_folder(str(bank.work)), "por la ruta real"
    assert not asyncio.run(_denied(guardian, inside)), "y el fichero de dentro se abre"


async def _denied(guardian: Guardian, path: Path) -> bool:
    return not (await _authorize(guardian, path)).granted


def test_grant_without_turn_respects_denied_folders(bank: Bank) -> None:
    banned = bank.folder("trabajo/vetada")
    ordinary = bank.folder("trabajo/corriente")
    _winapi.CreateJunction(str(banned), str(bank.root / "atajo_a_la_vetada"))
    remembered_items: list[str] = []
    guardian = bank.guardian(denied_folders=[banned], on_remember_folder=remembered_items.append)

    negated = guardian.always_grant_folder(str(banned))

    assert negated == DENIED_BEFORE_REASON
    assert "denegadas" in negated, "y dice como deshacerlo"
    assert guardian.always_grant_folder(str(bank.root / "atajo_a_la_vetada")) == (DENIED_BEFORE_REASON)
    assert guardian.always_grant_folder(str(ordinary)) == ""
    assert remembered_items == [str(ordinary)]
    assert not guardian.always_granted_folder(str(banned))


async def test_grant_without_turn_respects_a_denial_recorded_in_this_session(
    bank: Bank,
) -> None:
    file = bank.file("trabajo/vetada/diario.md")
    guardian = bank.guardian(confirmer=_deny(remember=True))
    await _authorize(guardian, file)

    assert guardian.always_grant_folder(str(file.parent)) == DENIED_BEFORE_REASON
    assert not guardian.always_granted_folder(str(file.parent))


def test_grant_without_turn_does_not_grant_what_battery_denies(bank: Bank) -> None:
    guardian = bank.guardian()

    assert guardian.always_grant_folder("papeles") != ""
    assert guardian.always_grant_folder("CON") != ""
    assert guardian.always_grant_folder("C:\\x\\y\x00z") != ""
    assert guardian.always_grant_folder(str(bank.work)) == ""


def test_grant_without_turn_does_not_grant_a_t_1_folder(bank: Bank) -> None:
    gnupg = bank.folder("perfil/.gnupg")
    another = bank.folder("perfil/notas")
    _winapi.CreateJunction(str(gnupg), str(bank.root / "atajo_a_gpg"))
    guardian = bank.guardian()

    assert "GPG" in guardian.always_grant_folder(str(gnupg))
    assert "GPG" in guardian.always_grant_folder(str(bank.root / "atajo_a_gpg"))
    assert guardian.always_grant_folder(str(another)) == ""


def test_grant_without_turn_does_not_grant_a_t_2_folder(bank: Bank) -> None:
    aws = bank.folder("perfil/.aws")
    another = bank.folder("perfil/notas")
    _winapi.CreateJunction(str(aws), str(bank.root / "atajo_a_aws"))
    remembered_items: list[str] = []
    guardian = bank.guardian(on_remember_folder=remembered_items.append)

    direct = guardian.always_grant_folder(str(aws))
    by_link = guardian.always_grant_folder(str(bank.root / "atajo_a_aws"))

    assert "AWS" in direct
    assert "anular_protegidos" in direct, "y dice la unica manera de abrirla"
    assert "AWS" in by_link, "y por el destino del enlace, no solo por el nombre pedido"
    assert guardian.always_grant_folder(str(another)) == ""
    assert remembered_items == [str(another)]


def test_the_toml_cancellation_opens_a_t_2_folder_and_nothing_more(bank: Bank) -> None:
    aws = bank.folder("perfil/.aws")
    open_guardian = bank.guardian(cancel=[aws])
    narrow_guardian = bank.guardian(cancel=[aws / "credentials"])

    assert open_guardian.always_grant_folder(str(aws)) == ""
    assert "AWS" in narrow_guardian.always_grant_folder(str(aws))


def test_the_cancellation_is_required_on_both_paths(bank: Bank) -> None:
    aws = bank.folder("perfil/.aws")
    shortcut = bank.work / "atajo_a_aws"
    _winapi.CreateJunction(str(aws), str(shortcut))

    only_the_requested_side = bank.guardian(cancel=[bank.work])
    only_the_destination = bank.guardian(cancel=[aws])
    the_two = bank.guardian(cancel=[bank.work, aws])

    assert "AWS" in only_the_requested_side.always_grant_folder(str(shortcut))
    assert "AWS" in only_the_destination.always_grant_folder(str(shortcut))
    assert the_two.always_grant_folder(str(shortcut)) == ""


def test_the_denylists_also_look_at_the_requested_path_not_just_the_destination(
    bank: Bank,
) -> None:
    ordinary = bank.folder("trabajo/corriente")
    _winapi.CreateJunction(str(ordinary), str(bank.work / "Cookies"))
    _winapi.CreateJunction(str(ordinary), str(bank.work / ".env"))
    guardian = bank.guardian()

    assert "Cookies" in guardian.always_grant_folder(str(bank.work / "Cookies"))
    assert ".env" in guardian.always_grant_folder(str(bank.work / ".env"))
    assert guardian.always_grant_folder(str(ordinary)) == "", "el destino si se concede"


def test_a_denial_that_did_not_exist_yet_is_hunted_by_lexical_grammar(bank: Bank) -> None:
    destination = bank.folder("trabajo/destino")
    banned = bank.work / "vetada"
    guardian = bank.guardian(denied_folders=[banned])
    _winapi.CreateJunction(str(destination), str(banned))

    assert guardian.always_grant_folder(str(banned)) == DENIED_BEFORE_REASON
    assert guardian.always_grant_folder(str(destination)) == "", "y el destino, por su nombre, no"


def test_grant_without_turn_twice_does_not_write_twice(bank: Bank) -> None:
    remembered_items: list[str] = []
    guardian = bank.guardian(on_remember_folder=remembered_items.append)

    assert guardian.always_grant_folder(str(bank.work)) == ""
    assert guardian.always_grant_folder(str(bank.work)) == ""

    assert remembered_items == [str(bank.work)]


def test_grant_without_turn_survives_a_toml_that_cannot_be_written(bank: Bank) -> None:
    def broken_memory_holder(_folder: str) -> None:
        raise OSError("el fichero está en uso")

    guardian = bank.guardian(on_remember_folder=broken_memory_holder)

    assert guardian.always_grant_folder(str(bank.work)) == ""
    assert guardian.always_granted_folder(str(bank.work))


async def test_grant_without_turn_does_not_skip_denylist(bank: Bank) -> None:
    wallet = bank.file("trabajo/papeles/wallet.dat")
    ordinary = bank.file("trabajo/papeles/notas.txt")
    guardian = bank.guardian()

    guardian.always_grant_folder(str(bank.root / "trabajo" / "papeles"))

    assert (await _authorize(guardian, wallet)).result is Result.HARD_DENIED
    assert (await _authorize(guardian, ordinary)).result is Result.ALLOWED


async def test_grant_without_turn_does_not_check_back_off(bank: Bank) -> None:
    file = bank.file("trabajo/papeles/uno.txt")
    guardian = bank.guardian(confirmer=_deny())
    assert (await _authorize(guardian, file)).result is Result.DENIED

    assert guardian.always_grant_folder(str(file.parent)) == ""

    assert guardian.always_granted_folder(str(file.parent)), "el indice si la ve concedida"
    assert (await _authorize(guardian, file)).result is Result.DENIED, (
        "y el back-off del paso 4 sigue delante del paso 5: el residuo de arriba"
    )


def test_asking_if_can_grant_answers_same_as_not_granting(bank: Bank) -> None:
    _winapi.CreateJunction(str(bank.profile), str(bank.root / "atajo_al_perfil"))
    banned = bank.folder("trabajo/vetada")
    remembered_items: list[str] = []
    guardian = bank.guardian(denied_folders=[banned], on_remember_folder=remembered_items.append)

    for raw_text in (
        str(bank.work),
        str(banned),
        str(bank.root / "atajo_al_perfil"),
        "papeles",
    ):
        asked = guardian.reason_not_to_grant(raw_text)
        other = bank.guardian(denied_folders=[banned])
        assert asked == other.always_grant_folder(raw_text), raw_text

    assert remembered_items == [], "preguntar no concede nada"


async def test_read_without_asking_answers_like_the_full_precedence(
    bank: Bank,
) -> None:
    work = bank.folder("trabajo/papeles")
    banned = bank.folder("trabajo/papeles/privado")
    bank.file("trabajo/papeles/notas.md", "la fianza")
    bank.file("trabajo/papeles/.env", "STRIPE_SECRET_KEY=sk_live_1")
    bank.file("trabajo/papeles/claves.kdbx", "keepass")
    bank.file("trabajo/papeles/abierto.env", "esto si")
    bank.file("trabajo/papeles/privado/diario.md", "hoy he llorado")
    bank.file("fuera/ajeno.md", "de otro")
    guardian = bank.guardian(
        folders=[work],
        denied_folders=[banned],
        cancel=[work / "abierto.env"],
    )

    for relative, reads in (
        ("trabajo/papeles/notas.md", True),
        ("trabajo/papeles/abierto.env", True),
        ("trabajo/papeles/.env", False),
        ("trabajo/papeles/claves.kdbx", False),
        ("trabajo/papeles/privado/diario.md", False),
        ("fuera/ajeno.md", False),
    ):
        path = bank.root / relative
        reason = guardian.reason_not_to_read(str(path))
        verdict = await _authorize(guardian, path)
        assert (reason == "") is reads, f"{relative}: {reason!r}"
        assert (reason == "") is verdict.granted, (
            f"{relative}: la puerta de los documentos y `autorizar` no dicen lo mismo"
        )


def test_read_without_asking_does_not_open_dialog_or_leave_trace(bank: Bank) -> None:
    confirmer = _always_allow()
    guardian = bank.guardian(confirmer=confirmer)
    outside = bank.file("fuera/ajeno.md")

    assert guardian.reason_not_to_read(str(outside)) == NOT_ALLOWED_REASON
    assert guardian.reason_not_to_read(str(outside)) == NOT_ALLOWED_REASON

    assert confirmer.requests == [], "no se pregunta a nadie"
    assert guardian.reason_not_to_sweep(str(outside.parent)) == NOT_ALLOWED_REASON


async def test_read_without_asking_skips_back_off_and_denials(
    bank: Bank,
) -> None:
    file = bank.file("papeles/uno.txt")
    another = bank.folder("vetada")
    bank.file("vetada/dos.txt")
    guardian = bank.guardian(denied_folders=[another], confirmer=_deny())
    assert (await _authorize(guardian, file)).result is Result.DENIED
    assert guardian.always_grant_folder(str(file.parent)) == ""

    assert guardian.reason_not_to_read(str(file)) == "", "el back-off no apaga el indice"
    assert (await _authorize(guardian, file)).result is Result.DENIED, (
        "y `autorizar` si lo mira: son dos preguntas distintas a proposito"
    )
    assert guardian.reason_not_to_read(str(another / "dos.txt")) == DENIED_BEFORE_REASON


def test_read_without_asking_considers_resolved_not_requested(bank: Bank) -> None:
    inside = bank.folder("trabajo/papeles")
    bank.folder("fuera/secreta")
    bank.file("fuera/secreta/nomina.md", "4321 euros")
    bank.file("trabajo/papeles/hondo/notas.md", "la fianza")
    _winapi.CreateJunction(str(bank.root / "fuera" / "secreta"), str(inside / "atajo_fuera"))
    _winapi.CreateJunction(str(inside / "hondo"), str(inside / "atajo_dentro"))
    guardian = bank.guardian(folders=[inside])

    assert guardian.reason_not_to_read(str(inside / "atajo_fuera" / "nomina.md")) == (NOT_ALLOWED_REASON)
    assert guardian.reason_not_to_read(str(inside / "atajo_dentro" / "notas.md")) == ""


def test_sweep_forgives_nonexistent_folder_and_any_other_rejection(
    bank: Bank,
) -> None:
    guardian = bank.guardian(folders=[bank.work])
    phantom = bank.work / "disco_desenchufado"

    assert guardian.reason_not_to_sweep(str(phantom)) == ""
    assert guardian.reason_not_to_read(str(phantom)) != "", "para LEER si hace falta que exista"

    hostiles = (
        str(bank.work / "x") + "\x00.md",
        "papeles",
        "\\\\?\\C:\\x",
        str(bank.work / "NUL"),
    )
    for hostile in hostiles:
        assert guardian.reason_not_to_sweep(hostile) != "", hostile


def test_sweep_without_asking_denies_denied_folder_and_does_not_allow_adjacent_one(
    bank: Bank,
) -> None:
    good = bank.folder("trabajo/papeles")
    banned = bank.folder("trabajo/privado")
    guardian = bank.guardian(folders=[bank.work], denied_folders=[banned])

    assert guardian.reason_not_to_sweep(str(good)) == ""
    assert guardian.reason_not_to_sweep(str(banned)) == DENIED_BEFORE_REASON


def test_read_without_asking_considers_denylist_on_requested(bank: Bank) -> None:
    ordinary = bank.folder("trabajo/corriente")
    bank.file("trabajo/corriente/notas.md")
    _winapi.CreateJunction(str(ordinary), str(bank.work / "Cookies"))
    _winapi.CreateJunction(str(ordinary), str(bank.work / ".env"))
    guardian = bank.guardian(folders=[bank.work])

    assert "Cookies" in guardian.reason_not_to_read(str(bank.work / "Cookies" / "notas.md"))
    assert ".env" in guardian.reason_not_to_read(str(bank.work / ".env" / "notas.md"))
    assert guardian.reason_not_to_read(str(ordinary / "notas.md")) == ""


def test_read_without_asking_considers_denials_on_both_paths(bank: Bank) -> None:
    banned = bank.folder("trabajo/vetada")
    bank.file("trabajo/vetada/diario.md")
    destination = bank.folder("trabajo/destino")
    bank.file("trabajo/destino/notas.md")
    future = bank.work / "futura"
    guardian = bank.guardian(folders=[bank.work], denied_folders=[banned, future])
    _winapi.CreateJunction(str(banned), str(bank.work / "atajo"))
    _winapi.CreateJunction(str(destination), str(future))

    by_resolved = guardian.reason_not_to_read(str(bank.work / "atajo" / "diario.md"))
    by_requested = guardian.reason_not_to_read(str(future / "notas.md"))

    assert by_resolved == DENIED_BEFORE_REASON
    assert by_requested == DENIED_BEFORE_REASON
    assert guardian.reason_not_to_read(str(destination / "notas.md")) == "", (
        "y el destino, por su nombre, se sigue leyendo"
    )


async def test_read_without_asking_respects_a_recorded_denial(bank: Bank) -> None:
    file = bank.file("trabajo/vetada/diario.md")
    other = bank.file("trabajo/corriente/notas.md")
    guardian = bank.guardian(confirmer=_deny(remember=True))
    await _authorize(guardian, file)
    assert guardian.always_grant_folder(str(bank.work)) == ""

    assert guardian.reason_not_to_read(str(file)) == DENIED_BEFORE_REASON
    assert guardian.reason_not_to_sweep(str(file.parent)) == DENIED_BEFORE_REASON
    assert guardian.reason_not_to_read(str(other)) == ""


def test_sweep_without_asking_does_not_forgive_denylist(bank: Bank) -> None:
    bank.folder("trabajo/claves.kdbx")
    bank.folder("trabajo/.env.d")
    ordinary = bank.folder("trabajo/corriente")
    guardian = bank.guardian(folders=[bank.work])

    assert "kdbx" in guardian.reason_not_to_sweep(str(bank.work / "claves.kdbx"))
    assert ".env.d" in guardian.reason_not_to_sweep(str(bank.work / ".env.d"))
    assert guardian.reason_not_to_sweep(str(ordinary)) == ""
