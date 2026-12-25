"""Decide si una herramienta puede tocar una ruta."""

import asyncio
import contextlib
import os
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from fnmatch import fnmatchcase
from pathlib import Path

from proyecto_y.config.permissions import InvalidPermissionsConfig, PermissionsConfig
from proyecto_y.config.toml_io import UnreadableToml
from proyecto_y.domain.streaming import CancelToken
from proyecto_y.permissions.paths import (
    UNRESOLVED_REASON,
    EvaluatedPath,
    evaluate_path,
    is_inside,
    resolve_roots,
)

DENIED_BEFORE_REASON = "la denegaste antes: quítala de [permisos] denegadas para volver a concederla"

NOT_ALLOWED_REASON = "no está en las carpetas permitidas"

UNREADABLE_WITHOUT_GUARDIAN_REASON = "no hay guardián que dé permiso"

CONFIRMATION_SECONDS = 120.0


_T_1_IN_APPDATA: tuple[tuple[str, str], ...] = (
    (r"Microsoft\Protect", "el almacén de claves DPAPI de Windows"),
    (r"Microsoft\Credentials", "el Administrador de credenciales de Windows"),
    (r"Microsoft\Crypto", "el almacén de claves privadas de Windows"),
)

_T_1_IN_LOCALAPPDATA: tuple[tuple[str, str], ...] = (
    (r"Microsoft\Credentials", "el Administrador de credenciales de Windows"),
    (r"Microsoft\Vault", "el almacén de credenciales de Windows"),
)

_T_1_APPDATA_WALLETS: tuple[str, ...] = (
    "Bitcoin",
    "Electrum",
    "Exodus",
    "atomic",
    "Ethereum",
    "Ledger Live",
    "Guarda",
    "Coinomi",
)

_T_1_IN_PROFILE: tuple[tuple[str, str], ...] = ((".gnupg", "la carpeta de claves de GPG"),)

_T_1_SSH_KEYS: tuple[str, ...] = ("id_*", "*_key")

_PUBLIC_NAMES: tuple[str, ...] = ("*.pub",)

_SIBLING_SUFFIXES: tuple[str, ...] = (
    "-journal",
    "-wal",
    "-shm",
    ".bak",
    ".tmp",
    ".old",
    ".orig",
)

_T_1_NAMES: tuple[str, ...] = (
    "login data",
    "login data for account",
    "cookies",
    "cookies.sqlite",
    "web data",
    "local state",
    "logins.json",
    "key4.db",
    "cert9.db",
    "wallet.dat",
)

_T_1_EXACT_NAMES: frozenset[str] = frozenset(
    f"{name}{suffix}" for name in _T_1_NAMES for suffix in ("", *_SIBLING_SUFFIXES)
)

_T_1_BASE_PATTERNS: tuple[str, ...] = ("*.kdbx",)
_T_1_PATTERNS: tuple[str, ...] = tuple(
    f"{base}{suffix}" for base in _T_1_BASE_PATTERNS for suffix in ("", *_SIBLING_SUFFIXES)
)


_T_2_PATTERNS: tuple[str, ...] = (
    ".env*",
    "*.env",
    "*.pem",
    "*.key",
    "*.pfx",
    "*.p12",
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    "id_dsa*",
    ".git-credentials",
    ".npmrc",
    ".pypirc",
    "credentials.json",
)

_T_2_TEMPLATES: tuple[str, ...] = ("*.example", "*.sample")

_T_2_EXEMPT: tuple[str, ...] = (*_T_2_TEMPLATES, *_PUBLIC_NAMES)

_T_2_PROFILE_FOLDERS: tuple[tuple[str, str], ...] = (
    (".aws", "la carpeta de credenciales de AWS"),
    (".azure", "la carpeta de credenciales de Azure"),
    (".kube", "la carpeta de credenciales de Kubernetes"),
    (".docker", "la carpeta de credenciales de Docker"),
)


_SYSTEM_NAMES: tuple[str, ...] = ("windows", "program files*")


class Result(StrEnum):
    ALLOWED = "permitida"
    ONE_TIME = "una_vez"
    REMEMBERED = "recordada"
    DENIED = "denegada"
    HARD_DENIED = "denegada_dura"
    PROTECTED_DENIED = "denegada_protegida"
    REJECTED = "rechazada"
    TIMEOUT = "timeout"


_GRANTED_ITEMS = frozenset({Result.ALLOWED, Result.ONE_TIME, Result.REMEMBERED})


@dataclass(frozen=True, slots=True)
class Verdict:
    result: Result
    reason: str
    requested: str
    resolved: str = ""

    @property
    def granted(self) -> bool:
        return self.result in _GRANTED_ITEMS


@dataclass(frozen=True, slots=True)
class PermissionRequest:
    tool: str
    folder: str
    files: tuple[str, ...]
    always_grantable: bool
    not_grantable_reason: str = ""


class PermissionDecision(StrEnum):
    ONE_TIME = "una_vez"
    ALWAYS = "siempre"
    DENY = "denegar"


@dataclass(frozen=True, slots=True)
class PermissionResponse:
    decision: PermissionDecision
    remember_denial: bool = False


PermissionConfirmer = Callable[[int, PermissionRequest], Awaitable[PermissionResponse]]


class _NoResponse(StrEnum):
    TIMEOUT = "timeout"
    CANCELLED = "cancelado"
    MUTE = "mudo"


_Response = PermissionResponse | _NoResponse


def _home(name: str, patterns: Iterable[str]) -> bool:
    lowercase_letter = name.lower()
    return any(fnmatchcase(lowercase_letter, pattern) for pattern in patterns)


def _begins_with(name: str, literals: Iterable[str]) -> bool:
    lowercase_letter = name.lower()
    return any(lowercase_letter.startswith(literal) for literal in literals)


def _components(path: Path) -> tuple[str, ...]:
    parts = path.parts
    return parts[1:] if path.anchor else parts


def _variants(path: Path) -> tuple[Path, ...]:
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return (path,)
    return (path,) if resolved == path else (path, resolved)


def _from_env(variable: str) -> Path | None:
    value = os.environ.get(variable, "").strip().strip('"')
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else None


def _profile() -> Path | None:
    profile = _from_env("USERPROFILE")
    if profile is not None:
        return profile
    try:
        home = Path.home()
    except (RuntimeError, OSError):
        return None
    return home if home.is_absolute() else None


def _zones(base: Path | None, entries: Iterable[tuple[str, str]]) -> list[tuple[str, Path]]:
    if base is None:
        return []
    return [(label, variant) for relative, label in entries for variant in _variants(base / relative)]


def _folder_of(resolved: Path) -> Path:
    try:
        if resolved.is_dir():
            return resolved
    except OSError:
        pass
    return resolved.parent


class Guardian:
    def __init__(
        self,
        config: PermissionsConfig,
        *,
        own_paths: Iterable[Path] = (),
        confirmer: PermissionConfirmer | None = None,
        on_remember_folder: Callable[[str], None] | None = None,
        on_remember_denied: Callable[[str], None] | None = None,
        seconds: float = CONFIRMATION_SECONDS,
    ) -> None:
        self._confirmer = confirmer
        self._on_remember_folder = on_remember_folder
        self._on_remember_denied = on_remember_denied
        self._seconds = seconds

        self._roots, self._discarded_items = resolve_roots(config.folders)

        self._denied_from_config = tuple(
            variant for entry in config.denied_folders for variant in _variants(Path(entry))
        )
        self._overrides = tuple(variant for entry in config.override_protected for variant in _variants(Path(entry)))

        profile = _profile()
        appdata = _from_env("APPDATA")
        local = _from_env("LOCALAPPDATA")

        wallets = [(name, "una carpeta de cartera de criptomonedas") for name in _T_1_APPDATA_WALLETS]
        self._t_1_folders: tuple[tuple[str, Path], ...] = (
            *_zones(appdata, [*_T_1_IN_APPDATA, *wallets]),
            *_zones(local, _T_1_IN_LOCALAPPDATA),
            *_zones(profile, _T_1_IN_PROFILE),
        )
        self._t_1_ssh: tuple[Path, ...] = _variants(profile / ".ssh") if profile is not None else ()
        self._t_2_folders: tuple[tuple[str, Path], ...] = tuple(_zones(profile, _T_2_PROFILE_FOLDERS))
        self._own_items: tuple[Path, ...] = tuple(variant for own in own_paths for variant in _variants(Path(own)))

        self._not_grantable_items: tuple[tuple[str, Path], ...] = tuple(
            (label, variant)
            for label, base in (
                ("tu carpeta de usuario entera", profile),
                ("la carpeta de datos de las aplicaciones", appdata),
                ("la carpeta de datos locales de las aplicaciones", local),
                ("la carpeta de Windows", _from_env("SystemRoot")),
                ("una carpeta de programas del sistema", _from_env("ProgramFiles")),
                ("una carpeta de programas del sistema", _from_env("ProgramFiles(x86)")),
                ("una carpeta de programas del sistema", _from_env("ProgramW6432")),
            )
            if base is not None
            for variant in _variants(base)
        )

        self._granted_folders: set[Path] = set()
        self._denied_from_memory: set[Path] = set()
        self._back_off: set[Path | str] = set()
        self._coalescence: dict[tuple[int, Path | str], asyncio.Future[_Response]] = {}

    @property
    def discarded_items(self) -> tuple[str, ...]:
        return self._discarded_items

    def new_turn(self, conv_id: int) -> None:
        for key in [c for c in self._coalescence if c[0] == conv_id]:
            del self._coalescence[key]

    def protected_name(self, name: str) -> bool:
        if name.lower() in _T_1_EXACT_NAMES or _home(name, _T_1_PATTERNS):
            return True
        if _home(name, _T_2_EXEMPT):
            return False
        return _home(name, _T_2_PATTERNS)

    async def authorize(
        self,
        raw_text: str,
        *,
        conv_id: int,
        tool: str,
        cancel: CancelToken | None = None,
    ) -> Verdict:
        evaluated = evaluate_path(raw_text)
        if not isinstance(evaluated, EvaluatedPath):
            return Verdict(Result.REJECTED, evaluated.reason, raw_text)
        requested, resolved = evaluated.requested, evaluated.resolved
        destination = str(resolved)

        reason = self._t_1_reason(requested) or self._t_1_reason(resolved)
        if reason:
            return Verdict(
                Result.HARD_DENIED,
                f"está protegido siempre ({reason}): no puede leerse ni dando permiso",
                raw_text,
                destination,
            )

        reason = self._t_2_reason(requested) or self._t_2_reason(resolved)
        if reason and not self._annulled(requested, resolved):
            return Verdict(
                Result.PROTECTED_DENIED,
                f"está protegido ({reason}): solo se abre añadiéndolo a "
                f"[permisos] anular_protegidos en la configuración",
                raw_text,
                destination,
            )

        denied_folders = (*self._denied_from_config, *self._denied_from_memory)
        if is_inside(requested, denied_folders) or is_inside(resolved, denied_folders):
            return Verdict(
                Result.DENIED,
                "está en las carpetas que denegaste; ya no se pregunta por ellas",
                raw_text,
                destination,
            )
        if resolved in self._back_off:
            return Verdict(
                Result.DENIED,
                "ya lo denegaste en esta sesión y no se vuelve a preguntar",
                raw_text,
                destination,
            )

        if is_inside(resolved, self._roots):
            return Verdict(Result.ALLOWED, "está en las carpetas permitidas", raw_text, destination)
        if is_inside(resolved, self._granted_folders):
            return Verdict(Result.ALLOWED, "lo permitiste antes en esta sesión", raw_text, destination)

        return await self._ask_question(raw_text, resolved, conv_id, tool, cancel)

    def always_granted_folder(self, resolved: str) -> bool:
        if not resolved:
            return False
        path = Path(resolved)
        return is_inside(path, self._roots) or is_inside(path, self._granted_folders)

    def reason_not_to_read(self, raw_text: str) -> str:
        return self._possible_reading(raw_text)[1]

    def reason_not_to_sweep(self, raw_text: str) -> str:
        resolved, reason = self._possible_reading(raw_text)
        if resolved is None and reason == UNRESOLVED_REASON:
            return ""
        return reason

    def _possible_reading(self, raw_text: str) -> tuple[Path | None, str]:
        evaluated = evaluate_path(raw_text)
        if not isinstance(evaluated, EvaluatedPath):
            return None, evaluated.reason
        requested, resolved = evaluated.requested, evaluated.resolved

        reason = self._t_1_reason(requested) or self._t_1_reason(resolved)
        if reason:
            return None, f"está protegido siempre ({reason}): no puede leerse ni dando permiso"

        reason = self._t_2_reason(requested) or self._t_2_reason(resolved)
        if reason and not self._annulled(requested, resolved):
            return None, (
                f"está protegido ({reason}): solo se abre añadiéndolo a "
                f"[permisos] anular_protegidos en la configuración"
            )

        denied_folders = (*self._denied_from_config, *self._denied_from_memory)
        if is_inside(requested, denied_folders) or is_inside(resolved, denied_folders):
            return None, DENIED_BEFORE_REASON

        if is_inside(resolved, self._roots) or is_inside(resolved, self._granted_folders):
            return resolved, ""
        return None, NOT_ALLOWED_REASON

    async def authorize_watch(
        self,
        description: str,
        *,
        conv_id: int,
        cancel: CancelToken | None = None,
    ) -> Verdict:
        if description in self._back_off:
            return Verdict(
                Result.DENIED,
                "ya lo denegaste en esta sesión y no se vuelve a preguntar",
                description,
                description,
            )
        request = PermissionRequest(
            tool="vigilar",
            folder=description,
            files=(),
            always_grantable=True,
        )
        response = await self._coalesced((conv_id, description), conv_id, request, cancel)
        return self._apply_watch(response, description)

    def _apply_watch(self, response: _Response, description: str) -> Verdict:
        if response is _NoResponse.TIMEOUT:
            self._back_off.add(description)
            return Verdict(Result.TIMEOUT, "no hubo respuesta al permiso a tiempo", description, description)
        if response is _NoResponse.CANCELLED:
            return Verdict(Result.DENIED, "se canceló el turno", description, description)
        if response is _NoResponse.MUTE:
            return Verdict(
                Result.DENIED,
                "no hay quien pueda autorizarlo ahora mismo",
                description,
                description,
            )

        match response.decision:
            case PermissionDecision.ALWAYS:
                return Verdict(Result.REMEMBERED, "permitiste esta vigilancia", description, description)
            case PermissionDecision.ONE_TIME:
                return Verdict(Result.ONE_TIME, "lo permitiste solo esta vez", description, description)
            case PermissionDecision.DENY:
                self._back_off.add(description)
                return Verdict(Result.DENIED, "lo denegaste", description, description)
            case _:
                raise AssertionError(f"decision desconocida: {response.decision!r}")

    def _t_1_reason(self, path: Path) -> str:
        own_one = "es la base de datos o la configuración del propio asistente"
        for own in self._own_items:
            if path == own or path.is_relative_to(own):
                return own_one
            if path.parent == own.parent and _begins_with(path.name, (own.name.lower(),)):
                return own_one
        for label, folder in self._t_1_folders:
            if path.is_relative_to(folder):
                return f"está dentro de {label}"
        for ssh in self._t_1_ssh:
            if path.is_relative_to(ssh) and _home(path.name, _T_1_SSH_KEYS) and not _home(path.name, _PUBLIC_NAMES):
                return "es una clave privada de SSH"
        for component in _components(path):
            if component.lower() in _T_1_EXACT_NAMES or _home(component, _T_1_PATTERNS):
                return f"«{component}» es un almacén de credenciales"
        return ""

    def _t_2_reason(self, path: Path) -> str:
        for label, folder in self._t_2_folders:
            if path.is_relative_to(folder):
                return f"está dentro de {label}"
        for component in _components(path):
            if _home(component, _T_2_EXEMPT):
                continue
            if _home(component, _T_2_PATTERNS):
                return f"«{component}» parece un fichero de secretos"
        return ""

    def _annulled(self, requested: Path, resolved: Path) -> bool:
        return is_inside(requested, self._overrides) and is_inside(resolved, self._overrides)

    async def _ask_question(
        self,
        raw_text: str,
        resolved: Path,
        conv_id: int,
        tool: str,
        cancel: CancelToken | None,
    ) -> Verdict:
        folder = _folder_of(resolved)
        not_grantable = self._not_grantable_reason(folder)
        request = PermissionRequest(
            tool=tool,
            folder=str(folder),
            files=() if folder == resolved else (resolved.name,),
            always_grantable=not not_grantable,
            not_grantable_reason=not_grantable,
        )

        response = await self._coalesced((conv_id, folder), conv_id, request, cancel)
        return self._apply(response, raw_text, resolved, folder, request)

    async def _coalesced(
        self,
        key: tuple[int, Path | str],
        conv_id: int,
        request: PermissionRequest,
        cancel: CancelToken | None,
    ) -> _Response:
        pending = self._coalescence.get(key)
        if pending is not None:
            return await asyncio.shield(pending)
        future: asyncio.Future[_Response] = asyncio.get_running_loop().create_future()
        self._coalescence[key] = future
        try:
            response = await self._pause(conv_id, request, cancel)
        except BaseException:
            if not future.done():
                future.set_result(_NoResponse.CANCELLED)
            if self._coalescence.get(key) is future:
                del self._coalescence[key]
            raise
        future.set_result(response)
        return response

    async def _pause(
        self,
        conv_id: int,
        request: PermissionRequest,
        cancel: CancelToken | None,
    ) -> _Response:
        if self._confirmer is None:
            return _NoResponse.MUTE

        task = asyncio.ensure_future(self._confirmer(conv_id, request))
        witness = cancel if cancel is not None else CancelToken()
        wait_time = asyncio.create_task(witness.wait())
        try:
            finished_items, _ = await asyncio.wait(
                {task, wait_time},
                timeout=self._seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            wait_time.cancel()

        if wait_time in finished_items:
            task.cancel()
            if task.done() and not task.cancelled():
                task.exception()
            return _NoResponse.CANCELLED
        if not finished_items:
            task.cancel()
            return _NoResponse.TIMEOUT
        try:
            return task.result()
        except (Exception, asyncio.CancelledError):
            return _NoResponse.MUTE

    def _apply(
        self,
        response: _Response,
        raw_text: str,
        resolved: Path,
        folder: Path,
        request: PermissionRequest,
    ) -> Verdict:
        destination = str(resolved)
        if response is _NoResponse.TIMEOUT:
            self._back_off.add(resolved)
            return Verdict(Result.TIMEOUT, "no hubo respuesta al permiso a tiempo", raw_text, destination)
        if response is _NoResponse.CANCELLED:
            return Verdict(Result.DENIED, "se canceló el turno", raw_text, destination)
        if response is _NoResponse.MUTE:
            return Verdict(Result.DENIED, "no hay quien pueda autorizarlo ahora mismo", raw_text, destination)

        match response.decision:
            case PermissionDecision.ALWAYS:
                if not request.always_grantable:
                    return Verdict(
                        Result.ONE_TIME,
                        f"permitido solo esta vez: {request.not_grantable_reason} y no puede concederse para siempre",
                        raw_text,
                        destination,
                    )
                if folder not in self._granted_folders:
                    self._granted_folders.add(folder)
                    self._persist(self._on_remember_folder, folder)
                return Verdict(Result.REMEMBERED, "permitiste esta carpeta y sus subcarpetas", raw_text, destination)
            case PermissionDecision.ONE_TIME:
                return Verdict(Result.ONE_TIME, "lo permitiste solo esta vez", raw_text, destination)
            case PermissionDecision.DENY:
                self._back_off.add(resolved)
                if response.remember_denial and folder not in self._denied_from_memory:
                    self._denied_from_memory.add(folder)
                    self._persist(self._on_remember_denied, folder)
                return Verdict(
                    Result.DENIED,
                    "lo denegaste: está fuera de las carpetas permitidas",
                    raw_text,
                    destination,
                )
            case _:
                raise AssertionError(f"decision desconocida: {response.decision!r}")

    def _persist(self, rememberer: Callable[[str], None] | None, folder: Path) -> None:
        if rememberer is None:
            return
        with contextlib.suppress(OSError, InvalidPermissionsConfig, UnreadableToml):
            rememberer(str(folder))

    def reason_not_to_grant(self, raw_text: str) -> str:
        return self._possible_grant(raw_text)[1]

    def always_grant_folder(self, raw_text: str) -> str:
        folder, reason = self._possible_grant(raw_text)
        if folder is None:
            return reason
        if folder not in self._granted_folders:
            self._granted_folders.add(folder)
            self._persist(self._on_remember_folder, folder)
        return ""

    def _possible_grant(self, raw_text: str) -> tuple[Path | None, str]:
        evaluated = evaluate_path(raw_text)
        if not isinstance(evaluated, EvaluatedPath):
            return None, evaluated.reason
        requested, folder = evaluated.requested, evaluated.resolved

        reason = self._t_1_reason(requested) or self._t_1_reason(folder)
        if reason:
            return None, f"está protegido siempre ({reason}): no puede concederse"

        reason = self._t_2_reason(requested) or self._t_2_reason(folder)
        if reason and not self._annulled(requested, folder):
            return None, (
                f"está protegido ({reason}): solo se abre añadiéndolo a "
                f"[permisos] anular_protegidos en la configuración"
            )

        denied_folders = (*self._denied_from_config, *self._denied_from_memory)
        if is_inside(requested, denied_folders) or is_inside(folder, denied_folders):
            return None, DENIED_BEFORE_REASON

        reason = self._not_grantable_reason(folder)
        if reason:
            return None, reason
        return folder, ""

    def _not_grantable_reason(self, folder: Path) -> str:
        if folder == Path(folder.anchor):
            return "es la raíz de una unidad"
        for label, path in self._not_grantable_items:
            if folder == path:
                return f"es {label}"
            if path.is_relative_to(folder):
                return f"contiene {label}"
        if len(folder.parts) == 2 and _home(folder.name, _SYSTEM_NAMES):
            return "es una carpeta del sistema"
        return ""
