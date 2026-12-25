"""Puente entre la ventana (Qt) y el hilo de asyncio."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import traceback
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from PySide6.QtCore import QThread, Signal

from proyecto_y.app.notifier import MuteNotifier, Notifier
from proyecto_y.app.services import Services
from proyecto_y.boundary.policy import (
    ConfirmationRequest,
    ConfirmationResponse,
    UserDecision,
)
from proyecto_y.domain.errors import InternalFailure, ProviderUnavailable
from proyecto_y.domain.messages import Message
from proyecto_y.domain.streaming import (
    CancelToken,
    ConsultationDone,
    ConsultationStarted,
    Done,
    Failed,
    FiredEvent,
    MemoryActionDone,
    ReasoningDelta,
    ReasoningDone,
    Rerouted,
    TextDelta,
    UsedMemory,
    VoiceDone,
    with_reasoning,
)
from proyecto_y.mcp.mcp_guardian import (
    McpPermissionDecision,
    McpPermissionRequest,
    McpPermissionResponse,
)
from proyecto_y.memory.index import CONSULTATION_SECONDS
from proyecto_y.orchestration.router import NoProviderAvailable
from proyecto_y.permissions.guardian import PermissionDecision, PermissionRequest, PermissionResponse
from proyecto_y.providers.embeddings import Embedder
from proyecto_y.voice.engines import Audio, AudioChunk, ModelFile, VoiceError
from proyecto_y.voice.models import megabytes
from proyecto_y.voice.speaker import Speaker
from proyecto_y.voice.wiring import TranscriptionFailed, reason_of

if TYPE_CHECKING:
    from proyecto_y.config.mcp import McpServer
    from proyecto_y.events.native import NativeEvent
    from proyecto_y.mcp.client import McpClient
    from proyecto_y.voice.config import VoiceConfig
    from proyecto_y.voice.factory import EngineFactory
    from proyecto_y.voice.wiring import VoiceWiring

T = TypeVar("T")

QUESTION_SECONDS = 5.0

MCP_STARTUP_SECONDS = 60.0

MEMORY_SECONDS = CONSULTATION_SECONDS + 2

ENGINE_OFF = "La voz ya no está disponible: la aplicación se está cerrando."

PROGRESS_READY = "listo"


class Engine(QThread):
    fragment = Signal(int, str)

    reasoning = Signal(int, str)

    reasoning_done = Signal(int, object)

    reasoning_checked = Signal()

    is_finished = Signal(int, object)

    failure = Signal(int, object)

    cancelled = Signal(int)

    rerouted = Signal(int, str)

    consultation_started = Signal(int, str)

    consultation_done = Signal(int, object)

    used_memory = Signal(int, object)

    memory_action = Signal(int, object)

    requested_confirmation = Signal(int, object)

    expired_confirmation = Signal(int)

    requested_permission = Signal(int, object)

    expired_permission = Signal(int)

    requested_mcp_permission = Signal(int, object)

    expired_mcp_permission = Signal(int)

    transcribed = Signal(int, str, str)

    audio_ready = Signal(int, object)

    voice_done = Signal(int, object)

    voice_failed = Signal(int, str)

    transcription_finished = Signal(int)

    download_progress = Signal(str)
    fired_event = Signal(int, object)

    open_conversation = Signal(int)

    def __init__(
        self,
        db_path: Path,
        config_path: Path,
        *,
        mcp_client_factory: Callable[[McpServer], McpClient] | None = None,
        engine_factory: EngineFactory | None = None,
        embedder_factory: Callable[[str, str], Embedder] | None = None,
        notifier: Notifier | None = None,
        notices_state: Callable[[], str] = lambda: "acepta",
        active_window: Callable[[], bool] = lambda: False,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        super().__init__()
        self._db_path = db_path
        self._config_path = config_path
        self._mcp_client_factory = mcp_client_factory
        self._engine_factory = engine_factory
        self._embedder_factory = embedder_factory
        self._notifier = MuteNotifier() if notifier is None else notifier
        self._notices_state = notices_state
        self._active_window = active_window
        self._now = now
        self._loop: asyncio.AbstractEventLoop | None = None
        self._services: Services | None = None
        self._startup_failure: BaseException | None = None
        self._started = threading.Event()
        self._cancels: dict[int, CancelToken] = {}
        self._confirmations: dict[int, asyncio.Future[ConfirmationResponse]] = {}
        self._permissions: dict[int, asyncio.Future[PermissionResponse]] = {}
        self._mcp_permissions: dict[int, asyncio.Future[McpPermissionResponse]] = {}
        self._mcp_startup_task: asyncio.Task[None] | None = None
        self._voice_startup_task: asyncio.Task[None] | None = None
        self._download_task: asyncio.Task[None] | None = None
        self._speaker: Speaker | None = None
        self._speaker_wiring: VoiceWiring | None = None
        self._speaker_lock = asyncio.Lock()
        self._mode = "conversacion"
        self._silence = False
        self._events_startup_task: asyncio.Task[None] | None = None
        self._documents_startup_task: asyncio.Task[None] | None = None
        self._reasoning_tasks: set[asyncio.Task[None]] = set()
        self._native_tasks: set[asyncio.Task[None]] = set()

    def run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            self._services = Services.open_(
                self._db_path,
                self._config_path,
                confirmer=self._confirm,
                permission_confirmer=self._confirm_permission,
                mcp_permission_confirmer=self._confirm_mcp_permission,
                mcp_client_factory=self._mcp_client_factory,
                engine_factory=self._engine_factory,
                embedder_factory=self._embedder_factory,
                notifier=self._notifier,
                notices_state=self._notices_state,
                active_window=self._active_window,
                on_fire=self._emit_firing,
                now=self._now,
            )
            self._mode = self._services.voice_config.mode
        except BaseException as error:
            self._startup_failure = error
            self._loop = None
            self._started.set()
            loop.close()
            return

        self._mcp_startup_task = loop.create_task(self._services.start_mcp())
        self._mcp_startup_task.add_done_callback(self._notify_mcp_startup_failure)
        self._voice_startup_task = loop.create_task(self._start_voice())
        self._voice_startup_task.add_done_callback(self._notify_voice_startup_failure)
        self._launch_reasoning_check(loop)

        self._events_startup_task = loop.create_task(self._services.start_events())
        self._events_startup_task.add_done_callback(self._notify_events_startup_failure)

        loop.call_soon(self._services.start_memory)

        self._documents_startup_task = loop.create_task(self._services.start_documents())
        self._documents_startup_task.add_done_callback(self._notify_documents_startup_failure)

        self._started.set()
        try:
            loop.run_forever()
        finally:
            pending_ones = asyncio.all_tasks(loop)
            for task in pending_ones:
                task.cancel()
            if pending_ones:
                loop.run_until_complete(asyncio.gather(*pending_ones, return_exceptions=True))
            with contextlib.suppress(BaseException):
                loop.run_until_complete(self._close_speaker())
            with contextlib.suppress(BaseException):
                loop.run_until_complete(self._services.close_voice())
            with contextlib.suppress(BaseException):
                loop.run_until_complete(self._services.close_documents())
            with contextlib.suppress(BaseException):
                loop.run_until_complete(self._services.close_memory())
            with contextlib.suppress(BaseException):
                loop.run_until_complete(self._services.close_events())
            with contextlib.suppress(BaseException):
                loop.run_until_complete(self._services.close_mcp())
            self._services.close()
            with contextlib.suppress(BaseException):
                loop.run_until_complete(loop.shutdown_default_executor())
            asyncio.set_event_loop(None)
            loop.close()

    def _notify_mcp_startup_failure(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None and self._services is not None:
            self._services.add_mcp_startup_notice(
                f"el arranque de los servidores MCP concedidos falló de forma inesperada: {error}"
            )

    def _notify_voice_startup_failure(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None and self._services is not None:
            self._services.add_voice_notice(f"el arranque de la voz falló de forma inesperada: {error}")

    def _notify_events_startup_failure(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None and self._services is not None:
            self._services.add_events_notice(
                f"el arranque de los recordatorios y las vigilancias falló de forma inesperada: {error}"
            )

    def _notify_documents_startup_failure(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None and self._services is not None:
            self._services.add_documents_notice(f"el arranque de los documentos falló de forma inesperada: {error}")

    def _launch_reasoning_check(self, loop: asyncio.AbstractEventLoop) -> None:
        task = loop.create_task(self._check_reasoning())
        self._reasoning_tasks.add(task)
        task.add_done_callback(self._reasoning_tasks.discard)

    async def _check_reasoning(self) -> None:
        await self.services.check_reasoning()
        self.reasoning_checked.emit()

    def start_up(self, seconds: float = 10.0) -> None:
        self.start()
        if not self._started.wait(seconds):
            raise RuntimeError("el hilo motor no llego a arrancar")
        if self._startup_failure is not None:
            raise self._startup_failure

    def _live(self) -> asyncio.AbstractEventLoop | None:
        loop = self._loop
        return None if loop is None or loop.is_closed() else loop

    def shut_down(self, milliseconds: int = 5000) -> None:
        loop = self._live()
        if loop is None:
            return
        loop.call_soon_threadsafe(loop.stop)
        if not self.wait(milliseconds):
            raise RuntimeError(f"el hilo motor no termino en {milliseconds} ms")

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None:
            raise RuntimeError("el motor no esta arrancado")
        return self._loop

    @property
    def services(self) -> Services:
        if self._services is None:
            raise RuntimeError("el motor no esta arrancado")
        return self._services

    def _on_engine(self, function: Callable[[], T], seconds: float = QUESTION_SECONDS) -> T:
        async def wrapper() -> T:
            return function()

        future = asyncio.run_coroutine_threadsafe(wrapper(), self.loop)
        try:
            return future.result(seconds)
        except TimeoutError:
            future.cancel()
            raise TimeoutError(f"{function} no respondio en {seconds}s") from None

    def _on_engine_async(
        self,
        function: Callable[[], Coroutine[object, object, T]],
        seconds: float = QUESTION_SECONDS,
    ) -> T:
        async def wrapper() -> T:
            return await function()

        future = asyncio.run_coroutine_threadsafe(wrapper(), self.loop)
        try:
            return future.result(seconds)
        except TimeoutError:
            future.cancel()
            raise TimeoutError(f"{function} no respondio en {seconds}s") from None

    def _on_engine_after_reload(self, function: Callable[[], None]) -> None:
        async def wrapper() -> None:
            function()
            self._launch_reasoning_check(self.loop)
            self.services.start_memory()
            await self.services.start_documents()
            await self.services.start_mcp()
            await self._start_voice()

        future = asyncio.run_coroutine_threadsafe(wrapper(), self.loop)
        try:
            future.result(MCP_STARTUP_SECONDS)
        except TimeoutError:
            future.cancel()
            raise TimeoutError(f"{function} + arrancar_mcp no respondio en {MCP_STARTUP_SECONDS}s") from None

    def problem(self) -> str | None:
        return self._on_engine(lambda: self.services.problem)

    def has_config(self) -> bool:
        return self._on_engine(lambda: self.services.has_config)

    def config_path(self) -> Path:
        return self._on_engine(lambda: self.services.config_path)

    def create_config(self) -> None:
        self._on_engine_after_reload(self.services.create_config_from_template)

    def reload_catalog(self) -> None:
        self._on_engine_after_reload(self.services.reload)

    def providers(self) -> list[tuple[str, bool]]:
        return self._on_engine(self.services.providers)

    def omitted(self) -> list[str]:
        return self._on_engine(self.services.omitted)

    def detail(self, identifier: str) -> tuple[str, int, bool] | None:
        return self._on_engine(lambda: self.services.detail(identifier))

    def save_key(self, provider: str, key: str) -> None:
        self._on_engine_after_reload(lambda: self.services.save_key(provider, key))

    def retire_key(self, provider: str) -> None:
        self._on_engine_after_reload(lambda: self.services.retire_key(provider))

    def list_conversations(self) -> list[tuple[int, str]]:
        return self._on_engine(self.services.list_conversations)

    def list_conversations_with_activity(self) -> list[tuple[int, str, datetime]]:
        return self._on_engine(self.services.list_conversations_with_activity)

    def create_conversation(self, title: str) -> int:
        return self._on_engine(lambda: self.services.create_conversation(title))

    def rename_conversation(self, conv_id: int, title: str) -> None:
        self._on_engine(lambda: self.services.rename_conversation(conv_id, title))

    def delete_conversation(self, conv_id: int) -> None:
        self._on_engine(lambda: self.services.delete_conversation(conv_id))

    def history(self, conv_id: int) -> list[Message]:
        return self._on_engine(lambda: self.services.history(conv_id))

    def spending(self, conv_id: int | None = None, since: datetime | None = None) -> float:
        return self._on_engine(lambda: self.services.spending(conv_id, since))

    def boundary_rows(self, boundary_limit: int = 200) -> list[dict[str, object]]:
        return self._on_engine(lambda: self.services.boundary_rows(boundary_limit))

    def action_rows(self, boundary_limit: int = 200) -> list[dict[str, object]]:
        return self._on_engine(lambda: self.services.action_rows(boundary_limit))

    def discarded_permissions(self) -> tuple[str, ...]:
        return self._on_engine(lambda: self.services.discarded_permissions)

    def mcp_action_rows(self, boundary_limit: int = 200) -> list[dict[str, object]]:
        return self._on_engine(lambda: self.services.mcp_action_rows(boundary_limit))

    def mcp_notices(self) -> tuple[str, ...]:
        return self._on_engine(lambda: self.services.mcp_notices)

    def reasoning_available(self, provider_ident: str | None) -> tuple[bool, str]:
        return self._on_engine(lambda: self.services.reasoning_available(provider_ident))

    def consultant(self) -> str | None:
        return self._on_engine(lambda: self.services.consultant())

    def voice_available(self) -> tuple[bool, str]:
        return self._on_engine(lambda: self.services.voice_available)

    def voice_missing(self) -> tuple[ModelFile, ...]:
        return self._on_engine(lambda: self.services.voice_missing)

    def voice_notices(self) -> tuple[str, ...]:
        return self._on_engine(lambda: self.services.voice_notices)

    def voice_config(self) -> VoiceConfig:
        return self._on_engine(lambda: self.services.voice_config)

    def reading_available(self) -> bool:
        return self._on_engine(lambda: self.services.reading_available)

    def _emit_firing(self, firing: FiredEvent) -> None:
        with contextlib.suppress(RuntimeError):
            self.fired_event.emit(-1 if firing.conv_id is None else firing.conv_id, firing)

    def open_conversation_from_toast(self, event_ident: int, conv_id: int | None) -> None:
        if conv_id is None:
            return
        with contextlib.suppress(RuntimeError):
            self.open_conversation.emit(conv_id)

    def notify_native(self, obj: NativeEvent) -> None:
        loop = self._live()
        if loop is None:
            return

        def launch() -> None:
            services = self._services
            if services is None:
                return
            task = loop.create_task(services.receive_native(obj))
            self._native_tasks.add(task)
            task.add_done_callback(self._native_tasks.discard)

        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(launch)

    def event_rows(self, boundary_limit: int = 200) -> list[dict[str, object]]:
        return self._on_engine(lambda: self.services.event_rows(boundary_limit))

    def cancel_event(self, event_ident: int) -> bool:
        return self._on_engine(lambda: self.services.cancel_event(event_ident))

    def reactivate_event(self, event_ident: int) -> bool:
        return self._on_engine(lambda: self.services.reactivate_event(event_ident))

    def events_notices(self) -> tuple[str, ...]:
        return self._on_engine(self.services.events_notices)

    def add_events_notice(self, message: str) -> None:
        self._on_engine(lambda: self.services.add_events_notice(message))

    def armed_events(self) -> int:
        return self._on_engine(self.services.armed_events)

    def retire_notices(self, conv_id: int) -> None:
        self._on_engine(lambda: self.services.retire_notices(conv_id))

    def send(
        self,
        conv_id: int,
        text: str,
        provider_ident: str | None,
        *,
        consult: bool = False,
        think: bool = False,
    ) -> None:
        loop = self._live()
        if loop is None:
            self.failure.emit(conv_id, ProviderUnavailable("motor", "el motor ya no esta arrancado"))
            return
        cancel = CancelToken()
        if conv_id not in self._cancels:
            self._cancels[conv_id] = cancel
        asyncio.run_coroutine_threadsafe(
            self._turn(conv_id, text, provider_ident, cancel, consult=consult, think=think),
            loop,
        )

    def halt(self, *, conv_id: int | None = None) -> None:
        loop = self._live()
        if loop is None:
            return
        if conv_id is None:
            target = list(self._cancels.values())
        elif conv_id in self._cancels:
            target = [self._cancels[conv_id]]
        else:
            target = []
        for cancel in target:
            loop.call_soon_threadsafe(cancel.cancel)
        loop.call_soon_threadsafe(self._silence_on_engine)

    def busy(self) -> bool:
        return bool(self._cancels)

    async def _turn(
        self,
        conv_id: int,
        text: str,
        provider_ident: str | None,
        cancel: CancelToken,
        *,
        consult: bool = False,
        think: bool = False,
    ) -> None:
        try:
            chat = self.services.chat
            if chat is None:
                self.failure.emit(conv_id, NoProviderAvailable("motor", self.services.problem or ""))
                return

            terminal: Done | Failed | None = None
            speaker = self._speaker
            if speaker is not None:
                speaker.begin(conv_id)
            stream = chat.send(
                conv_id,
                text,
                provider_id=provider_ident,
                consult=consult,
                cancel=cancel,
                **with_reasoning(think),
            )
            async with contextlib.aclosing(stream):
                async for event in stream:
                    match event:
                        case TextDelta():
                            self.fragment.emit(conv_id, event.text)
                            if speaker is not None:
                                speaker.feed(conv_id, event.text)
                        case ReasoningDelta():
                            self.reasoning.emit(conv_id, event.text)
                        case ReasoningDone():
                            self.reasoning_done.emit(conv_id, event.part)
                        case Done() | Failed():
                            terminal = event
                        case Rerouted():
                            self.rerouted.emit(conv_id, event.reason)
                        case ConsultationStarted():
                            self.consultation_started.emit(conv_id, event.destination)
                        case ConsultationDone():
                            self.consultation_done.emit(conv_id, event)
                        case UsedMemory():
                            self.used_memory.emit(conv_id, event.part)
                        case MemoryActionDone():
                            self.memory_action.emit(conv_id, event)
                        case _:
                            pass
            # Se avisa del final cuando el turno ya está guardado.
            if isinstance(terminal, Done) and speaker is not None:
                await speaker.finish(conv_id, cancel)
            match terminal:
                case Done():
                    self.is_finished.emit(conv_id, terminal)
                case Failed():
                    self.failure.emit(conv_id, terminal.error)
                case None:
                    self.cancelled.emit(conv_id)
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            with contextlib.suppress(Exception):
                traceback.print_exception(error)
            self.failure.emit(conv_id, InternalFailure.since(error))
        finally:
            if self._cancels.get(conv_id) is cancel:
                del self._cancels[conv_id]

    async def _confirm(self, conv_id: int, request: ConfirmationRequest) -> ConfirmationResponse:
        future: asyncio.Future[ConfirmationResponse] = asyncio.get_running_loop().create_future()
        self._confirmations[conv_id] = future
        self.requested_confirmation.emit(conv_id, request)
        try:
            return await future
        except asyncio.CancelledError:
            self.expired_confirmation.emit(conv_id)
            raise
        finally:
            if self._confirmations.get(conv_id) is future:
                del self._confirmations[conv_id]

    def answer_confirmation(self, conv_id: int, response: ConfirmationResponse) -> None:
        loop = self._live()
        if loop is None:
            return
        future = self._confirmations.get(conv_id)
        if future is None:
            return

        def resolve() -> None:
            if not future.done():
                future.set_result(response)

        loop.call_soon_threadsafe(resolve)

    def cancel_confirmations(self) -> None:
        for conv_id in list(self._confirmations):
            self.answer_confirmation(conv_id, ConfirmationResponse(UserDecision.CANCEL))

    async def _confirm_permission(self, conv_id: int, request: PermissionRequest) -> PermissionResponse:
        future: asyncio.Future[PermissionResponse] = asyncio.get_running_loop().create_future()
        self._permissions[conv_id] = future
        self.requested_permission.emit(conv_id, request)
        try:
            return await future
        except asyncio.CancelledError:
            self.expired_permission.emit(conv_id)
            raise
        finally:
            if self._permissions.get(conv_id) is future:
                del self._permissions[conv_id]

    def answer_permission(self, conv_id: int, response: PermissionResponse) -> None:
        loop = self._live()
        if loop is None:
            return
        future = self._permissions.get(conv_id)
        if future is None:
            return

        def resolve() -> None:
            if not future.done():
                future.set_result(response)

        loop.call_soon_threadsafe(resolve)

    def cancel_permissions(self) -> None:
        for conv_id in list(self._permissions):
            self.answer_permission(conv_id, PermissionResponse(PermissionDecision.DENY))

    async def _confirm_mcp_permission(self, conv_id: int, request: McpPermissionRequest) -> McpPermissionResponse:
        future: asyncio.Future[McpPermissionResponse] = asyncio.get_running_loop().create_future()
        self._mcp_permissions[conv_id] = future
        self.requested_mcp_permission.emit(conv_id, request)
        try:
            return await future
        except asyncio.CancelledError:
            self.expired_mcp_permission.emit(conv_id)
            raise
        finally:
            if self._mcp_permissions.get(conv_id) is future:
                del self._mcp_permissions[conv_id]

    def answer_mcp_permission(self, conv_id: int, response: McpPermissionResponse) -> None:
        loop = self._live()
        if loop is None:
            return
        future = self._mcp_permissions.get(conv_id)
        if future is None:
            return

        def resolve() -> None:
            if not future.done():
                future.set_result(response)

        loop.call_soon_threadsafe(resolve)

    def cancel_mcp_permissions(self) -> None:
        for conv_id in list(self._mcp_permissions):
            self.answer_mcp_permission(conv_id, McpPermissionResponse(McpPermissionDecision.DENY))

    async def _start_voice(self) -> None:
        async with self._speaker_lock:
            if self._speaker is not None and self._speaker_wiring is not self.services.voice:
                await self._close_speaker()
            await self.services.start_voice()
            await self._rearm_speaker()

    async def _rearm_speaker(self) -> None:
        wiring = self.services.voice
        if self._speaker is not None and self._speaker_wiring is wiring:
            return
        await self._close_speaker()
        self._speaker_wiring = wiring
        if wiring is None or wiring.tts is None:
            return
        speaker = Speaker(
            wiring.tts,
            wiring.speak_executor,
            on_chunk=self._on_chunk,
            on_done=self._done_of(wiring.tts.id),
            on_failure=self._on_speech_failure,
            gate=self.services,
            destination=wiring.remote_target,
        )
        speaker.active = self._active_reading()
        self._speaker = speaker

    async def _close_speaker(self) -> None:
        old, self._speaker = self._speaker, None
        if old is not None:
            await old.close()

    def _on_chunk(self, conv_id: int, chunk: AudioChunk) -> None:
        self.audio_ready.emit(conv_id, chunk)

    def _done_of(self, model: str) -> Callable[[int, VoiceDone], None]:
        def on_done(conv_id: int, done_item: VoiceDone) -> None:
            try:
                self.services.record_speech_spending(conv_id, done_item, model=model)
            except Exception as error:
                self.voice_failed.emit(conv_id, f"el gasto de la lectura no se anotó: {reason_of(error)}")
            self.voice_done.emit(conv_id, done_item)

        return on_done

    def _on_speech_failure(self, conv_id: int, reason: str) -> None:
        self.voice_failed.emit(conv_id, reason)

    def _active_reading(self) -> bool:
        return self._mode == "conversacion" and not self._silence

    def _apply_reading(self) -> None:
        if self._speaker is None:
            return
        active = self._active_reading()
        self._speaker.active = active
        if not active:
            self._speaker.silence()

    def _silence_on_engine(self) -> None:
        if self._speaker is not None:
            self._speaker.silence()

    def transcribe(self, conv_id: int, audio: Audio, mode: str) -> None:
        loop = self._live()
        if loop is None:
            self.voice_failed.emit(conv_id, ENGINE_OFF)
            self.transcription_finished.emit(conv_id)
            return
        asyncio.run_coroutine_threadsafe(self._transcribe(conv_id, audio, mode), loop)

    async def _transcribe(self, conv_id: int, audio: Audio, mode: str) -> None:
        try:
            try:
                transcription, done_item = await self.services.transcribe(conv_id, audio)
            except asyncio.CancelledError:
                raise
            except TranscriptionFailed as error:
                self.voice_done.emit(conv_id, error.done_item)
                self.voice_failed.emit(conv_id, error.reason)
                return
            except VoiceError as error:
                self.voice_failed.emit(conv_id, error.reason)
                return
            except BaseException as error:
                self.voice_failed.emit(conv_id, f"{type(error).__name__}: {error}")
                return
            if done_item is not None:
                self.voice_done.emit(conv_id, done_item)
            self.transcribed.emit(conv_id, transcription.text, mode)
        finally:
            self.transcription_finished.emit(conv_id)

    def silence(self) -> None:
        loop = self._live()
        if loop is None:
            return
        loop.call_soon_threadsafe(self._silence_on_engine)

    def put_mode(self, mode: str) -> None:
        loop = self._live()
        if loop is None:
            return

        def apply() -> None:
            self._mode = mode
            self._apply_reading()

        loop.call_soon_threadsafe(apply)

    def put_silence(self, active: bool) -> None:
        loop = self._live()
        if loop is None:
            return

        def apply() -> None:
            self._silence = active
            self._apply_reading()

        loop.call_soon_threadsafe(apply)

    def download_voice_models(self) -> None:
        loop = self._live()
        if loop is None:
            self.download_progress.emit(ENGINE_OFF)
            return

        def launch() -> None:
            if self._download_task is not None and not self._download_task.done():
                return
            self._download_task = loop.create_task(self._download())

        loop.call_soon_threadsafe(launch)

    async def _download(self) -> None:
        def progress(done_items: int, total: int) -> None:
            self.download_progress.emit(f"{megabytes(done_items)} / {megabytes(total)} MB")

        try:
            await self.services.download_voice_models(progress, CancelToken())
            async with self._speaker_lock:
                await self._rearm_speaker()
        except asyncio.CancelledError:
            raise
        except VoiceError as error:
            self.download_progress.emit(error.reason)
            return
        except Exception as error:
            self.download_progress.emit(f"{type(error).__name__}: {error}")
            return
        self.download_progress.emit(PROGRESS_READY)

    def memories(self) -> list[dict[str, object]]:
        return self._on_engine(self.services.memories)

    def add_memory(self, text: str) -> int:
        return self._on_engine_async(lambda: self.services.add_memory(text), MEMORY_SECONDS)

    def edit_memory(self, memory_id: int, text: str) -> None:
        self._on_engine_async(lambda: self.services.edit_memory(memory_id, text), MEMORY_SECONDS)

    def delete_memory(self, memory_id: int) -> None:
        self._on_engine(lambda: self.services.delete_memory(memory_id))

    def activate_memory(self, memory_id: int, active: bool) -> None:
        self._on_engine(lambda: self.services.activate_memory(memory_id, active))

    def undo_remember(self, memory_id: int) -> None:
        self._on_engine(lambda: self.services.undo_remember(memory_id))

    def undo_forget(self, memory_id: int) -> None:
        self._on_engine(lambda: self.services.undo_forget(memory_id))

    def mark_private(self, conv_id: int, private: bool) -> None:
        self._on_engine(lambda: self.services.mark_private(conv_id, private))

    def is_private(self, conv_id: int) -> bool:
        return self._on_engine(lambda: self.services.is_private(conv_id))

    def private_items(self) -> frozenset[int]:
        return self._on_engine(self.services.private_items)

    def memory_state(self) -> dict[str, object]:
        return self._on_engine(self.services.memory_state)

    def reindex(self) -> None:
        self._on_engine(self.services.reindex)

    def memory_notices(self) -> tuple[str, ...]:
        return self._on_engine(lambda: self.services.memory_notices)

    def documents_folders(self) -> list[dict[str, object]]:
        return self._on_engine(self.services.documents_folders)

    def add_folder(self, folder: str) -> None:
        self._on_engine_after_reload(lambda: self.services.add_folder(folder))

    def remove_folder(self, folder: str) -> None:
        self._on_engine_after_reload(lambda: self.services.remove_folder(folder))

    def reason_not_to_grant(self, folder: str) -> str:
        return self._on_engine(lambda: self.services.reason_not_to_grant(folder))

    def grant_folder(self, folder: str) -> None:
        self._on_engine_after_reload(lambda: self.services.grant_folder(folder))

    def reindex_folder(self, folder: Path) -> None:
        self._on_engine(lambda: self.services.reindex_folder(folder))

    def documents_state(self) -> dict[str, object]:
        return self._on_engine(self.services.documents_state)

    def document_path(self, document_id: int) -> Path | None:
        return self._on_engine(lambda: self.services.document_path(document_id))

    def documents_notices(self) -> tuple[str, ...]:
        return self._on_engine(lambda: self.services.documents_notices)
