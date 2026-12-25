from collections.abc import Sequence

from proyecto_y.voice.engines import VoiceError


class FalseEgress:
    def __init__(self, frequency: int, free_ones: int = 1000) -> None:
        self.frequency = frequency
        self.free_ones = free_ones
        self.accepts = True
        self.attempts = 0
        self.consultations = 0
        self.writings: list[int] = []
        self.written = bytearray()
        self.silent = False
        self.us = 0

    def write(self, pcm: bytes) -> int:
        self.attempts += 1
        if not self.accepts:
            return 0
        self.writings.append(len(pcm))
        self.written.extend(pcm)
        return len(pcm)

    def free_bytes(self) -> int:
        self.consultations += 1
        return 0 if self.silent else self.free_ones

    def played_us(self) -> int:
        return self.us

    def silence(self) -> None:
        self.silent = True

    @property
    def written_us(self) -> int:
        return len(self.written) * 500_000 // self.frequency

    @property
    def is_finished(self) -> bool:
        if not self.written:
            return False
        return self.us >= self.written_us

    def advance_us(self, us: int) -> None:
        self.us += us

    def play_all(self) -> None:
        self.us = self.written_us


class FakeEgressFactory:
    def __init__(self, free_ones: int = 1000, *, error: str = "") -> None:
        self.free_ones = free_ones
        self.error = error
        self.egresses: list[FalseEgress] = []

    def create(self, frequency: int) -> FalseEgress:
        if self.error:
            raise VoiceError(self.error)
        output = FalseEgress(frequency, self.free_ones)
        self.egresses.append(output)
        return output


class FalseEntry:
    def __init__(
        self,
        chunks: Sequence[bytes] = (),
        *,
        filler: bytes = b"",
        fmt: tuple[int, int, str] = (16000, 1, "int16"),
    ) -> None:
        self._pending_ones = list(chunks)
        self._filler = filler
        self._fmt = fmt
        self.error = ""
        self.read_items = 0
        self.started = 0
        self.stops = 0

    def begin(self) -> None:
        self.started += 1

    def read(self) -> bytes:
        data = self._pending_ones.pop(0) if self._pending_ones else self._filler
        if data:
            self.read_items += 1
        return data

    def halt(self) -> None:
        self.stops += 1

    def fmt(self) -> tuple[int, int, str]:
        return self._fmt

    def error_state(self) -> str:
        return self.error


class FakeInputFactory:
    def __init__(
        self,
        entry: FalseEntry | None = None,
        *,
        names: Sequence[str] = ("Micrófono (Realtek)",),
        creates: bool = True,
    ) -> None:
        self.entry = FalseEntry() if entry is None else entry
        self._names = list(names)
        self._creates = creates
        self.requested_items: list[str] = []

    def set_names(self, names: Sequence[str]) -> None:
        self._names = list(names)

    def names(self) -> list[str]:
        return list(self._names)

    def create(self, name: str) -> FalseEntry | None:
        self.requested_items.append(name)
        return self.entry if self._creates else None
