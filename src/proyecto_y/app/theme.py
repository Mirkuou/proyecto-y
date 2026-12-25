"""Aplica los temas y los recarga si cambian."""

import hashlib
import os
import re
import shutil
import stat
import sys
import tempfile
import weakref
from collections.abc import Callable, Collection, Iterable, Iterator
from contextlib import contextmanager, suppress
from importlib import resources
from pathlib import Path
from typing import NamedTuple

from PySide6.QtCore import (
    QBuffer,
    QByteArray,
    QFileSystemWatcher,
    QMessageLogContext,
    QObject,
    Qt,
    QTimer,
    QtMsgType,
    Signal,
    qInstallMessageHandler,
)
from PySide6.QtGui import QGuiApplication, QImage, QImageReader, QImageWriter
from PySide6.QtWidgets import QApplication, QWidget

from proyecto_y.app import chat_view, conversation_list, icons, status_line, theme_properties
from proyecto_y.appearance import (
    DEFAULT_THEME,
    FileTooLarge,
    Mode,
    Preference,
    Theme,
    Variant,
    discover,
    error_reason,
    measure_without_following,
    read_qss,
    read_without_following,
    with_header,
)
from proyecto_y.appearance import preference as preferences
from proyecto_y.config.toml_io import UnreadableToml, read_toml

DECLARE_PROPERTIES = (chat_view, conversation_list, icons, status_line)

RELOAD_WAIT = 200

MAX_STYLESHEET_NOTICES = 5
MAX_STYLESHEET = 1024 * 1024
BROKEN = "Could not parse application stylesheet"
_UNKNOWN = re.compile(r"Unknown property (\S+)")
_NO_PROPERTY = re.compile(r'does not have a property named\s+"([^"]+)"')
_DECLARATION = re.compile(r"qproperty-([A-Za-z_]\w*+)\s*+:([^;{}]*+)(;?)", re.IGNORECASE)
_QPROPERTY = re.compile(r"qproperty-([^\s:;{}]*+)", re.IGNORECASE)
_ATTACHED = re.compile(r"[\w-]qproperty-", re.IGNORECASE)
_TYPE_NAME = {
    theme_properties.COLOR: "un color válido",
    theme_properties.WHOLE: "un número entero dentro de su rango",
    theme_properties.TEXT: "un valor admitido",
}
_URL = re.compile(r"url\s*+\((?P<value>[^)]*+)\)", re.IGNORECASE)
_LOOSE_URL = re.compile(r"url\s*+\(", re.IGNORECASE)
_IMPORT = re.compile(r"@import", re.IGNORECASE)
_THEME_PATH = re.compile(r"[A-Za-z0-9._-]++(?:/[A-Za-z0-9._-]++)*+")
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".gif"})
BITMAP_FORMATS = frozenset({b"png", b"jpeg", b"bmp", b"gif"})
MAX_IMAGE = 5 * 1024 * 1024
MAX_SIDE = 1024
MAX_PIXELS = MAX_SIDE * MAX_SIDE
MAX_IMAGES = 64
NOT_A_THEME_IMAGE = "que no es una imagen PNG, JPG, BMP o GIF de la carpeta del tema"
COPIES_PREFIX = "proyecto-y-temas-"


def builtin_themes() -> Path:
    return Path(str(resources.files("proyecto_y.app") / "themes"))


def read_base() -> str:
    return read_qss(builtin_themes() / "base.qss")


def pin_fusion(app: QApplication) -> None:
    app.setStyle("Fusion")


def read_preference(path: Path, themes: Collection[str]) -> tuple[Preference, list[str]]:
    if not path.exists():
        return preferences.interpret(None, themes)
    try:
        data = read_toml(path)
    except UnreadableToml as error:
        return preferences.unreadable(str(error))
    return preferences.interpret(data, themes, path.name)


def remove_invalid_values(text: str) -> tuple[str, list[str]]:
    notices: list[str] = []

    def substitute(found_item: re.Match[str]) -> str:
        finished = found_item.group(3) == ";" or text.startswith("}", found_item.end())
        name, value = found_item.group(1), found_item.group(2).strip().strip("\"'")
        kind = theme_properties.KINDS.get(name)
        if not finished or kind is None or kind.supports(value):
            return found_item.group(0)
        notices.append(f"qproperty-{name}: «{value}» no es {_TYPE_NAME[kind.category]}; se usa el valor por defecto.")
        return " "

    return _DECLARATION.sub(substitute, text), notices


def review_properties(text: str) -> str | None:
    attached = _ATTACHED.search(text)
    if attached is not None:
        return f"lleva «{attached.group(0)}», una qproperty- pegada a otra palabra"
    for found_item in _QPROPERTY.finditer(text):
        name = found_item.group(1)
        if name and name not in theme_properties.KINDS:
            return f"usa qproperty-{name}, que no es una propiedad de los temas"
    return None


def _safe_measure(path: Path) -> os.stat_result | None:
    try:
        return measure_without_following(path)
    except OSError:
        return None


def _theme_file(folder: Path, parts: list[str]) -> Path | None:
    destination = folder
    measure = _safe_measure(destination)
    for part in parts:
        if measure is None:
            return None
        destination = destination / part
        measure = _safe_measure(destination)
    if measure is None or not stat.S_ISREG(measure.st_mode):
        return None
    return destination


def _theme_image(value: str, folder: Path) -> Path | None:
    parts = value.split("/")
    if (
        not _THEME_PATH.fullmatch(value)
        or any(part in {".", ".."} for part in parts)
        or Path(value).suffix.lower() not in IMAGE_EXTENSIONS
    ):
        return None
    return _theme_file(folder, parts)


class Copy(NamedTuple):
    path: Path
    pixels: int


def _decode(data: bytes) -> QImage | str:
    entry = QBuffer()
    entry.setData(QByteArray(data))
    reader = QImageReader(entry)
    if bytes(reader.format().data()) not in BITMAP_FORMATS:
        return NOT_A_THEME_IMAGE
    size = reader.size()
    if not size.isValid() or size.isEmpty():
        return NOT_A_THEME_IMAGE
    if size.width() > MAX_SIDE or size.height() > MAX_SIDE:
        return f"que mide más de {MAX_SIDE}×{MAX_SIDE} píxeles"
    image = reader.read()
    if image.isNull():
        return NOT_A_THEME_IMAGE
    return image


class ImageCopies:
    def __init__(self, root: Path | None = None) -> None:
        self._root = root
        self._folder: Path | None = None
        self._delete: weakref.finalize[[Path], ImageCopies] | None = None
        self._done_items: dict[str, Copy] = {}

    def folder(self) -> Path:
        if self._folder is None:
            folder = Path(tempfile.mkdtemp(prefix=COPIES_PREFIX, dir=self._root))
            self._delete = weakref.finalize(self, _delete_folder, folder)
            self._folder = folder
        return self._folder

    def copy(self, data: bytes) -> Copy | str:
        fingerprint = hashlib.sha256(data).hexdigest()
        done_item = self._done_items.get(fingerprint)
        if done_item is not None and done_item.path.is_file():
            return done_item
        image = _decode(data)
        if isinstance(image, str):
            return image
        output = QBuffer()
        if not QImageWriter(output, b"png").write(image):
            return NOT_A_THEME_IMAGE
        path = self.folder() / f"{fingerprint}.png"
        path.write_bytes(bytes(output.data().data()))
        copy = Copy(path, image.width() * image.height())
        self._done_items[fingerprint] = copy
        return copy

    def keep_those_of(self, stylesheet: str) -> None:
        if self._folder is None:
            return
        named_items = {
            found_item.group(1)
            for found_item in re.finditer(re.escape(self._folder.as_posix()) + r"/([0-9a-f]{64})\.png", stylesheet)
        }
        for fingerprint in [fingerprint for fingerprint in self._done_items if fingerprint not in named_items]:
            copy = self._done_items.pop(fingerprint)
            with suppress(OSError):
                copy.path.unlink(missing_ok=True)

    def close(self) -> None:
        if self._delete is not None:
            self._delete()
        self._folder, self._delete = None, None
        self._done_items.clear()


def _delete_folder(folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)


def _theme_copy(value: str, folder: Path, copies: ImageCopies) -> Copy | str:
    file = _theme_image(value, folder)
    if file is None:
        return NOT_A_THEME_IMAGE
    try:
        data = read_without_following(file, MAX_IMAGE)
    except FileTooLarge:
        return f"que pesa más de {MAX_IMAGE // (1024 * 1024)} MB"
    except OSError:
        return NOT_A_THEME_IMAGE
    try:
        return copies.copy(data)
    except OSError as error:
        return f"que no se pudo copiar a la carpeta de la aplicación ({error_reason(error)})"


def review_urls(text: str, folder: Path, copies: ImageCopies) -> tuple[str, str | None]:
    if "\\" in text:
        return text, "lleva una barra invertida (en un url() las carpetas se separan con «/»)"
    if _IMPORT.search(text):
        return text, "usa @import"
    if _LOOSE_URL.search(text, text.rfind(")") + 1):
        return text, "tiene un url( sin cerrar"
    if len(_LOOSE_URL.findall(text)) != len(_URL.findall(text)):
        return text, "tiene un url( sin cerrar"
    outside: list[str] = []
    seen: dict[str, Copy | str] = {}
    summed: set[Path] = set()
    pixels = 0

    def substitute(found_item: re.Match[str]) -> str:
        nonlocal pixels
        if outside:
            return found_item.group(0)
        value = found_item.group("value").strip().strip("\"'")
        if value not in seen:
            if len(seen) >= MAX_IMAGES:
                outside.append(f"usa más de {MAX_IMAGES} imágenes distintas")
                return found_item.group(0)
            seen[value] = _theme_copy(value, folder, copies)
        copy = seen[value]
        if isinstance(copy, str):
            outside.append(f"usa url({value}), {copy}")
            return found_item.group(0)
        if copy.path not in summed:
            summed.add(copy.path)
            pixels += copy.pixels
            if pixels > MAX_PIXELS:
                outside.append(
                    f"usa url({value}), y con ella sus imágenes pasan de {MAX_SIDE}×{MAX_SIDE} píxeles entre todas"
                )
                return found_item.group(0)
        return f'url("{copy.path.as_posix()}")'

    reviewed = _URL.sub(substitute, text)
    if outside:
        return text, outside[0]
    return reviewed, None


def _named_items(text: str) -> list[str]:
    if _LOOSE_URL.search(text, text.rfind(")") + 1) is not None:
        return []
    values: dict[str, None] = {}
    for found_item in _URL.finditer(text):
        values[found_item.group("value").strip().strip("\"'")] = None
        if len(values) == MAX_IMAGES:
            break
    return list(values)


def _copy_images(texts: Iterable[str], folder: Path, destination: Path) -> None:
    for value in dict.fromkeys(value for text in texts for value in _named_items(text)):
        file = _theme_image(value, folder)
        if file is None:
            continue
        try:
            data = read_without_following(file, maximum=MAX_IMAGE)
        except OSError:
            continue
        copy = destination / value
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(data)


def review(text: str, folder: Path, copies: ImageCopies) -> tuple[str, str | None]:
    foreign = review_properties(text)
    if foreign is not None:
        return text, foreign
    return review_urls(text, folder, copies)


def _exists_without_following(path: Path) -> bool:
    try:
        return measure_without_following(path) is not None
    except OSError:
        return True


def _can_be_watched(path: Path) -> bool:
    return _safe_measure(path.parent) is not None and _safe_measure(path) is not None


class Schemes(QObject):
    changed = Signal()

    def from_system(self) -> Variant:
        raise NotImplementedError

    def ask_for(self, variant: Variant) -> None:
        raise NotImplementedError

    def release(self) -> None:
        raise NotImplementedError


class QtSchemes(Schemes):
    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._hints = QGuiApplication.styleHints()
        self._hints.colorSchemeChanged.connect(self._on_change)

    def _on_change(self, _schema: Qt.ColorScheme) -> None:
        self.changed.emit()

    def from_system(self) -> Variant:
        dark = self._hints.colorScheme() == Qt.ColorScheme.Dark
        return Variant.DARK if dark else Variant.LIGHT

    def ask_for(self, variant: Variant) -> None:
        schema = Qt.ColorScheme.Dark if variant is Variant.DARK else Qt.ColorScheme.Light
        self._hints.setColorScheme(schema)

    def release(self) -> None:
        self._hints.unsetColorScheme()


class ThemeManager(QObject):
    applied = Signal(str, str)
    notice = Signal(str)
    changed_notices = Signal()

    def __init__(
        self,
        app: QApplication,
        *,
        builtin_root: Path,
        user: Path,
        preference: Path,
        schemes: Schemes | None = None,
        base: str | None = None,
        copies: ImageCopies | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._app = app
        self._builtin = builtin_root
        self._user = user
        self._preference_path = preference
        self._schemes = schemes if schemes is not None else QtSchemes(self)
        self._base = base if base is not None else read_base()
        self._copies = copies if copies is not None else ImageCopies()
        self._last_good = self._base
        self._requested_ok: Variant | None = None
        self._probe: QWidget | None = QWidget()
        self._probe.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        self._probe.ensurePolished()
        app.aboutToQuit.connect(self.close)
        self._themes: list[Theme] = []
        self._preference = Preference()
        self._active: Theme | None = None
        self._variant: Variant | None = None
        self._applying = False
        self._catalog_notices: list[str] = []
        self._general_notices: list[str] = []
        self._stylesheet_notices: list[str] = []
        self._depth = 0
        self._generation = 0
        self._pending_ones: list[str] = []
        self._pending_applied = False
        self._announced_notices: list[str] = []
        self._watched: Path | None = None
        self._watchman = QFileSystemWatcher(self)
        self._watchman.fileChanged.connect(self._on_disk_change)
        self._watchman.directoryChanged.connect(self._on_disk_change)
        self._wait_time = QTimer(self)
        self._wait_time.setSingleShot(True)
        self._wait_time.setInterval(RELOAD_WAIT)
        self._wait_time.timeout.connect(self.reload)
        self._schemes.changed.connect(self._on_schema_change)

    def themes(self) -> list[Theme]:
        return list(self._themes)

    def preference(self) -> Preference:
        return self._preference

    def active(self) -> Theme | None:
        return self._active

    def variant(self) -> Variant | None:
        return self._variant

    def user_folder(self) -> Path:
        return self._user

    def notices(self) -> list[str]:
        return [*self._catalog_notices, *self._general_notices, *self._stylesheet_notices]

    def start_up(self) -> None:
        with self._operation():
            self._general_notices = []
            self._discover()
            preference, notices = read_preference(self._preference_path, {t.id for t in self._themes})
            self._preference = preference
            for notice in notices:
                self._notify_general(notice)
            self._apply_with_fallback()

    def _apply_with_fallback(self) -> None:
        chosen = self._chosen_theme()
        if self._apply() or chosen is None or chosen.id == DEFAULT_THEME:
            return
        broken, broken_notices = self._watched, self._stylesheet_notices
        sobrio = self._by_id(DEFAULT_THEME)
        if sobrio is None or not self._apply(sobrio):
            return
        fallback = f"Se usa «{sobrio.name}» hasta que «{chosen.name}» se pueda aplicar."
        self._stylesheet_notices = [*broken_notices, fallback, *self._stylesheet_notices]
        self._pending_ones.append(fallback)
        if broken is not None:
            self._watch(broken)

    def use(self, theme_id: str, mode: Mode) -> None:
        with self._operation():
            if theme_id not in {t.id for t in self._themes}:
                self._notify_general(f"El tema «{theme_id}» no existe: se sigue con el actual.")
                return
            self._general_notices = []
            self._preference = Preference(theme_id, mode)
            try:
                preferences.write(self._preference_path, self._preference)
            except OSError as error:
                self._notify_general(
                    f"No se pudo guardar la apariencia en {self._preference_path}: {error_reason(error)}"
                )
            self._apply()

    def rediscover(self) -> None:
        with self._operation():
            self._discover()

    def duplicate(self) -> str:
        with self._operation():
            return self._duplicate()

    def _duplicate(self) -> str:
        origin = self._active if self._active is not None else self._chosen_theme()
        if origin is None:
            raise OSError("No hay ningún tema que duplicar.")
        if _exists_without_following(self._user) and _safe_measure(self._user) is None:
            raise OSError(
                f"La carpeta de temas {self._user} es un enlace, una unión o está en la nube: no se escribe en ella."
            )
        texts: dict[str, str] = {}
        for variant in Variant:
            file = origin.file(variant)
            if file.name in texts:
                continue
            try:
                text = read_qss(file, MAX_STYLESHEET)
            except FileTooLarge as error:
                raise OSError(f"{file} pesa más de 1 MB: no se puede duplicar.") from error
            except UnicodeDecodeError as error:
                raise OSError(f"{file} no está en UTF-8: no se puede duplicar.") from error
            texts[file.name] = with_header(text, f"{origin.name} (copia)", origin.version)
        new = self._free_id(f"{origin.id}-copia")
        destination = self._user / new
        destination.mkdir(parents=True)
        for name, text in texts.items():
            (destination / name).write_text(text, encoding="utf-8", newline="\n")
        _copy_images(texts.values(), origin.file(Variant.LIGHT).parent, destination)
        self._discover()
        self.use(new, self._preference.mode)
        return new

    def reload(self) -> None:
        with self._operation():
            chosen, active = self._chosen_theme(), self._active
            if chosen is not None and (active is None or active.id != chosen.id):
                self._apply_with_fallback()
            else:
                self._apply()

    def close(self) -> None:
        self._wait_time.stop()
        self._stop_watching()
        self._copies.close()
        if self._probe is not None:
            probe, self._probe = self._probe, None
            probe.deleteLater()

    @contextmanager
    def _operation(self) -> Iterator[None]:
        if self._depth == 0:
            self._generation += 1
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1
            if self._depth == 0:
                self._emit_pending()

    def _emit_pending(self) -> None:
        generation = self._generation
        pending_ones, self._pending_ones = list(dict.fromkeys(self._pending_ones)), []
        applied, self._pending_applied = self._pending_applied, False
        in_force_ones = self.notices()
        for text in pending_ones:
            if text in in_force_ones:
                self.notice.emit(text)
                if self._generation != generation:
                    return
        if applied and self._active is not None and self._variant is not None:
            self.applied.emit(self._active.id, self._variant.value)
        current_ones = self.notices()
        if current_ones != self._announced_notices:
            self._announced_notices = current_ones
            self.changed_notices.emit()

    def _discover(self) -> None:
        discovery = discover(self._builtin, self._user)
        self._themes = discovery.themes
        new_items = [a for a in discovery.notices if a not in self._catalog_notices]
        self._catalog_notices = list(discovery.notices)
        self._pending_ones.extend(new_items)

    def _by_id(self, theme_id: str) -> Theme | None:
        return next((t for t in self._themes if t.id == theme_id), None)

    def _free_id(self, base: str) -> str:
        busy_ones = {t.id for t in self._themes}
        candidate, number = base, 2
        while candidate in busy_ones or _exists_without_following(self._user / candidate):
            candidate, number = f"{base}-{number}", number + 1
        return candidate

    def _chosen_theme(self) -> Theme | None:
        return self._by_id(self._preference.theme) or self._by_id(DEFAULT_THEME)

    def _pin_schema(self) -> tuple[Variant, Variant | None]:
        if self._preference.mode is Mode.SYSTEM:
            self._schemes.release()
            return self._schemes.from_system(), None
        variant = Variant.DARK if self._preference.mode is Mode.DARK else Variant.LIGHT
        self._schemes.ask_for(variant)
        return variant, variant

    def _return_to_good(self) -> None:
        if self._requested_ok is None:
            self._schemes.release()
        else:
            self._schemes.ask_for(self._requested_ok)
        self._app.setStyleSheet(self._last_good)

    def _apply(self, theme: Theme | None = None) -> bool:
        self._applying = True
        try:
            chosen = theme if theme is not None else self._chosen_theme()
            if chosen is None:
                return self._apply_base_alone()
            return self._apply_for_real(chosen)
        finally:
            self._applying = False
            self._copies.keep_those_of(self._last_good)

    def _apply_base_alone(self) -> bool:
        variant, requested = self._pin_schema()
        self._stop_watching()
        self._stylesheet_notices = []
        self._app.setStyleSheet(self._base)
        self._last_good, self._requested_ok = self._base, requested
        self._active, self._variant = None, variant
        self._notify_stylesheet_issue("No hay ningún tema que aplicar: se usa solo la base interna.")
        return False

    def _apply_for_real(self, theme: Theme) -> bool:
        variant, requested = self._pin_schema()
        path = theme.file(variant)
        self._watch(path)
        self._stylesheet_notices = []
        try:
            text = read_qss(path, MAX_STYLESHEET)
        except FileTooLarge:
            return self._reject(f"{path} pesa más de 1 MB: no se aplica.")
        except UnicodeDecodeError:
            return self._reject(f"{path} no está en UTF-8: no se aplica. Guárdalo en UTF-8.")
        except OSError as error:
            return self._reject(f"No se pudo leer {path}: {error_reason(error)}. No se aplica.")
        invalid_items: list[str] = []
        _, reason = review(text, path.parent, self._copies)
        if reason is None:
            text, invalid_items = remove_invalid_values(text)
            text, reason = review(text, path.parent, self._copies)
        if reason is not None:
            return self._reject(f"{path} {reason}: no se aplica.")
        stylesheet = f"{self._base}\n{text}"
        messages = self._apply_while_listening(stylesheet)
        if any(BROKEN in message for message in messages):
            return self._reject(f"{path} tiene un error de sintaxis: no se aplica.")
        self._last_good, self._requested_ok = stylesheet, requested
        self._active, self._variant = theme, variant
        for notice in self._notices_of(messages, [*invalid_items, *theme_properties.invalid_items()], path):
            self._notify_stylesheet_issue(notice)
        self._pending_applied = True
        return True

    def _reject(self, notice: str) -> bool:
        self._return_to_good()
        self._notify_stylesheet_issue(notice)
        return False

    def _apply_while_listening(self, stylesheet: str) -> list[str]:
        messages: list[str] = []
        previous: Callable[[QtMsgType, QMessageLogContext, str], object] | None = None

        def listen(kind: QtMsgType, context: QMessageLogContext, message: str) -> None:
            if BROKEN in message or _UNKNOWN.search(message) or _NO_PROPERTY.search(message):
                messages.append(message)
            elif previous is not None:
                previous(kind, context, message)
            else:
                print(message, file=sys.stderr)

        theme_properties.drain_invalid()
        previous = qInstallMessageHandler(listen)
        try:
            self._app.setStyleSheet(stylesheet)
        finally:
            qInstallMessageHandler(previous)
        return messages

    @staticmethod
    def _notices_of(messages: list[str], invalid_items: list[str], path: Path) -> list[str]:
        notices: list[str] = []
        for message in messages:
            unknown = _UNKNOWN.search(message)
            no_property = _NO_PROPERTY.search(message)
            if unknown is not None:
                notices.append(f"{path}: Qt no conoce la propiedad «{unknown.group(1)}».")
            elif no_property is not None:
                notices.append(f"{path}: no existe qproperty-{no_property.group(1)}.")
        notices.extend(f"{path}: {invalid_item}" for invalid_item in invalid_items)
        unique = list(dict.fromkeys(notices))
        return unique[:MAX_STYLESHEET_NOTICES]

    def _notify_general(self, text: str) -> None:
        self._general_notices.append(text)
        self._pending_ones.append(text)

    def _notify_stylesheet_issue(self, text: str) -> None:
        self._stylesheet_notices.append(text)
        self._pending_ones.append(text)

    def _stop_watching(self) -> None:
        old_items = [*self._watchman.files(), *self._watchman.directories()]
        if old_items:
            self._watchman.removePaths(old_items)

    def _watch(self, path: Path) -> None:
        self._stop_watching()
        self._watched = path
        folder = path.parent
        if not _exists_without_following(folder):
            if _safe_measure(folder.parent) is not None:
                self._watchman.addPath(str(folder.parent))
            return
        if _safe_measure(folder) is None:
            return
        self._watchman.addPath(str(folder))
        if _safe_measure(path) is not None:
            self._watchman.addPath(str(path))

    def _on_disk_change(self, _path: str) -> None:
        path = self._watched
        if path is not None and str(path) not in self._watchman.files() and _can_be_watched(path):
            self._watchman.addPath(str(path))
        self._wait_time.start()

    def _on_schema_change(self) -> None:
        if self._applying or self._preference.mode is not Mode.SYSTEM:
            return
        if self._variant is None:
            return
        if self._schemes.from_system() is not self._variant:
            with self._operation():
                self._apply_with_fallback()
