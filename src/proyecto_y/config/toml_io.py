"""Lee TOML guardado con editores de Windows."""

import tomllib
from pathlib import Path
from typing import Any


class UnreadableToml(Exception):
    pass


def read_toml(path: Path) -> dict[str, Any]:
    try:
        raw_value = path.read_bytes()
        # El Bloc de notas añade un BOM que `tomllib` no acepta.
        raw_value = raw_value.removeprefix(b"\xef\xbb\xbf")
        return tomllib.loads(raw_value.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise UnreadableToml(f"{path} no es TOML valido: {error}. El fichero debe estar en UTF-8.") from error
    except OSError as error:
        raise UnreadableToml(f"No se puede leer {path}: {error}") from error
