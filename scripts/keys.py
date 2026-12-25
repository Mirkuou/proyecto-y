"""Guarda las claves de API en el Administrador de credenciales de Windows.

python scripts/keys.py listar
python scripts/keys.py poner anthropic
python scripts/keys.py quitar anthropic
"""

import argparse
import getpass
import sys
import tomllib
from pathlib import Path

from proyecto_y.config.paths import config_path
from proyecto_y.config.secrets import delete_api_key, has_api_key, set_api_key

KNOWN = ("anthropic", "openai", "openrouter")


def _providers(config: Path) -> list[str]:
    if not config.exists():
        return list(KNOWN)
    raw_value = config.read_bytes().removeprefix(b"\xef\xbb\xbf")
    data = tomllib.loads(raw_value.decode("utf-8"))
    blocks = data.get("proveedor", [])
    if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
        raise ValueError(
            "Cada proveedor se declara con [[proveedor]], entre DOBLES corchetes. "
            "Con un solo par, TOML crea una tabla en lugar de una lista y la "
            "configuracion no se puede leer."
        )
    declared_ones = [str(block["id"]) for block in blocks if block.get("id")]
    return declared_ones or list(KNOWN)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="ruta al TOML de proveedores (por defecto, el del directorio de datos)",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("listar")
    put = sub.add_parser("poner")
    put.add_argument("provider", metavar="proveedor")
    remove = sub.add_parser("quitar")
    remove.add_argument("provider", metavar="proveedor")
    args = parser.parse_args()

    try:
        config = args.config if args.config is not None else config_path()
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2

    if args.action == "listar":
        if not config.exists():
            print(
                f"No existe {config}; muestro la lista de respaldo. Crealo con: python scripts/chat.py --crear-config",
                file=sys.stderr,
            )
        try:
            providers = _providers(config)
        except ValueError as error:
            is_encoding = isinstance(error, UnicodeDecodeError)
            suffix = " El fichero debe estar en UTF-8." if is_encoding else ""
            print(f"{config}: {error}{suffix}", file=sys.stderr)
            return 1
        except OSError as error:
            print(f"{config}: {error}", file=sys.stderr)
            return 1
        for provider in providers:
            state = "configurada" if has_api_key(provider) else "sin clave"
            print(f"  {provider:12} {state}")
        return 0

    if args.action == "poner":
        if not sys.stdin.isatty():
            print(
                "Esto pide la clave por teclado y la entrada no es un terminal.\n"
                "getpass se queda colgado sin decir nada en Windows cuando eso\n"
                "pasa, asi que se aborta aqui. Ejecutalo desde una consola.",
                file=sys.stderr,
            )
            return 2
        key = getpass.getpass(f"Clave para {args.provider}: ").strip()
        if not key:
            print("No se guardo nada: la clave estaba vacia.")
            return 1
        set_api_key(args.provider, key)
        print(f"Guardada la clave de {args.provider}.")
        return 0

    delete_api_key(args.provider)
    print(f"Retirada la clave de {args.provider}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
