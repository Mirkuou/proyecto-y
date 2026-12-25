import ast
import sys
from pathlib import Path

import proyecto_y

ROOT = Path(proyecto_y.__file__).parent
PREFIX = "proyecto_y."

ALLOWED: dict[str, frozenset[str]] = {
    "config": frozenset({"permissions.paths"}),
    "storage": frozenset({"domain"}),
    "permissions": frozenset({"domain", "config"}),
    "tools": frozenset({"domain", "permissions", "storage", "events"}),
    "providers": frozenset({"domain", "config"}),
    "voice": frozenset({"domain", "config"}),
    "mcp": frozenset({"domain", "config", "storage", "orchestration"}),
    "memory": frozenset({"domain", "config", "storage", "providers", "mcp"}),
    "documents": frozenset({"domain", "config", "storage", "providers", "mcp", "memory", "events", "permissions"}),
    "boundary": frozenset({"domain", "config", "providers"}),
    "orchestration": frozenset({"domain", "config", "providers", "storage", "boundary", "tools"}),
    "events": frozenset({"domain", "config", "storage", "permissions", "mcp"}),
    "state": frozenset(),
    "appearance": frozenset(),
    "app": frozenset(
        {
            "domain",
            "config",
            "storage",
            "providers",
            "orchestration",
            "boundary",
            "tools",
            "permissions",
            "mcp",
            "voice",
            "events",
            "memory",
            "documents",
            "state",
            "appearance",
        }
    ),
}


def _imported_modules(file: Path) -> set[str]:
    tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module)
    return modules


def _allowed(module: str, package: str, allowed: frozenset[str]) -> bool:
    layers_ok = {package} | set(allowed)
    return any(module == f"{PREFIX}{layer}" or module.startswith(f"{PREFIX}{layer}.") for layer in layers_ok)


def _violations(package: str, allowed: frozenset[str]) -> list[str]:
    files = sorted((ROOT / package).glob("*.py"))
    assert files, f"no se encontro ningun modulo en {ROOT / package}"
    return [
        f"{package}/{file.name} importa {module}"
        for file in files
        for module in sorted(_imported_modules(file))
        if module.startswith(PREFIX) and not _allowed(module, package, allowed)
    ]


def test_each_layer_only_matters_for_the_layers_below_it() -> None:
    violations = [violation for package, allowed in ALLOWED.items() for violation in _violations(package, allowed)]
    assert not violations, "violacion de capas:\n  " + "\n  ".join(violations)


def test_events_declared_and_tools_and_app_win() -> None:
    assert ALLOWED["events"] == frozenset({"domain", "config", "storage", "permissions", "mcp"})
    assert "events" in ALLOWED["tools"]
    assert "events" in ALLOWED["app"]
    assert "events" not in ALLOWED["storage"]


def test_the_check_would_detect_events_importing_orchestration(tmp_path: Path) -> None:
    culprit = tmp_path / "culpable.py"
    culprit.write_text("from proyecto_y.orchestration.agent import Agent\n", encoding="utf-8")
    imported = _imported_modules(culprit)
    assert "proyecto_y.orchestration.agent" in imported
    assert not _allowed("proyecto_y.orchestration.agent", "events", ALLOWED["events"])


def test_the_check_would_detect_an_infraction_between_layers(tmp_path: Path) -> None:
    culprit = tmp_path / "culpable.py"
    culprit.write_text(
        "from proyecto_y.orchestration.conversation import Conversation\nimport proyecto_y.config.secrets\n",
        encoding="utf-8",
    )
    imported = _imported_modules(culprit)
    assert "proyecto_y.orchestration.conversation" in imported
    assert "proyecto_y.config.secrets" in imported
    assert not _allowed("proyecto_y.orchestration.conversation", "storage", ALLOWED["storage"])
    assert not _allowed("proyecto_y.config.secrets", "storage", ALLOWED["storage"])


def test_memory_is_declared_and_app_wins_but_orchestration_does_not() -> None:
    assert ALLOWED["memory"] == frozenset({"domain", "config", "storage", "providers", "mcp"})
    assert "memory" in ALLOWED["app"]
    assert "memory" not in ALLOWED["orchestration"]


def test_memory_importing_orchestration_would_be_detected(tmp_path: Path) -> None:
    culprit = tmp_path / "culpable.py"
    culprit.write_text("from proyecto_y.orchestration.agent import Agent\n", encoding="utf-8")
    imported = _imported_modules(culprit)
    assert "proyecto_y.orchestration.agent" in imported
    assert not _allowed("proyecto_y.orchestration.agent", "memory", ALLOWED["memory"])


def test_documents_is_declared_and_app_wins_but_orchestration_does_not() -> None:
    assert ALLOWED["documents"] == frozenset(
        {"domain", "config", "storage", "providers", "mcp", "memory", "events", "permissions"}
    )
    assert "documents" in ALLOWED["app"]
    assert "documents" not in ALLOWED["orchestration"]


def test_documents_importing_orchestration_would_be_detected(tmp_path: Path) -> None:
    culprit = tmp_path / "culpable.py"
    culprit.write_text("from proyecto_y.orchestration.agent import Agent\n", encoding="utf-8")
    imported = _imported_modules(culprit)
    assert "proyecto_y.orchestration.agent" in imported
    assert not _allowed("proyecto_y.orchestration.agent", "documents", ALLOWED["documents"])


def test_config_only_supports_permissions_paths() -> None:
    assert _allowed("proyecto_y.permissions.paths", "config", ALLOWED["config"])
    assert not _allowed("proyecto_y.permissions", "config", ALLOWED["config"])
    assert not _allowed("proyecto_y.permissions.guardian", "config", ALLOWED["config"])
    assert not _allowed("proyecto_y.permissions.rutas_win", "config", ALLOWED["config"])
    unproject = {
        module
        for module in _imported_modules(ROOT / "permissions" / "paths.py")
        if module.startswith(PREFIX) or module == "proyecto_y"
    }
    assert not unproject, f"permissions/rutas.py dejo de ser suelo puro: {unproject}"


def _foreign_to_library(folder: Path, package: str) -> list[str]:
    own_one = f"{PREFIX}{package}"
    foreign_items: list[str] = []
    for file in sorted(folder.glob("*.py")):
        tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level > 1:
                foreign_items.append(f"{file.name} importa {'.' * node.level}{node.module or ''}")
        for module in sorted(_imported_modules(file)):
            if module.split(".")[0] in sys.stdlib_module_names:
                continue
            if module == own_one or module.startswith(f"{own_one}."):
                continue
            foreign_items.append(f"{file.name} importa {module}")
    return foreign_items


def test_state_is_declared_empty_and_only_app_wins() -> None:
    assert ALLOWED["state"] == frozenset()
    assert "state" in ALLOWED["app"]
    assert [layer for layer, allowed in ALLOWED.items() if "state" in allowed] == ["app"]
    scripts = ROOT.parents[1] / "scripts"
    assert scripts.is_dir()
    culprits = [script.name for script in sorted(scripts.rglob("*.py")) if _import_layer(script, "state")]
    assert not culprits, f"scripts/ importa estado/: {culprits}"


def _import_layer(file: Path, layer: str) -> bool:
    own = f"{PREFIX}{layer}"
    tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module == PREFIX.rstrip("."):
                names = [f"{PREFIX}{alias.name}" for alias in node.names]
            else:
                names = [node.module]
        else:
            continue
        if any(name == own or name.startswith(f"{own}.") for name in names):
            return True
    return False


def test_script_check_would_detect_state_anyway(tmp_path: Path) -> None:
    culprits = {
        "a.py": "import proyecto_y.state\n",
        "b.py": "from proyecto_y.state.kinds import Activity\n",
        "c.py": "from proyecto_y import app, state\n",
        "d.py": "def main():\n    from proyecto_y.state import line_text_of\n",
    }
    innocents = {
        "e.py": "import proyecto_y.estado_otro\n",
        "f.py": "from proyecto_y import app\n",
        "g.py": "import os\nfrom proyecto_y.app.tray import Tray\n",
    }
    for name, code in {**culprits, **innocents}.items():
        (tmp_path / name).write_text(code, encoding="utf-8")
    seen = {f.name for f in sorted(tmp_path.glob("*.py")) if _import_layer(f, "state")}
    assert seen == set(culprits)


def test_state_is_pure() -> None:
    foreign_items = _foreign_to_library(ROOT / "state", "state")
    assert not foreign_items, "estado/ no es pura:\n  " + "\n  ".join(foreign_items)


def test_the_check_would_detect_importing_qt_or_domain_state(tmp_path: Path) -> None:
    (tmp_path / "limpio.py").write_text(
        "from __future__ import annotations\n"
        "import dataclasses\n"
        "import collections.abc\n"
        "from enum import StrEnum\n"
        "from proyecto_y.state.kinds import Activity\n"
        "from . import kinds\n",
        encoding="utf-8",
    )
    assert _foreign_to_library(tmp_path, "state") == []
    (tmp_path / "culpable.py").write_text(
        "from typing import TYPE_CHECKING\n"
        "import proyecto_y.domain.messages\n"
        "import proyecto_y.estado_otro\n"
        "from .. import domain\n"
        "if TYPE_CHECKING:\n"
        "    from PySide6.QtCore import QObject\n"
        "def f():\n"
        "    import numpy\n",
        encoding="utf-8",
    )
    assert _foreign_to_library(tmp_path, "state") == [
        "culpable.py importa ..",
        "culpable.py importa PySide6.QtCore",
        "culpable.py importa numpy",
        "culpable.py importa proyecto_y.domain.messages",
        "culpable.py importa proyecto_y.estado_otro",
    ]
    assert not _allowed("proyecto_y.domain.messages", "state", ALLOWED["state"])


def test_appearance_is_declared_with_nothing_and_only_app_wins() -> None:
    assert ALLOWED["appearance"] == frozenset()
    assert "appearance" in ALLOWED["app"]
    assert [layer for layer, allowed in ALLOWED.items() if "appearance" in allowed] == ["app"]
    scripts = ROOT.parents[1] / "scripts"
    assert scripts.is_dir()
    culprits = [script.name for script in sorted(scripts.rglob("*.py")) if _import_layer(script, "appearance")]
    assert not culprits, f"scripts/ importa apariencia/: {culprits}"


def test_appearance_is_pure() -> None:
    foreign_items = _foreign_to_library(ROOT / "appearance", "appearance")
    assert not foreign_items, "apariencia/ no es pura:\n  " + "\n  ".join(foreign_items)


def test_check_would_detect_appearance_when_importing_config_or_qt(tmp_path: Path) -> None:
    (tmp_path / "limpio.py").write_text(
        "import os\nimport tempfile\nfrom zoneinfo import ZoneInfo\nfrom proyecto_y.appearance.catalog import Theme\n",
        encoding="utf-8",
    )
    assert _foreign_to_library(tmp_path, "appearance") == []
    (tmp_path / "culpable.py").write_text(
        "from proyecto_y.config.toml_io import read_toml\nfrom PySide6.QtGui import QColor\n",
        encoding="utf-8",
    )
    assert _foreign_to_library(tmp_path, "appearance") == [
        "culpable.py importa PySide6.QtGui",
        "culpable.py importa proyecto_y.config.toml_io",
    ]
    assert not _allowed("proyecto_y.config.toml_io", "appearance", ALLOWED["appearance"])
    script = tmp_path / "guion.py"
    script.write_text("from proyecto_y import appearance\n", encoding="utf-8")
    assert _import_layer(script, "appearance")
