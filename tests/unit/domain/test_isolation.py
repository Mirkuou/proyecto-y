import ast
from pathlib import Path

import proyecto_y.domain

DOMAIN = Path(proyecto_y.domain.__file__).parent
OWN_PREFIX = "proyecto_y."
UNIQUE_ALLOWED = "proyecto_y.domain"


def _imported_modules(file: Path) -> set[str]:
    tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module)
    return modules


def test_domain_does_not_matter_from_other_subpackages() -> None:
    files = sorted(DOMAIN.glob("*.py"))
    assert files, f"no se encontro ningun modulo en {DOMAIN}"

    violations = [
        f"{file.name} importa {module}"
        for file in files
        for module in sorted(_imported_modules(file))
        if module.startswith(OWN_PREFIX) and not module.startswith(UNIQUE_ALLOWED)
    ]

    assert not violations, "domain/ debe ser independiente:\n  " + "\n  ".join(violations)


def test_the_check_would_detect_an_infraction(tmp_path: Path) -> None:
    culprit = tmp_path / "culpable.py"
    culprit.write_text(
        "from proyecto_y.storage.db import open_db\nimport proyecto_y.providers.base\n",
        encoding="utf-8",
    )
    imported = _imported_modules(culprit)
    assert "proyecto_y.storage.db" in imported
    assert "proyecto_y.providers.base" in imported
