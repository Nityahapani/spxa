"""Every public function, class and method in a guarded package has a docstring.

"Public" means the definition's own name does not start with an underscore;
dunder methods are skipped. Property setters and deleters share the getter's
docstring, and ``typing.overload`` stubs document nothing at runtime, so both
are exempt. A package joins ``GUARDED`` once it is fully documented, and the
test keeps it that way (see CONTRIBUTING.md, "Code style").
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

GUARDED = (
    "analytics",
    "calculus",
    "compile",
    "copula",
    "diff",
    "geom",
    "ops",
    "rates",
    "rough",
    "signature",
    "sim",
    "vis",
)


def _exempt(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Attribute) and dec.attr in ("setter", "deleter"):
            return True
        name = dec.id if isinstance(dec, ast.Name) else getattr(dec, "attr", "")
        if name == "overload":
            return True
    return False


def undocumented(package: str) -> list[str]:
    """Return ``path:line name`` for each public definition without a docstring."""
    missing: list[str] = []

    def visit(body: list[ast.stmt], path: Path, prefix: str) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                if node.name.startswith("_"):
                    continue
                if ast.get_docstring(node) is None:
                    missing.append(f"{path}:{node.lineno} {prefix}{node.name}")
                visit(node.body, path, f"{prefix}{node.name}.")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_") or _exempt(node):
                    continue
                if ast.get_docstring(node) is None:
                    missing.append(f"{path}:{node.lineno} {prefix}{node.name}")

    for path in sorted((ROOT / "spxa" / package).rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        visit(tree.body, path.relative_to(ROOT), "")
    return missing


@pytest.mark.parametrize("package", GUARDED)
def test_every_public_definition_has_a_docstring(package: str) -> None:
    missing = undocumented(package)
    assert not missing, f"{len(missing)} undocumented in spxa.{package}:\n" + "\n".join(missing)


def test_the_checker_sees_methods_and_skips_private_and_setters(tmp_path: Path) -> None:
    src = '''
class Public:
    """Doc."""

    def documented(self):
        """Doc."""

    def bare(self):
        pass

    @property
    def value(self):
        """Doc."""

    @value.setter
    def value(self, v):
        pass

    def _private(self):
        pass

    def __repr__(self):
        return ""


def free():
    pass
'''
    tree = ast.parse(src)
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            if not _exempt(node) and ast.get_docstring(node) is None:
                names.append(node.name)
    assert sorted(names) == ["bare", "free"]
