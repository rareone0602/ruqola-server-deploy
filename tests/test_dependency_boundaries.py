"""Enforce package layering, stdlib-only runtime, acyclic imports, and size caps."""

from __future__ import annotations

import ast
import sys
from graphlib import TopologicalSorter
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "ruqola"
STDLIB = frozenset(sys.stdlib_module_names)
MAX_MODULE_LOC = 800
MAX_FUNCTION_STATEMENTS = 60

_FORBIDDEN_CLI_DAEMON_IMPORTS = frozenset(
    {
        "ruqola.gpuq.daemon.daemon",
        "ruqola.gpuq.daemon.store",
        "ruqola.gpuq.daemon.runner",
        "ruqola.gpuq.daemon.reconcile",
        "ruqola.gpuq.daemon.observe",
        "ruqola.gpuq.daemon.sessions",
        "ruqola.gpuq.daemon.stopper",
        "ruqola.gpuq.daemon.nvsmi",
        "ruqola.gpuq.daemon.devices",
        "ruqola.gpuq.daemon.holders",
        "ruqola.gpuq.daemon.launch",
        "ruqola.gpuq.daemon.exithook",
        "ruqola.gpuq.daemon.server",
        "ruqola.gpuq.daemon.confine",
        "ruqola.gpuq.daemon.smoke",
    }
)


def _module_name(path: Path) -> str:
    parts = path.relative_to(PACKAGE).with_suffix("").parts
    if parts == ("__init__",):
        return "ruqola"
    if parts[-1] == "__init__":
        return "ruqola." + ".".join(parts[:-1])
    return "ruqola." + ".".join(parts)


def _top_level_import_nodes(tree: ast.Module) -> set[int]:
    allowed: set[int] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            allowed.add(id(stmt))
        elif isinstance(stmt, ast.If) and (
            (isinstance(stmt.test, ast.Name) and stmt.test.id == "TYPE_CHECKING")
            or (isinstance(stmt.test, ast.Attribute) and stmt.test.attr == "TYPE_CHECKING")
        ):
            for inner in stmt.body:
                if isinstance(inner, (ast.Import, ast.ImportFrom)):
                    allowed.add(id(inner))
    return allowed


def _count_statements(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    total = 0
    for node in ast.walk(fn):
        if node is fn:
            continue
        if isinstance(node, ast.stmt) and not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            total += 1
    return total


def test_package_dependency_boundaries_and_size_caps() -> None:
    modules = {
        _module_name(path): path
        for path in sorted(PACKAGE.rglob("*.py"))
        if "__pycache__" not in path.parts
    }
    graph: dict[str, set[str]] = {name: set() for name in modules}

    for name, path in modules.items():
        source = path.read_text(encoding="utf-8")
        loc = len(source.splitlines())
        assert loc <= MAX_MODULE_LOC, f"{name} exceeds {MAX_MODULE_LOC} LOC ({loc})"

        tree = ast.parse(source, filename=str(path))
        top_imports = _top_level_import_nodes(tree)

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                stmts = _count_statements(node)
                assert stmts <= MAX_FUNCTION_STATEMENTS, (
                    f"{name}.{node.name} has {stmts} statements (limit {MAX_FUNCTION_STATEMENTS})"
                )
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            assert id(node) in top_imports, (name, node.lineno, "non-top-level import")
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0, (name, node.lineno, "relative import forbidden")
                mod = node.module or ""
                targets = [mod] + [f"{mod}.{alias.name}" for alias in node.names]
            else:
                targets = [alias.name for alias in node.names]

            for target in targets:
                root_pkg = target.split(".", 1)[0]
                assert root_pkg in STDLIB or root_pkg == "ruqola", (
                    f"{name} imports non-stdlib package {target!r}"
                )
                _check_layer_rule(name, target)
                if target.startswith("ruqola."):
                    if target in modules and target != name:
                        graph[name].add(target)
                    else:
                        parent = target.rsplit(".", 1)[0]
                        if parent in modules and parent != name:
                            graph[name].add(parent)

    TopologicalSorter(graph).prepare()


def _check_layer_rule(name: str, target: str) -> None:
    if name in {"ruqola.policy", "ruqola.sysops"}:
        assert not target.startswith("ruqola.") or target == "ruqola.policy", (name, target)
    elif name in {"ruqola.mail", "ruqola.render"}:
        assert not target.startswith("ruqola.gpuq"), (name, target)
        assert not target.startswith("ruqola.admin"), (name, target)
        assert target != "ruqola.deploy" and not target.startswith("ruqola.deploy."), (
            name,
            target,
        )
    elif name.startswith("ruqola.gpuq.scheduler"):
        if target.startswith("ruqola."):
            assert (
                target.startswith("ruqola.gpuq.scheduler")
                or target == "ruqola.policy"
                or target.startswith("ruqola.policy.")
            ), (
                name,
                target,
            )
    elif name.startswith("ruqola.gpuq"):
        assert not target.startswith("ruqola.admin"), (name, target)
        assert target != "ruqola.deploy" and not target.startswith("ruqola.deploy."), (
            name,
            target,
        )
        if name.startswith("ruqola.gpuq.cli"):
            for forbidden in _FORBIDDEN_CLI_DAEMON_IMPORTS:
                assert target != forbidden and not target.startswith(forbidden + "."), (
                    name,
                    target,
                )
    elif name.startswith("ruqola.admin") and name != "ruqola.admin.cli":
        assert target != "ruqola.deploy" and not target.startswith("ruqola.deploy."), (
            name,
            target,
        )
    elif name == "ruqola.deploy" or name.startswith("ruqola.deploy."):
        assert not target.startswith("ruqola.admin"), (name, target)
