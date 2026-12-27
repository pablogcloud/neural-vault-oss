# tests/test_health_endpoint_contract.py
"""/health must never 500 — it is the endpoint the restart machinery watches.

Round-3 shipped a rename (`_hours_since_last_processed` ->
`_hours_since_last_success`) but left the stale name in brain/main.py's health
handler, ABOVE its try block. Every /health request would have raised
ImportError -> 500, and scripts/healthcheck.sh (cron, EVERY MINUTE) restarts
`neural-vault-stack.service` after two non-2xx responses 3s apart. Restarting
the stack cannot fix ingest — the worker is a separate host service — so that
is an unbounded 60-second restart loop.

Why this is a STATIC check: tests/test_brain_api.py drives a live server and
sits in the pre-existing-failure set on this machine, so the regression hid
inside failures already triaged as unrelated. Importing brain.main here is
also impossible under python 3.9 (FastAPI evaluates `str | None` annotations
at import). Parsing the source needs neither a server nor a modern runtime.
"""
from __future__ import annotations

import ast
from pathlib import Path

import brain.api.lint as lint_mod

MAIN_PY = Path(__file__).resolve().parent.parent / "brain" / "main.py"


def _health_func() -> ast.AsyncFunctionDef:
    tree = ast.parse(MAIN_PY.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)) and node.name == "health":
            return node
    raise AssertionError("no health() handler found in brain/main.py")


def _lint_imports(func) -> list[tuple[str, bool]]:
    """(imported_name, is_inside_try) for every name pulled from brain.api.lint.

    Walks with an explicit guard-depth so nesting is decided structurally.
    An earlier version asked "does any Try in this function contain this
    node?", which reports an import inside a nested helper as guarded even
    when that helper is CALLED outside the try — an ImportError would then
    still 500 while the test passed. It also descends into nested function
    definitions, which do not execute in the handler's own try scope.
    """
    out: list[tuple[str, bool]] = []

    def walk(node, in_try: bool, in_nested_func: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                # A nested def's body runs when CALLED, not here — never
                # inherit this scope's try protection.
                walk(child, in_try=False, in_nested_func=True)
                continue
            if isinstance(child, ast.ImportFrom) and (child.module or "").endswith("api.lint"):
                for alias in child.names:
                    out.append((alias.name, in_try and not in_nested_func))
                continue
            if isinstance(child, ast.Try):
                for stmt in child.body:
                    walk_node(stmt, True, in_nested_func, out)
                # An inner try's except/else/finally are still covered by any
                # OUTER try — inherit in_try rather than forcing False, or a
                # correctly guarded import inside a nested finally is reported
                # unguarded.
                for handler in child.handlers:
                    walk(handler, in_try=in_try, in_nested_func=in_nested_func)
                for stmt in child.orelse + child.finalbody:
                    walk_node(stmt, in_try, in_nested_func, out)
                continue
            walk(child, in_try, in_nested_func)

    def walk_node(node, in_try: bool, in_nested_func: bool, sink) -> None:
        if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("api.lint"):
            for alias in node.names:
                sink.append((alias.name, in_try and not in_nested_func))
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            walk(node, in_try=False, in_nested_func=True)
            return
        if isinstance(node, ast.Try):
            for stmt in node.body:
                walk_node(stmt, True, in_nested_func, sink)
            for handler in node.handlers:
                walk(handler, in_try=in_try, in_nested_func=in_nested_func)
            for stmt in node.orelse + node.finalbody:
                walk_node(stmt, in_try, in_nested_func, sink)
            return
        walk(node, in_try, in_nested_func)

    walk(func, in_try=False, in_nested_func=False)
    return out


def test_health_imports_from_lint_actually_exist():
    """A rename that leaves this handler stale is a 500 on the one endpoint
    the every-60s restart probe reads."""
    imported = _lint_imports(_health_func())
    assert imported, "expected health() to import ingest-liveness helpers"
    for name, _ in imported:
        assert hasattr(lint_mod, name), (
            f"brain/main.py health() imports {name!r} from brain.api.lint, which "
            f"does not exist -> /health returns 500 -> healthcheck.sh restarts "
            f"the stack every 60 seconds"
        )


def test_health_liveness_imports_are_inside_the_try():
    """The import must be guarded. Outside the try it raises BEFORE the
    except can degrade to ingest='unknown', which is the 500 path."""
    for name, guarded in _lint_imports(_health_func()):
        assert guarded, (
            f"import of {name!r} sits OUTSIDE health()'s try block; an ImportError "
            f"there bypasses the degrade-to-unknown guard and returns 500"
        )


def test_health_never_returns_a_non_200_status():
    """/health is a LIVENESS probe. Returning 503 for a stalled ingest caused
    a restart loop (round 2). Nothing in the handler may set a status code."""
    src = ast.unparse(_health_func()) if hasattr(ast, "unparse") else MAIN_PY.read_text()
    assert "status_code" not in src, (
        "health() must not set a status code: scripts/healthcheck.sh restarts the "
        "stack on any non-2xx, and a stalled ingest cannot be cleared by a restart"
    )
