"""Fail on reference-repository imports, absolute runtime paths or bulky junk."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_PARTS = {
    ".git", "archive", "tiger", "opq", "diger", "llada-rec", "diffurec",
    "diffuseq", "fmshortcut on text", "fm", "shortcut", "__pycache__",
}
FORBIDDEN_IMPORTS = {
    "gin", "wandb", "accelerate", "torch_geometric", "modules", "data",
    "rq_sid", "genrec", "diffurec", "diffuseq",
}
FORBIDDEN_RUNTIME_TEXT = (
    "/mnt" + "/sda", "/home" + "/", "what makes" + " a good sid", "baselines" + "/decoder",
)


def main():
    files = [path for path in ROOT.rglob("*") if path.is_file()]
    errors = []
    for path in files:
        relative = path.relative_to(ROOT)
        lowered = {part.lower() for part in relative.parts}
        if lowered & FORBIDDEN_PARTS:
            errors.append(f"forbidden path: {relative}")
        if path.stat().st_size > 20 * 1024 * 1024:
            errors.append(f"unexpected large file: {relative}")
        if path.suffix == ".py":
            text = path.read_text(encoding="utf-8")
            if any(token in text.lower() for token in FORBIDDEN_RUNTIME_TEXT):
                errors.append(f"runtime reference path in code: {relative}")
            tree = ast.parse(text, filename=str(relative))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    names = [node.module]
                for name in names:
                    if name.split(".")[0] in FORBIDDEN_IMPORTS:
                        errors.append(f"forbidden import {name}: {relative}")
        if path.suffix in {".log", ".pyc", ".tmp"}:
            errors.append(f"junk or large log: {relative}")
    if errors:
        print("\n".join(errors))
        raise SystemExit(1)
    print(f"STANDALONE_AUDIT_PASSED files={len(files)}")


if __name__ == "__main__":
    main()
