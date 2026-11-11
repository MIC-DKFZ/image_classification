"""glovita_preprocess: run a dataset preprocessing script by name.

    glovita_preprocess                       list the scripts in glovita/datasets/preprocessing_scripts
    glovita_preprocess <script> [args ...]   run <script>.py with the given arguments, e.g.
        glovita_preprocess panorama preprocess --raw_dir RAW --out_dir OUT
        glovita_preprocess generic_3d derive resize --src OUT/MyData_1mm --dst OUT/MyData_1mm_downsampled192
    glovita_preprocess <script> --help       the options of that script

Every script in the folder (one per dataset, plus generic_3d for any dataset) has a `main()` that reads sys.argv.
The script is imported as a module, with the folder on sys.path, and its `main()` is called; this way the
multiprocessing workers of the scripts can import their functions (they could not from a file run as __main__).
"""
from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "datasets" / "preprocessing_scripts"


def available_scripts() -> dict[str, str]:
    """Script name -> first line of its docstring, for every runnable script in SCRIPTS_DIR."""
    scripts = {}
    for path in sorted(SCRIPTS_DIR.glob("*.py")):
        if path.stem.startswith("_"):
            continue
        tree = ast.parse(path.read_text())
        if not any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body):
            continue
        doc = (ast.get_docstring(tree) or "").strip().splitlines()
        scripts[path.stem] = doc[0] if doc else ""
    return scripts


def _usage(scripts: dict[str, str]) -> str:
    width = max((len(name) for name in scripts), default=0)
    lines = ["usage: glovita_preprocess <script> [args ...]   (glovita_preprocess <script> --help for its options)", "",
             f"scripts in {SCRIPTS_DIR}:"]
    lines += [f"  {name:<{width}}  {doc}" for name, doc in scripts.items()]
    lines += ["", "Guide: docs/preprocessing_3d.md"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    scripts = available_scripts()
    if not argv or argv[0] in ("-h", "--help"):
        print(_usage(scripts))
        return 0
    name = argv[0].removesuffix(".py")
    if name not in scripts:
        print(f"glovita_preprocess: unknown script {argv[0]!r}\n\n{_usage(scripts)}", file=sys.stderr)
        return 2

    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))  # the scripts import each other (e.g. panorama -> generic_3d)
    module = importlib.import_module(name)
    old_argv = sys.argv
    sys.argv = [f"glovita_preprocess {name}", *argv[1:]]
    try:
        result = module.main()
    finally:
        sys.argv = old_argv
    return result if isinstance(result, int) else 0


if __name__ == "__main__":
    sys.exit(main())
