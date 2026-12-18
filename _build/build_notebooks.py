#!/usr/bin/env python3
"""
Convert a "# %%" python source file into a Jupyter notebook and syntax-check
every code cell. Used to build the CV lab notebooks without running the training.

    python3 build_notebooks.py lab7
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse(path: Path):
    cells, cur, kind = [], [], "code"
    for line in path.read_text().splitlines():
        if line.startswith("# %%"):
            if cur:
                cells.append((kind, "\n".join(cur).strip("\n")))
            kind = "markdown" if "[markdown]" in line else "code"
            cur = []
            continue
        cur.append(line)
    if cur:
        cells.append((kind, "\n".join(cur).strip("\n")))
    return cells


def md_text(src: str) -> str:
    out = []
    for line in src.splitlines():
        if line.startswith("# "):
            out.append(line[2:])
        elif line.strip() == "#":
            out.append("")
        else:
            out.append(line)
    return "\n".join(out).strip("\n")


def build(stem: str, kernel_name: str = "python3") -> Path:
    src = HERE / f"{stem}_source.py"
    cells = parse(src)

    nb_cells, errors = [], 0
    for kind, body in cells:
        if kind == "markdown":
            nb_cells.append({"cell_type": "markdown", "metadata": {},
                             "source": md_text(body).splitlines(keepends=True)})
        else:
            try:
                compile(body, f"{stem}:{len(nb_cells)}", "exec")
            except SyntaxError as e:
                errors += 1
                print(f"  SYNTAX ERROR in cell {len(nb_cells)}: {e}")
            nb_cells.append({"cell_type": "code", "execution_count": None,
                             "metadata": {}, "outputs": [],
                             "source": body.splitlines(keepends=True)})

    nb = {
        "cells": nb_cells,
        "metadata": {
            "colab": {"provenance": [], "toc_visible": True,
                      "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": kernel_name,
                           "language": "python"},
            "language_info": {"name": "python", "version": "3.10"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }

    out = HERE / f"{stem}.ipynb"
    out.write_text(json.dumps(nb, indent=1))
    print(f"{out.name}: {len(nb_cells)} cells, {errors} syntax errors")
    return out


if __name__ == "__main__":
    for stem in sys.argv[1:] or ["lab7"]:
        build(stem)
