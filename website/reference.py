"""Render public signatures and original, column-aligned help without importing preate."""
import ast
import html
import textwrap
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "preate"


def entry(func, name, depth, method=False, description=None):
    if method:
        func.args.args = func.args.args[1:]
    signature = f"{name}({ast.unparse(func.args)})"
    if any(isinstance(d, ast.Name) and d.id == "property" for d in func.decorator_list):
        signature = name
    elif len(signature) > 85:
        signature = textwrap.fill(signature, width=82, subsequent_indent="    ",
                                  break_long_words=False, break_on_hyphens=False)
    help_text = ast.get_docstring(func) or description or ""
    if not help_text:
        return f"\n{'#' * depth} {name}\n\n```python\n{signature}\n```\n"
    return f"\n{'#' * depth} {name}\n\n```python\n{signature}\n```\n\n```text\n{help_text}\n```\n"


def on_page_markdown(markdown, page, **kwargs):
    module = Path(page.file.src_uri).stem
    if module in {"index", "citation"}:
        readme = (PACKAGE.parent / "README.md").read_text(encoding="utf-8")
        block = readme.split("<!-- paper:start -->", 1)[1].split("<!-- paper:end -->", 1)[0]
        paper, bibtex, _ = block.strip().split("```")
        bibtex = bibtex.removeprefix("bibtex").strip()
        if module == "index":
            markdown += f'\n<template id="paper-bib">{html.escape(bibtex)}</template>\n'
        return markdown.replace("{{ paper }}", paper.strip()).replace("{{ bibtex }}", bibtex)
    if module not in {"estimate", "power", "simulate"}:
        return markdown
    tree = ast.parse((PACKAGE / f"{module}.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, (ast.ClassDef, ast.FunctionDef)) or node.name.startswith("_"):
            continue
        name = f"{module}.{node.name}"
        if isinstance(node, ast.FunctionDef):
            markdown += entry(node, name, 2)
            continue
        for func in node.body:
            if not isinstance(func, ast.FunctionDef):
                continue
            if func.name == "__init__":
                markdown += entry(func, name, 2, True, ast.get_docstring(node))
            elif not func.name.startswith("_"):
                markdown += entry(func, f"{node.name}.{func.name}", 3, True)
    return markdown
