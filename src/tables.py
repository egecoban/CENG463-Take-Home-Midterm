"""Save result tables as CSV (machine-readable) and booktabs LaTeX (for the report).

Note: columns passed as `raw_cols` hold LaTeX markup, which then also appears in the CSV."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config

_LATEX_ESCAPES = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                  "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
                  "^": r"\textasciicircum{}", "<": r"$<$", ">": r"$>$",
                  "|": r"\textbar{}"}  # bare | prints as an em-dash under OT1 encoding


def latex_escape(s) -> str:
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in str(s))


def _fmt(v, digits: int) -> str:
    if v is None or (np.isscalar(v) and pd.isna(v)) or v is pd.NA:
        return "--"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return f"{v:,.{digits}f}"
    return latex_escape(v)


def _header(name) -> str:
    """Escaped column header, broken into lines at underscores."""
    parts = [latex_escape(p) for p in str(name).split("_") if p != ""]
    if len(parts) <= 1:
        return latex_escape(name)
    return r"\makecell[b]{" + r" \\ ".join(parts) + "}"


def to_latex(df: pd.DataFrame, caption: str, label: str, digits: int = 3,
             col_format: str | None = None, size: str = r"\small",
             raw_cols: list[str] | None = None, midrule_after: list[int] | None = None) -> str:
    """Booktabs table. Header and cells are escaped; `caption` is inserted as raw LaTeX
    (so it may contain math such as $\\geq$) and must therefore already be valid LaTeX.

    Layout: header names are broken into lines at underscores (`\\makecell`), and the tabular is
    shrunk only if it is still wider than the text (`adjustbox`, max width). The report preamble
    needs `booktabs`, `makecell` and `adjustbox`.
    `raw_cols`: string columns whose cells are already valid LaTeX (inserted without escaping).
    `midrule_after`: 0-based row positions followed by a thin rule (visual grouping)."""
    cols = list(df.columns)
    col_format = col_format or ("l" + "r" * (len(cols) - 1))
    lines = [r"\begin{table}[htbp]", r"\centering", size,
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{adjustbox}{max width=\linewidth}",
             rf"\begin{{tabular}}{{{col_format}}}", r"\toprule",
             " & ".join(_header(c) for c in cols) + r" \\", r"\midrule"]
    # itertuples keeps each column's own dtype (iterrows would upcast ints to float).
    raw = [c in (raw_cols or []) for c in cols]
    for i, row in enumerate(df.itertuples(index=False, name=None)):
        lines.append(" & ".join((str(v) if not pd.isna(v) else "--") if r else _fmt(v, digits)
                                for v, r in zip(row, raw)) + r" \\")
        if i in (midrule_after or []) and i < len(df) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""]
    return "\n".join(lines)


def save_table(df: pd.DataFrame, name: str, caption: str, digits: int = 3,
               col_format: str | None = None, latex: bool = True, size: str = r"\small",
               raw_cols: list[str] | None = None, midrule_after: list[int] | None = None) -> None:
    df.to_csv(config.TABLES / f"{name}.csv", index=False)
    if latex:
        (config.TABLES / f"{name}.tex").write_text(
            to_latex(df, caption, f"tab:{name}", digits, col_format, size, raw_cols, midrule_after))


def _to_builtin(o):
    """Recursively convert numpy/pandas scalars (values AND dict keys) to JSON-safe builtins;
    NaN/NA -> None so the output is strict JSON."""
    if isinstance(o, dict):
        return {str(_to_builtin(k)) if not isinstance(k, str) else k: _to_builtin(v)
                for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_builtin(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_to_builtin(v) for v in o.tolist()]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if np.isnan(o) else float(o)
    if o is pd.NA or o is None:
        return None
    return o


def save_json(obj, name: str) -> None:
    (config.RESULTS / f"{name}.json").write_text(
        json.dumps(_to_builtin(obj), indent=2, allow_nan=False) + "\n")
