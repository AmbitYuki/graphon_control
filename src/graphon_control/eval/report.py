"""Plain-text tables for result files."""
from __future__ import annotations

import csv
import io
from typing import Dict, Iterable, List, Sequence


def to_markdown(header: Sequence[str], rows: Iterable[Sequence]) -> str:
    def fmt(x):
        return f"{x:.3g}" if isinstance(x, float) else str(x)

    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(fmt(x) for x in r) + " |")
    return "\n".join(lines)


def to_csv(header: Sequence[str], rows: Iterable[Sequence]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    for r in rows:
        w.writerow(r)
    return buf.getvalue()


def transfer_rows(table: Dict[str, Dict[str, float]], groups: Sequence[str]) -> List[List]:
    return [[m] + [v.get(g, float("nan")) for g in groups] for m, v in table.items()]
