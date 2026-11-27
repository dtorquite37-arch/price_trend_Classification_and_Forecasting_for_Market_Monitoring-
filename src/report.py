"""Downloadable summary report for decision-makers."""
from __future__ import annotations

import html
from datetime import date

import pandas as pd


def _md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def build_markdown(meta: dict, priority: pd.DataFrame, cls_summary: str,
                   fc_summary: str, demo: bool) -> str:
    lines = ["# San Francisco Public Market - Price Monitoring Summary", ""]
    if demo:
        lines += ["> **DEMO DATA.** Figures below come from synthetic data used to demonstrate "
                  "the system. They are not actual findings.", ""]
    lines += [
        f"Generated: {date.today():%B %d, %Y}",
        f"Data coverage: {meta['start']:%b %d, %Y} to {meta['end']:%b %d, %Y} "
        f"({meta['weeks']} weeks, {meta['items']} commodities)", "",
        "## Trend classification", cls_summary, "",
        "## Forecasting", fc_summary, "",
        "## Commodities needing attention", ""]
    flagged = priority[priority["Alert level"].isin(["High", "Medium", "Watch (falling)"])]
    if flagged.empty:
        lines.append("No commodity met the alert criteria.")
    else:
        cols = [c for c in flagged.columns if c != "Recommended action"]
        lines.append(_md_table(flagged[cols].round(2)))
        lines += ["", "### Suggested actions"]
        for lvl in ["High", "Medium", "Watch (falling)"]:
            n = int((flagged["Alert level"] == lvl).sum())
            if n:
                lines.append(f"- **{lvl}** ({n}): {flagged[flagged['Alert level'] == lvl]['Recommended action'].iloc[0]}")
    lines += ["", "_Model outputs support, but do not replace, the judgment of market and "
              "agriculture officials._"]
    return "\n".join(lines)


def markdown_to_html(md_text: str) -> str:
    """Tiny converter good enough for the report above (no extra dependency)."""
    out, in_table = [], False
    for raw in md_text.splitlines():
        line = raw.rstrip()
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            tag = "th" if not in_table else "td"
            if not in_table:
                out.append("<table>")
                in_table = True
            out.append("<tr>" + "".join(f"<{tag}>{html.escape(c)}</{tag}>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        esc = html.escape(line)
        while "**" in esc:
            esc = esc.replace("**", "<b>", 1).replace("**", "</b>", 1)
        if line.startswith("### "):
            out.append(f"<h3>{html.escape(line[4:])}</h3>")
        elif line.startswith("## "):
            out.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("# "):
            out.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("> "):
            out.append(f"<blockquote>{esc[5:] if esc.startswith('&gt; ') else esc}</blockquote>")
        elif line.startswith("- "):
            out.append(f"<li>{esc[2:]}</li>")
        elif line.strip():
            out.append(f"<p>{esc.strip('_')}</p>")
    if in_table:
        out.append("</table>")
    style = ("body{font-family:Arial,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;"
             "color:#17251F;line-height:1.5}table{border-collapse:collapse;width:100%;font-size:.85rem}"
             "td,th{border:1px solid #cfd8d3;padding:4px 6px;text-align:left}th{background:#eef3f1}"
             "blockquote{background:#fff4e0;border-left:4px solid #c77b00;margin:1rem 0;padding:.5rem 1rem}")
    return f"<!doctype html><html><head><meta charset='utf-8'><style>{style}</style></head><body>{''.join(out)}</body></html>"
