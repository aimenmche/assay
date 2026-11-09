"""Inline stylesheet for the reports.

One string, no build step, no external fonts. The reports are meant to be
emailed, committed or opened from disk without a network connection.
"""

BASE_CSS = """
:root {
  --bg: #f1f5f9;
  --panel: #ffffff;
  --ink: #0f172a;
  --muted: #64748b;
  --line: #e2e8f0;
  --accent: #2563eb;
  --good: #059669;
  --warn: #d97706;
  --bad: #dc2626;
  --soft: #f8fafc;
}
* { box-sizing: border-box; }
html { color-scheme: light; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: "Segoe UI", Helvetica, Arial, sans-serif;
  font-size: 15px;
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}
.page { max-width: 1180px; margin: 0 auto; padding: 44px 24px 64px; }
.hero { display: flex; justify-content: space-between; gap: 24px; align-items: flex-start; flex-wrap: wrap; }
.eyebrow { margin: 0 0 6px; font-size: 11px; letter-spacing: 0.18em; text-transform: uppercase; color: var(--accent); font-weight: 700; }
h1 { margin: 0; font-size: 34px; line-height: 1.15; letter-spacing: -0.025em; }
.subtitle { margin: 8px 0 0; color: var(--muted); font-size: 14px; }
.meta { color: var(--muted); font-size: 12.5px; text-align: right; line-height: 1.7; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(158px, 1fr)); gap: 14px; margin-top: 28px; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; }
.card .label { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); font-weight: 600; }
.card .value { font-size: 23px; font-weight: 650; font-variant-numeric: tabular-nums; margin-top: 2px; }
.card .hint { font-size: 11.5px; color: var(--muted); }
.section { margin-top: 36px; }
.section h2 { font-size: 20px; margin: 0 0 12px; letter-spacing: -0.015em; }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 20px 22px; }
.quality { display: grid; grid-template-columns: 170px 1fr; gap: 24px; align-items: center; }
@media (max-width: 760px) { .quality { grid-template-columns: 1fr; } }
.muted { color: var(--muted); }
.small { font-size: 12.5px; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; }
.badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 11px; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; background: #eef2ff; color: #3730a3; }
.badge.good { background: #ecfdf5; color: #047857; }
.badge.warn { background: #fffbeb; color: #b45309; }
.badge.bad { background: #fef2f2; color: #b91c1c; }
.kind { display: inline-block; padding: 1px 8px; border-radius: 999px; background: #eef2ff; color: #3730a3; font-size: 11px; font-weight: 600; }
.flag { display: inline-block; padding: 1px 8px; border-radius: 999px; background: var(--soft); border: 1px solid var(--line); color: var(--muted); font-size: 11px; }
.flag.warn { background: #fffbeb; border-color: #fde68a; color: #b45309; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
th, td { padding: 9px 11px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }
th { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); background: var(--soft); font-weight: 650; }
tbody tr:hover td { background: var(--soft); }
td.num { font-variant-numeric: tabular-nums; white-space: nowrap; }
.scroll { overflow-x: auto; }
.column-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(500px, 1fr)); gap: 18px; }
@media (max-width: 700px) { .column-grid { grid-template-columns: 1fr; } }
.column { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 18px 20px; break-inside: avoid; }
.column-head { display: flex; justify-content: space-between; gap: 12px; align-items: baseline; flex-wrap: wrap; }
.column h3 { margin: 0; font-size: 16.5px; letter-spacing: -0.01em; word-break: break-word; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(104px, 1fr)); gap: 8px; margin: 14px 0 10px; }
.stat { background: var(--soft); border-radius: 8px; padding: 7px 10px; }
.stat .label { font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 650; }
.stat .value { font-size: 14.5px; font-weight: 600; font-variant-numeric: tabular-nums; }
.note { background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 10px; padding: 12px 16px; color: #1e3a8a; font-size: 13.5px; }
.note ul { margin: 6px 0 0 18px; padding: 0; }
.legend { display: flex; gap: 16px; font-size: 12px; color: var(--muted); margin: 4px 0 8px; }
.swatch { display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }
footer { margin-top: 44px; padding-top: 16px; border-top: 1px solid var(--line); color: var(--muted); font-size: 12px; }
footer a { color: var(--accent); text-decoration: none; }
details { margin-top: 8px; }
summary { cursor: pointer; color: var(--accent); font-size: 13px; }
code { background: var(--soft); border: 1px solid var(--line); border-radius: 4px; padding: 1px 5px; font-family: ui-monospace, Consolas, monospace; font-size: 12px; }
@media print {
  body { background: #ffffff; }
  .page { padding: 0; max-width: none; }
  .card, .column, .panel { break-inside: avoid; }
}
"""
