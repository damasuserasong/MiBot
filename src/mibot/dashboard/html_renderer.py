"""Self-contained HTML5 + inline SVG oversight dashboard renderer."""

from __future__ import annotations

import html
from typing import Any

from mibot.dashboard.data import DashboardPayload


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _pill_class(status: str) -> str:
    low = status.lower()
    if low in {"healthy", "go", "long", "approved"}:
        return "pill pill-ok"
    if low in {"warning", "degraded", "short"}:
        return "pill pill-warn"
    if low in {"critical", "suspend", "no-go", "vetoed"}:
        return "pill pill-bad"
    return "pill pill-muted"


def _render_equity_svg(
    equity_points: tuple[tuple[str, float], ...],
    *,
    width: int = 860,
    height: int = 240,
) -> str:
    if len(equity_points) < 2:
        return (
            '<div class="empty-state">'
            "Not enough closed-trade equity points to plot a curve yet."
            "</div>"
        )

    pad_left = 68.0
    pad_right = 20.0
    pad_top = 20.0
    pad_bottom = 32.0
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    values = [float(val) for _, val in equity_points]
    min_v = min(values)
    max_v = max(values)
    if max_v - min_v < 1e-6:
        min_v -= 10.0
        max_v += 10.0
    else:
        margin = (max_v - min_v) * 0.08
        min_v -= margin
        max_v += margin

    span = max_v - min_v
    n = len(equity_points)

    coords: list[tuple[float, float]] = []
    for idx, (_, val) in enumerate(equity_points):
        x = pad_left + (idx / float(n - 1)) * plot_w
        y = pad_top + (1.0 - ((val - min_v) / span)) * plot_h
        coords.append((x, y))

    polyline_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    area_pts = (
        f"{coords[0][0]:.1f},{pad_top + plot_h:.1f} "
        + polyline_pts
        + f" {coords[-1][0]:.1f},{pad_top + plot_h:.1f}"
    )

    init_val = values[0]
    base_y = pad_top + (1.0 - ((init_val - min_v) / span)) * plot_h
    line_color = "#22c55e" if values[-1] >= values[0] else "#ef4444"
    fill_color = "rgba(34, 197, 94, 0.14)" if values[-1] >= values[0] else "rgba(239, 68, 68, 0.14)"

    start_lbl = _esc(equity_points[0][0][:16])
    end_lbl = _esc(equity_points[-1][0][:16])

    return (
        f'<svg viewBox="0 0 {width} {height}" class="equity-svg" role="img" '
        'aria-label="Paper equity curve">'
        f'<line x1="{pad_left:.1f}" y1="{base_y:.1f}" x2="{width - pad_right:.1f}" '
        f'y2="{base_y:.1f}" stroke="#475569" stroke-dasharray="4 4" stroke-width="1" />'
        f'<polygon points="{area_pts}" fill="{fill_color}" />'
        f'<polyline fill="none" stroke="{line_color}" stroke-width="2.5" '
        f'stroke-linejoin="round" stroke-linecap="round" points="{polyline_pts}" />'
        f'<text x="8" y="{pad_top + 10:.1f}" class="svg-label">{max_v:,.0f}</text>'
        f'<text x="8" y="{pad_top + plot_h:.1f}" class="svg-label">{min_v:,.0f}</text>'
        f'<text x="{pad_left:.1f}" y="{height - 8}" class="svg-label">{start_lbl}</text>'
        f'<text x="{width - pad_right:.1f}" y="{height - 8}" text-anchor="end" '
        f'class="svg-label">{end_lbl}</text>'
        "</svg>"
    )


def _render_regime_section(regime_counts: dict[str, int]) -> str:
    if not regime_counts:
        return '<div class="empty-state">No decision audit log entries loaded.</div>'
    total = max(1, sum(regime_counts.values()))
    rows = []
    for regime, count in sorted(regime_counts.items(), key=lambda item: (-item[1], item[0])):
        pct = (count / total) * 100.0
        rows.append(
            '<div class="bar-row">'
            f'<div class="bar-label">{_esc(regime)}</div>'
            '<div class="bar-track">'
            f'<div class="bar-fill bar-blue" style="width: {pct:.1f}%"></div>'
            "</div>"
            f'<div class="bar-val">{count} ({pct:.1f}%)</div>'
            "</div>"
        )
    return "".join(rows)


def _render_exposure_section(currency_exposure: dict[str, float]) -> str:
    if not currency_exposure:
        return '<div class="empty-state">No open directional currency exposure.</div>'
    max_abs = max(1.0, max(abs(v) for v in currency_exposure.values()))
    rows = []
    for ccy, val in sorted(currency_exposure.items()):
        pct = min(100.0, (abs(val) / max_abs) * 100.0)
        bar_cls = "bar-green" if val >= 0 else "bar-red"
        rows.append(
            '<div class="bar-row">'
            f'<div class="bar-label">{_esc(ccy)}</div>'
            '<div class="bar-track">'
            f'<div class="bar-fill {bar_cls}" style="width: {pct:.1f}%"></div>'
            "</div>"
            f'<div class="bar-val">{val:+.2f}%</div>'
            "</div>"
        )
    return "".join(rows)


def _render_journal_section(journal_analytics: dict[str, Any] | None) -> str:
    if not journal_analytics or journal_analytics.get("total_trades", 0) == 0:
        return '<div class="empty-state">No journal or closed paper trades available.</div>'

    clean_r = float(journal_analytics.get("clean_avg_r", 0.0))
    mistake_r = float(journal_analytics.get("mistake_avg_r", 0.0))
    r_gap = float(journal_analytics.get("r_gap_clean_vs_mistake", 0.0))
    clean_cnt = int(journal_analytics.get("clean_trades", 0))
    mistake_cnt = int(journal_analytics.get("mistake_trades", 0))

    summary_html = (
        '<div class="mini-kpis">'
        f'<div><span class="muted">Clean ({clean_cnt}):</span> '
        f'<strong class="mono">{clean_r:+.3f}R</strong></div>'
        f'<div><span class="muted">Mistake ({mistake_cnt}):</span> '
        f'<strong class="mono">{mistake_r:+.3f}R</strong></div>'
        f'<div><span class="muted">R-Gap:</span> '
        f'<strong class="mono">{r_gap:+.3f}R</strong></div>'
        "</div>"
    )

    by_mistake = journal_analytics.get("by_mistake") or []
    if not by_mistake:
        return summary_html + '<p class="muted">No mistake tags or rule violations recorded.</p>'

    rows_html = []
    for row in by_mistake:
        rows_html.append(
            "<tr>"
            f"<td>{_esc(row.get('mistake_tag'))}</td>"
            f"<td class=\"mono\">{int(row.get('trade_count', 0))}</td>"
            f"<td class=\"mono\">{float(row.get('win_rate_pct', 0.0)):.1f}%</td>"
            f"<td class=\"mono\">{float(row.get('avg_r', 0.0)):+.3f}R</td>"
            f"<td class=\"mono\">{float(row.get('total_pnl', 0.0)):+,.2f}</td>"
            "</tr>"
        )
    table_html = (
        '<table class="data-table">'
        "<thead><tr><th>Mistake Tag</th><th>Trades</th><th>Win Rate</th>"
        "<th>Avg R</th><th>Total PnL</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table>"
    )
    return summary_html + table_html


def _render_readiness_section(readiness_gate: dict[str, Any] | None) -> str:
    if not readiness_gate:
        return ""
    verdict = "GO" if readiness_gate.get("go_for_pilot") else "NO-GO"
    items: list[str] = []
    for chk in readiness_gate.get("passed_checks", []):
        items.append(f'<li class="chk-pass">[PASS] {_esc(chk)}</li>')
    for chk in readiness_gate.get("failed_checks", []):
        items.append(f'<li class="chk-fail">[FAIL] {_esc(chk)}</li>')
    return (
        '<section class="card">'
        f'<h2>Live-Pilot Readiness Checklist <span class="{_pill_class(verdict)}">{verdict}</span></h2>'
        f'<ul class="checklist">{"".join(items)}</ul>'
        "</section>"
    )


def _render_decisions_table(recent_decisions: tuple[dict[str, Any], ...]) -> str:
    if not recent_decisions:
        return '<div class="empty-state">No decision audit records loaded.</div>'

    rows_html: list[str] = []
    for rec in recent_decisions:
        action = str(rec.get("action") or "NO_TRADE")
        support = ", ".join(str(x) for x in (rec.get("supporting_evidence") or ()))
        conflict = ", ".join(str(x) for x in (rec.get("conflicting_evidence") or ()))
        rejections = ", ".join(str(x) for x in (rec.get("rejection_reasons") or ()))
        risk_lbl = "APPROVED" if rec.get("risk_approved") else (rejections or "VETOED")
        rows_html.append(
            "<tr>"
            f"<td class=\"mono\">{_esc(str(rec.get('timestamp_utc', ''))[:19])}</td>"
            f"<td>{_esc(rec.get('symbol'))}</td>"
            f"<td>{_esc(rec.get('market_regime'))}</td>"
            f"<td>{_esc(rec.get('selected_strategy'))}</td>"
            f"<td><span class=\"{_pill_class(action)}\">{_esc(action)}</span></td>"
            f"<td class=\"mono\">{float(rec.get('confidence', 0.0)):.2f}</td>"
            f"<td>{_esc(support)}</td>"
            f"<td>{_esc(conflict)}</td>"
            f"<td>{_esc(risk_lbl)}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table class="data-table">'
        "<thead><tr><th>Time (UTC)</th><th>Symbol</th><th>Regime</th>"
        "<th>Strategy</th><th>Action</th><th>Conf</th><th>Supporting</th>"
        "<th>Conflicting</th><th>Risk Gate</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></div>"
    )


def render_dashboard_html(payload: DashboardPayload) -> str:
    """Render a self-contained HTML5 oversight report from a DashboardPayload."""
    acc = payload.account_summary
    drift = payload.drift_report
    readiness_badge = ""
    if payload.readiness_gate is not None:
        verdict = "GO" if payload.readiness_gate.get("go_for_pilot") else "NO-GO"
        readiness_badge = f'<span class="{_pill_class(verdict)}">PILOT: {verdict}</span>'

    health_status = str(payload.health_status).upper()
    drift_status = str(drift.get("status", "unknown")).upper()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MiBot Oversight Dashboard</title>
  <style>
    :root {{
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --green: #22c55e;
      --amber: #f59e0b;
      --red: #ef4444;
      --blue: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }}
    .container {{ max-width: 1200px; margin: 0 auto; display: grid; gap: 18px; }}
    .header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 14px;
    }}
    h1 {{ margin: 0; font-size: 1.45rem; }}
    h2 {{ margin: 0 0 12px 0; font-size: 1.05rem; color: #f8fafc; }}
    .muted {{ color: var(--muted); font-size: 0.85rem; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .pill {{
      display: inline-block;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
      letter-spacing: 0.03em;
    }}
    .pill-ok {{ background: rgba(34, 197, 94, 0.18); color: #4ade80; }}
    .pill-warn {{ background: rgba(245, 158, 11, 0.18); color: #fbbf24; }}
    .pill-bad {{ background: rgba(239, 68, 68, 0.18); color: #f87171; }}
    .pill-muted {{ background: rgba(148, 163, 184, 0.18); color: #cbd5e1; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; }}
    .kpi-value {{ font-size: 1.35rem; font-weight: 700; margin-top: 4px; }}
    .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 18px; }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
    }}
    .equity-svg {{ width: 100%; height: auto; display: block; }}
    .svg-label {{ fill: var(--muted); font-size: 11px; font-family: ui-monospace, monospace; }}
    .bar-row {{
      display: grid;
      grid-template-columns: 150px 1fr 90px;
      align-items: center;
      gap: 10px;
      margin-bottom: 8px;
      font-size: 0.86rem;
    }}
    .bar-track {{ background: #0f172a; height: 10px; border-radius: 999px; overflow: hidden; }}
    .bar-fill {{ height: 100%; border-radius: 999px; }}
    .bar-blue {{ background: var(--blue); }}
    .bar-green {{ background: var(--green); }}
    .bar-red {{ background: var(--red); }}
    .bar-val {{ text-align: right; font-family: ui-monospace, monospace; font-size: 0.82rem; }}
    .mini-kpis {{ display: flex; flex-wrap: wrap; gap: 18px; margin-bottom: 12px; }}
    .table-wrap {{ overflow-x: auto; }}
    .data-table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
    .data-table th, .data-table td {{
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }}
    .data-table th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
    .checklist {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 6px; font-size: 0.86rem; }}
    .chk-pass {{ color: #4ade80; }}
    .chk-fail {{ color: #f87171; }}
    .empty-state {{ color: var(--muted); font-size: 0.88rem; padding: 12px 0; }}
  </style>
</head>
<body>
  <div class="container">
    <header class="header">
      <div>
        <h1>MiBot Oversight Dashboard</h1>
        <div class="muted">Generated UTC: {_esc(payload.generated_at_utc)}</div>
      </div>
      <div class="pills">
        <span class="{_pill_class(health_status)}">HEALTH: {_esc(health_status)}</span>
        <span class="{_pill_class(drift_status)}">DRIFT: {_esc(drift_status)}</span>
        {readiness_badge}
      </div>
    </header>

    <section class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Paper Equity</div>
        <div class="kpi-value mono">{float(acc.get('equity', 0.0)):,.2f}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Total Return</div>
        <div class="kpi-value mono">{float(acc.get('total_return_pct', 0.0)):+.2f}%</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Current Drawdown</div>
        <div class="kpi-value mono">{float(drift.get('current_drawdown_pct', 0.0)):.2f}%</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Rolling Expectancy</div>
        <div class="kpi-value mono">{float(drift.get('rolling_expectancy_r', 0.0)):+.3f}R</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Open / Closed Trades</div>
        <div class="kpi-value mono">{int(acc.get('open_positions_count', 0))} / {int(acc.get('closed_trades_count', 0))}</div>
      </div>
    </section>

    <section class="card">
      <h2>Equity Curve</h2>
      {_render_equity_svg(payload.equity_points)}
    </section>

    <div class="two-col">
      <section class="card">
        <h2>Market Regime Distribution</h2>
        {_render_regime_section(payload.regime_counts)}
      </section>
      <section class="card">
        <h2>Currency Exposure</h2>
        {_render_exposure_section(payload.currency_exposure)}
      </section>
    </div>

    <section class="card">
      <h2>Trader Mistake-Cost Attribution</h2>
      {_render_journal_section(payload.journal_analytics)}
    </section>

    {_render_readiness_section(payload.readiness_gate)}

    <section class="card">
      <h2>Decision Audit Trail</h2>
      {_render_decisions_table(payload.recent_decisions)}
    </section>
  </div>
</body>
</html>
"""
