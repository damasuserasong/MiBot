"""Optional Streamlit interactive oversight UI (lazy-imports streamlit)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mibot.dashboard.data import build_dashboard_payload


def run_streamlit_app() -> None:
    """Launch the interactive MiBot oversight dashboard in Streamlit."""
    try:
        import streamlit as st
    except ImportError as exc:
        raise RuntimeError(
            "Streamlit is not installed. Install with 'pip install streamlit' "
            "or generate the zero-dependency HTML report via build_dashboard.py."
        ) from exc

    st.set_page_config(page_title="MiBot Oversight Dashboard", layout="wide")
    st.title("MiBot Oversight Dashboard")

    with st.sidebar:
        st.header("Data Sources")
        state_input = st.text_input("Paper State JSON", value="data/paper/state.json")
        audit_input = st.text_input("Decision Audit JSONL", value="data/paper/decisions.jsonl")
        journal_input = st.text_input(
            "Journal CSVs (comma-separated)",
            value="data/paper/paper_trades.csv",
        )
        max_decisions = st.slider("Recent Decisions", min_value=10, max_value=200, value=50)

    journal_paths = [
        Path(p.strip()) for p in journal_input.split(",") if p.strip()
    ]
    payload = build_dashboard_payload(
        state_path=Path(state_input) if state_input.strip() else None,
        audit_log_path=Path(audit_input) if audit_input.strip() else None,
        journal_paths=journal_paths,
        max_recent_decisions=max_decisions,
    )

    acc = payload.account_summary
    drift = payload.drift_report
    cols = st.columns(5)
    cols[0].metric("Equity", f"{acc['equity']:,.2f}")
    cols[1].metric("Return", f"{acc['total_return_pct']:+.2f}%")
    cols[2].metric("Drawdown", f"{drift['current_drawdown_pct']:.2f}%")
    cols[3].metric("Health", payload.health_status.upper())
    cols[4].metric("Drift", str(drift["status"]).upper())

    if payload.equity_points:
        eq_df = pd.DataFrame(payload.equity_points, columns=["timestamp_utc", "equity"])
        st.subheader("Equity Curve")
        st.line_chart(eq_df.set_index("timestamp_utc")["equity"])

    left, right = st.columns(2)
    with left:
        st.subheader("Market Regime Distribution")
        if payload.regime_counts:
            st.bar_chart(pd.Series(payload.regime_counts, name="bars"))
        else:
            st.info("No audit records found.")
    with right:
        st.subheader("Currency Exposure (%)")
        if payload.currency_exposure:
            st.bar_chart(pd.Series(payload.currency_exposure, name="exposure_pct"))
        else:
            st.info("No open positions.")

    st.subheader("Trader Mistake-Cost Attribution")
    if payload.journal_analytics:
        ja = payload.journal_analytics
        st.write(
            f"Clean ({ja['clean_trades']}): **{ja['clean_avg_r']:+.3f}R** | "
            f"Mistake ({ja['mistake_trades']}): **{ja['mistake_avg_r']:+.3f}R** | "
            f"R-Gap: **{ja['r_gap_clean_vs_mistake']:+.3f}R**"
        )
        if ja.get("by_mistake"):
            st.dataframe(pd.DataFrame(ja["by_mistake"]), use_container_width=True)
    else:
        st.info("No journal trades loaded.")

    st.subheader("Recent Decision Audit Trail")
    if payload.recent_decisions:
        st.dataframe(pd.DataFrame(list(payload.recent_decisions)), use_container_width=True)
    else:
        st.info("No decision audit records loaded.")


if __name__ == "__main__":
    run_streamlit_app()
