"""Page 6 - Performance Comparison: fixed-time vs Webster vs DQN on identical demand/duration/seeds.
Runs in a background job; results are read from the saved report (real measurements only)."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from config.rl_config import TEST_SEED_BASE
from dashboard.components import ui
from dashboard.jobs import JobState, comparison_target, get_comparison_job
from dashboard.sim_settings import build_sim_config, webster_plan_for
from dashboard.state import get_settings
from dashboard.styles.theme import COLORS
from dashboard.visualizations import charts
from evaluation.reports import csv_bytes, load_latest
from reinforcement_learning.dqn_agent import CheckpointError
from simulation.adaptive_controller import default_checkpoint_path
from simulation.webster_controller import greens_text

LABEL_NAME = {"fixed_time": ("Fixed-time", COLORS["amber"]), "webster": ("Webster", COLORS["purple"]),
              "dqn": ("DQN", COLORS["cyan"])}
METRIC_KEYS = {"Average waiting time (s)": "avg_waiting_time_s", "Average queue length (veh)": "avg_queue_length",
               "Throughput (veh/h)": "throughput_veh_per_hour", "Average travel time (s)": "avg_travel_time_s",
               "Stopped vehicles (avg)": "avg_stopped_vehicles", "Total delay (s)": "total_delay_s"}


def _has_webster(imp) -> bool:
    return "improvement_vs_webster_%" in imp.columns and imp["webster"].notna().any()


def _job_progress(job) -> None:
    running = job.snapshot()["state"] == JobState.RUNNING.value

    @st.fragment(run_every=1.0 if running else None)
    def view() -> None:
        s = job.snapshot()
        if running and s["state"] != JobState.RUNNING.value:
            st.rerun()
        if s["state"] == JobState.RUNNING.value:
            st.progress(min(s["done"] / max(s["total"], 1), 1.0),
                        text=f'{s["message"]} · {s["done"]}/{s["total"]} runs · {s["elapsed_s"]:.0f} s elapsed')
            if st.button("Cancel (after current run)", key="cmp_cancel"):
                job.cancel()
        elif s["state"] == JobState.ERROR.value:
            ui.alert(s["error"], "red", "Comparison failed", preformatted=True)
        elif s["state"] == JobState.CANCELLED.value:
            ui.alert("The comparison was cancelled; the previous saved report (if any) is shown below.", "amber")

    view()


def _controls(settings: dict) -> None:
    job = get_comparison_job()
    with st.container(border=True):
        c = st.columns([1, 1, 1, 2.4])
        n_seeds = c[0].slider("Number of seeds", 1, 10, 3, key="cmp_n")
        base_seed = c[1].number_input("First seed", 0, 1_000_000, TEST_SEED_BASE, key="cmp_seed")
        with_webster = c[2].toggle("Include Webster baseline", value=True, key="cmp_webster",
                                   help="Webster's optimised fixed plan, the classical baseline used in the VIA AI paper.")
        d = settings["demand_vph"]
        c[2].caption(f'Uses the settings from Page 7: demand N/S/E/W {d["N"]:.0f}/{d["S"]:.0f}/{d["E"]:.0f}/{d["W"]:.0f} veh/h · '
                     f'{settings["duration"]} s · green {settings["min_green"]}-{settings["max_green"]} s · fixed plan {settings["fixed_greens"]} s · '
                     f'checkpoint {settings["checkpoint"] or "auto (best.pt, else last.pt)"}. Always 1.0 s steps and no ambulances. '
                     f'Seeds ≥ {TEST_SEED_BASE} are held out from DQN training/validation.')
        if with_webster:
            try:
                plan = webster_plan_for(settings)
                st.caption(f"Webster plan for this demand: greens {greens_text(plan.greens)} s, cycle {plan.cycle_s:.0f} s, "
                           f"Y = {plan.Y:.3f} (details on Page 7).")
            except ValueError:
                pass
        if int(base_seed) < TEST_SEED_BASE:
            ui.alert(f"Seeds below {TEST_SEED_BASE} may overlap training or validation seeds, so the result is not strictly held-out.", "amber")
        running = job.snapshot()["state"] == JobState.RUNNING.value
        n_ctrl = 3 if with_webster else 2
        if st.button(f"▶  Run comparison ({n_ctrl * n_seeds} simulations)", type="primary", disabled=running, key="cmp_run"):
            try:
                cfg = dataclasses.replace(build_sim_config(settings), step_length=1.0, emergency_probability=0.0,
                                          emergency_events=[])
                cfg.validate()
                ck = settings.get("checkpoint")
                ckpt = Path(ck) if ck else default_checkpoint_path()
                if not ckpt.exists():
                    raise CheckpointError(f"Checkpoint not found: {ckpt}")
                seeds = [int(base_seed) + i for i in range(n_seeds)]
                job.start(comparison_target, cfg, ckpt, seeds, tuple(settings["fixed_greens"]), bool(with_webster))
                st.rerun()
            except (ValueError, CheckpointError) as exc:
                ui.alert(str(exc), "red", "Cannot start the comparison", preformatted=True)
    _job_progress(job)


def _improvement_bar(imp) -> go.Figure:
    if _has_webster(imp):
        fig = go.Figure()
        for col, name, color in (("improvement_%", "DQN vs fixed-time", COLORS["amber"]),
                                 ("improvement_vs_webster_%", "DQN vs Webster", COLORS["purple"])):
            vals = imp[col].astype(float)
            fig.add_trace(go.Bar(x=vals.fillna(0), y=list(imp.index), orientation="h", name=name, marker_color=color,
                                 text=[f"{v:+.1f}%" if v == v else "n/a" for v in vals], textposition="outside"))
        fig.update_layout(barmode="group")
        fig = charts.style(fig, 380, "DQN improvement over each baseline (positive = DQN better)")
        fig.update_xaxes(title_text="improvement (%)", zeroline=True, zerolinecolor=COLORS["muted"])
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(hovermode="closest")
        return fig
    vals = imp["improvement_%"].astype(float)
    colors = [COLORS["green"] if (v == v and v > 0) else COLORS["red"] for v in vals]
    text = [f"{v:+.1f}%" if v == v else "n/a" for v in vals]
    fig = go.Figure(go.Bar(x=vals.fillna(0), y=list(imp.index), orientation="h", marker_color=colors, text=text,
                           textposition="outside"))
    fig = charts.style(fig, 300, "DQN improvement over fixed-time (positive = DQN better)", legend=False)
    fig.update_xaxes(title_text="improvement (%)", zeroline=True, zerolinecolor=COLORS["muted"])
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(hovermode="closest")
    return fig


def _metric_bars(imp) -> go.Figure:
    fig = make_subplots(rows=2, cols=3, subplot_titles=list(imp.index), vertical_spacing=0.2)
    keys = ["fixed_time", "webster", "dqn"] if _has_webster(imp) else ["fixed_time", "dqn"]
    for i, (label, row) in enumerate(imp.iterrows()):
        r, c = divmod(i, 3)
        std = np.nan_to_num([row[f"{k}_std"] for k in keys])
        fig.add_trace(go.Bar(x=[LABEL_NAME[k][0] for k in keys], y=[row[k] for k in keys],
                             error_y=dict(type="data", array=list(std), visible=True, color=COLORS["muted"]),
                             marker_color=[LABEL_NAME[k][1] for k in keys], showlegend=False), row=r + 1, col=c + 1)
    fig.update_layout(height=520, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=40, r=14, t=40, b=30), font=dict(color=COLORS["muted"], size=12))
    fig.update_annotations(font_size=12, font_color=COLORS["text"])
    fig.update_xaxes(gridcolor=COLORS["grid"])
    fig.update_yaxes(gridcolor=COLORS["grid"], zeroline=False)
    return fig


def _ts_line(ts, column: str, title: str) -> go.Figure:
    g = ts.groupby(["controller", "time"])[column].mean().unstack("controller")
    step = max(1, len(g) // 600)
    g = g.iloc[::step]
    fig = go.Figure()
    for key, (name, color) in LABEL_NAME.items():
        if key in g:
            fig.add_trace(go.Scatter(x=g.index, y=g[key], name=name, mode="lines", line=dict(color=color, width=2)))
    return charts.style(fig, 290, title)


def _results() -> None:
    try:
        data = load_latest()
    except ValueError as exc:
        ui.alert(str(exc), "red", "Saved comparison unreadable")
        return
    if data is None:
        ui.alert("No comparison has been run yet. Press Run above (needs a trained DQN checkpoint), or: "
                 "python scripts\\run_comparison.py --seeds 3", "blue", "No results yet")
        return
    rep, imp = data["report"], data["improvement"]
    ck = rep.get("checkpoint", {})
    cfg = rep["config"]
    webster = _has_webster(imp)
    wp = rep.get("webster_plan")
    st.caption(f'Report generated {rep.get("generated_at")} · seeds {rep["seeds"]} · {cfg["duration"]} s per run · demand {cfg["demand_vph"]} veh/h · '
               f'fixed plan {rep["fixed_greens"]} s · '
               + (f'Webster plan {greens_text(wp["greens"])} s (cycle {wp["cycle_s"]:.0f} s) · ' if wp else "")
               + f'DQN checkpoint {Path(str(ck.get("checkpoint", "?"))).name} '
               f'({ck.get("episodes_trained")} training episodes)')
    if not webster:
        ui.alert("This saved report has no Webster baseline (it was made before Webster was added or with the toggle off). "
                 "Run the comparison again to include it.", "blue")
    for w in rep.get("warnings", []):
        ui.alert(w, "amber", "Compatibility warning")
    wait_label = next((i for i in imp.index if i.startswith("Average waiting")), None)
    if wait_label is not None and imp.loc[wait_label, "improvement_%"] == imp.loc[wait_label, "improvement_%"]:
        v = float(imp.loc[wait_label, "improvement_%"])
        msg = (f'Average waiting time: the DQN is {abs(v):.1f}% {"lower (better)" if v > 0 else "higher (worse)"} than fixed-time on average; '
               f'DQN better in {imp.loc[wait_label, "dqn_better_in_seeds"]} seeds.')
        good = v > 0
        if webster:
            vw = float(imp.loc[wait_label, "improvement_vs_webster_%"])
            msg += (f' Against Webster the DQN is {abs(vw):.1f}% {"lower (better)" if vw > 0 else "higher (worse)"}; '
                    f'better in {imp.loc[wait_label, "dqn_better_than_webster_in_seeds"]} seeds.')
            good = good and vw > 0
        ui.alert(msg, "green" if good else "amber", "Headline (measured)")
    _kpi_row(data, imp, webster)
    _paper_table(data)
    st.plotly_chart(_improvement_bar(imp), use_container_width=True, config=charts.PLOT_CONFIG, key="cmp_imp")
    st.plotly_chart(_metric_bars(imp), use_container_width=True, config=charts.PLOT_CONFIG, key="cmp_bars")
    ts = data["timeseries"]
    c1, c2 = st.columns(2)
    c1.plotly_chart(_ts_line(ts, "queue_total", "Queue length over time (mean over seeds)"), use_container_width=True,
                    config=charts.PLOT_CONFIG, key="cmp_l1")
    c2.plotly_chart(_ts_line(ts, "avg_waiting_now", "Mean current waiting time (s)"), use_container_width=True,
                    config=charts.PLOT_CONFIG, key="cmp_l2")
    c3, c4 = st.columns(2)
    c3.plotly_chart(_ts_line(ts, "stopped_vehicles", "Stopped vehicles"), use_container_width=True,
                    config=charts.PLOT_CONFIG, key="cmp_l3")
    c4.plotly_chart(_ts_line(ts, "cum_arrived", "Cumulative vehicles arrived"), use_container_width=True,
                    config=charts.PLOT_CONFIG, key="cmp_l4")
    names = ["Comparison table", "Per-seed vs fixed-time %"] + (["Per-seed vs Webster %", "Webster plan"] if webster else []) \
        + ["Context", "Raw runs"]
    tabs = dict(zip(names, st.tabs(names)))
    t3, t4 = tabs["Context"], tabs["Raw runs"]
    with tabs["Comparison table"]:
        st.dataframe(imp.round(2), use_container_width=True)
        st.caption("improvement_% = DQN vs fixed-time · improvement_vs_webster_% = DQN vs Webster · "
                   "webster_vs_fixed_% = how much Webster itself gains over the hand-chosen plan. Positive = better.")
    with tabs["Per-seed vs fixed-time %"]:
        st.dataframe(data["per_seed"].round(1), use_container_width=True)
    if webster:
        with tabs["Per-seed vs Webster %"]:
            if data.get("per_seed_webster") is not None:
                st.dataframe(data["per_seed_webster"].round(1), use_container_width=True)
        with tabs["Webster plan"]:
            _webster_plan(wp)
    with t3:
        st.dataframe(data["context"].round(1), use_container_width=True)
        st.caption("Average travel time counts only vehicles that arrived; compare 'vehicles_in_network_end' to see whether a controller leaves vehicles stuck.")
    with t4:
        st.dataframe(data["summaries"], use_container_width=True, hide_index=True)
    d = st.columns(4)
    d[0].download_button("⬇  Comparison (CSV)", csv_bytes(imp), file_name="comparison.csv", mime="text/csv", use_container_width=True)
    if data.get("paper_style") is not None:
        st.download_button("⬇  Summary table, paper style (CSV)", csv_bytes(data["paper_style"]), file_name="paper_style.csv",
                           mime="text/csv")
    d[1].download_button("⬇  Per-seed (CSV)", csv_bytes(data["per_seed"]), file_name="per_seed_improvement.csv", mime="text/csv", use_container_width=True)
    d[2].download_button("⬇  Raw runs (CSV)", csv_bytes(data["summaries"], index=False), file_name="summaries.csv", mime="text/csv", use_container_width=True)
    d[3].download_button("⬇  Full report (Markdown)", data["markdown"].encode("utf-8"), file_name="comparison_report.md",
                         mime="text/markdown", use_container_width=True)
    ui.alert("Results apply only to the demand, duration and seeds shown. Fixed-time is a hand-chosen plan; Webster is the classical "
             "optimised fixed plan computed from the average demand (it cannot react to fluctuations, the DQN can). There is no significance "
             "test; read the 'better in seeds' columns for consistency. The DQN was trained on simulated SUMO traffic.",
             "blue", "How to read this")


def _kpi_row(data, imp, webster: bool) -> None:
    """Average waiting time per controller as KPI tiles."""
    keys = ["fixed_time", "webster", "dqn"] if webster else ["fixed_time", "dqn"]
    wait = next((i for i in imp.index if i.startswith("Average waiting")), None)
    trav = next((i for i in imp.index if i.startswith("Average travel")), None)
    if wait is None:
        return
    best = min(keys, key=lambda k: float(imp.loc[wait, k]))
    items = []
    for k in keys:
        name, _ = LABEL_NAME[k]
        sub = f'travel {float(imp.loc[trav, k]):.1f} s' if trav else ""
        if k == best:
            sub += " · " + ui.pill("lowest waiting", "green")
        items.append(dict(label=f"{name}: avg waiting", value=ui.fmt(float(imp.loc[wait, k]), 1, " s"), sub=sub,
                          accent={"fixed_time": "amber", "webster": "purple", "dqn": "cyan"}[k],
                          icon={"fixed_time": "✋", "webster": "🧮", "dqn": "🧠"}[k]))
    ui.kpi_grid(items, cols=len(items))


def _paper_table(data) -> None:
    """VIA-AI-paper-style summary: one row per controller."""
    tab = data.get("paper_style")
    if tab is None:
        summ = data["summaries"]
        mean = summ.groupby("controller")[list(METRIC_KEYS.values())].mean()
        order = [k for k in ("dqn", "webster", "fixed_time") if k in mean.index]
        tab = mean.loc[order].rename(index={k: LABEL_NAME[k][0] for k in order},
                                     columns={v: k for k, v in METRIC_KEYS.items()})
        tab.index.name = "algorithm"
    st.markdown("**Summary table (same layout as Table 1 of the VIA AI paper; mean over seeds)**")
    st.dataframe(tab.round(1), use_container_width=True)


def _webster_plan(wp) -> None:
    if not wp:
        st.caption("No Webster plan stored in this report.")
        return
    rows = [{"phase": n, "critical lane": cl, "flow ratio y": y, "green (s)": g}
            for n, cl, y, g in zip(wp["phase_names"], wp["critical_lanes"], wp["flow_ratios"], wp["greens"])]
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.markdown(f"Cycle **{wp['cycle_s']:.0f} s** (formula C0 = {wp['webster_cycle_s']} s) · Y = {wp['Y']} · "
                f"lost time L = {wp['lost_time_s']} s · PCU factor {wp['pcu_factor']}")
    st.latex(r"C_0 = \frac{1.5\,L + 5}{1 - Y}, \qquad g_i = (C_0 - L)\,\frac{y_i}{Y}")
    for n in wp.get("notes", []):
        st.caption("Note: " + n)


def render() -> None:
    ui.page_header("Performance Comparison", "Fixed-time vs Webster vs DQN control under identical demand, duration and seeds "
                   "(route files hash-verified).", "📈")
    _controls(get_settings())
    _results()