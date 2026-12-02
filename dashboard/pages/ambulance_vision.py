"""Vision-based ambulance detection panel for the Emergency page (Page 5).

Three tabs: image, video (with multi-frame confirmation) and results saved by
scripts/run_ambulance_detection.py. A detection can be forwarded to the running SUMO
simulation, which injects a SIMULATED ambulance on the detected approach so the emergency
controller pre-empts the signal. The camera is NOT physically part of the SUMO scene; the
dashboard says so wherever this is used.
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import List, Optional

import cv2
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from computer_vision.ambulance_detector import (HELP, LIMITATIONS, AmbulanceConfirmer, AmbulanceDetector,
                                                AmbulanceDetectorUnavailableError, locate_sightings)
from computer_vision.detector import draw_detections
from computer_vision.lane_analyzer import LaneAnalyzer, load_or_default
from computer_vision.video_processor import decode_image_bytes
from config.constants import APPROACH_NAMES, APPROACHES, LANE_INDEX, PHASE_NAMES
from config.cv_config import AMBULANCE_WEIGHTS, VISION_OUT_DIR
from dashboard.components import ui
from dashboard.styles.theme import COLORS
from dashboard.visualizations import charts
from simulation.emergency_controller import required_phase

METRICS_FILE = VISION_OUT_DIR / "ambulance_detector_test_metrics.json"
LANE_TO_MOVEMENT = {v: k for k, v in LANE_INDEX.items()}


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner=False)
def _detector(mtime: float) -> AmbulanceDetector:
    """Cached per weights-file mtime, so a newly trained model is picked up automatically."""
    d = AmbulanceDetector()
    d.load()
    return d


def _get_detector(conf: float) -> AmbulanceDetector:
    det = _detector(AMBULANCE_WEIGHTS.stat().st_mtime)
    det.conf = float(conf)
    return det


def _load_metrics() -> Optional[dict]:
    if not METRICS_FILE.exists():
        return None
    try:
        return json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _metric(m: dict, *keys: str) -> Optional[float]:
    """Read the ambulance metric from either the single-class or the multi-class report."""
    for k in keys:
        if k in m and m[k] is not None:
            return float(m[k])
    return None


def _phase_for(approach: Optional[str], lane: Optional[int]) -> str:
    if not approach:
        return "—"
    return PHASE_NAMES[required_phase(approach, LANE_INDEX["straight"] if lane is None else lane)]


def _sightings_table(sights) -> pd.DataFrame:
    return pd.DataFrame([{"confidence": round(s.confidence, 3),
                          "approach": APPROACH_NAMES[s.approach] if s.approach else "outside regions",
                          "lane": s.lane_index, "would request phase": _phase_for(s.approach, s.lane_index)}
                         for s in sights])


# ------------------------------------------------------------------ model card
def _model_card(det: AmbulanceDetector) -> None:
    info = det.model_info()
    m = _load_metrics() or {}
    map50 = _metric(m, "ambulance_map50", "map50")
    prec = _metric(m, "ambulance_precision", "precision")
    rec = _metric(m, "ambulance_recall", "recall")
    classes = info["model_classes"]
    tone = "green" if (map50 or 0) >= 0.7 else "amber" if (map50 or 0) >= 0.4 else "red"
    ui.kpi_grid([
        dict(label="Ambulance model", value="Loaded",
             sub=ui.esc(f'{Path(info["weights"]).name} · {len(classes)} class(es)'), accent="green", icon="🧠"),
        dict(label="Test mAP50 (ambulance)", value=ui.fmt(map50, 2),
             sub=ui.pill("held-out test split" if map50 is not None else "no metrics file", tone), accent=tone, icon="🎯"),
        dict(label="Precision", value=ui.fmt(prec, 2), sub="share of detections that are real", accent="cyan", icon="✔"),
        dict(label="Recall", value=ui.fmt(rec, 2), sub="share of real ambulances found", accent="purple", icon="🔎"),
    ], cols=4)
    if len(classes) > 1:
        st.caption("Model classes: " + ", ".join(classes) + ". Only classes containing 'ambulance' are reported.")
    if map50 is not None and map50 < 0.5:
        ui.alert("The model's test accuracy is low; expect missed ambulances. Lower the confidence threshold for demos and "
                 "rely on multi-frame confirmation in video mode.", "amber", "Model quality")


# ------------------------------------------------------------------ send to SUMO
def _send_to_simulation(sess, detected_approach: Optional[str], lane: Optional[int], key: str) -> None:
    with st.container(border=True):
        st.markdown("**🚦 Trigger signal priority in the live simulation**")
        c = st.columns([1.3, 1.3, 1.6])
        idx = APPROACHES.index(detected_approach) if detected_approach in APPROACHES else 0
        ap = c[0].selectbox("Approach", APPROACHES, index=idx, format_func=lambda a: APPROACH_NAMES[a], key=f"{key}_ap")
        mv_default = LANE_TO_MOVEMENT.get(lane, "straight") if lane is not None else "straight"
        mvs = list(LANE_INDEX.keys())
        mv = c[1].selectbox("Movement", mvs, index=mvs.index(mv_default) if mv_default in mvs else 0, key=f"{key}_mv")
        active = bool(getattr(sess, "is_active", False))
        if c[2].button("🚑  Send to live simulation", type="primary", disabled=not active,
                       use_container_width=True, key=f"{key}_send"):
            try:
                vid = sess.dispatch_ambulance(ap, mv)
                st.session_state.setdefault("amb_vision_dispatches", []).append(
                    {"time": time.strftime("%H:%M:%S"), "vehicle": vid, "approach": APPROACH_NAMES[ap],
                     "movement": mv, "source": key})
                st.success(f"{vid} injected on {APPROACH_NAMES[ap]} ({mv}). Watch the live status above and the Live page.")
            except Exception as exc:  # noqa: BLE001 - surface any SUMO error to the operator
                ui.alert(str(exc), "red", "Could not send to the simulation")
        if not active:
            st.caption("Start a simulation on the Live page to enable this button.")
        st.caption("The camera image is not part of the SUMO scene: this injects a SIMULATED ambulance on the chosen approach, "
                   "so the emergency controller pre-empts the signal as it would for a real confirmed sighting.")


# ------------------------------------------------------------------ image tab
def _image_tab(sess, conf: float, analyzer: LaneAnalyzer) -> None:
    up = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png"], key="amb_img_up")
    if st.button("🔍  Detect ambulances", disabled=up is None, type="primary", key="amb_img_run"):
        try:
            det = _get_detector(conf)
            img = decode_image_bytes(up.getvalue())
            t0 = time.perf_counter()
            dets = det.predict(img)
            ms = (time.perf_counter() - t0) * 1000
            sights = locate_sightings(dets, img.shape, analyzer)
            annotated = draw_detections(analyzer.draw_overlay(img), dets, thickness=3)
            st.session_state["amb_img_result"] = {"name": up.name, "img": annotated, "sights": sights, "ms": ms,
                                                  "conf": conf}
        except (AmbulanceDetectorUnavailableError, ValueError) as exc:
            ui.alert(str(exc), "red", "Detection failed", preformatted=True)

    res = st.session_state.get("amb_img_result")
    if not res:
        return
    sights = res["sights"]
    best = max(sights, key=lambda s: s.confidence) if sights else None
    ui.kpi_grid([
        dict(label="Ambulances detected", value=str(len(sights)), sub=ui.esc(res["name"]),
             accent="red" if sights else "green", icon="🚑", pulse=bool(sights)),
        dict(label="Top confidence", value=ui.fmt(best.confidence * 100 if best else None, 0, "%"),
             sub=f'threshold {res["conf"]:.2f}', accent="amber", icon="📈"),
        dict(label="Approach", value=ui.esc(APPROACH_NAMES[best.approach]) if best and best.approach else "—",
             sub=ui.pill("uncalibrated regions" if best and not best.calibrated else "calibrated", "amber"
                         if best and not best.calibrated else "green") if best else "", accent="blue", icon="🧭"),
        dict(label="Inference time", value=ui.fmt(res["ms"], 0, " ms"), sub="single frame, CPU/GPU as configured",
             accent="cyan", icon="⏱"),
    ], cols=4)
    st.image(res["img"], channels="BGR", use_column_width=True, caption="Red boxes = ambulance detections")
    if sights:
        st.dataframe(_sightings_table(sights), use_container_width=True, hide_index=True)
        _send_to_simulation(sess, best.approach, best.lane_index, "img")
    else:
        st.info("No ambulance detected above the threshold. Try lowering the confidence threshold.")
    st.caption("A single frame is NOT confirmed; the controller logic requires several confirming frames (see the Video tab).")


# ------------------------------------------------------------------ video tab
def _video_tab(sess, conf: float, analyzer: LaneAnalyzer) -> None:
    up = st.file_uploader("Upload a traffic video", type=["mp4", "avi", "mov", "mkv"], key="amb_vid_up")
    c = st.columns(3)
    stride = c[0].slider("Process every n-th frame", 1, 10, 3, key="amb_vid_stride")
    max_frames = c[1].slider("Max frames to process", 50, 1500, 300, 50, key="amb_vid_max")
    confirm = c[2].slider("Confirm after (of last 5 frames)", 1, 5, 3, key="amb_vid_confirm")
    if st.button("🎞  Analyse video", disabled=up is None, type="primary", key="amb_vid_run"):
        try:
            det = _get_detector(conf)
            confirmer = AmbulanceConfirmer(min_conf=conf, confirm_frames=int(confirm), window=5)
            with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as tmp:
                tmp.write(up.getvalue())
                path = tmp.name
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise ValueError("Cannot open the video (unsupported codec?).")
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            budget = min(max_frames, max(total // stride, 1)) if total else max_frames
            bar = st.progress(0.0, text="Analysing video…")
            per_frame: List[dict] = []
            confirmed: List[dict] = []
            best_frame, best_conf = None, -1.0
            read = done = 0
            try:
                while done < max_frames:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    read += 1
                    if (read - 1) % stride:
                        continue
                    done += 1
                    t = (read - 1) / fps
                    dets = det.predict(frame)
                    sights = locate_sightings(dets, frame.shape, analyzer)
                    top = max((s.confidence for s in sights), default=0.0)
                    conf_now = confirmer.update(sights)
                    per_frame.append({"time_s": t, "detections": len(dets), "top_confidence": top,
                                      "confirmed": bool(conf_now)})
                    for s in conf_now:
                        confirmed.append({"time_s": round(t, 2), "approach": s.approach, "lane": s.lane_index,
                                          "confidence": round(s.confidence, 3)})
                    if top > best_conf and dets:
                        best_conf = top
                        best_frame = draw_detections(analyzer.draw_overlay(frame), dets, thickness=3)
                    bar.progress(min(done / max(budget, 1), 1.0), text=f"Frame {read} · t={t:.1f}s · "
                                 f"{len(confirmed)} confirmed")
            finally:
                cap.release()
                Path(path).unlink(missing_ok=True)
            bar.empty()
            st.session_state["amb_vid_result"] = {"name": up.name, "frames": done, "per_frame": pd.DataFrame(per_frame),
                                                  "confirmed": pd.DataFrame(confirmed,
                                                                            columns=["time_s", "approach", "lane", "confidence"]),
                                                  "best_frame": best_frame, "best_conf": best_conf, "confirm": confirm}
        except (AmbulanceDetectorUnavailableError, ValueError) as exc:
            ui.alert(str(exc), "red", "Video analysis failed", preformatted=True)

    res = st.session_state.get("amb_vid_result")
    if not res:
        return
    pf, cf = res["per_frame"], res["confirmed"]
    first = cf.iloc[0] if len(cf) else None
    ui.kpi_grid([
        dict(label="Frames analysed", value=str(res["frames"]), sub=ui.esc(res["name"]), accent="blue", icon="🎞"),
        dict(label="Frames with a detection", value=str(int((pf["detections"] > 0).sum())) if len(pf) else "0",
             sub="before confirmation", accent="amber", icon="👁"),
        dict(label="Ambulance confirmed", value="YES" if first is not None else "NO",
             sub=f'first at t={first["time_s"]:.1f}s' if first is not None else f'needs {res["confirm"]}/5 frames',
             accent="red" if first is not None else "green", icon="🚑", pulse=first is not None),
        dict(label="Confirmed approach",
             value=ui.esc(APPROACH_NAMES[first["approach"]]) if first is not None and first["approach"] else "—",
             sub="from lane regions", accent="purple", icon="🧭"),
    ], cols=4)
    if len(pf):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pf["time_s"], y=pf["top_confidence"], mode="lines", name="Top confidence",
                                 line=dict(color=COLORS["amber"], width=2)))
        conf_pts = pf[pf["confirmed"]]
        fig.add_trace(go.Scatter(x=conf_pts["time_s"], y=conf_pts["top_confidence"], mode="markers", name="Confirmed",
                                 marker=dict(color=COLORS["red"], size=9, symbol="diamond")))
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(charts.style(fig, 260, "Ambulance confidence over time"), use_container_width=True,
                        config=charts.PLOT_CONFIG, key="amb_vid_chart")
    if res["best_frame"] is not None:
        st.image(res["best_frame"], channels="BGR", use_column_width=True,
                 caption=f'Highest-confidence frame ({res["best_conf"]:.2f})')
    if len(cf):
        st.dataframe(cf, use_container_width=True, hide_index=True)
        st.download_button("⬇  Confirmed sightings (CSV)", cf.to_csv(index=False).encode("utf-8"),
                           file_name=f'{Path(res["name"]).stem}_ambulance_confirmed.csv', mime="text/csv")
        _send_to_simulation(sess, first["approach"], None if pd.isna(first["lane"]) else int(first["lane"]), "vid")
    else:
        st.info("No confirmed ambulance. Lower the threshold or the number of confirming frames.")


# ------------------------------------------------------------------ saved results tab
def _saved_tab() -> None:
    imgs = sorted(VISION_OUT_DIR.glob("*_ambulance.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    csvs = sorted(VISION_OUT_DIR.glob("*_ambulance_confirmed.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not imgs and not csvs:
        st.caption("No saved results yet. Run: python scripts\\run_ambulance_detection.py --image <file> (or --video <file>).")
        return
    if imgs:
        st.markdown(f"**Annotated images** ({len(imgs)}) from `scripts\\run_ambulance_detection.py`")
        cols = st.columns(3)
        for i, p in enumerate(imgs[:9]):
            cols[i % 3].image(str(p), caption=p.name.replace("_ambulance.jpg", ""), use_column_width=True)
    for p in csvs[:5]:
        df = pd.read_csv(p)
        st.markdown(f"**{p.name}** · {len(df)} confirmed frame(s)")
        if len(df):
            st.dataframe(df.groupby("approach").agg(frames=("time_s", "size"), first_s=("time_s", "min"),
                                                    max_conf=("confidence", "max")).reset_index(),
                         use_container_width=True, hide_index=True)


# ------------------------------------------------------------------ entry point
def render_vision_section(sess) -> None:
    if not AmbulanceDetector().available():
        ui.alert(HELP.format(path="models\\ambulance_detector.pt"), "blue",
                 "Ambulance model not trained yet (no substitute is used)", preformatted=True)
        return
    try:
        det = _get_detector(0.25)
    except AmbulanceDetectorUnavailableError as exc:
        ui.alert(str(exc), "red", "Ambulance model could not be loaded", preformatted=True)
        return
    _model_card(det)
    c = st.columns([2, 3])
    conf = c[0].slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05, key="amb_conf",
                       help="Lower = more detections (and more false alarms).")
    analyzer = LaneAnalyzer(load_or_default())
    if not analyzer.config.calibrated:
        c[1].caption("⚠ Lane regions are uncalibrated (default wedge template): approach assignment is indicative only. "
                     "Calibrate with scripts\\calibrate_regions.py.")
    t_img, t_vid, t_saved = st.tabs(["🖼  Image", "🎞  Video (confirmed)", "📁  Saved results"])
    with t_img:
        _image_tab(sess, conf, analyzer)
    with t_vid:
        _video_tab(sess, conf, analyzer)
    with t_saved:
        _saved_tab()
    log = st.session_state.get("amb_vision_dispatches", [])
    if log:
        st.markdown("**Vision-triggered dispatches this session**")
        st.dataframe(pd.DataFrame(log), use_container_width=True, hide_index=True)
    with st.expander("Limitations of visual ambulance detection"):
        for item in LIMITATIONS:
            st.markdown(f"- {item}")
