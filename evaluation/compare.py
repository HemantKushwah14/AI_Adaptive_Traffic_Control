"""Fixed-time vs Webster vs DQN comparison under IDENTICAL demand, duration and seed.

Controllers: the hand-chosen fixed-time plan, the Webster-optimised fixed-time plan (the classical
baseline used in the VIA AI paper) and the trained DQN. Webster can be switched off.
Identical demand is VERIFIED: the generated route file is hashed per run and all
controllers' hashes must match for each seed, otherwise ComparisonError is raised.
All numbers come from SUMO via TraCI. Nothing is estimated or filled in.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from config.settings import SimulationConfig
from simulation.adaptive_controller import AdaptiveController
from simulation.fixed_time_controller import FixedTimeController
from simulation.sumo_environment import SumoEnvironment
from simulation.webster_controller import WebsterController
from utils.logging_utils import get_logger

log = get_logger(__name__)

METRICS = ["avg_waiting_time_s", "avg_queue_length", "throughput_veh_per_hour",
           "avg_travel_time_s", "avg_stopped_vehicles", "total_delay_s"]
METRIC_LABELS = {
    "avg_waiting_time_s": "Average waiting time (s)",
    "avg_queue_length": "Average queue length (veh)",
    "throughput_veh_per_hour": "Throughput (veh/h)",
    "avg_travel_time_s": "Average travel time (s)",
    "avg_stopped_vehicles": "Stopped vehicles (avg)",
    "total_delay_s": "Total delay (s)",
}
HIGHER_IS_BETTER = {"throughput_veh_per_hour"}
CONTEXT = ["vehicles_entered", "vehicles_arrived", "vehicles_in_network_end", "phase_switches",
           "max_queue_length"]
CONTROLLERS = ("fixed_time", "webster", "dqn")
CONTROLLER_LABELS = {"fixed_time": "Fixed-time", "webster": "Webster", "dqn": "DQN"}


class ComparisonError(RuntimeError):
    """Raised when a comparison cannot be run fairly."""


def pct_improvement(metric: str, fixed: float, dqn: float) -> float:
    """Positive = the second controller (`dqn`) is better than the baseline (`fixed`).
    Higher-is-better metrics: (dqn-fixed)/|fixed|; others (fixed-dqn)/|fixed|."""
    if fixed is None or dqn is None or abs(float(fixed)) < 1e-9:
        return float("nan")
    gain = (dqn - fixed) if metric in HIGHER_IS_BETTER else (fixed - dqn)
    return 100.0 * float(gain) / abs(float(fixed))


def _file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def run_one(controller, cfg: SimulationConfig, seed: int, label: str,
            on_step: Optional[Callable] = None) -> Dict:
    """One full simulation with one controller. Always closes SUMO."""
    with SumoEnvironment(cfg, label=label) as env:
        env.reset(seed=seed)
        rs = env.route_summary
        demand_hash = _file_hash(rs.path)
        summary = env.run(controller, on_step=on_step)
        ts = env.metrics.to_dataframe()
    extras = controller.stats() if hasattr(controller, "stats") else {}
    return {"summary": summary, "timeseries": ts, "demand_hash": demand_hash,
            "vehicles_generated": rs.total_vehicles, "per_approach": rs.per_approach,
            "extras": extras}


@dataclass
class ComparisonResult:
    config: dict
    seeds: List[int]
    fixed_greens: List[float]
    checkpoint: dict
    summaries: pd.DataFrame
    timeseries: pd.DataFrame
    warnings: List[str] = field(default_factory=list)
    dqn_extras: Dict[int, dict] = field(default_factory=dict)
    webster_plan: Optional[dict] = None

    @property
    def controllers(self) -> List[str]:
        present = set(self.summaries["controller"])
        return [c for c in CONTROLLERS if c in present]

    @property
    def has_webster(self) -> bool:
        return "webster" in self.controllers

    # ---- tables ----
    def per_seed_improvement(self, baseline: str = "fixed_time", candidate: str = "dqn") -> pd.DataFrame:
        """Per-seed % improvement of `candidate` over `baseline` (positive = candidate better)."""
        rows = []
        for sd, g in self.summaries.groupby("seed"):
            f = g[g.controller == baseline].iloc[0]
            d = g[g.controller == candidate].iloc[0]
            row = {"seed": int(sd)}
            for m in METRICS:
                row[m] = pct_improvement(m, float(f[m]), float(d[m]))
            rows.append(row)
        return pd.DataFrame(rows).set_index("seed")

    def improvement_table(self) -> pd.DataFrame:
        """Columns kept for compatibility: fixed_time, dqn, *_std, improvement_% (DQN vs fixed-time),
        dqn_better_in_seeds. With Webster: webster, webster_std, improvement_vs_webster_% (DQN vs
        Webster), dqn_better_than_webster_in_seeds and webster_vs_fixed_% (Webster vs fixed-time)."""
        mean = self.summaries.groupby("controller")[METRICS].mean()
        std = self.summaries.groupby("controller")[METRICS].std(ddof=1)
        per = self.per_seed_improvement()
        per_w = self.per_seed_improvement("webster", "dqn") if self.has_webster else None
        n = len(per)
        rows = []
        for m in METRICS:
            f, d = float(mean.loc["fixed_time", m]), float(mean.loc["dqn", m])
            row = {"metric": METRIC_LABELS[m], "fixed_time": f, "dqn": d,
                   "fixed_time_std": float(std.loc["fixed_time", m]),
                   "dqn_std": float(std.loc["dqn", m]),
                   "improvement_%": pct_improvement(m, f, d),
                   "dqn_better_in_seeds": f"{int((per[m] > 0).sum())}/{n}"}
            if per_w is not None:
                w = float(mean.loc["webster", m])
                row.update({"webster": w, "webster_std": float(std.loc["webster", m]),
                            "improvement_vs_webster_%": pct_improvement(m, w, d),
                            "dqn_better_than_webster_in_seeds": f"{int((per_w[m] > 0).sum())}/{n}",
                            "webster_vs_fixed_%": pct_improvement(m, f, w)})
            rows.append(row)
        return pd.DataFrame(rows).set_index("metric")

    def paper_style_table(self) -> pd.DataFrame:
        """VIA-AI-style table: one row per controller, mean of the key metrics (lower is better
        except throughput)."""
        mean = self.summaries.groupby("controller")[METRICS].mean()
        rows = [{"algorithm": CONTROLLER_LABELS[c], **{METRIC_LABELS[m]: float(mean.loc[c, m]) for m in METRICS}}
                for c in reversed(self.controllers)]
        return pd.DataFrame(rows).set_index("algorithm")

    def context_table(self) -> pd.DataFrame:
        return self.summaries.groupby("controller")[CONTEXT].mean().T

    def timeseries_mean(self, column: str) -> pd.DataFrame:
        """Mean over seeds of a per-step column; index = sim time, columns = controllers."""
        return self.timeseries.groupby(["controller", "time"])[column].mean().unstack("controller")

    def to_dict(self) -> dict:
        return {"config": self.config, "seeds": self.seeds, "fixed_greens": self.fixed_greens,
                "checkpoint": self.checkpoint, "warnings": self.warnings, "controllers": self.controllers,
                "webster_plan": self.webster_plan,
                "improvement": self.improvement_table().reset_index().to_dict("records")}


def compare_controllers(cfg: SimulationConfig, checkpoint: Optional[Path] = None,
                        seeds: Sequence[int] = (20000,),
                        fixed_greens: Sequence[float] = (35, 10, 35, 10),
                        progress_cb: Optional[Callable[[int, int, str], None]] = None,
                        include_webster: bool = True) -> ComparisonResult:
    cfg.validate()
    seeds = [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise ValueError("seeds must be a non-empty list of unique non-negative integers")
    fixed = FixedTimeController(fixed_greens)                       # validates green times
    webster = WebsterController.from_config(cfg) if include_webster else None
    dqn = AdaptiveController.from_checkpoint(checkpoint)            # raises CheckpointError
    warnings = dqn.compatibility_warnings(cfg)
    for w in warnings:
        log.warning("Compatibility: %s", w)
    if webster is not None:
        log.info(webster.plan.summary())
        warnings = warnings + [f"Webster: {n}" for n in webster.plan.notes if "capacity" in n]
    runs = [("fixed_time", fixed)] + ([("webster", webster)] if webster is not None else []) + [("dqn", dqn)]

    total, done = len(runs) * len(seeds), 0
    rows: List[dict] = []
    ts_frames: List[pd.DataFrame] = []
    dqn_extras: Dict[int, dict] = {}
    for sd in seeds:
        hashes = {}
        for name, ctrl in runs:
            if progress_cb:
                progress_cb(done, total, f"{name} | seed {sd}")
            res = run_one(ctrl, cfg, sd, label=f"cmp_{name}")
            hashes[name] = res["demand_hash"]
            rows.append({"controller": name, "seed": sd, **res["summary"],
                         "vehicles_generated": res["vehicles_generated"],
                         "demand_hash": res["demand_hash"]})
            ts = res["timeseries"].copy()
            ts.insert(0, "seed", sd)
            ts.insert(0, "controller", name)
            ts_frames.append(ts)
            if name == "dqn":
                dqn_extras[sd] = res["extras"]
            done += 1
        if len(set(hashes.values())) != 1:
            raise ComparisonError(f"Demand mismatch for seed {sd} (route hashes differ); "
                                  "comparison would be unfair.")
    if progress_cb:
        progress_cb(done, total, "finished")

    info = dqn.info()
    return ComparisonResult(
        config=cfg.to_dict(), seeds=seeds, fixed_greens=[float(g) for g in fixed.green_times],
        checkpoint=info, summaries=pd.DataFrame(rows), timeseries=pd.concat(ts_frames, ignore_index=True),
        warnings=warnings, dqn_extras=dqn_extras,
        webster_plan=webster.plan_info() if webster is not None else None)