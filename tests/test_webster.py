"""Webster's method: hand-checked formula values, plan behaviour, controller and 3-way comparison tables."""
from __future__ import annotations

import pandas as pd
import pytest

from config.constants import APPROACHES
from config.settings import SimulationConfig
from evaluation.compare import CONTEXT, METRICS, ComparisonResult
from evaluation.reports import build_markdown, load_latest, save_report
from simulation.webster_controller import (PCU_FACTORS, WebsterController, compute_webster_plan, pcu_factor,
                                           plan_table)


def cfg_with(demand, **kw) -> SimulationConfig:
    c = SimulationConfig(**kw)
    c.demand_vph = dict(demand) if isinstance(demand, dict) else {a: float(demand) for a in APPROACHES}
    return c


# ------------------------------------------------------------------ formula
def test_pcu_factor_of_default_mix():
    # 0.70*1 + 0.12*0.5 + 0.06*3 + 0.12*3 = 1.30
    assert pcu_factor(SimulationConfig().vehicle_mix) == pytest.approx(1.30)
    assert PCU_FACTORS["car"] == 1.0


def test_balanced_plan_matches_hand_computation():
    p = compute_webster_plan(cfg_with(500.0))
    # through lane: 500 * 0.6 * 1.3 = 390 PCU/h / 1800 -> 0.2167 ; left lane: 130 / 1600 -> 0.08125
    assert p.flow_ratios[0] == pytest.approx(390 / 1800, abs=1e-4)
    assert p.flow_ratios[1] == pytest.approx(130 / 1600, abs=1e-4)
    Y = 2 * 390 / 1800 + 2 * 130 / 1600
    assert p.Y == pytest.approx(Y, abs=1e-4)
    L = 4 * (2 + 3 + 1 - 2)                                 # startup + yellow + all-red - yellow used
    assert p.lost_time_s == L == 16
    c0 = (1.5 * L + 5) / (1 - Y)
    assert p.webster_cycle_s == pytest.approx(c0, abs=0.1)
    g_through = (c0 - L) * (390 / 1800) / Y                 # displayed = effective here (l == yellow + all-red)
    assert p.greens[0] == pytest.approx(g_through, abs=0.1)
    assert p.greens[1] == 10.0                              # 7.6 s clamped up to min_green
    assert p.greens[0] == p.greens[2] and p.greens[1] == p.greens[3]
    assert p.cycle_s == pytest.approx(sum(p.greens) + 4 * 4, abs=0.2)
    assert any("Clamped" in n for n in p.notes)


def test_heavier_direction_gets_more_green():
    p = compute_webster_plan(cfg_with({"N": 800.0, "S": 800.0, "E": 300.0, "W": 300.0}))
    assert p.greens[0] > p.greens[2] and p.greens[1] > p.greens[3]
    assert p.critical_lanes[0] in ("N straight", "S straight")


def test_more_demand_means_longer_cycle_and_caps():
    low, mid, high = (compute_webster_plan(cfg_with(v)) for v in (300.0, 600.0, 900.0))
    assert low.webster_cycle_s < mid.webster_cycle_s < high.webster_cycle_s
    assert high.oversaturated and any("capacity" in n for n in high.notes)
    assert high.cycle_s <= 150.0 + 16 + 1e-6
    assert all(10.0 <= g <= 60.0 for g in high.greens)


def test_zero_demand_gives_min_greens():
    p = compute_webster_plan(cfg_with(0.0))
    assert p.greens == [10.0] * 4 and p.Y == 0.0


def test_green_limits_are_respected():
    p = compute_webster_plan(cfg_with(700.0, min_green=12, max_green=30, decision_interval=5))
    assert all(12.0 <= g <= 30.0 for g in p.greens)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        compute_webster_plan(cfg_with(500.0), sat_flow_through=0)
    with pytest.raises(ValueError):
        compute_webster_plan(cfg_with(5000.0))                 # SimulationConfig.validate() rejects it


def test_plan_serialisation_and_table():
    p = compute_webster_plan(cfg_with(500.0))
    d = p.to_dict()
    assert d["phase_names"][0] == "NS_THROUGH" and d["greens"] == p.greens and d["oversaturated"] is False
    rows = plan_table(p)
    assert len(rows) == 4 and rows[0]["green (s)"] == p.greens[0]
    assert "Webster plan" in p.summary()


# ------------------------------------------------------------------ controller
class Sig:
    def __init__(self, phase, elapsed):
        self.active_phase, self.elapsed_green = phase, elapsed


class Env:
    def __init__(self, phase, elapsed):
        self.signal = Sig(phase, elapsed)


def test_webster_controller_cycles_with_its_greens():
    c = WebsterController.from_config(cfg_with(500.0))
    assert c.name == "webster" and tuple(c.green_times) == tuple(c.plan.greens)
    g0 = c.green_times[0]
    assert c.select_phase(Env(0, g0 - 1)) == 0
    assert c.select_phase(Env(0, g0)) == 1
    assert c.select_phase(Env(3, c.green_times[3])) == 0
    assert c.plan_info()["cycle_s"] == c.plan.cycle_s


# ------------------------------------------------------------------ 3-way comparison tables
def make_result3() -> ComparisonResult:
    waits = {"fixed_time": (100.0, 100.0), "webster": (90.0, 70.0), "dqn": (80.0, 75.0)}
    rows = []
    for i, seed in enumerate((1, 2)):
        for ctrl in ("fixed_time", "webster", "dqn"):
            r = {"controller": ctrl, "seed": seed}
            r.update({m: 100.0 for m in METRICS})
            r.update({c: 10.0 for c in CONTEXT})
            r["avg_waiting_time_s"] = waits[ctrl][i]
            rows.append(r)
    ts = pd.DataFrame({"controller": ["fixed_time", "webster", "dqn"], "seed": [1, 1, 1], "time": [1.0] * 3,
                       "queue_total": [1, 2, 3]})
    plan = compute_webster_plan(SimulationConfig()).to_dict()
    return ComparisonResult(config=SimulationConfig().to_dict(), seeds=[1, 2], fixed_greens=[35, 10, 35, 10],
                            checkpoint={"checkpoint": "x.pt", "episodes_trained": 3, "trained_at": None},
                            summaries=pd.DataFrame(rows), timeseries=ts, webster_plan=plan)


def test_three_way_improvement_table():
    r = make_result3()
    assert r.controllers == ["fixed_time", "webster", "dqn"] and r.has_webster
    t = r.improvement_table()
    w = t.loc["Average waiting time (s)"]
    assert w["fixed_time"] == 100.0 and w["webster"] == 80.0 and w["dqn"] == pytest.approx(77.5)
    assert w["improvement_%"] == pytest.approx(22.5)
    assert w["improvement_vs_webster_%"] == pytest.approx(100 * (80 - 77.5) / 80)
    assert w["dqn_better_than_webster_in_seeds"] == "1/2"          # seed 1: 80 < 90 ; seed 2: 75 > 70
    assert w["webster_vs_fixed_%"] == pytest.approx(20.0)
    per = r.per_seed_improvement("webster", "dqn")
    assert per.loc[1, "avg_waiting_time_s"] == pytest.approx(100 * 10 / 90)
    assert per.loc[2, "avg_waiting_time_s"] < 0


def test_paper_style_table_and_dict():
    r = make_result3()
    p = r.paper_style_table()
    assert list(p.index) == ["DQN", "Webster", "Fixed-time"]
    assert p.loc["Webster", "Average waiting time (s)"] == 80.0
    d = r.to_dict()
    assert d["controllers"] == ["fixed_time", "webster", "dqn"] and d["webster_plan"]["greens"]


def test_report_roundtrip_with_webster(tmp_path):
    r = make_result3()
    md = build_markdown(r, "2026-01-01T00:00:00")
    assert "Fixed-time vs Webster vs DQN" in md and "Webster plan" in md and "VIA AI" in md
    save_report(r, tmp_path)
    data = load_latest(tmp_path)
    assert data["per_seed_webster"] is not None and data["paper_style"] is not None
    assert "improvement_vs_webster_%" in data["improvement"].columns
    assert data["report"]["webster_plan"]["cycle_s"] == r.webster_plan["cycle_s"]


def test_two_way_result_is_unchanged():
    r = make_result3()
    r.summaries = r.summaries[r.summaries.controller != "webster"].reset_index(drop=True)
    r.webster_plan = None
    t = r.improvement_table()
    assert "improvement_vs_webster_%" not in t.columns and not r.has_webster
    assert list(r.paper_style_table().index) == ["DQN", "Fixed-time"]
