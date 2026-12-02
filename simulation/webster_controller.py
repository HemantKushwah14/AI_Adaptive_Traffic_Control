"""Webster's method: an OPTIMISED fixed-time signal plan computed from the traffic demand.

This is the classical baseline also used in the VIA AI paper (IEEE ICDMW 2024), where the
DQN is compared against "a program schedule generated using Webster's formula".

Method (Webster, 1958), applied to this project's 4-phase intersection
----------------------------------------------------------------------
1. Flow per lane (PCU/h). Each approach has one lane per movement (0 right, 1 straight, 2 left),
   so  q[approach, movement] = demand_vph[approach] * turn_prob[movement] * PCU factor,
   where the PCU factor converts the vehicle mix into passenger-car units.
2. Flow ratio of a lane:  y = q / s   (s = saturation flow of that lane, PCU/h).
   The critical flow ratio of a phase is the largest y among the lanes it serves:
       NS_THROUGH: N,S lanes 0,1   NS_LEFT: N,S lane 2   EW_THROUGH: E,W lanes 0,1   EW_LEFT: E,W lane 2
3. Y = sum of the four critical flow ratios (Y >= 1 means the intersection is over capacity).
4. Lost time per phase l = start-up loss + yellow + all-red - yellow used by drivers;
   total lost time L = 4 * l.
5. Optimal cycle:   C0 = (1.5 * L + 5) / (1 - Y)
6. Effective green split:  g_i = (C0 - L) * y_i / Y
   Displayed green  G_i = g_i + l - (yellow + all-red), clamped to [min_green, max_green].

The resulting plan is applied with the same FixedTimeController logic (cycle 0->1->2->3),
so the yellow / all-red safety transitions are identical for all controllers.
All parameters are explicit and printed with the plan, so the baseline is reproducible.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

from config.constants import APPROACHES, NUM_PHASES, PHASE_GREEN, PHASE_NAMES
from config.settings import SimulationConfig
from simulation.fixed_time_controller import FixedTimeController

# Saturation flow (PCU per hour of green, per lane). 1800 is the textbook value for a through
# lane; turning lanes discharge more slowly because of the turning radius.
SAT_FLOW_THROUGH_PCU = 1800.0
SAT_FLOW_TURN_PCU = 1600.0
# Passenger-car-unit factors (IRC:106-1990 style values for mixed Indian traffic).
PCU_FACTORS: Dict[str, float] = {"car": 1.0, "motorcycle": 0.5, "bus": 3.0, "truck": 3.0, "ambulance": 1.0}
STARTUP_LOST_S = 2.0          # start-up lost time per phase
YELLOW_USED_S = 2.0           # part of the yellow still used by drivers (end gain)
MAX_CYCLE_S = 150.0           # practical upper limit for a cycle
Y_CAP = 0.90                  # above this Webster's formula explodes; the plan is capped
MOVEMENT_OF_LANE = {0: "right", 1: "straight", 2: "left"}


@dataclass
class WebsterPlan:
    """Everything needed to understand and reproduce a Webster plan."""
    greens: List[float]                       # displayed green per phase (s), PHASE_NAMES order
    cycle_s: float                            # cycle actually used: sum(greens) + 4 * (yellow + all-red)
    webster_cycle_s: float                    # C0 from the formula (before limits)
    flow_ratios: List[float]                  # critical y per phase
    critical_lanes: List[str]                 # e.g. "N straight"
    Y: float
    lost_time_s: float                        # L
    lost_per_phase_s: float                   # l
    pcu_factor: float
    lane_flows_pcu: Dict[str, float]          # "N straight" -> PCU/h
    params: Dict[str, float]
    notes: List[str] = field(default_factory=list)

    @property
    def oversaturated(self) -> bool:
        return self.Y >= 1.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["phase_names"] = list(PHASE_NAMES)
        d["oversaturated"] = self.oversaturated
        return d

    def summary(self) -> str:
        g = " / ".join(f"{x:.0f}" for x in self.greens)
        return (f"Webster plan: greens {g} s (NS-through/NS-left/EW-through/EW-left), cycle {self.cycle_s:.0f} s "
                f"(formula C0 = {self.webster_cycle_s:.1f} s), Y = {self.Y:.3f}, L = {self.lost_time_s:.0f} s")


def pcu_factor(vehicle_mix: Dict[str, float]) -> float:
    """Average PCU of one vehicle for the configured mix."""
    total = sum(vehicle_mix.values())
    if total <= 0:
        return 1.0
    return sum(p * PCU_FACTORS.get(t, 1.0) for t, p in vehicle_mix.items()) / total


def compute_webster_plan(cfg: SimulationConfig,
                         sat_flow_through: float = SAT_FLOW_THROUGH_PCU,
                         sat_flow_turn: float = SAT_FLOW_TURN_PCU,
                         startup_lost_s: float = STARTUP_LOST_S,
                         yellow_used_s: float = YELLOW_USED_S,
                         max_cycle_s: float = MAX_CYCLE_S,
                         use_pcu: bool = True) -> WebsterPlan:
    """Compute the Webster plan for the demand, turn ratios and timings in `cfg`."""
    cfg.validate()
    if sat_flow_through <= 0 or sat_flow_turn <= 0:
        raise ValueError("saturation flows must be > 0")
    notes: List[str] = []
    pcu = pcu_factor(cfg.vehicle_mix) if use_pcu else 1.0

    lane_flows: Dict[str, float] = {}
    lane_y: Dict[str, float] = {}
    for a in APPROACHES:
        for lane, mv in MOVEMENT_OF_LANE.items():
            q = float(cfg.demand_vph[a]) * float(cfg.turn_probs[mv]) * pcu
            s = sat_flow_through if mv == "straight" else sat_flow_turn
            key = f"{a} {mv}"
            lane_flows[key] = q
            lane_y[key] = q / s

    ratios: List[float] = []
    critical: List[str] = []
    for ph in range(NUM_PHASES):
        lanes = [f"{a} {MOVEMENT_OF_LANE[i]}" for a, idx in PHASE_GREEN[ph].items() for i in idx]
        crit = max(lanes, key=lambda k: lane_y[k])
        critical.append(crit)
        ratios.append(lane_y[crit])
    Y = sum(ratios)

    inter = float(cfg.yellow_time + cfg.all_red_time)
    lost_per_phase = max(0.0, startup_lost_s + inter - yellow_used_s)
    L = NUM_PHASES * lost_per_phase

    if Y <= 1e-9:
        notes.append("No demand: every phase gets the minimum green.")
        greens = [float(cfg.min_green)] * NUM_PHASES
        c0 = float("nan")
    else:
        y_eff = Y
        if Y >= Y_CAP:
            y_eff = Y_CAP
            notes.append(f"Y = {Y:.2f} >= {Y_CAP}: demand is at/over capacity, Webster's cycle is capped "
                         f"(Y treated as {Y_CAP}). Expect growing queues for any fixed plan.")
        c0 = (1.5 * L + 5.0) / (1.0 - y_eff)
        c_use = c0
        if c_use > max_cycle_s:
            notes.append(f"Formula cycle {c0:.0f} s exceeds the practical maximum; limited to {max_cycle_s:.0f} s.")
            c_use = max_cycle_s
        eff_total = max(c_use - L, 0.0)
        greens = []
        for y in ratios:
            g_eff = eff_total * y / Y
            greens.append(g_eff + lost_per_phase - inter)

    clamped = []
    for i, g in enumerate(greens):
        g2 = min(max(g, float(cfg.min_green)), float(cfg.max_green))
        if abs(g2 - g) > 0.05:
            clamped.append(f"{PHASE_NAMES[i]} {g:.1f}->{g2:.0f} s")
        greens[i] = round(g2, 1)
    if clamped:
        notes.append("Clamped to the min/max green limits: " + ", ".join(clamped) + ".")
    greens = [max(g, 3.0) for g in greens]           # FixedTimeController requires >= 3 s
    cycle = sum(greens) + NUM_PHASES * inter

    return WebsterPlan(
        greens=greens, cycle_s=round(cycle, 1), webster_cycle_s=round(c0, 1) if c0 == c0 else float("nan"),
        flow_ratios=[round(r, 4) for r in ratios], critical_lanes=critical, Y=round(Y, 4),
        lost_time_s=round(L, 1), lost_per_phase_s=round(lost_per_phase, 1), pcu_factor=round(pcu, 3),
        lane_flows_pcu={k: round(v, 1) for k, v in lane_flows.items()},
        params={"sat_flow_through_pcu": sat_flow_through, "sat_flow_turn_pcu": sat_flow_turn,
                "startup_lost_s": startup_lost_s, "yellow_used_s": yellow_used_s,
                "yellow_s": float(cfg.yellow_time), "all_red_s": float(cfg.all_red_time),
                "min_green_s": float(cfg.min_green), "max_green_s": float(cfg.max_green),
                "max_cycle_s": max_cycle_s, "y_cap": Y_CAP, "use_pcu": bool(use_pcu)},
        notes=notes)


class WebsterController(FixedTimeController):
    """Fixed-time control with green times from Webster's method (an optimised fixed plan)."""
    name = "webster"

    def __init__(self, plan: WebsterPlan) -> None:
        super().__init__(plan.greens)
        self.plan = plan

    @classmethod
    def from_config(cls, cfg: SimulationConfig, **kwargs) -> "WebsterController":
        return cls(compute_webster_plan(cfg, **kwargs))

    def plan_info(self) -> dict:
        return self.plan.to_dict()


def plan_table(plan: WebsterPlan) -> List[dict]:
    """Rows for display: one per phase."""
    return [{"phase": PHASE_NAMES[i], "critical lane": plan.critical_lanes[i],
             "flow ratio y": plan.flow_ratios[i], "green (s)": plan.greens[i]} for i in range(NUM_PHASES)]


def greens_text(greens: Sequence[float]) -> str:
    return " / ".join(f"{g:.0f}" for g in greens)


if __name__ == "__main__":  # quick look:  python -m simulation.webster_controller
    import argparse

    ap = argparse.ArgumentParser(description="Print the Webster plan for a demand scenario.")
    ap.add_argument("--demand", type=float, default=500.0)
    for a in APPROACHES:
        ap.add_argument(f"--demand-{a.lower()}", type=float, default=None)
    ap.add_argument("--min-green", type=int, default=10)
    ap.add_argument("--max-green", type=int, default=60)
    args = ap.parse_args()
    c = SimulationConfig.with_uniform_demand(args.demand, min_green=args.min_green, max_green=args.max_green)
    for a in APPROACHES:
        v: Optional[float] = getattr(args, f"demand_{a.lower()}")
        if v is not None:
            c.demand_vph[a] = v
    p = compute_webster_plan(c)
    print(p.summary())
    for row in plan_table(p):
        print(f"  {row['phase']:<11} critical lane {row['critical lane']:<11} y={row['flow ratio y']:.3f}  "
              f"green {row['green (s)']:.1f} s")
    print(f"  PCU factor {p.pcu_factor} | lost time per phase {p.lost_per_phase_s} s")
    for n in p.notes:
        print("  NOTE:", n)
