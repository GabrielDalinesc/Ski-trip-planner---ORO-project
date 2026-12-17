from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import warnings

import pandas as pd
import pulp

warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"pulp(\..*)?")

from .data import BASE_NODE, CROWD_LEVELS, ResortData

TIER_WEIGHTS = (1.0, 0.7, 0.4)
TIER_CAPS = (2, 2, None)


@dataclass(frozen=True)
class Scenario:
    skill: str = "Intermediate"
    t_max: float = 360.0                 # minutes (6-hour session)
    crowd: str = "weekday"               # weekday | weekend
    closed_lifts: tuple[str, ...] = ()
    diminishing_returns: bool = True
    alpha: float = 0.25                  # lift transfer penalty
    tier_weights: tuple[float, ...] = TIER_WEIGHTS
    tier_caps: tuple = TIER_CAPS
    big_m: float | None = None           # None = tight valid bound per node (see _big_m)
    name: str = ""
    time_limit: float = 120.0            # CBC seconds
    gap_rel: float = 0.0
    connectivity: bool = True            # constraint (5); off only to demonstrate subtours

    def label(self) -> str:
        return self.name or f"{self.skill}-{self.crowd}-{int(self.t_max)}min"

    def with_(self, **kw) -> "Scenario":
        return replace(self, **kw)


@dataclass
class Solution:
    scenario: Scenario
    status: str
    objective: float
    lift_trips: dict[str, int]
    slope_runs: dict[str, int]
    slope_tiers: dict[tuple[str, int], int]
    visited: list[str]
    solve_seconds: float
    lifts: pd.DataFrame                  # lift table with t_wait / t_total for this scenario
    slopes: pd.DataFrame                 # slope table with e_s / t_s / value for this scenario
    n_variables: int = 0
    n_constraints: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return self.status in ("Optimal", "Feasible")


def scenario_tables(data: ResortData, sc: Scenario) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach scenario-dependent times and enjoyment to the lift and slope tables."""
    if sc.crowd not in CROWD_LEVELS:
        raise ValueError(f"crowd must be one of {list(CROWD_LEVELS)}")
    unknown = set(sc.closed_lifts) - set(data.lifts.index)
    if unknown:
        raise ValueError(f"unknown lifts in closure set: {sorted(unknown)}")

    lifts = data.lifts.copy()
    lifts["t_wait"] = lifts[CROWD_LEVELS[sc.crowd]]
    lifts["t_total"] = lifts["ride_min"] + lifts["t_wait"]
    lifts["closed"] = lifts.index.isin(sc.closed_lifts)

    slopes = data.slopes.copy()
    speed = data.speed_m_per_min(sc.skill)
    slopes["e"] = data.enjoyment_for(sc.skill)
    slopes["t"] = slopes["fixed_time_min"].where(slopes["fixed_time_min"].notna(),
                                                 slopes["length_m"] / speed)
    slopes["d_km"] = slopes["length_m"] / 1000.0
    slopes["value"] = slopes["e"] * slopes["d_km"]          # e_s * d_s, before tier weight
    return lifts, slopes


def _edges(lifts: pd.DataFrame, slopes: pd.DataFrame):
    """(kind, id, from, to, time) for every directed edge of the multigraph."""
    out = [("L", i, r.from_node, r.to_node, r.t_total) for i, r in lifts.iterrows()]
    out += [("S", i, r.from_node, r.to_node, r.t) for i, r in slopes.iterrows()]
    return out


def _big_m(nodes, edges, t_max: float, override: float | None) -> dict[str, float]:
    if override is not None:
        return {v: float(override) for v in nodes}
    m = {}
    for v in nodes:
        t_in = [e[4] for e in edges if e[3] == v]
        t_out = [e[4] for e in edges if e[2] == v]
        if not t_in or not t_out:
            m[v] = 0.0
        else:
            m[v] = float(math.floor(t_max / (min(t_in) + min(t_out))))
    return m


def build_model(data: ResortData, sc: Scenario):
    lifts, slopes = scenario_tables(data, sc)
    nodes = list(data.nodes.index)
    others = [v for v in nodes if v != BASE_NODE]
    edges = _edges(lifts, slopes)
    weights = sc.tier_weights if sc.diminishing_returns else tuple(1.0 for _ in sc.tier_weights)
    tiers = range(1, len(weights) + 1)

    prob = pulp.LpProblem("Kopaonik_ski_day", pulp.LpMaximize)

    # --- decision variables -------------------------------------------------------
    x = {}
    for l, r in lifts.iterrows():
        x[l] = pulp.LpVariable(f"x_{l}", lowBound=0, upBound=0 if r.closed else None,
                               cat="Integer")
    y = {}
    for s, r in slopes.iterrows():
        for k in tiers:
            cap = sc.tier_caps[k - 1] if sc.diminishing_returns else None
            if r.e <= 0:                                             # (3) safety
                cap = 0
            y[s, k] = pulp.LpVariable(f"y_{s}_{k}", lowBound=0, upBound=cap, cat="Integer")
    y_tot = {s: pulp.lpSum(y[s, k] for k in tiers) for s in slopes.index}
    z = {v: pulp.LpVariable(f"z_{v}", cat="Binary") for v in others}
    u = {(e[0], e[1]): pulp.LpVariable(f"u_{e[0]}_{e[1]}", lowBound=0) for e in edges}

    def f(e):
        return x[e[1]] if e[0] == "L" else y_tot[e[1]]

    # --- objective ----------------------------------------------------------------
    prob += (pulp.lpSum(weights[k - 1] * slopes.at[s, "value"] * y[s, k]
                        for s in slopes.index for k in tiers)
             - sc.alpha * pulp.lpSum(x.values())), "net_enjoyment"

    # (1) time budget
    prob += (pulp.lpSum(lifts.at[l, "t_total"] * x[l] for l in lifts.index)
             + pulp.lpSum(slopes.at[s, "t"] * y_tot[s] for s in slopes.index)
             <= sc.t_max), "time_budget"

    # (2) flow conservation at every node
    inc = {v: [e for e in edges if e[3] == v] for v in nodes}
    outg = {v: [e for e in edges if e[2] == v] for v in nodes}
    for v in nodes:
        prob += (pulp.lpSum(f(e) for e in inc[v]) == pulp.lpSum(f(e) for e in outg[v])), f"flow_{v}"

    # (5) base-connected subtour elimination (single-commodity flow)
    if not sc.connectivity:
        for v_ in others:
            prob += z[v_] == 0, f"no_conn_{v_}"
        return prob, {"x": x, "y": y, "z": z, "u": u, "tiers": list(tiers),
                      "lifts": lifts, "slopes": slopes}
    big_m = _big_m(nodes, edges, sc.t_max, sc.big_m)
    n_cap = len(nodes) - 1
    for v in others:
        inflow = pulp.lpSum(f(e) for e in inc[v])
        prob += inflow <= big_m[v] * z[v], f"activate_hi_{v}"
        prob += z[v] <= inflow, f"activate_lo_{v}"
        prob += (pulp.lpSum(u[e[0], e[1]] for e in inc[v])
                 - pulp.lpSum(u[e[0], e[1]] for e in outg[v]) == z[v]), f"demand_{v}"
    prob += (pulp.lpSum(u[e[0], e[1]] for e in outg[BASE_NODE])
             - pulp.lpSum(u[e[0], e[1]] for e in inc[BASE_NODE])
             == pulp.lpSum(z.values())), "supply_base"
    for e in edges:
        prob += u[e[0], e[1]] <= n_cap * f(e), f"couple_{e[0]}_{e[1]}"

    return prob, {"x": x, "y": y, "z": z, "u": u, "tiers": list(tiers),
                  "lifts": lifts, "slopes": slopes}


def solve(data: ResortData, sc: Scenario, msg: bool = False) -> Solution:
    prob, v = build_model(data, sc)
    solver = pulp.PULP_CBC_CMD(msg=msg, timeLimit=sc.time_limit, gapRel=sc.gap_rel)
    t0 = time.perf_counter()
    prob.solve(solver)
    elapsed = time.perf_counter() - t0
    status = pulp.LpStatus[prob.status]
    if prob.sol_status == pulp.LpSolutionIntegerFeasible:
        status = "Feasible"  # time limit hit with an incumbent; not proven optimal

    def ival(var):
        val = var.value()
        return int(round(val)) if val is not None else 0

    lift_trips = {l: ival(var) for l, var in v["x"].items()}
    tiers = {key: ival(var) for key, var in v["y"].items()}
    slope_runs = {s: sum(tiers[s, k] for k in v["tiers"]) for s in v["slopes"].index}
    visited = [BASE_NODE] + [n for n, var in v["z"].items() if ival(var) == 1]
    return Solution(
        scenario=sc, status=status, objective=float(pulp.value(prob.objective) or 0.0),
        lift_trips=lift_trips, slope_runs=slope_runs, slope_tiers=tiers, visited=visited,
        solve_seconds=elapsed, lifts=v["lifts"], slopes=v["slopes"],
        n_variables=len(prob.variables()), n_constraints=len(prob.constraints),
    )
