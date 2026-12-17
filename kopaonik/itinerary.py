from __future__ import annotations

from datetime import datetime, timedelta

import networkx as nx
import pandas as pd

from .data import BASE_NODE, ResortData
from .model import Solution

CENTRAL_LIFTS = ("1", "2", "3", "4", "5", "7", "22")  


def used_multigraph(sol: Solution) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    g.add_node(BASE_NODE)
    for l, n in sol.lift_trips.items():
        r = sol.lifts.loc[l]
        for _ in range(n):
            g.add_edge(r.from_node, r.to_node, kind="L", id=l)
    for s, n in sol.slope_runs.items():
        r = sol.slopes.loc[s]
        for _ in range(n):
            g.add_edge(r.from_node, r.to_node, kind="S", id=s)
    return g


def build_itinerary(sol: Solution, data: ResortData, start: str = "09:00") -> pd.DataFrame:
    g = used_multigraph(sol)
    cols = ["step", "start", "end", "kind", "id", "name", "from", "to", "category",
            "wait_min", "move_min", "enjoyment"]
    if g.number_of_edges() == 0:
        return pd.DataFrame(columns=cols)
    weights = sol.scenario.tier_weights if sol.scenario.diminishing_returns else (1.0,) * 3
    caps = [c for c in sol.scenario.tier_caps if c is not None] if sol.scenario.diminishing_returns else []
    clock = datetime.strptime(start, "%H:%M")
    seen: dict[str, int] = {}
    rows = []
    for i, (u, v, key) in enumerate(nx.eulerian_circuit(g, source=BASE_NODE, keys=True), 1):
        e = g.edges[u, v, key]
        if e["kind"] == "L":
            r = sol.lifts.loc[e["id"]]
            wait, move, enjoy, cat = float(r.t_wait), float(r.ride_min), -sol.scenario.alpha, "Lift"
        else:
            r = sol.slopes.loc[e["id"]]
            seen[e["id"]] = seen.get(e["id"], 0) + 1
            n = seen[e["id"]]
            tier, bound = len(weights) - 1, 0
            for k, cap in enumerate(caps):          # run n falls in tier k if n <= cumulative cap
                bound += cap
                if n <= bound:
                    tier = k
                    break
            wait, move, cat = 0.0, float(r.t), r.category
            enjoy = weights[tier] * float(r.value)
        t0 = clock
        clock += timedelta(minutes=wait + move)
        rows.append([i, t0.strftime("%H:%M"), clock.strftime("%H:%M"), e["kind"], e["id"], r["name"],
                     u, v, cat, round(wait, 2), round(move, 2), round(enjoy, 3)])
    return pd.DataFrame(rows, columns=cols)


def metrics(sol: Solution) -> dict:
    lifts, slopes = sol.lifts, sol.slopes
    x = pd.Series(sol.lift_trips, dtype=float)
    y = pd.Series(sol.slope_runs, dtype=float)
    ride = float((x * lifts["ride_min"]).sum())
    wait = float((x * lifts["t_wait"]).sum())
    ski = float((y * slopes["t"]).sum())
    tier_w = sol.scenario.tier_weights if sol.scenario.diminishing_returns else (1.0,) * 3
    gross = sum(tier_w[k - 1] * slopes.at[s, "value"] * n for (s, k), n in sol.slope_tiers.items())
    runs = int(y[slopes["category"] != "SkiRoad"].sum())
    cat_runs = y.groupby(slopes["category"]).sum()
    share = y / y.sum() if y.sum() else y
    central = float(x[list(CENTRAL_LIFTS)].sum())
    hubs = [v for v in sol.visited if "_" not in v]
    return {
        "scenario": sol.scenario.label(),
        "skill": sol.scenario.skill,
        "crowd": sol.scenario.crowd,
        "t_max": sol.scenario.t_max,
        "status": sol.status,
        "objective": round(sol.objective, 2),
        "gross_enjoyment": round(gross, 3),
        "lift_rides": int(x.sum()),
        "runs": runs,
        "distinct_slopes": int((y[slopes["category"] != "SkiRoad"] > 0).sum()),
        "max_repeats_one_slope": int(y.max()) if len(y) else 0,
        "slope_concentration_hhi": round(float((share ** 2).sum()), 3),
        "ski_km": round(float((y * slopes["d_km"]).sum()), 2),
        "vertical_m": int((x * lifts["elev_gain_m"]).sum()),
        "ski_min": round(ski, 1),
        "lift_ride_min": round(ride, 1),
        "queue_min": round(wait, 1),
        "total_min": round(ski + ride + wait, 1),
        "central_lift_rides": int(central),
        "central_lift_share": round(central / x.sum(), 3) if x.sum() else 0.0,
        "hubs_visited": len(hubs),
        "hubs": " ".join(hubs),
        **{f"runs_{c.lower()}": int(cat_runs.get(c, 0)) for c in ("Nursery", "Blue", "Red", "Black")},
        "solve_s": round(sol.solve_seconds, 2),
    }


def audit(sol: Solution, data: ResortData, tol: float = 1e-6) -> list[str]:
    problems = []
    lifts, slopes = sol.lifts, sol.slopes
    if not sol.feasible:
        return [f"solver status {sol.status}"]
    total = sum(lifts.at[l, "t_total"] * n for l, n in sol.lift_trips.items()) + \
        sum(slopes.at[s, "t"] * n for s, n in sol.slope_runs.items())
    if total > sol.scenario.t_max + tol:
        problems.append(f"time budget exceeded: {total:.2f} > {sol.scenario.t_max}")
    g = used_multigraph(sol)
    for v in g.nodes:
        if g.in_degree(v) != g.out_degree(v):
            problems.append(f"flow imbalance at {v}: in {g.in_degree(v)} out {g.out_degree(v)}")
    for s, n in sol.slope_runs.items():
        if n and slopes.at[s, "e"] <= 0:
            problems.append(f"unsafe slope {s} ({slopes.at[s, 'category']}) used {n}x")
    for l in sol.scenario.closed_lifts:
        if sol.lift_trips.get(l, 0):
            problems.append(f"closed lift {l} used")
    if g.number_of_edges():
        reach = nx.descendants(g, BASE_NODE) | {BASE_NODE}
        stranded = [v for v in g.nodes if g.degree(v) and v not in reach]
        if stranded:
            problems.append(f"subtour not connected to base: {stranded}")
        if not nx.is_eulerian(nx.MultiDiGraph(g.subgraph([v for v in g.nodes if g.degree(v)]))):
            problems.append("used edges do not form a closed walk")
    if sol.scenario.diminishing_returns:
        for (s, k), n in sol.slope_tiers.items():
            cap = sol.scenario.tier_caps[k - 1]
            if cap is not None and n > cap:
                problems.append(f"tier cap broken on {s} tier {k}: {n}")
    return problems
