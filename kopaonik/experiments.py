from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import viz
from .data import SKILLS, ResortData
from .itinerary import audit, build_itinerary, metrics
from .model import Scenario, Solution, solve

WIND_CLOSURE = ("4", "19", "15")  
ARTERIAL = ("4", "7")


class Runner:

    def __init__(self, data: ResortData, out: Path, maps: bool = True, verbose: bool = True):
        self.data, self.out, self.maps, self.verbose = data, Path(out), maps, verbose
        for sub in ("tables", "figures", "itineraries", "routes"):
            (self.out / sub).mkdir(parents=True, exist_ok=True)
        self.solutions: dict[str, Solution] = {}

    def run(self, sc: Scenario, experiment: str, map_: bool = False) -> dict:
        sol = solve(self.data, sc)
        problems = audit(sol, self.data)
        if problems:
            raise RuntimeError(f"{sc.label()}: solution failed audit: {problems}")
        self.solutions[sc.label()] = sol
        row = {"experiment": experiment, **metrics(sol),
               "closed_lifts": " ".join(sc.closed_lifts),
               "diminishing_returns": sc.diminishing_returns,
               "arterial_rides_4_7": sum(sol.lift_trips[l] for l in ARTERIAL)}
        itin = build_itinerary(sol, self.data)
        itin.to_csv(self.out / "itineraries" / f"{sc.label()}.csv", index=False)
        if map_ and self.maps:
            viz.plot_route(self.data, sol, self.out / "routes" / f"{sc.label()}.png",
                           subtitle=f"{row['runs']} runs, {row['lift_rides']} lift rides, "
                                    f"{row['ski_km']} km skied, {row['vertical_m']} m vertical, "
                                    f"{row['queue_min']} min queuing")
        if self.verbose:
            print(f"  {sc.label():<42} {sol.status:<8} obj={sol.objective:7.2f}  "
                  f"runs={row['runs']:3d}  lifts={row['lift_rides']:3d}  {sol.solve_seconds:5.2f}s")
        return row


def exp1_skill_profiles(r: Runner) -> pd.DataFrame:
    rows = [r.run(Scenario(skill=s, name=f"E1-{s}"), "E1 skill profiles", map_=True) for s in SKILLS]
    return pd.DataFrame(rows)


def exp2_crowds(r: Runner) -> pd.DataFrame:
    rows = []
    for s in SKILLS:
        for crowd in ("weekday", "weekend"):
            rows.append(r.run(Scenario(skill=s, crowd=crowd, name=f"E2-{s}-{crowd}"),
                              "E2 crowd sensitivity", map_=crowd == "weekend"))
    return pd.DataFrame(rows)


def exp3_closure(r: Runner) -> pd.DataFrame:
    rows = []
    for s in SKILLS:
        for closed, tag in (((), "open"), (WIND_CLOSURE, "wind")):
            rows.append(r.run(Scenario(skill=s, closed_lifts=closed, name=f"E3-{s}-{tag}"),
                              "E3 wind closure", map_=bool(closed)))
    df = pd.DataFrame(rows)
    df["weather"] = df["closed_lifts"].map(lambda c: "wind" if c else "open")
    return df


def exp4_diminishing(r: Runner) -> pd.DataFrame:
    rows = []
    for s in SKILLS:
        for dr in (True, False):
            tag = "DR" if dr else "noDR"
            rows.append(r.run(Scenario(skill=s, diminishing_returns=dr, name=f"E4-{s}-{tag}"),
                              "E4 diminishing returns", map_=not dr))
    df = pd.DataFrame(rows)
    df["dr"] = df["diminishing_returns"].map({True: "with", False: "without"})
    return df


def exp5_budget(r: Runner, budgets=(120, 180, 240, 300, 360)) -> pd.DataFrame:
    rows = [r.run(Scenario(skill=s, t_max=t, name=f"E5-{s}-{t}"), "E5 time budget")
            for s in SKILLS for t in budgets]
    return pd.DataFrame(rows)


def run_all(data: ResortData, out: Path, maps: bool = True) -> dict[str, pd.DataFrame]:
    r = Runner(data, out, maps)
    res = {}
    for key, fn in (("E1", exp1_skill_profiles), ("E2", exp2_crowds), ("E3", exp3_closure),
                    ("E4", exp4_diminishing), ("E5", exp5_budget)):
        print(f"{key} ...")
        res[key] = fn(r)
        res[key].to_csv(r.out / "tables" / f"{key}.csv", index=False)
    pd.concat(res.values()).to_csv(r.out / "tables" / "all_runs.csv", index=False)

    fig = r.out / "figures"
    viz.draw_network(data, title="Kopaonik resort network (lifts and slopes)")
    viz.plt.gcf().savefig(fig / "resort_network.png")
    viz.plt.close("all")
    viz.single_series_chart(res["E1"], [("objective", "Net enjoyment", "{:.1f}"),
                                         ("runs", "Runs", "{:.0f}"),
                                         ("vertical_m", "Vertical (m)", "{:.0f}"),
                                         ("distinct_slopes", "Distinct slopes", "{:.0f}")],
                            "E1: skill profiles, 360 min weekday session", fig / "E1_skills.png")
    viz.comparison_chart(res["E2"], "crowd", ["weekday", "weekend"], ["Weekday", "Weekend / peak"],
                         [("objective", "Net enjoyment", "{:.1f}"),
                          ("queue_min", "Minutes queuing", "{:.0f}"),
                          ("arterial_rides_4_7", "Rides on lifts 4 + 7", "{:.0f}")],
                         "E2: crowd congestion and queue sensitivity", fig / "E2_crowds.png")
    viz.comparison_chart(res["E3"], "weather", ["open", "wind"], ["All lifts open", "Lifts 4, 15, 19 closed"],
                         [("objective", "Net enjoyment", "{:.1f}"),
                          ("vertical_m", "Vertical (m)", "{:.0f}"),
                          ("hubs_visited", "Hubs visited", "{:.0f}")],
                         "E3: high-wind lift closures", fig / "E3_closure.png")
    viz.comparison_chart(res["E4"], "dr", ["with", "without"],
                         ["With diminishing returns", "Without"],
                         [("distinct_slopes", "Distinct slopes", "{:.0f}"),
                          ("max_repeats_one_slope", "Most repeats of one slope", "{:.0f}"),
                          ("slope_concentration_hhi", "Run concentration (HHI)", "{:.2f}")],
                         "E4: effect of diminishing returns", fig / "E4_diminishing.png")
    viz.budget_chart(res["E5"], fig / "E5_budget.png")
    return res
