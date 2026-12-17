import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

from kopaonik.data import SKILLS, load_data
from kopaonik.itinerary import audit, build_itinerary, metrics
from kopaonik.model import Scenario, solve

SKILL_MENU = [
    ("Beginner", "nursery and blue slopes only"),
    ("Intermediate", "mostly blue slopes"),
    ("Advanced", "mostly red slopes"),
    ("Expert", "mostly black slopes"),
]
DAY_MENU = [
    ("weekday", "short queues"),
    ("weekend", "long queues"),
]


def ask(question: str, menu: list[tuple[str, str]]) -> str:
    print(question)
    for i, (name, hint) in enumerate(menu, 1):
        print(f"  {i}. {name.capitalize():<13} ({hint})")
    while True:
        answer = input(f"Your choice (1-{len(menu)}): ").strip().lower()
        for i, (name, _) in enumerate(menu, 1):
            if answer in (str(i), name.lower()):
                print()
                return name
        print(f"  Please type a number from 1 to {len(menu)}, or the name of an option.")


def ask_user() -> tuple[str, str]:
    print("\n=== Kopaonik ski-day planner ===\n")
    try:
        skill = ask("What is your skill level?", SKILL_MENU)
        crowd = ask("Are you planning your day for a weekday or a weekend?", DAY_MENU)
    except (EOFError, KeyboardInterrupt):
        raise SystemExit("\nCancelled.")
    print(f"Finding the best plan for: {skill}, {crowd} ...\n")
    return skill, crowd


def print_summary(sol, itin: pd.DataFrame) -> None:
    """Overall statistics of the day, printed after the itinerary."""
    m, sc = metrics(sol), sol.scenario

    def line(label, value):
        print(f"  {label:<28}{value}")

    def share(minutes):
        return f"{minutes:6.1f} min  ({minutes / m['total_min']:.0%})"

    print("\n" + "=" * 60)
    print(f"  SUMMARY OF THE DAY: {sc.skill}, {sc.crowd}")
    print("=" * 60)
    if itin.empty:
        print("  There is not enough time for any run.")
        return

    runs = pd.Series(sol.slope_runs)
    km = (runs * sol.slopes["d_km"]).groupby(sol.slopes["category"]).sum()
    print("\nRuns")
    line("Total runs", m["runs"])
    for cat in ("Nursery", "Blue", "Red", "Black"):
        line(f"  {cat}", f"{m['runs_' + cat.lower()]:<4} ({km.get(cat, 0):.1f} km)")
    roads = int(runs[sol.slopes["category"] == "SkiRoad"].sum())
    if roads:
        line("Connecting ski roads", f"{roads:<4} ({km['SkiRoad']:.1f} km)")
    line("Different slopes skied", m["distinct_slopes"])
    top = runs.idxmax()
    line("Most repeated slope", f"{top} {sol.slopes.at[top, 'name']} ({runs[top]}x)")
    line("Distance skied", f"{m['ski_km']:.1f} km")

    trips = pd.Series(sol.lift_trips)
    print("\nLifts")
    line("Total lift rides", m["lift_rides"])
    line("Different lifts used", int((trips > 0).sum()))
    line("Total height climbed", f"{m['vertical_m']:,} m")

    print("\nTime")
    line("Start - end", f"{itin.iloc[0]['start']} - {itin.iloc[-1]['end']}")
    line("Skiing", share(m["ski_min"]))
    line("Riding lifts", share(m["lift_ride_min"]))
    line("Waiting in queues", share(m["queue_min"]))
    line("Total", f"{m['total_min']:6.1f} of {sc.t_max:g} min available")

    print("\nEnjoyment")
    line("Points from runs", f"{m['gross_enjoyment']:7.2f}")
    line("Cost of lift rides", f"{-sc.alpha * m['lift_rides']:7.2f}")
    line("Final enjoyment score", f"{sol.objective:7.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skill", choices=SKILLS, help="skip the questions (default: Intermediate)")
    ap.add_argument("--budget", type=float, default=360.0, help="T_max in minutes")
    ap.add_argument("--crowd", choices=["weekday", "weekend"],
                    help="skip the questions (default: weekday)")
    ap.add_argument("--close", nargs="*", default=[], metavar="LIFT", help="lift ids to close")
    ap.add_argument("--alpha", type=float, default=0.25, help="lift transfer penalty")
    ap.add_argument("--no-diminishing", action="store_true")
    ap.add_argument("--start", default="09:00", help="clock time of the first lift")
    ap.add_argument("--map", metavar="PNG", help="save a route map to this file")
    ap.add_argument("--csv", metavar="CSV", help="save the itinerary to this file")
    a = ap.parse_args()
    if a.skill is None and a.crowd is None:
        a.skill, a.crowd = ask_user()
    a.skill = a.skill or "Intermediate"
    a.crowd = a.crowd or "weekday"

    data = load_data()
    sc = Scenario(skill=a.skill, t_max=a.budget, crowd=a.crowd, closed_lifts=tuple(a.close),
                  alpha=a.alpha, diminishing_returns=not a.no_diminishing)
    sol = solve(data, sc)
    print(f"Status: {sol.status}   objective: {sol.objective:.3f}   "
          f"({sol.n_variables} variables, {sol.n_constraints} constraints, {sol.solve_seconds:.2f}s)")
    if not sol.feasible:
        raise SystemExit(1)
    problems = audit(sol, data)
    print("Audit:", "all constraints satisfied" if not problems else problems)
    print()
    itin = build_itinerary(sol, data, start=a.start)
    with pd.option_context("display.max_rows", None, "display.width", 160):
        print(itin.drop(columns=["kind"]).to_string(index=False))
    print_summary(sol, itin)
    if a.csv:
        itin.to_csv(a.csv, index=False)
    if a.map:
        from kopaonik.viz import plot_route
        plot_route(data, sol, a.map)
        print(f"\nRoute map saved to {a.map}")
