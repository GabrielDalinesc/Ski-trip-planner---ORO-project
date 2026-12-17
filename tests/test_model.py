"""Model correctness tests:  py -3 -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from kopaonik.data import SKILLS, check_integrity, load_data  # noqa: E402
from kopaonik.experiments import WIND_CLOSURE  # noqa: E402
from kopaonik.itinerary import audit, build_itinerary, metrics  # noqa: E402
from kopaonik.model import Scenario, solve  # noqa: E402

DATA = load_data()


class DataTests(unittest.TestCase):
    def test_counts(self):
        self.assertEqual((DATA.nodes.kind == "hub").sum(), 10)
        self.assertEqual(len(DATA.lifts), 22)

    def test_downhill_cycle_rejected(self):
        bad = DATA.slopes.copy()
        bad.loc["X"] = bad.loc["8"]
        bad.loc["X", ["from_node", "to_node"]] = ["N3", "N7"]   # N3->N7 + slope 8 N7->N3
        d = type(DATA)(DATA.nodes, DATA.lifts, bad, DATA.enjoyment, DATA.speeds_kmh)
        with self.assertRaises(ValueError):
            check_integrity(d)


class ModelTests(unittest.TestCase):
    def check(self, sc):
        sol = solve(DATA, sc)
        self.assertEqual(sol.status, "Optimal")
        self.assertEqual(audit(sol, DATA), [])
        return sol

    def test_all_skills_valid(self):
        for s in SKILLS:
            with self.subTest(skill=s):
                sol = self.check(Scenario(skill=s))
                itin = build_itinerary(sol, DATA)
                self.assertEqual(itin.iloc[0]["from"], "N1")
                self.assertEqual(itin.iloc[-1]["to"], "N1")
                total = itin.wait_min.sum() + itin.move_min.sum()
                self.assertLessEqual(total, 360 + 1e-6)
                # itinerary enjoyment equals the MILP objective
                self.assertAlmostEqual(itin.enjoyment.sum(), sol.objective, places=2)

    def test_beginner_safety(self):
        m = metrics(self.check(Scenario(skill="Beginner")))
        self.assertEqual(m["runs_red"] + m["runs_black"], 0)

    def test_closure(self):
        sol = self.check(Scenario(skill="Expert", closed_lifts=WIND_CLOSURE))
        self.assertTrue(all(sol.lift_trips[l] == 0 for l in WIND_CLOSURE))

    def test_closure_never_helps(self):
        for s in SKILLS:
            base = solve(DATA, Scenario(skill=s)).objective
            closed = solve(DATA, Scenario(skill=s, closed_lifts=WIND_CLOSURE)).objective
            self.assertLessEqual(closed, base + 1e-6)

    def test_more_time_never_hurts(self):
        objs = [solve(DATA, Scenario(skill="Advanced", t_max=t)).objective for t in (120, 240, 360)]
        self.assertEqual(objs, sorted(objs))

    def test_tiny_budget_stays_home(self):
        sol = self.check(Scenario(skill="Expert", t_max=1))
        self.assertEqual(sum(sol.lift_trips.values()), 0)

    def test_subtour_elimination_matters(self):
        """Without constraint (5), flow conservation alone admits loops that never touch the
        base (e.g. lapping Gobelja without getting there); with it, every route starts at N1."""
        relaxed = solve(DATA, Scenario(skill="Expert", t_max=60, connectivity=False))
        problems = audit(relaxed, DATA)
        self.assertTrue(any("not connected to base" in p for p in problems), problems)
        strict = self.check(Scenario(skill="Expert", t_max=60))
        self.assertLess(strict.objective, relaxed.objective)

if __name__ == "__main__":
    unittest.main()
