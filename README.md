# Ski-Day Itinerary Optimization at Kopaonik: a MILP approach

This project optimizes a full ski day at Kopaonik as a mixed-integer linear program in PuLP, solved with CBC. It chooses how many times to ride each lift and ski each slope to maximize length-weighted, skill-matched enjoyment within a time budget. The result is one closed, connected tour that starts and ends at Dolina Sportova (N1). A Hierholzer pass then turns the chosen counts into a timed itinerary.

## Quick start

```powershell
py -3 -m pip install -r requirements.txt        # pulp, pandas, networkx, matplotlib

py -3 solve.py                                                    # asks for skill level and weekday/weekend
py -3 solve.py --skill Advanced                                   # one scenario, printed itinerary
py -3 solve.py --skill Expert --crowd weekend --budget 300 --map route.png --csv route.csv
py -3 solve.py --skill Intermediate --close 4 19 15               # wind closures
py -3 solve.py --skill Beginner --no-diminishing

py -3 run_experiments.py                       # all scenarios, writes results/ and results/REPORT.md
py -3 -m unittest discover -s tests -v         # model correctness tests
```

The full experiment run solves 48 MILPs in about 30 seconds.

## Project layout

```
data/
  nodes.csv             10 hub nodes + 6 virtual lift-top nodes (elevation, plot x)
  lifts.csv             22 lifts: ride time, elevation gain, capacity, weekday/weekend queue
  slopes.csv            49 slopes + 3 ski roads, length, official rating, model category
  enjoyment_matrix.csv  skill × category enjoyment scores e_s
  skill_profiles.csv    descent speed per skill level
kopaonik/
  data.py               loading + integrity checks (unknown nodes, self-loops, downhill cycles)
  model.py              Scenario, MILP construction, CBC solve
  itinerary.py          Euler-circuit itinerary, metrics, independent constraint audit
  experiments.py        experiments E1-E5
  viz.py                resort map, route overlays, comparison charts
  report.py             results/REPORT.md generator
solve.py                CLI for a single scenario
run_experiments.py      CLI for the full study
tests/test_model.py     unit tests
results/                generated: REPORT.md, tables/, figures/, routes/, itineraries/
```

## Formulation (as implemented)

**Sets.** V = nodes, v0 = N1, L = lifts, S = slopes ∪ ski roads, K = {1,2,3} tiers.

**Parameters.**
- t_l = ride + queue (crowd scenario).
- t_s = d_s / speed(skill). Ski roads use a fixed 2–4 min.
- e_s comes from the enjoyment matrix. Ski roads score 0.5.
- w = (1.0, 0.7, 0.4), α = 0.25, T_max = 360 min (6-hour session, the upper end of the spec's 4–6 h window; change it with `--budget`).

**Variables.**
- x_l ∈ ℤ≥0: rides on lift l.
- y_{s,k} ∈ ℤ≥0: descents of slope s in tier k, with y_s = Σ_k y_{s,k}.
- z_v ∈ {0,1}: node v is visited.
- u_e ≥ 0: commodity flow on edge e.

```
max  Σ_s Σ_k w_k·e_s·d_s·y_{s,k} − α·Σ_l x_l
s.t. Σ_l t_l x_l + Σ_s t_s y_s ≤ T_max                                (1) time budget
     Σ_{e∈δ⁻(v)} f_e = Σ_{e∈δ⁺(v)} f_e                ∀v              (2) flow conservation
     y_{s,k} = 0                                      ∀s: e_s = 0     (3) safety
     y_{s,1} ≤ 2,  y_{s,2} ≤ 2                        ∀s              (4) diminishing returns
     Σ_{δ⁻(v)} f_e ≤ M_v z_v,  z_v ≤ Σ_{δ⁻(v)} f_e    ∀v ≠ v0         (5) hub activation
     Σ_{δ⁺(v0)} u_e − Σ_{δ⁻(v0)} u_e = Σ_{v≠v0} z_v                       commodity supply
     Σ_{δ⁻(v)} u_e − Σ_{δ⁺(v)} u_e = z_v              ∀v ≠ v0             commodity demand
     u_e ≤ (|V|−1)·f_e                                ∀e                  capacity coupling
```

No extra binaries are needed to fill the tiers in order. The weights w_k decrease, so a maximizing solver always fills tier 1 before tier 2, and tier 2 before tier 3.

Constraints (2) and (5) together guarantee that the used edges form a connected Eulerian multigraph that contains N1. `itinerary.build_itinerary` therefore always finds a closed walk from the base. The resulting timeline adds up to the same enjoyment as the MILP objective, and a unit test checks this.

## Modelling decisions and data corrections

Some parts of the specification could not be implemented literally without producing wrong optimal solutions. Each change below is checked in code.

1. **Virtual lift-top nodes for loop lifts.** The spec lists lifts 2, 22, 24, 11, 12 and 13 and their slopes as self-loops (for example N9→N9). A self-loop always satisfies flow conservation on its own, so the model could ski Gobelja forever without riding the Gobelja lift. Each loop lift now ends at its own virtual top node (`N9_GO`, `N1_MJ`, …), and its slopes start there. The loader rejects self-loops.
2. **Lift and slope 9/9a direction.** The spec has lift 9 going N7→N9 (1,920 m → 1,778 m, yet "+187 m gain") and slope 9 going N9→N7. Together with slope 10 (N7→N9), that makes a downhill-only cycle, and the first solves exploited it: dozens of free laps. Lift 9/9a now runs N9→N7 and slope 9/9a runs N7→N9, which matches the Marine vode geography.
3. **Ski road N3→N7 disabled.** Combined with slopes 8/8a (N7→N3), it forms another loop that needs no lift. The spec says this road leads to "the base of Mali Karaman", which in the model is N3 itself. The road stays in `slopes.csv` with `active = 0` and a note explaining why.
4. **Gravity check.** `data.check_integrity` rejects any directed cycle made only of slopes, so data errors like 2 and 3 cannot come back.
5. **Big-M.** The spec's M = 50 is not a valid bound. A Mašinac lap (queue, lift, run) takes 3.0–3.9 min depending on skill, so 92 (Beginner) to 121 (Expert) laps fit in 360 min. The model instead uses a tight valid bound for each node: M_v = ⌊T_max / (min t_in(v) + min t_out(v))⌋. You can still pass `Scenario(big_m=50)` explicitly.
6. **Lifts 9 and 9a** share one row in the spec. They are modelled as two parallel lifts with the same timings.

## Assumptions (editable in `data/`)

- **Queue times.** The spec gives waits only for some lifts. All other values are assumptions, and the `wait_source` column in `lifts.csv` marks each one. Weekday: arterial lifts 4 and 7 wait 1.5 min, peripheral lifts 0.5, the rest 1.0, nursery lifts 0.5. Weekend: lifts 4, 7 and 8 wait 10 min, lifts 6, 20 and 21 wait 4, lifts 13 and 19 wait 1.5, and the other village lifts wait 4–6.
- **Ski roads.** Lengths of 500–900 m are estimated, and traverse times are fixed at 2–4 min regardless of skill.
- **Node elevations and x positions** are only used for the map. The spec's node elevations do not always match each lift's own elevation gain; vertical metres come from the lift table.
- **The T-bar (lift 5)** is open to every skill level. The spec does not restrict lift types.

## Results for the 6-hour session (`results/REPORT.md` has every table and figure)

| Experiment | Main finding |
|---|---|
| E1 skill profiles | Beginners ski only nursery and blue runs (0 red, 0 black). Experts get the most vertical (≈18,900 m vs ≈7,800 m for beginners) and the most black runs. Intermediate and Advanced score highest, because blue and red runs are the longest in the network. |
| E2 weekend queues | Net enjoyment drops by 17–21%. Rides on the central lifts 4 + 7 fall from 6 to 1 (Intermediate) and from 11 to 2 (Advanced), and the share of rides boarding at N1 drops from 39% to 16% and from 29% to 5%. This confirms the re-routing hypothesis: skiers return to the base less often and spend more of the day in the outer sectors. |
| E3 wind closure (4, 19, 15) | Enjoyment drops 6–16%, with Experts losing the most. Beginners and Intermediates ski Sunčana dolina more (6 → 8 runs). Experts give up the Brzeće runs, cut Gvozdac from 13 runs to 4 (climbing out on lift 14) and increase their Gobelja laps (14 → 20). |
| E4 no diminishing returns | Routes collapse onto 3–4 slopes (one slope gets up to 54 repeats; concentration index 0.40–0.91). With tiers, routes use 17–21 distinct slopes (concentration index ≤ 0.08). |
| E5 time budget | Enjoyment rises almost linearly with T_max from 120 to 360 min; the marginal gain per hour falls slightly. |

Every solve reaches proven optimality, and every solution passes an independent audit (`itinerary.audit`). The audit re-checks the time budget, node balance, safety, closures, tier caps, connectivity to N1 and the Euler circuit.
