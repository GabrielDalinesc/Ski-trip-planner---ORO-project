from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BASE_NODE = "N1"  # v0 - Dolina Sportova
SKILLS = ["Beginner", "Intermediate", "Advanced", "Expert"]
CATEGORIES = ["Nursery", "Blue", "Red", "Black", "SkiRoad"]
CROWD_LEVELS = {"weekday": "wait_weekday", "weekend": "wait_weekend"}


@dataclass
class ResortData:
    nodes: pd.DataFrame        # index node_id
    lifts: pd.DataFrame        # index lift_id
    slopes: pd.DataFrame       # index slope_id
    enjoyment: pd.DataFrame    # index skill, columns = CATEGORIES
    speeds_kmh: pd.Series      # index skill

    def enjoyment_for(self, skill: str) -> pd.Series:
        """e_s for every slope, given the skier's level."""
        row = self.enjoyment.loc[skill]
        return self.slopes["category"].map(row).astype(float)

    def speed_m_per_min(self, skill: str) -> float:
        return float(self.speeds_kmh.loc[skill]) * 1000.0 / 60.0


def load_data(data_dir: Path | str = DATA_DIR) -> ResortData:
    data_dir = Path(data_dir)
    nodes = pd.read_csv(data_dir / "nodes.csv", dtype={"node_id": str}).set_index("node_id")
    lifts = pd.read_csv(data_dir / "lifts.csv", dtype={"lift_id": str}).set_index("lift_id")
    slopes_all = pd.read_csv(data_dir / "slopes.csv", dtype={"slope_id": str, "note": str})
    slopes = slopes_all[slopes_all["active"] == 1].drop(columns="active").set_index("slope_id")
    enjoyment = pd.read_csv(data_dir / "enjoyment_matrix.csv").set_index("skill")
    speeds = pd.read_csv(data_dir / "skill_profiles.csv").set_index("skill")["speed_kmh"]
    data = ResortData(nodes, lifts, slopes, enjoyment, speeds)
    check_integrity(data)
    return data


def check_integrity(d: ResortData) -> None:
    for name, df in (("nodes", d.nodes), ("lifts", d.lifts), ("slopes", d.slopes)):
        dup = df.index[df.index.duplicated()].tolist()
        if dup:
            raise ValueError(f"duplicate ids in {name}: {dup}")
    if BASE_NODE not in d.nodes.index:
        raise ValueError(f"base node {BASE_NODE} missing")
    for name, df in (("lifts", d.lifts), ("slopes", d.slopes)):
        bad = set(df["from_node"]).union(df["to_node"]) - set(d.nodes.index)
        if bad:
            raise ValueError(f"{name} reference unknown nodes: {sorted(bad)}")
        loops = df.index[df["from_node"] == df["to_node"]].tolist()
        if loops:
            raise ValueError(f"{name} contain self-loops (use a virtual top node): {loops}")
    g = nx.DiGraph()
    g.add_edges_from(zip(d.slopes["from_node"], d.slopes["to_node"]))
    try:
        cycle = nx.find_cycle(g)
    except nx.NetworkXNoCycle:
        cycle = None
    if cycle:
        raise ValueError(f"slopes contain a lift-free (downhill-only) cycle: {cycle}")
    bad_cat = set(d.slopes["category"]) - set(CATEGORIES)
    if bad_cat:
        raise ValueError(f"unknown slope categories: {bad_cat}")
    if list(d.enjoyment.columns) != CATEGORIES:
        raise ValueError(f"enjoyment matrix columns must be {CATEGORIES}")
    for skill in SKILLS:
        if skill not in d.enjoyment.index or skill not in d.speeds_kmh.index:
            raise ValueError(f"skill {skill} missing from enjoyment matrix or speed table")
    if (d.lifts[["ride_min", "wait_weekday", "wait_weekend"]] < 0).any().any():
        raise ValueError("negative lift times")
