"""The measured habit-strength column of report Table 1 (tab_cooccurrence.tex, Point 3b, H4)."""

import numpy as np
import pytest

from trustmap import report_tables
from trustmap.cooccurrence import COOCCURRENCE, HABIT_STRENGTH, ROOM_TYPES
from trustmap.pool import load_pool, pool_path

needs_pool = pytest.mark.skipif(not pool_path("train").exists(), reason="build the pools first: python -m trustmap.pool")


def direct_max_habit(target, room_types):
    """max_k h_k written out by hand from the weight table, independent of room_weights/normalize."""
    weights = [COOCCURRENCE[target][ROOM_TYPES.index(t)] for t in room_types]
    return max(weights) / sum(weights)


def table_rows(tmp_path, monkeypatch, houses):
    """Generate tab_cooccurrence.tex for `houses` into tmp_path; return {row name: last column}."""
    monkeypatch.setattr(report_tables, "OUT", tmp_path)
    report_tables.table_cooccurrence(houses)
    lines = (tmp_path / "tab_cooccurrence.tex").read_text().splitlines()
    rows = {}
    for line in lines:
        cells = [c.strip() for c in line.rstrip(r"\ ").split("&")]
        if len(cells) == len(ROOM_TYPES) + 2 and cells[0] != "Target":
            rows[cells[0]] = cells[-1]
    return rows, lines


def test_worked_example_from_decisions(two_bedroom_house):
    # DECISIONS 3b: towel in a two-bedroom house is 8 / 13.5, about 0.59.
    assert report_tables.mean_max_habit([two_bedroom_house], "towel") == pytest.approx(8 / 13.5)


@needs_pool
def test_table_matches_direct_computation_on_a_few_houses(tmp_path, monkeypatch):
    pool = load_pool("train")
    # The first house of each of the three room specs (second bedroom, office, dining room).
    few, seen = [], set()
    for h in pool:
        spec = tuple(sorted(h.room_types))
        if spec not in seen:
            seen.add(spec)
            few.append(h)
    assert len(few) == 3
    rows, _ = table_rows(tmp_path, monkeypatch, few)
    assert len(rows) == len(COOCCURRENCE)
    for target in COOCCURRENCE:
        expected = np.mean([direct_max_habit(target, h.room_types) for h in few])
        assert rows[target.replace("_", " ").capitalize()] == f"{expected:.2f}"


@needs_pool
def test_rows_stay_grouped_strong_then_weak(tmp_path, monkeypatch):
    pool = load_pool("train")
    rows, lines = table_rows(tmp_path, monkeypatch, pool)
    names = list(rows)
    strong = [n for n in names if HABIT_STRENGTH[n.lower().replace(" ", "_")] == "strong"]
    assert names[:4] == strong
    # A rule sits directly above the first weak-habit row.
    first_weak = next(i for i, line in enumerate(lines) if line.startswith(names[4] + " &"))
    assert lines[first_weak - 1] == r"\midrule"
    # On the full training pool the measured strength separates the locked groups.
    assert min(float(rows[n]) for n in names[:4]) > max(float(rows[n]) for n in names[4:])
