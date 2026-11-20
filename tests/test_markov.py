"""Does the observation determine the optimal action? (Point 4a; critique point 1, OPEN_QUESTIONS Q15.)

The belief depends on the current room, the searched set and the start room
(a wrong claim puts the object among the three rooms that are neither claimed
nor the start room). Without a start-room flag, the third decision showed two
searched rooms besides the current one that looked alike; Q15 added the flag.

For every episode we also build the episodes that differ only in which
non-claimed room was the start, play every reachable decision state, and
group the states by their exact observation. If one observation needs two
different optimal rooms, the observation does not determine the optimal action.
"""

import dataclasses
import itertools

import numpy as np
import pytest

from conftest import random_house
from trustmap.episode import EpisodeConfig, generate_episode
from trustmap.house import NUM_ROOMS
from trustmap.observation import build_observation
from trustmap.optimum import solve_episode

CAP = 3


def _states(episode):
    """(current room, searched bits, decisions made) of every reachable decision state."""
    out = []
    others = [k for k in range(NUM_ROOMS) if k != episode.start_room]
    for n in range(CAP):
        for path in itertools.permutations(others, n):
            bits = (1 << episode.start_room) | sum(1 << k for k in path)
            current = path[-1] if path else episode.start_room
            out.append((current, bits, n))
    return out


def _conflicts(decision_index):
    """Observations at the given decision (0, 1 or 2 made before) that need two different optimal rooms."""
    rng = np.random.default_rng(0)
    seen = {}
    conflicts = 0
    for index in range(60):
        house = random_house(rng)
        base = generate_episode(house, EpisodeConfig(rho=0.6, kappa=1.0), rng)
        starts = [k for k in range(NUM_ROOMS) if k != base.claimed_room]
        for start in starts:
            ep = dataclasses.replace(base, start_room=start)
            sol = solve_episode(house, ep, CAP)
            for current, bits, n in _states(ep):
                if n != decision_index:
                    continue
                q = sol.q_values(current, bits)
                if not np.isfinite(q).any():
                    continue
                best = set(np.flatnonzero(q >= q.max() - 1e-9))  # ties: any best room is fine
                searched = [bool(bits & (1 << k)) for k in range(NUM_ROOMS)]
                key = (index, build_observation(house, ep, current, searched).tobytes())
                if key in seen:
                    if not seen[key] & best:
                        conflicts += 1
                    seen[key] &= best
                else:
                    seen[key] = best
    return conflicts


@pytest.mark.parametrize("decision_index", [0, 1, 2])
def test_observation_determines_optimal_action(decision_index):
    # The third decision (index 2) failed before the start-room flag (Q15).
    assert _conflicts(decision_index) == 0
