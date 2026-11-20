"""Exact optimum: compared against trying every room order with RoomSearch."""

import dataclasses
import itertools

import numpy as np
import pytest

from trustmap.episode import EpisodeConfig, generate_episode
from trustmap.optimum import object_belief, solve_episode
from trustmap.search import RoomSearch


def play_order(house, episode, order, max_decisions):
    """Return of searching rooms in a fixed order until the episode ends."""
    s = RoomSearch(house, episode, max_decisions)
    total = 0.0
    for room in order:
        if s.done:
            break
        total += s.step(int(np.where(episode.row_order == room)[0][0]))
    return total


def expected_return_of_order(house, episode, order, max_decisions, belief):
    """Average the played return over where the object could be."""
    total = 0.0
    for room, p in enumerate(belief):
        if p > 0:
            ep = dataclasses.replace(episode, object_room=room)
            total += p * play_order(house, ep, order, max_decisions)
    return total


@pytest.mark.parametrize("max_decisions", [2, 3, 4])
def test_value_iteration_matches_best_fixed_order(two_bedroom_house, max_decisions):
    # Detection is perfect, so the only thing learned along the way is "not
    # here"; the best policy is therefore the best fixed order of rooms.
    rng = np.random.default_rng(3)
    cfg = EpisodeConfig(rho=0.4, kappa=1.0)
    for _ in range(30):
        ep = generate_episode(two_bedroom_house, cfg, rng)
        belief = object_belief(ep, ep.r)
        sol = solve_episode(two_bedroom_house, ep, max_decisions)
        unsearched = [k for k in range(5) if k != ep.start_room]
        best = max(expected_return_of_order(two_bedroom_house, ep, order, max_decisions, belief)
                   for order in itertools.permutations(unsearched))
        assert sol.start_value(ep.start_room) == pytest.approx(best)


def test_belief_sums_to_one_and_excludes_start(two_bedroom_house):
    rng = np.random.default_rng(4)
    for _ in range(50):
        ep = generate_episode(two_bedroom_house, EpisodeConfig(rho=0.6, kappa=1.0), rng)
        b = object_belief(ep, ep.r)
        assert b.sum() == pytest.approx(1.0)
        assert b[ep.start_room] == 0.0 and b[ep.claimed_room] == pytest.approx(ep.r)


def test_perfect_map_goes_straight_to_claim(two_bedroom_house):
    rng = np.random.default_rng(5)
    ep = generate_episode(two_bedroom_house, EpisodeConfig(rho=0.0, kappa=1.0), rng)
    sol = solve_episode(two_bedroom_house, ep, 3)
    start_bits = 1 << ep.start_room
    assert sol.best_room(ep.start_room, start_bits) == ep.claimed_room
    d = two_bedroom_house.distances[ep.start_room, ep.claimed_room] / two_bedroom_house.max_distance
    assert sol.start_value(ep.start_room) == pytest.approx(-d)


def test_value_iteration_matches_brute_force_on_thousands_of_episodes():
    # Point 8c check 1: on a few thousand random episodes in random houses, the
    # optimum must equal the best of all 24 three-room search orders.
    from conftest import random_house

    rng = np.random.default_rng(8)
    for i in range(2000):
        house = random_house(rng)
        cfg = EpisodeConfig(rho=float(rng.uniform(0, 0.8)), kappa=1.0)
        ep = generate_episode(house, cfg, rng)
        belief = object_belief(ep, ep.r)
        sol = solve_episode(house, ep, 3)
        unsearched = [k for k in range(5) if k != ep.start_room]
        orders = list(itertools.permutations(unsearched, 3))
        assert len(orders) == 24
        best = max(expected_return_of_order(house, ep, order, 3, belief) for order in orders)
        assert sol.start_value(ep.start_room) == pytest.approx(best, abs=1e-9)


def test_q_learning_reaches_the_optimum(two_bedroom_house):
    # Point 8c check 2 (E0) with exploring starts (Q20): tabular Q-learning
    # converges to the value-iteration Q-values in every reachable decision
    # state and picks the same rooms (up to near-ties).
    from trustmap.optimum import object_belief
    from trustmap.qlearning import q_learning, reachable_decision_states

    rng = np.random.default_rng(9)
    cfg = EpisodeConfig(rho=0.4, kappa=1.0)
    for i in range(3):
        ep = generate_episode(two_bedroom_house, cfg, rng)
        sol = solve_episode(two_bedroom_house, ep, 3)
        Q = q_learning(two_bedroom_house, ep, 3, num_episodes=20_000, seed=i)
        states = reachable_decision_states(ep, object_belief(ep, ep.r), 3)
        assert (ep.start_room, 1 << ep.start_room) in states
        for current, bits in states:
            q_star = sol.q_values(current, bits)
            allowed = np.isfinite(q_star)
            assert np.allclose(Q[current, bits][allowed], q_star[allowed], atol=0.1)
            greedy = int(np.argmax(np.where(allowed, Q[current, bits], -np.inf)))
            assert q_star[greedy] >= q_star[allowed].max() - 0.05


def test_reachable_decision_states_count(two_bedroom_house):
    # With the 3-decision cap and every non-start room possible: 1 state before the
    # first decision, 4 after it, and 4 * 3 = 12 after the second (current room x other searched room).
    from trustmap.optimum import object_belief
    from trustmap.qlearning import reachable_decision_states

    ep = generate_episode(two_bedroom_house, EpisodeConfig(rho=0.4, kappa=1.0), np.random.default_rng(1))
    assert len(reachable_decision_states(ep, object_belief(ep, ep.r), 3)) == 1 + 4 + 12


def test_fixed_order_lines_match_value_iteration_and_c_star():
    # Point 9c machinery: the best fixed-order line equals V*, and c* is where
    # the optimum's first choice switches to the claimed room.
    from conftest import random_house
    from trustmap.optimum import confidence_threshold, follows_claim, order_returns

    rng = np.random.default_rng(11)
    found = 0
    for _ in range(300):
        house = random_house(rng)
        ep = generate_episode(house, EpisodeConfig(rho=float(rng.uniform(0, 0.8)), kappa=1.0), rng)
        _, ret = order_returns(house, ep, 3, ep.r)
        sol = solve_episode(house, ep, 3)
        assert ret.max() == pytest.approx(sol.start_value(ep.start_room), abs=1e-12)
        assert follows_claim(house, ep, 3, ep.r)[0] == (sol.best_room(ep.start_room, 1 << ep.start_room) == ep.claimed_room)
        c_star = confidence_threshold(house, ep, 3)
        if c_star is None:
            continue
        found += 1
        assert 0.0 < c_star < 1.0
        assert follows_claim(house, ep, 3, min(1.0, c_star + 1e-6))[0]
        assert not follows_claim(house, ep, 3, max(0.0, c_star - 1e-6))[0]
    assert found > 250
