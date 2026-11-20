"""E0 sanity check: tabular Q-learning reaches the exact optimum (Point 8c).

For one fixed episode configuration (house, target, claim, r, start room),
the room-level problem is a small table: state = (current room, searched set),
action = room to search. Each training episode draws only where the object
is, exactly as the 3c recipe does once the claim and start are fixed (with
probability r in the claimed room, otherwise among the other three rooms by
the table). Q-learning (M4-2) should then converge to the value-iteration
Q-values of optimum.py and pick the same rooms.

Update, with gamma = 1 (6c):
    Q(s, a) <- Q(s, a) + alpha * (reward + max over allowed a' of Q(s', a') - Q(s, a))
where the max is 0 when the episode has ended. Exploration is epsilon-greedy
over unsearched rooms only (the 5a mask). The step size is alpha = 1 / (number
of times (s, a) was updated), the incremental-mean step size from the course;
with it the estimates settle on exact averages instead of jittering.

Exploring starts (Q20, DECISIONS 2026-11-20; Sutton and Barto ch. 5, M4-1).
Q-learning converges to Q* only if every state-action pair keeps being tried.
Started always from the start room, states reached only after an unusual
choice are visited only through epsilon and some pairs almost never get an
update. With exploring starts, each training episode instead begins in a
decision state drawn uniformly from all reachable ones, with a uniformly drawn
unsearched first action, so every pair is tried regularly:
  1. draw a decision state (current room, searched set containing the start
     room and the current room, fewer than 3 decisions made) uniformly from
     those the episode can reach without having found the object;
  2. draw where the object is from the configuration's belief, conditioned on
     it not being in the rooms already searched (otherwise that state could
     not have been reached);
  3. take a uniformly drawn unsearched room as the first action;
  4. continue epsilon-greedy as before, updating Q at every decision.
The decisions that lead from the start room to the drawn state are replayed
without updating Q, so the search keeps the right decision count.
"""

import dataclasses

import numpy as np

from trustmap.house import NUM_ROOMS
from trustmap.optimum import ALL_SEARCHED, decisions_made, object_belief
from trustmap.search import RoomSearch


def reachable_decision_states(episode, belief, max_decisions):
    """(current room, searched bits) of every decision state the episode can reach.

    The searched set contains the start room and the current room, fewer than
    max_decisions decisions have been made, and the object can still be in an
    unsearched room (the state can be reached without finding it).
    """
    start = episode.start_room
    out = []
    for bits in range(ALL_SEARCHED + 1):
        if not bits & (1 << start) or decisions_made(bits) >= max_decisions:
            continue
        unsearched_mass = sum(belief[k] for k in range(NUM_ROOMS) if not bits & (1 << k))
        if unsearched_mass <= 0.0:
            continue
        for current in range(NUM_ROOMS):
            # The robot is in a searched room; it is the start room only before the first decision.
            if bits & (1 << current) and (current == start) == (bits == 1 << start):
                out.append((current, bits))
    return out


def _path_to(episode, current, bits):
    """Rooms searched after the start, in an order that ends in `current` (at most 2 with the 3-decision cap)."""
    others = [k for k in range(NUM_ROOMS) if bits & (1 << k) and k not in (episode.start_room, current)]
    return others + ([current] if current != episode.start_room else [])


def q_learning(house, episode, max_decisions, num_episodes=20_000, epsilon=0.2, seed=0, on_episode=None,
               exploring_starts=True):
    """Learn Q for one episode configuration. Returns Q[current room, searched bits, room].

    exploring_starts=True is the E0 setting (Q20); False starts every training
    episode in the start room (the version before Q20, kept for comparison).
    on_episode(n, Q), if given, is called after every training episode n = 1, 2, ...
    (E0 uses it to record the learning curve).
    """
    rng = np.random.default_rng(seed)
    belief = object_belief(episode, episode.r)
    states = reachable_decision_states(episode, belief, max_decisions)
    Q = np.zeros((NUM_ROOMS, ALL_SEARCHED + 1, NUM_ROOMS))
    visits = np.zeros_like(Q)

    for n in range(1, num_episodes + 1):
        if exploring_starts:
            current, bits = states[rng.integers(len(states))]
            # Object drawn from the belief conditioned on "not in a searched room".
            p = np.array([0.0 if bits & (1 << k) else belief[k] for k in range(NUM_ROOMS)])
            object_room = int(rng.choice(NUM_ROOMS, p=p / p.sum()))
        else:
            current, bits = episode.start_room, 1 << episode.start_room
            object_room = int(rng.choice(NUM_ROOMS, p=belief))
        ep = dataclasses.replace(episode, object_room=object_room)
        search = RoomSearch(house, ep, max_decisions)
        for room in _path_to(episode, current, bits):  # replay to the drawn state, no update
            search.step(search.row_of_room(room))
        first = exploring_starts
        while not search.done:
            s_room, s_bits = search.current_room, search.searched_bits
            allowed = [k for k in range(NUM_ROOMS) if not search.searched[k]]
            if first or rng.random() < epsilon:
                room = int(rng.choice(allowed))  # exploring start's first action, or epsilon
            else:
                room = max(allowed, key=lambda k: Q[s_room, s_bits, k])
            first = False
            reward = search.step(search.row_of_room(room))

            if search.done:
                target = reward
            else:
                next_allowed = [k for k in range(NUM_ROOMS) if not search.searched[k]]
                target = reward + max(Q[search.current_room, search.searched_bits, k] for k in next_allowed)
            visits[s_room, s_bits, room] += 1
            alpha = 1.0 / visits[s_room, s_bits, room]
            Q[s_room, s_bits, room] += alpha * (target - Q[s_room, s_bits, room])
        if on_episode is not None:
            on_episode(n, Q)
    return Q
