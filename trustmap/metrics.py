"""Per-episode metrics: Point 6b (success, first-decision success) and 8b (regret).

SPL (success weighted by path length) was dropped on 2026-12-07: the report
used it in one table cell only, and with room-to-room distances even the
optimum scores below 1, so it was not comparable with ObjectNav SPL.
Everything is reported in meters (6a).

Decision regret (Point 8b) judges each decision by what was knowable when it
was made, not by where the object turned out to be:
    regret of one decision = Q*(s, best room) - Q*(s, room the agent chose)
using the exact optimum with the true r (8a). An episode's regret is the sum
over the decisions actually made, multiplied by the house's largest distance
to turn house-widths into meters. It is never negative, and it is 0 exactly
when every decision was an optimal one.
"""

from dataclasses import dataclass

from trustmap.optimum import solve_episode


@dataclass(frozen=True)
class EpisodeMetrics:
    success: bool
    success_first_decision: bool  # found on the very first search (6b extra metric)
    decisions: int
    distance_m: float
    regret_m: float | None = None  # decision regret in meters (8b); None if not computed
    first_room: int | None = None  # house room searched first (E2 follow rate)


def decision_regret(search, solution):
    """Expected decision regret of a finished or running episode, in meters (8b).

    `solution` must be the optimum of this episode (`solve_episode` with the
    true r). Uses the decisions stored in `search.history`.
    """
    total = 0.0
    for current, searched_bits, chosen in search.history:
        q = solution.q_values(current, searched_bits)
        total += q.max() - q[chosen]
    return total * search.house.max_distance


def episode_metrics(search, solution=None):
    """Metrics of a finished `RoomSearch`.

    Pass the episode's optimum as `solution` to also get decision regret; it
    is optional because solving costs about 5 ms per episode.
    """
    if not search.done:
        raise ValueError("episode not finished")
    return EpisodeMetrics(
        success=search.success,
        success_first_decision=search.success and search.decisions == 1,
        decisions=search.decisions,
        distance_m=search.distance_m,
        regret_m=None if solution is None else decision_regret(search, solution),
        first_room=search.history[0][2] if search.history else None,
    )
