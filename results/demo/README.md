# Demo episodes (Gazebo, PPO-Conf)

**These are hand-picked illustrative examples. They are not part of the Gazebo result rows** (those come only from `trustmap.gazebo_runner`, see `results/gazebo/summary.csv`). They follow the DECISIONS paragraph "Demo material (Khaled, 2026-11-19; refines 9e and 11b)" and Q18b (re-recorded with the retrained policy). This file is written by `python -m trustmap.demo_readme`.

## How the episodes were picked

The candidates are the 25 E1 test episodes (9b, seed 200,000) of each demo house, 200,000, 200,001, 200,002 and 200,003, at ρ = 0.4 and κ = 1: 100 candidates. Each one was played in 2D by the exported PPO-Conf policy (`gazebo/policies/ppo_conf.npz`, the median-validation seed); Gazebo decisions are identical to 2D, so the 2D outcome is the Gazebo decision outcome. The rule (`python -m trustmap.demo_select`, written to `selection.json`) is:

- successes: go through the houses in order; in each house take the first 2 successful episodes (by episode index) whose target has not already been selected, falling back to any target if none is left;
- failures: take the first 2 failed episodes in scan order (house order, then episode index) at ρ = 0.4, falling back to ρ = 0.6 and then 0.8 if there are fewer than 2.

11 of the 100 candidates fail at ρ = 0.4. The result is 10 episodes: 8 successes and 2 failures, targets: alarm clock, book, cell phone, keys, laptop, mug, remote control, towel.

## Episodes

| house | episode | target | ρ | claim c (claim) | object room | rooms searched | outcome | planned / driven (m) | regret (m) | camera saw object | files |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 200000 | 0 | laptop | 0.4 | 0.69 (correct) | kitchen | kitchen | success | 2.4 / 2.4 | 0.00 | yes | [video](200000_0/video.mp4), [still](200000_0/still.png), [json](200000_0/episode.json) |
| 200000 | 1 | alarm clock | 0.4 | 0.33 (wrong) | bedroom | bathroom → bedroom | success | 19.9 / 20.3 | 0.93 | yes | [video](200000_1/video.mp4), [still](200000_1/still.png), [json](200000_1/episode.json) |
| 200001 | 1 | remote control | 0.4 | 0.75 (correct) | bedroom 2 | bedroom 2 | success | 11.6 / 12.2 | 0.00 | yes | [video](200001_1/video.mp4), [still](200001_1/still.png), [json](200001_1/episode.json) |
| 200001 | 2 | book | 0.4 | 0.74 (correct) | bathroom | bathroom | success | 8.5 / 9.5 | 0.00 | yes | [video](200001_2/video.mp4), [still](200001_2/still.png), [json](200001_2/episode.json) |
| 200002 | 1 | mug | 0.4 | 0.38 (correct) | bedroom | kitchen → living → bedroom | success | 19.5 / 20.0 | 0.00 | yes | [video](200002_1/video.mp4), [still](200002_1/still.png), [json](200002_1/episode.json) |
| 200002 | 2 | towel | 0.4 | 0.55 (wrong) | kitchen | living → kitchen | success | 11.2 / 11.1 | 0.00 | yes | [video](200002_2/video.mp4), [still](200002_2/still.png), [json](200002_2/episode.json) |
| 200003 | 1 | cell phone | 0.4 | 0.63 (correct) | kitchen | kitchen | success | 3.7 / 3.7 | 0.00 | yes | [video](200003_1/video.mp4), [still](200003_1/still.png), [json](200003_1/episode.json) |
| 200003 | 12 | keys | 0.4 | 0.42 (correct) | dining | dining | success | 3.7 / 3.7 | 0.15 | yes | [video](200003_12/video.mp4), [still](200003_12/still.png), [json](200003_12/episode.json) |
| 200000 | 11 | book | 0.4 | 0.64 (wrong) | bathroom | living → kitchen → dining | **failure** | 11.4 / 11.4 | 0.00 | no | [video](200000_11/video.mp4), [json](200000_11/episode.json) |
| 200000 | 18 | alarm clock | 0.4 | 0.51 (wrong) | dining | living → bedroom → bathroom | **failure** | 23.4 / 23.6 | 4.35 | no | [video](200000_18/video.mp4), [json](200000_18/episode.json) |

"Camera saw object" is the virtual camera (field-of-view cone plus line of sight) at the robot's actual pose after its 360-degree look. Objects are placed within 1.4 m of the viewpoint and the camera sees 1.5 m, so a robot stopped within Nav2's 0.10 m goal tolerance still sees the object (Q18c).

## What each file shows

`video.mp4` (1280 × 720, H.264, 3× simulation speed) shows the fixed overhead camera on the left. The room labels are drawn on top, the claimed room is marked "map: here, c = …", and a red ring marks the object. On the right is a panel synchronised to the simulation timestamps:

- what the robot is told at the start: target, start room, claimed room and confidence c, ρ, κ, and each room's habit weight for the target;
- a box "hidden from the robot": the true reliability r, the object's real room, and whether the claim is correct;
- one line per decision as it happens: the chosen room, the optimum's choice in the same state, that choice's regret in meters, then the outcome (FOUND, not here, or FAILURE after the third search);
- at the end, planned and driven distance and the episode's regret.

`still.png` (successes only) is one picture from the robot's camera (`/camera/image`) after the robot detected the object and turned toward it. `episode.json` holds everything the panel uses. `logs/` holds the Gazebo launch and runner logs.

## 2D animation

`demo_2d.gif` and `demo_2d_follower.gif` are the 2D backup animation of test house 200,000 episode 16 at ρ = 0.4 (book), chosen by the rule in `trustmap/demo_select.py` (first episode of house 200,000 where PPO-Conf finds the object, the greedy map follower fails, and PPO-Conf drives less). PPO-Conf finds the object (5.9 m), while the greedy map follower fails (18.1 m).
