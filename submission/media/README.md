# Submission media

Pictures and videos that show each part of the project: the world, training, every experiment (E0-E3, H4, ProcTHOR-10K) and the Gazebo runs. Built by `python -m trustmap.media` from files in `results/`; nothing here is a new result. The 2D clips and the Gazebo episodes are illustrations chosen by fixed rules (module docstring of `trustmap/media.py`, `results/demo/README.md`), not result rows. In every clip the red star is the object (hidden from the robot), the blue frame is the room the map claims, grey rooms are searched, and each decision line gives that decision's regret in meters against the exact optimum.

| file | what it shows |
|---|---|
| `01_world_house_and_search_episode.png` | A generated test house (occupancy grid, rooms, viewpoints) and one search episode. |
| `02_world_map_error_model.png` | How the map is made wrong: true reliability r per corruption level rho, and displayed confidence c against r for honest and miscalibrated maps. |
| `03_agent_observation_and_variant_masks.png` | The 5 x 6 observation and what PPO-Conf, PPO-Binary and PPO-NoPrior are allowed to see. |
| `04_training_length_pilot.png` | Pilot run used to fix the training length at 3M decisions. |
| `05_training_learning_curves.png` | Validation regret during training for every PPO run. |
| `06_e0_qlearning_reaches_optimum.png` | E0: tabular Q-learning converges to the value-iteration optimum. |
| `07_e1_regret_vs_corruption.png` | E1 (H1): regret against corruption level for every agent and baseline. |
| `08_e1_same_episode_four_agents.mp4 / .gif / .png` | E1 (H1): one test episode (rho = 0.6) played by PPO-NoPrior, PPO-Binary, PPO-Conf and the greedy map follower. Outcome: PPO-NoPrior: success, regret 2.4 m; PPO-Binary: success, regret 0.7 m; PPO-Conf: success, regret 0.0 m; Greedy map follower: failure, regret 16.2 m. |
| `09_e2_follow_rate_vs_threshold.png` | E2 (H2): how often each agent searches the claimed room first, against c minus c*. |
| `10_e2_low_vs_high_confidence.mp4 / .gif / .png` | E2 (H2): PPO-Conf in the same house and with the same claimed room, once with a low and once with a high confidence: it skips the claim at low c and goes straight to it at high c, as the optimum does. Outcome: PPO-Conf: success, regret 0.0 m; PPO-Conf: success, regret 0.0 m. |
| `11_e3_calibration_3x3.png` | E3 (H3): PPO-Conf trained at kappa 0.5, 1 and 3, each tested at 0.5, 1 and 3, with the Bayes planners. |
| `12_e3_overconfident_map.mp4 / .gif / .png` | E3 (H3): one episode on an overconfident map (kappa = 3) played by PPO-Conf trained at kappa 0.5, 1 and 3. Outcome: PPO-Conf (trained kappa 0.5): success, regret 1.7 m; PPO-Conf (trained kappa 1): success, regret 1.7 m; PPO-Conf (trained kappa 3): success, regret 0.0 m. |
| `13_e3_underconfident_map.mp4 / .gif / .png` | E3 (H3): one episode on an underconfident map (kappa = 0.5) played by PPO-Conf trained at kappa 0.5, 1 and 3. Outcome: PPO-Conf (trained kappa 0.5): success, regret 0.0 m; PPO-Conf (trained kappa 1): success, regret 8.7 m; PPO-Conf (trained kappa 3): success, regret 16.0 m. |
| `14_h4_map_value_by_habit.png` | H4: value of the map for strong- and weak-habit targets. |
| `15_procthor_unseen_houses_regret.png` | ProcTHOR-10K houses from another generator, never trained on: regret against rho. |
| `16_procthor_houses.png` | The converted ProcTHOR-10K test houses. |
| `17_gazebo_world_and_robot.png` | Gazebo Fortress world exported from a test house, the robot and its camera view. |
| `18_gazebo_episode_screenshot.png` | Last frame of a Gazebo demo episode with the decision panel and the driven trail. |
| `19_gazebo_confident_claim_followed.mp4 / _robot_camera.png` | Gazebo demo, house 200001, episode 1, rho = 0.4: Confident claim (c = 0.75, correct) followed straight away; the remote is found in the second bedroom. |
| `20_gazebo_low_confidence_habit_first.mp4 / _robot_camera.png` | Gazebo demo, house 200002, episode 1, rho = 0.4: Low-confidence claim (c = 0.38) on the bedroom: the robot first checks the kitchen, where mugs usually are, then the living room, and finds the mug in the bedroom; every choice equals the optimum's (zero regret). |
| `21_gazebo_failure_without_regret.mp4` | Gazebo demo, house 200000, episode 11, rho = 0.4: Failure with zero regret: every choice was optimal, but the book was in the room left for last. |

Gazebo videos: overhead camera on the left (3x simulation speed), decision panel on the right; robot-camera stills are taken after the virtual camera detected the object.
