# KUKA sorting robot (ROS 2 Jazzy, Gazebo Harmonic, MoveIt 2)

A simulated KUKA KR 6 R900 finds coloured blocks with a camera, plans around an
obstacle and sorts the blocks into bins. You can tell it what to do in plain
language, and a benchmark measures how well it works.

| Feature | How |
|---|---|
| Finding blocks | Overhead camera, OpenCV colour segmentation, pixel-to-world projection |
| Avoiding obstacles | MoveIt 2: RRTConnect plans the moves with an empty gripper, and every carrying path is collision-checked with the block attached |
| Carrying without slipping | Smooth joint-space arcs that keep the gripper upright |
| Straight pick and place moves | Own inverse kinematics (damped least squares) |
| Plain-language commands | Rule-based parser, plus an optional local AI model (Ollama) |
| Measuring | Benchmark with random block positions, writes CSV and a results table |

## Results

50 picks per run at random positions, with MoveIt 2 and the wall:

| | Before the fix | After the fix |
|---|---|---|
| Success, normal speed | 41/50 (82%) | 100/100 (two runs) |
| Success, double speed | 39/50 (78%) | 50/50 |
| Average placement error, normal speed | 10.8 mm | 1.8 mm |
| Average placement error, double speed | 13.3 mm | 2.3 mm |
| Time per block, normal speed | 20.8 s | 22.1 s |
| Time per block, double speed | 19.4 s | 20.4 s |

**What was wrong:** the camera was accurate to 1 mm, but blocks landed about
11 mm off target. The planned paths tilted the gripper, so blocks slipped
between the fingers.

**What fixed it:** carrying each block along an arc that keeps the gripper
upright. In a separate physics test, four times the grip force made almost no
difference.

**What is still open:** at double speed, three of 50 blocks slipped by more than
12 mm. The worst landed 28 mm off target, just inside the 30 mm limit. Doubling
the speed saves only about 8% of the time, so normal speed is the better choice.

All runs use the same random seed. Raw data is in `results/`, including the
second of the two normal-speed runs after the fix.

## Install

Needs Ubuntu 24.04 (directly or in WSL2) with ROS 2 Jazzy.

```bash
sudo apt install ros-jazzy-desktop ros-jazzy-ros-gz ros-jazzy-gz-ros2-control \
  ros-jazzy-ros2-control ros-jazzy-ros2-controllers ros-jazzy-moveit \
  python3-opencv python3-numpy python3-yaml python3-pytest python3-colcon-common-extensions
```

Put this folder in `~/kuka_ws/src`, then:

```bash
cd ~/kuka_ws && source /opt/ros/jazzy/setup.bash
colcon build --symlink-install && source install/setup.bash
```

## Run

Use two terminals. The first runs the simulation and stays open:

```bash
ros2 launch kuka_pick_place sorting.launch.py               # simple planner
ros2 launch kuka_pick_place sorting.launch.py moveit:=true  # MoveIt 2 and a wall
```

Add `rviz:=true` to see the camera detections and the planned path.

In the second terminal, once Gazebo is ready:

```bash
ros2 run kuka_pick_place sort        # sort all blocks by colour
ros2 run kuka_pick_place chat        # type instructions
ros2 run kuka_pick_place benchmark   # 50 random picks, about 20 minutes
```

A shorter benchmark: `ros2 run kuka_pick_place benchmark --ros-args -p trials:=6`.
Results are saved in `~/kuka_results`.

### Optional AI model for freer phrasing

The built-in parser handles everyday commands. For looser wording, install
[Ollama](https://ollama.com), then:

```bash
ollama pull llama3.2:3b
ros2 run kuka_pick_place chat --ros-args -p model:=llama3.2:3b
```

The parser is tried first and the model only gets what it cannot read. Every
answer is checked against the list of allowed moves before the robot acts.

## Files

| File | Purpose |
|---|---|
| `kuka_pick_place/layout.py` | Positions of blocks, bins, camera and wall |
| `kuka_pick_place/vision.py` | Block detection |
| `kuka_pick_place/motion.py` | Kinematics and trajectories |
| `kuka_pick_place/moveit_client.py` | MoveIt 2 planning and planning scene |
| `kuka_pick_place/commands.py` | Plain-language commands |
| `kuka_pick_place/robot.py` | Robot skills: look, pick, place |
| `kuka_pick_place/apps.py` | The `sort`, `chat` and `benchmark` programs |
| `moveit/` | MoveIt 2 settings |
| `tools/make_world.py` | Rebuilds the Gazebo world after changes to `layout.py` |


Tests, no Gazebo needed: `python3 -m pytest test`

## Limits

- Simulation only. Link masses and motor torques are estimates, and the gripper
  is a simple made-up design.
- The short straight moves above a block or bin are not checked against
  obstacles while running.
- Carrying paths are chosen from a few upright arcs over the table, so a very
  different obstacle would need new options in `carry_options()`.
- The camera covers the pick area only. Free places in the bins come from
  Gazebo, as does the ground truth for the benchmark.

## Credits

Robot meshes and the base of the MoveIt settings: kuka_robot_descriptions,
Apache-2.0 (see `meshes/NOTICE.md`).
