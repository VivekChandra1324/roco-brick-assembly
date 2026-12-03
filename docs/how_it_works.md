# How it works

## The cell

The DexMate Vega (two 7-joint arms with a pinch gripper each, a torso lift and
flip, a head) stands at a table. The structure is built on a baseplate locked
at robot (0.42 m, 0.00 m) for every task; the loose bricks lie in a bin at
robot x 0.24-0.66 m, y ±0.45 m (the simulator packs them, with keep-out areas
beside the shoulders that no carry can reach). The torso lift stays at 0.20 m.
These numbers came from offline reachability and carry maps of the robot, not
from trial runs.

BrickSim models the LEGO connection: a brick snaps when it is pressed onto
its studs with about 1 N per stud-hole pair, and the bricks have **no
clearance** - a brick 0.5 mm off lands on its neighbour instead of its seat.

## One task

`run/phase1/run_task.sh <task> <label> PRESET=v1 [KEY=VAL ...]` starts the
cuRobo planner server if needed, then the simulator with
`run/phase1/sim_place_gate.py` under a watchdog (`run_gate.sh`: Kit can hang
instead of exiting, so a run whose log stays silent is killed).

1. **Build order.** Layer by layer; inside a layer, the brick whose finger zones
   (the space each finger needs beside the brick) are still empty goes first, and
   a brick is not placed into a gap of exactly its length when that can be
   avoided (`build_order.py`). A brick is skipped when nothing below holds it
   (its support failed earlier).
2. **Pick.** The arm on the brick's side picks it (the left arm for y ≥ 0 in the
   robot frame). cuRobo plans a
   free-space move (**MoveJ**) to a joint configuration 150 mm above the brick
   that leaves every joint room for the next straight line; a Cartesian servo
   (**MoveL**, damped least squares with a joint-limit term in the null space)
   runs straight down; the gripper closes to the brick's width; MoveL straight up.
   The tool yaw is chosen by the wrist's joint margin. Bricks on spots no arm can
   reach are moved inside the bin before the run starts.
3. **Carry.** cuRobo plans the carry to the **hand-over pose** above the seat
   with the brick's orientation held; the gripper squeezes slightly so the brick
   cannot turn in the jaws. If every carry is refused, the other seat turn is
   tried, and the parked other arm is sent home.
4. **Approach (Segment B).** The **ACT policy** (`policy_runner.py`) moves the
   brick from the hand-over pose to first contact. From the 3 camera images, the
   joint state and the target (seat and pick pose in the tool frame) it predicts
   a chunk of 50 joint commands (the arm joints relative to the joints at that
   moment), which the arm executes open loop; then the next chunk. It stops at contact
   (BrickSim reports a force), when the tip reaches the seat, or when the
   structure guard fires. Without a policy, the controller does this segment
   (MoveL to the seat, with a descent guard that stops at an unexpected contact).
5. **Press.** A guarded press: small steps down with re-alignment and a force
   limit around 1.5 N, until the brick snaps or a depth limit is reached; the
   plate is kinematic (it does not move under the press).
6. **Release and check.** The jaws open, the arm rises; the brick must be
   connected (BrickSim) and, in the data and evaluation settings, tilted less than
   5° (`PLACE_TILT_MAX_DEG=5`). Then the next
   brick, directly from above the seat when the same arm continues.

At the end, the built structure is read from the brick poses and scored with
the competition's rule (`eval/achieved.py`, `eval/scorer.py`): a brick counts
only if it covers exactly its goal cells.

## The planner server

cuRobo needs a different Python stack than Isaac Sim, so it runs as a server
(`run/phase1/curobo/planner_server.py`, in `~/.venv-curobo`) and the simulator
asks it over a Unix socket (`src/rocobrick/oracle/curobo_client.py`). The world
it plans in (table, plate, bin, placed and loose bricks, the carried brick) is
built from the scene each time (`scene_builder.py`). The robot model is the
URDF with fitted collision spheres (`vega_1u_refit_hull.yml`).

## The teacher and the data

The teacher is this controller with noise: the bin bricks are moved by up to
±2.5 mm / ±2.5°, the grasp by ±2 mm along the brick, the hand-over pose by
±2.5 mm. Every draw is keyed by (seed, task, brick, retry), so a retry gets a
fresh draw and an earlier retry does not change the noise of later bricks
(`teacher_noise.py`). A failed brick is retried twice from an exact snapshot of
the scene before it, with attempts chosen by its failure class
(`retry_diagnose.py`). Every control row is recorded: joints, commands, force,
the 3 cameras (the workspace camera with masks of the target brick and its seat)
(`demo_recorder.py`, `workspace_camera.py`, `mask_projection.py`).

`to_lerobot.py --chain` keeps, for each structure, the successful attempt of
every brick in the scene it really had, and writes Segment B of each brick as
one LeRobot episode ([dataset.md](dataset.md)).

## The policy

ACT (Action Chunking with Transformers, LeRobot 0.4.4): a ResNet-18 per camera
and a transformer encoder-decoder with a CVAE latent; input 3 images
(240×320), the joint state (24) and the target vector (11); output a chunk of
50 joint commands (23). The 14 arm joints are predicted relative to the joints
of the observation, which made the motion ~3× more precise at the seat.
Training details: [reproduce.md](reproduce.md); results:
[results.md](results.md).
