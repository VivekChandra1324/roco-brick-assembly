# RoCo Brick Assembly: a learned policy that builds LEGO structures

A DexMate Vega dual-arm robot in NVIDIA Isaac Sim picks LEGO bricks from a bin
and presses them onto a baseplate, one by one, until the whole structure stands.
A motion controller (cuRobo + a Cartesian servo + a force-guided press) does the
pick, the carry and the press; an **ACT policy**, trained by imitation on
demonstrations from that controller, moves each brick from the hand-over pose
to its seat.

Built on the starter kit of the RoCo Challenge @ IROS 2026, Brick Assembly track
(BrickSim, Isaac Sim 5.1, Isaac Lab 2.3).

## Results

5 structures the policy never trained on × 3 noise seeds, twice (30 runs):

| structure | bricks | placed |
|---|---:|---:|
| proc_pyramid_006 | 18 | 100/108 (93 %) |
| proc_corner_012 | 12 | 65/72 (90 %) |
| type2/J | 9 | 42/54 (78 %) |
| proc_wall_000 | 19 | 85/114 (75 %) |
| hand_robot_01 | 14 | 60/84 (71 %) |
| **all** | | **352/432 (81.5 %)** |

Competition score 83.0 %; the scripted teacher it learned from: 84-85 %. Protocol,
comparisons (absolute vs relative actions, Diffusion Policy, augmentation) and
limits: [docs/results.md](docs/results.md).

## Data and models

| what | Hugging Face |
|---|---|
| dataset: 1,629 per-brick episodes, 134,346 frames, 3 cameras, LeRobot v3 | [`VivekChandra/roco-brick-assembly-dataset`](https://huggingface.co/datasets/VivekChandra/roco-brick-assembly-dataset) ([docs/dataset.md](docs/dataset.md)) |
| the final ACT checkpoint | [`VivekChandra/roco-brick-assembly-act`](https://huggingface.co/VivekChandra/roco-brick-assembly-act) |
| videos of the best run per structure | [`VivekChandra/roco-brick-assembly-eval-videos`](https://huggingface.co/datasets/VivekChandra/roco-brick-assembly-eval-videos) |

## How it works

```
structure.json -> build order (layer by layer, fingers kept clear of placed bricks)
for each brick:
   pick from the bin   cuRobo MoveJ to a precomputed joint anchor, straight Cartesian line down, grip
   carry               cuRobo MoveJ to the hand-over pose above the seat (orientation held)
   approach            ACT policy: 3 cameras + joints in, 50-step joint chunks out, until first contact
   press               force-guided press until the studs snap
   check               connected, level, in the right cells; skip bricks whose support failed
```

Details: [docs/how_it_works.md](docs/how_it_works.md).

This repository is the cleaned version of the research code: everything the final pipeline does not use was
removed, and the cleaned controller was checked to give **bit-identical** per-brick results to the original on the
5 evaluation structures (72 bricks) and on a 13-run teacher chain with retries (the controller is deterministic;
the learned policy is not, so policy runs vary slightly from run to run).

## Quick start

**1. Without a GPU** (any OS): run the unit tests.

```bash
scripts/run_tests.sh          # ~165 tests in a few seconds (218 with the full simulator environment)
```

**2. Run the final policy in the simulator** (Linux and an NVIDIA RTX GPU; we
used an RTX PRO 6000): set up the machine ([docs/setup.md](docs/setup.md)), then

```bash
uv run hf download VivekChandra/roco-brick-assembly-act --local-dir models/act
run/phase1/run_task.sh type2/J my_first_run PRESET=v1 \
    POLICY_CKPT=$PWD/models/act/act_relm_aug_b_1050k RECORD_DEMO=1 WORKSPACE_CAM=1 RECORD_MASKS=1 \
    RECORD_MASK_CAMS=Workspace_Camera,Wrist_Left_Camera,Wrist_Right_Camera
```

The run writes `run/tasks/type2_J/<time>_my_first_run/` with `video.mp4`,
`run.log`, one record per brick (`place_*.json`) and a row in that task's
`INDEX.md`.

**3. Reproduce everything** (teacher data -> dataset -> training ->
evaluation): [docs/reproduce.md](docs/reproduce.md).

## Repository layout

| path | what |
|---|---|
| `run/phase1/` | the controller and per-brick loop (`sim_place_gate.py`), the teacher, recording, dataset conversion, the policy runner, evaluation |
| `run/phase1/curobo/` | the cuRobo planner server and the robot's collision model |
| `run/hpc/` | training (`train_policy.py`), frame decoding, the Apptainer container for a Slurm cluster |
| `run/brickgpt/` | the generators of the extra task structures |
| `Multiple_Tasks/tasks/` | the tasks: the competition's (`type1`, `type2`) and the generated ones (`type2_gen`) |
| `eval/` | the competition scorer and reading the built structure from brick poses |
| `src/rocobrick/`, `run/main.py`, `run/demo.py`, `config/`, `robot_assets/`, `tasks/` | the organizers' starter kit (unchanged except one URDF joint limit, see [docs/setup.md](docs/setup.md)) |
| `tests/` | unit tests (pure logic, no simulator) |
| `docs/` | setup, how it works, reproduction, dataset, results |

## License

MIT (see `LICENSE`). The starter kit, BrickSim and the robot assets are by the
RoCo Challenge organizers (Intelligent Control Lab, CMU) under their licenses.
