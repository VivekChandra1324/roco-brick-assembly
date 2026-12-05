# RoCo Brick Assembly: a learned policy that builds LEGO structures

<p align="center">
  <img src="docs/media/build.gif" alt="The dual-arm robot builds a 14-brick robot figure in Isaac Sim, brick by brick; the learned policy places every brick. 5x speed, then a close-up of the finished figure" width="560">
</p>
<p align="center"><sub>The learned policy builds a 14-brick robot figure it never saw in training: 14 of 14 bricks placed (5x speed, then a close-up of the result).</sub></p>

A DexMate Vega dual-arm robot in NVIDIA Isaac Sim picks LEGO bricks from a bin
and presses them onto a baseplate, one by one, until the whole structure stands.
A motion controller (cuRobo + a Cartesian servo + a force-guided press) does the
pick, the carry and the press; an **ACT policy**, trained by imitation on
demonstrations from that controller, moves each brick from the hand-over pose
to its seat. On 5 structures it never trained on, the policy places
**81.5 % of the bricks** - close to the scripted teacher it learned from (84 %).

Built on the starter kit of the RoCo Challenge @ IROS 2026, Brick Assembly track
(BrickSim, Isaac Sim 5.1, Isaac Lab 2.3).

## What I built

* **A hybrid controller** for a 23-joint dual-arm robot: cuRobo plans free-space
  moves only to joint configurations chosen offline from reachability maps, so the
  arm never winds into a joint limit; a damped-least-squares Cartesian servo runs
  every straight line near the bricks; a force-guided press snaps each brick
  (LEGO has no clearance: 0.5 mm off and the brick lands on its neighbour). During
  development it built all 30 competition structures (up to 39 bricks).
* **A data engine**: the controller became a scripted teacher with controlled noise
  (keyed per brick and per retry) and two targeted retries chosen by the failure
  class; 135 extra structures were generated; the result is **1,629 per-brick
  demonstrations on 100 structures** (LeRobot v3, 3 cameras).
* **A learned policy that is precise enough**: predicting action chunks *relative*
  to the current joints cut the sideways error at contact from ~7 mm to ~2 mm;
  with image augmentation and a learning-rate cool-down, bricks placed rose from
  72 % (absolute actions) to 82 %. Diffusion Policy reached 29 %.
* **Fast training on a Slurm cluster**: pre-decoded video frames on node-local disk
  and a vectorised batch loader took ACT from 2.0 to 0.044 s per step on an H100
  (45x; data wait 98 % -> 1.4 %), in an Apptainer container.
* **An honest evaluation**: whole structures held out from training; the
  competition's scorer reimplemented by fitting the grid from brick poses and
  cross-checked against the simulator's own export.
* **Evaluated at scale**: 1,000+ simulator runs on Google Cloud GPU VMs.

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/results_dark.png">
    <img src="docs/media/results_light.png" alt="Bricks placed per held-out structure (71 to 93 %, 81.5 % overall) and a comparison: scripted teacher 84.2 %, final ACT 82.4 %, ACT relative 81.9 %, ACT absolute 72.2 %, Diffusion Policy 29.2 %" width="720">
  </picture>
</p>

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

### Training curves

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/training_final_dark.png">
    <img src="docs/media/training_final_light.png" alt="Training of the final ACT model: L1 loss, validation loss, gradient norm and learning rate over 1.75M steps; the chosen checkpoint is at 1.05M steps" width="720">
  </picture>
</p>

The final ACT run: training and validation L1 loss, the gradient norm and the
learning rate. At 4e-5 the run became unstable near 1M steps (gradient spikes),
so it was restarted from 975k at 2e-5. The checkpoint was chosen by bricks
placed in the simulator, not by validation loss. The ACT variants, Diffusion
Policy's MSE loss and the training speed-up: [docs/training.md](docs/training.md).

## Data and models

Everything is on Hugging Face:

| what | Hugging Face |
|---|---|
| dataset: 1,629 per-brick episodes, 134,346 frames, 3 cameras, LeRobot v3 | [`VivekChandra/roco-brick-assembly-dataset`](https://huggingface.co/datasets/VivekChandra/roco-brick-assembly-dataset) ([docs/dataset.md](docs/dataset.md)) |
| the final ACT checkpoint (1.05M steps) | [`VivekChandra/roco-brick-assembly-act`](https://huggingface.co/VivekChandra/roco-brick-assembly-act) |
| videos of the best run per evaluation structure | [`VivekChandra/roco-brick-assembly-eval-videos`](https://huggingface.co/datasets/VivekChandra/roco-brick-assembly-eval-videos) |

```bash
uv run hf download VivekChandra/roco-brick-assembly-act --local-dir models/act                          # ~200 MB
uv run hf download VivekChandra/roco-brick-assembly-dataset --repo-type dataset --local-dir data/lerobot  # the dataset
uv run hf download VivekChandra/roco-brick-assembly-eval-videos --repo-type dataset --local-dir data/eval_videos
```

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/pipeline_dark.svg">
    <img src="docs/media/pipeline_light.svg" alt="For every brick: build order, pick (cuRobo MoveJ + Cartesian MoveL), carry (cuRobo), approach (ACT policy), press (force-guided), check. The policy comes from a scripted teacher, a 1,629-episode dataset and ACT training." width="900">
  </picture>
</p>

Details: [docs/how_it_works.md](docs/how_it_works.md).

## Getting started

### What you need

| | needed | used for the results |
|---|---|---|
| OS | Linux (BrickSim is Linux only) | Ubuntu 22.04 |
| GPU | an NVIDIA **RTX** GPU (Isaac Sim needs RT cores; A100/H100 do not work for the simulator) | RTX PRO 6000 Blackwell, 96 GB |
| disk | ~30 GB for the two Python environments, plus ~20 MB per recorded brick | |
| tools | [`uv`](https://docs.astral.sh/uv/), `git`, `xvfb`, `ffmpeg` | |

Only the unit tests (step 1) run without a GPU, on any OS.

### 1. Clone and run the unit tests (any OS, no GPU)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # installs uv
git clone https://github.com/VivekChandra1324/roco-brick-assembly.git
cd roco-brick-assembly
scripts/run_tests.sh                                   # ~165 tests in a few seconds
```

### 2. Install the simulator environment (Linux + RTX GPU)

```bash
sudo apt-get install -y xvfb ffmpeg
uv sync --locked                    # Python 3.11, Isaac Sim 5.1, Isaac Lab 2.3, BrickSim, LeRobot 0.4.4, torch 2.7 (cu128)
export OMNI_KIT_ACCEPT_EULA=YES     # accept the NVIDIA Omniverse license
uv run bricksim ./run/demo.py       # the organizers' demo: the scene opens and the robot moves
```

The first start of Isaac Sim compiles shaders and is much slower than later starts.

### 3. Install the motion planner (cuRobo, its own environment)

```bash
run/setup/install_curobo.sh         # cuRobo at a fixed commit in ~/curobo-src, environment ~/.venv-curobo
run/phase1/start_gate_server.sh     # start the planner once; prints its log path
tail -f <that log>                  # wait for "[curobo-server] READY" (the first start compiles GPU kernels: minutes)
```

Every run script starts the planner itself when it is not running.

### 4. Check the controller alone

```bash
run/phase1/run_task.sh type2/18 check PRESET=v1     # a 4-brick task, scripted controller only
tail -3 run/tasks/type2_18/INDEX.md                  # expect "4 of 4"
```

### 5. Run the learned policy

```bash
uv run hf download VivekChandra/roco-brick-assembly-act --local-dir models/act
EVAL_SEEDS=11 run/phase1/eval_policies.sh 1 final=$PWD/models/act/act_relm_aug_b_1050k -- type2/J
grep -c "\[policy\] segment B" run/tasks/type2_J/*_ev_final_s11/run.log   # bricks the policy drove
```

`eval_policies.sh` runs the task with the evaluation's exact switches:
`PRESET=v1`, the recording switches (the policy sees the same three camera
images it was trained on) and the teacher's hand-over (`TEACHER_SEED` +
`HANDOVER_NOISE_MM`). The policy takes over at the hand-over pose, so without
these switches the controller would place every brick itself. The run writes
`run/tasks/type2_J/<time>_ev_final_s11/` with `video.mp4`, `run.log`, one record
per brick (`place_*.json`) and a row in that task's `INDEX.md`. More setup
details: [docs/setup.md](docs/setup.md).

### 6. Reproduce everything

Teacher demonstrations -> dataset -> training -> evaluation, with the exact
commands and times: [docs/reproduce.md](docs/reproduce.md). To train without
recording your own data, download the dataset (see above) and start at its
step 4.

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
| `docs/` | setup, how it works, reproduction, dataset, training curves, results; `docs/media/` holds the figures and the scripts that draw them |

## Acknowledgements

This project is built on the work of others:

* **RoCo Challenge @ IROS 2026, Brick Assembly track** and the **Intelligent
  Control Lab (Carnegie Mellon University)**: the starter kit (`src/rocobrick/`,
  `run/main.py`, `run/demo.py`, `config/`, `tasks/`), the competition tasks and
  scoring rules, and **BrickSim**, the LEGO simulation with stud connections.
* **DexMate**: the Vega dual-arm robot model (`robot_assets/DexMate/`).
* **NVIDIA Isaac Sim** and **Isaac Lab**: the physics simulator and robot framework.
* **cuRobo** (NVIDIA, [NVlabs/curobo](https://github.com/NVlabs/curobo)):
  GPU motion planning for every free-space move. Sundaralingam et al.,
  *cuRobo: Parallelized Collision-Free Minimum-Jerk Robot Motion Generation*,
  2023 ([arXiv:2310.17274](https://arxiv.org/abs/2310.17274)).
* **ACT** (Action Chunking with Transformers): Zhao et al., *Learning
  Fine-Grained Bimanual Manipulation with Low-Cost Hardware*, RSS 2023
  ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)). The policy we trained.
* **Diffusion Policy**: Chi et al., *Diffusion Policy: Visuomotor Policy
  Learning via Action Diffusion*, RSS 2023
  ([arXiv:2303.04137](https://arxiv.org/abs/2303.04137)). The comparison policy.
* **LeRobot** (Hugging Face, [huggingface/lerobot](https://github.com/huggingface/lerobot)):
  the ACT and Diffusion Policy implementations and the dataset format (v3).
* **BrickGPT** and the **StableText2Brick** dataset: Pun et al., *Generating
  Physically Stable and Buildable Brick Structures from Text*, ICCV 2025
  ([arXiv:2505.05469](https://arxiv.org/abs/2505.05469),
  [AvaLovelace1/BrickGPT](https://github.com/AvaLovelace1/BrickGPT),
  [dataset](https://huggingface.co/datasets/AvaLovelace/StableText2Brick)):
  structure designs for the extra and out-of-distribution tasks
  (`run/brickgpt/`, `Multiple_Tasks/tasks/type2_gen/ood_*`).
* **Pinocchio** (rigid-body kinematics): the offline reachability and plate
  layout searches.
* **robomimic** (Mandlekar et al., CoRL 2021): its finding that validation loss
  does not pick the best imitation-learning checkpoint shaped our evaluation.

Compute: Google Cloud GPU VMs for the simulator, and a university Slurm
cluster with H100 GPUs for training.

## License

This repository uses the MIT license (see `LICENSE`). Some parts come from other
projects. The table shows where each part comes from; all of them are MIT too.

| part | origin | license |
|---|---|---|
| the controller, teacher, data, training and evaluation code, docs and figures | this project | MIT |
| the starter kit: `src/rocobrick/`, `run/main.py`, `run/demo.py`, `config/`, `tasks/`, the robot model in `robot_assets/` | the organizers' repository [rocochallenge/RoCo_BrickAssembly](https://github.com/rocochallenge/RoCo_BrickAssembly) (Intelligent Control Lab, CMU) | MIT |
| task designs taken from StableText2Brick or generated with BrickGPT (in `Multiple_Tasks/tasks/type2_gen/ood_*` and `show_*`) | [StableText2Brick](https://huggingface.co/datasets/AvaLovelace/StableText2Brick), [BrickGPT](https://github.com/AvaLovelace1/BrickGPT) | MIT |

Installed separately, not included here: BrickSim, Isaac Sim and Isaac Lab
(NVIDIA's license terms), cuRobo (Apache-2.0), LeRobot (Apache-2.0).
