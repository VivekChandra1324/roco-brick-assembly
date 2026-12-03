# Setup

## The simulator machine

| | used for the results |
|---|---|
| OS | Ubuntu 22.04, x86_64 |
| GPU | NVIDIA RTX PRO 6000 Blackwell (96 GB), driver 580.159 (CUDA 12.8 builds of PyTorch) |
| CPU / RAM | 48 vCPUs, 176 GiB (GCP `g4-standard-48`); 4 simulators ran in parallel |
| disk | ~30 GB for the two Python environments (21 + 7.4 GB), plus ~20 MB per recorded brick |

Isaac Sim needs an RTX GPU (it does not run on data-center GPUs without RT cores,
such as the A100 or H100); BrickSim is Linux only.

### 1. The main environment (Isaac Sim, Isaac Lab, BrickSim, LeRobot)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/VivekChandra1324/roco-brick-assembly.git && cd roco-brick-assembly
uv sync --locked          # Python 3.11, Isaac Sim 5.1.0, Isaac Lab 2.3.2, BrickSim 0.1.0.dev570,
                          # LeRobot 0.4.4, torch 2.7.0+cu128 (pinned in uv.lock)
export OMNI_KIT_ACCEPT_EULA=YES   # accept the NVIDIA Omniverse license (run_gate.sh sets it for every run)
uv run bricksim ./run/demo.py     # the organizers' demo: opens the scene and moves the robot
```

The first start of Isaac Sim compiles shaders and caches extensions, so it is
much slower than later starts. Runs are headless (`xvfb-run`):

```bash
sudo apt-get install -y xvfb ffmpeg
```

### 2. The cuRobo planner environment

cuRobo runs as a separate server process in its own environment (it needs a
different Python stack than Isaac Sim):

```bash
run/setup/install_curobo.sh       # ~/curobo-src at the fixed commit + ~/.venv-curobo
```

`run/phase1/start_gate_server.sh` starts the server (every run script calls it
when it is not running). Before the first run on a new machine, start it once
and wait until its log shows `[curobo-server] READY`: the first start compiles the GPU
kernels (NVIDIA Warp) and can take minutes; a run started before that finds no
planner.

### 3. Check

```bash
RUN_TESTS_PYTHON=.venv/bin/python scripts/run_tests.sh    # the full unit-test set
run/phase1/run_task.sh type2/18 check PRESET=v1            # a 4-brick task with the controller alone
tail -3 run/tasks/type2_18/INDEX.md                        # "4 of 4", competition 4/4
```

## The training machine

An NVIDIA GPU with CUDA 12.8 trains ACT (batch 32). The results were trained on
H100s of a Slurm cluster in an Apptainer container:

```bash
apptainer build lerobot.sif run/hpc/lerobot.def    # or: sbatch -A <account> run/hpc/build.sbatch
apptainer exec --nv lerobot.sif python run/hpc/train_policy.py --help
```

Without a container: Python 3.11, `torch==2.7.0` and `torchvision==0.22.0` from
the cu128 index, `lerobot==0.4.4`, `wandb` (optional).

## Without a GPU

The unit tests run on any OS:

```bash
scripts/run_tests.sh        # creates .venv-test from requirements-test.txt
```

## Changes to the starter kit

One line: in `robot_assets/DexMate/vega_1u_gripper.urdf` the left arm's
`L_arm_j3` limit is ±3.071 rad (it was ±3.15), the value of the right arm and of
the simulator's USD model. With ±3.15 the planner could choose angles the
simulator does not reach.
