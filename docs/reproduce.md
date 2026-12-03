# Reproduce the results

The whole chain, in the order it was run. Set up the simulator machine first
([setup.md](setup.md)). Times are for one RTX PRO 6000 (simulator) and one H100
(training).

| step | what | output | time |
|---|---|---|---|
| 1 | the task structures | `Multiple_Tasks/tasks/type2_gen/` (already in the repo) | 1 min |
| 2 | record demonstrations with the teacher | `run/tasks/<task>/<run>/` with `demos/` | ~10-25 min per structure, 4 in parallel |
| 3 | convert to a LeRobot dataset and check it | `data/lerobot/<part>/` | minutes per part |
| 4 | decode the camera frames once | `data/frames/<part>/*.npy` | ~2 min per 17k frames on 60 CPUs |
| 5 | train ACT | `runs/<name>/checkpoints/<step>/` | ~11 h to 1M steps |
| 6 | evaluate in the simulator | `run/tasks/EVAL_*.md` | ~15 min per run, 4 in parallel |

Shortcut: the dataset and the final checkpoint are on Hugging Face; skip to
step 4 (dataset) or step 6 (checkpoint).

## 1. Task structures

The 30 starter type2 tasks are in `Multiple_Tasks/tasks/type2/`. The generated
structures are in `Multiple_Tasks/tasks/type2_gen/`:

```bash
python run/brickgpt/proc_gen.py           # 80 procedural structures -> datasets/procedural/proc_structures.jsonl
python run/brickgpt/make_tasks.py proc    # -> Multiple_Tasks/tasks/type2_gen/proc_*  (identical to the committed files)
python run/brickgpt/hand_gen.py           # hand-style families -> datasets/brickgpt_showcase/hand_gen.jsonl
python run/brickgpt/make_tasks.py hand
```

`proc_gen.py` reproduces the committed procedural structures exactly. The
committed hand-designed structures (`hand_*`) came from an earlier version of
`hand_gen.py`; today's version makes the same families but not the identical
designs, so use the committed folders to reproduce the dataset.

Each `source.json` says how a structure may be used: `train`, `train candidate`
or `test ...` (never recorded for training).

## 2. Record demonstrations

One structure, with the noise and recording settings of the dataset:

```bash
REC="RECORD_DEMO=1 WORKSPACE_CAM=1 RECORD_MASKS=1 RECORD_MASK_CAMS=Workspace_Camera,Wrist_Left_Camera,Wrist_Right_Camera RECORD_CODEC=h264 RECORD_FULL=1"
NOISE="TEACHER_SEED=2 BIN_NOISE_MM=2.5 BIN_NOISE_DEG=2.5 GRASP_NOISE_MM=2 GRASP_NOISE_DEG=0 HANDOVER_NOISE_MM=2.5 PLACE_TILT_MAX_DEG=5"
run/phase1/teacher_task.sh type2_gen/proc_wall_001 g1s2 $REC $NOISE
```

The teacher builds the structure once (`run_task.sh ... STOP_ON_FAIL=1`), then
retries each failed brick up to twice from a snapshot of the scene before it
(`retry_task.sh`, attempts chosen by `retry_diagnose.py`), and continues the
structure after a fix. The parts of the dataset:

| part | structures | label | `TEACHER_SEED` |
|---|---|---|---|
| `c1s2_cmd_b` | `type2/<name>` (the 30 starter tasks) | `c1s2` | 2 |
| `c1s3_cmd_b` | the same | `c1s3` | 3 |
| `g1s2_cmd_b` | `type2_gen/proc_*` with `"split": "train"` (70) | `g1s2` | 2 |
| `hand2_cmd_b` | `type2_gen/hand_*` with `"split": "train"` (13 complete) | `hand2` | 2 |

Runs are slow but independent: run up to 4 at once on one GPU
(`KIT_START_GAP=45` keeps two simulators from starting at the same moment).

## 3. Convert and check

```bash
python run/phase1/to_lerobot.py run/tasks data/lerobot/g1s2_cmd_b --chain g1s2 --target cmd --segment b
python run/phase1/eval_lerobot.py data/lerobot/g1s2_cmd_b --out data/lerobot/g1s2_cmd_b.check.md
```

`--chain g1s2` joins each structure's first pass and its retries (`g1s2rt*`)
into one chain and keeps only the successful attempt of each brick. Test
structures are refused. The check must end with 0 failed.

## 4. Decode the frames

```bash
python run/hpc/decode_frames.py data/lerobot/g1s2_cmd_b data/frames/g1s2_cmd_b --workers 60
```

On a Slurm cluster: `run/hpc/decode.sbatch` (see `run/hpc/env.sh`).

## 5. Train

In the training container (`run/hpc/lerobot.def`: CUDA 12.8, LeRobot 0.4.4,
torch 2.7) or any environment with those versions:

```bash
python run/hpc/train_policy.py --policy act --loader fast --rel-actions --aug-shift 8 --lr 4e-5 \
    --steps 975000 --data data/lerobot --frames data/frames --out runs/act_relm_aug
python run/hpc/train_policy.py --policy act --loader fast --rel-actions --aug-shift 8 --lr 2e-5 \
    --steps 1050000 --data data/lerobot --frames data/frames --out runs/act_relm_aug_b \
    --init-from runs/act_relm_aug/checkpoints/0975000
```

The script holds out 5 whole structures for validation (`<out>/split.json`).
On a Slurm GPU node: `run/hpc/train_node.sh` (frames copied to the node's local
disk first; reading them from a shared file system starved the GPU).

## 6. Evaluate

```bash
EVAL_SEEDS="11 12 13" run/phase1/eval_policies.sh 4 final=$PWD/runs/act_relm_aug_b/checkpoints/1050000 -- \
    type2/J type2_gen/hand_robot_01 type2_gen/proc_corner_012 type2_gen/proc_pyramid_006 type2_gen/proc_wall_000
python run/phase1/eval_summary.py --out run/tasks/EVAL_mine.md
```

`name=none` instead of a checkpoint runs the controller alone under the same
settings (the teacher's score). Each run records per-brick results and a video;
`eval_summary.py` writes the table of [results.md](results.md).
