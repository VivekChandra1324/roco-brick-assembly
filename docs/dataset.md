# The dataset

1,629 episodes, 134,346 frames, LeRobot v3.0 format, 30 fps. One episode is
**one brick's Segment B**: from the still hand-over pose above the seat to the
first contact with the seat, recorded from the scripted teacher.

On Hugging Face: `VivekChandra/roco-brick-assembly-dataset` (one folder per
part; load a part with `LeRobotDataset("roco/<part>", root=<folder>, video_backend="pyav")`;
TorchCodec 0.10 does not work with torch 2.7).

## Parts

| part | episodes | frames | structures |
|---|---:|---:|---|
| `c1s2_cmd_b` | 208 | 17,145 | 17 starter type2 tasks (`Multiple_Tasks/tasks/type2`; the ones with a complete chain), teacher noise seed 2 |
| `c1s3_cmd_b` | 196 | 16,219 | the same tasks, noise seed 3 |
| `g1s2_cmd_b` | 1,002 | 82,576 | 70 procedural structures (`type2_gen/proc_*`), seed 2 |
| `hand2_cmd_b` | 223 | 18,406 | 13 hand-designed structures (`type2_gen/hand_*`), seed 2 |

Only complete chains are in it: for each structure, the successful attempt of
every brick, in the scene that brick really had (`run/phase1/episode_chain.py`).

## Features

| key | shape | what |
|---|---|---|
| `observation.state` | 24 | the 23 measured joint positions (`JOINT_NAMES` order) + the press force (0 before contact) |
| `observation.environment_state` | 11 | the seat pose and the pick pose in the tool frame (dx, dy, dz, sin yaw, cos yaw each) + the arm (+1 right, -1 left) |
| `action` | 23 | the joint commands of the next control row (`action[i] = q_cmd[i + 1]`) |
| `observation.images.workspace` | 240×320×3 | the workspace camera, dimmed outside the target brick and its seat |
| `observation.images.wrist_left`, `wrist_right` | 240×320×3 | the two wrist cameras |

Videos are AV1. The training pairs joint state row i with image row i + 1 (the
renderer lags one row). At inference a controller cannot look ahead, so the
newest image is one row old; this is the one known difference between training
and inference (`run/phase1/policy_runner.py`).

## Splits

**Held out from training.** `run/hpc/train_policy.py` holds out whole
structures, never single episodes: one structure per family (starter, corner,
pyramid, wall, hand) picked with seed 0 — `type2/J`, `proc_corner_012`,
`proc_pyramid_006`, `proc_wall_000`, `hand_robot_01` (79 episodes, 4.9 %). The
policy is evaluated in the simulator on exactly these 5 structures. They are
in the dataset files (their `source.json` says `train`), so a different
training script must hold them out itself.

**Never recorded.** The last 2 procedural structures per family, the
hand-designed held-out ones (`hand_arch_*`, `hand_wall_*`) and the other
generated test sets are refused by `to_lerobot.py` (`source.json` `use: test`).

## How it was made

1. The teacher builds each structure with noise and retries, recording every
   control row (`run/phase1/teacher_task.sh ... RECORD_DEMO=1 ...`).
2. `run/phase1/to_lerobot.py run/tasks <out> --chain <label> --target cmd --segment b`
   joins each structure's attempts into one chain and writes the LeRobot dataset.
3. `run/phase1/eval_lerobot.py <out>` checks it (frame counts, timing, action
   labels, video round trip).

For training, the frames are decoded once to `.npy` arrays
(`run/hpc/decode_frames.py`; about 690 KB per frame for the 3 cameras, ~93 GB in
all) because a GPU job with few CPUs cannot decode 3 AV1 videos per sample fast
enough.
