# Results

All numbers come from runs in the simulator (Isaac Sim 5.1 + BrickSim) on one
NVIDIA RTX PRO 6000. A run builds one structure from an empty plate, brick by
brick, with the bricks starting loose in a bin.

## Evaluation protocol

* **Structures:** 5 structures that the policy never trained on: `type2/J`
  (starter task, 9 bricks), `type2_gen/hand_robot_01` (14), `proc_corner_012`
  (12), `proc_pyramid_006` (18), `proc_wall_000` (19). These are the 5
  validation structures of the training split (`train_policy.py` holds out
  one structure per family with seed 0, see [dataset.md](dataset.md)).
* **Noise:** the same perturbations as the training data (bin pose ±2.5 mm /
  ±2.5°, grasp offset ±2 mm, hand-over pose ±2.5 mm), drawn per noise seed.
  Seeds 11, 12, 13 (the data used 2 and 3).
* **One pass:** each brick gets one attempt (no retries); the run goes on after a
  failed brick. A brick whose support failed is skipped (it cannot stand), so an
  early failure costs every brick above it.
* **Metrics:** bricks placed (per brick), complete structures, and the
  competition's own scorer (`eval/scorer.py`: a brick counts only if it covers
  exactly the right grid cells).

## Final model

ACT, relative arm-joint actions, 8 px random-shift augmentation, step
1,050,000. 30 runs (5 structures × 3 seeds, twice):

| structure | bricks | placed |
|---|---:|---:|
| proc_pyramid_006 | 18 | 100/108 (93 %) |
| proc_corner_012 | 12 | 65/72 (90 %) |
| type2/J | 9 | 42/54 (78 %) |
| proc_wall_000 | 19 | 85/114 (75 %) |
| hand_robot_01 | 14 | 60/84 (71 %) |
| **all** | | **352/432 (81.5 %)** |

Competition score 83.0 %; 9 of 30 runs built the whole structure. In the
second set of 15 runs an extra retry rule was switched on (one more attempt
for a failed brick that others stand on); it fired once in those runs and is
not part of this repository. First set alone: 178/216 (82.4 %).

## Comparison (the first 15-run set)

| model | bricks | per brick | complete | competition | sideways error at contact (median) |
|---|---:|---:|---:|---:|---:|
| scripted teacher (controller alone, 7 runs) | 80/95 | 84.2 % | 3/7 | 85.1 % | - |
| **ACT, relative actions + augmentation, 1,050k** | **178/216** | **82.4 %** | **5/15** | **84.7 %** | **2.1 mm** |
| ACT, relative actions, 700k | 177/216 | 81.9 % | 3/15 | 81.2 % | 2.6 mm |
| ACT, relative + augmentation + 2× wrist images, 200k | 170/216 | 78.7 % | 2/15 | 81.7 % | 2.3 mm |

Earlier, shorter runs (seed 11, 5 runs each): ACT with absolute joint actions
72.2 % at 100k steps (6.9 mm sideways error), relative actions 70.8 % (2.6 mm);
Diffusion Policy 29 % (300k, even with inference fixes).

The learned policy is within 2 points of the scripted teacher it learned from.

## What made the difference

* **Relative actions.** Absolute joint targets are normalised by each joint's
  spread over the whole dataset (0.3-1.5 rad); a chunk relative to the joints of
  its own observation spreads 0.01-0.03 rad, so the same normalised error is
  30-100× smaller in radians. The sideways error at contact fell from ~7 mm to
  ~2 mm. Only the 14 arm joints are relative; the gripper, lift, torso and head
  stay absolute (an offset of a constant gripper command was 0.2 rad off).
* **The hybrid split.** The learned policy does only the approach to the seat
  (Segment B: hand-over pose to first contact). A replay test showed that the
  press does not work open loop, so the force-guided press stays with the
  controller.
* **Open-loop chunks.** ACT executes a whole 50-step chunk from the still
  hand-over pose. Temporal ensembling and replanning made it worse in the
  simulator although they looked fine offline.
* **A learning-rate cool-down.** ACT at lr 4e-5 (batch 32, fp32) became
  unstable late (gradient spikes near 1M steps); the final model continued from
  975k at lr 2e-5.

## What did not help

* Diffusion Policy (29 %): its chunks drifted sideways by ~20 mm.
* 2× upsampled wrist images: a lower validation loss, but it diverged twice and
  placed fewer bricks.
* Picking checkpoints by validation loss: the best-validation checkpoint was not
  the best in the simulator; checkpoints were chosen by bricks placed.

## Limits

* **Cascades dominate the losses.** Most lost bricks were never attempted: an
  early failed brick makes every brick above it unsupported. One run can swing
  by 10+ bricks (hand_robot_01, seed 12: 0/14 with the final model, 4/14 with
  the teacher).
* **Run-to-run variation.** Policy runs vary even with the same noise seed (the
  controller alone repeats exactly), so a few bricks of difference between models
  is within noise.
* **Simulation only.** No real robot was used.
