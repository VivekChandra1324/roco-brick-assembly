# Training curves

The charts below come from the training logs of the real runs (one H100 per run,
on a Slurm cluster). The logs are in [`media/training_logs/`](media/training_logs/),
reduced to one row per 5,000 steps. Redraw the charts with:

```
python docs/media/make_training_charts.py        (needs matplotlib)
```

All runs use the same split: 95 structures for training, 5 whole structures held
out for validation (79 episodes; the 5 evaluation structures of [results.md](results.md)).
So every validation curve here is measured on structures the model never saw.

## The final model

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="media/training_final_dark.png">
    <img src="media/training_final_light.png" alt="Training of the final ACT model: training L1 loss falls from 0.09 to 0.004; validation L1 loss reaches about 0.03 early and then rises slowly; the gradient norm becomes spiky after about 750k steps; the learning rate is 4e-5 until 975k, then 2e-5. The chosen checkpoint is at 1.05M steps." width="820">
  </picture>
</p>

ACT, actions relative to the current joints, image augmentation (random shift of
up to 8 pixels), batch 32, fp32, constant learning rate.

* **Loss.** ACT is trained with an L1 loss on the normalised action chunk (plus a
  small KL term of its VAE). The training loss keeps falling. The validation loss
  stays near 0.03 from ~50k to ~700k steps (lowest 0.029 at 625k) and then rises
  slowly: the model starts to fit the training structures more closely than new ones.
* **Learning rate.** At 4e-5 the run became unstable after ~750k steps: the
  largest gradient norm, below 7 until then, began to spike, and reached 135
  just after 975k. We restarted from the 975k checkpoint at **2e-5** (a
  learning-rate cool-down). The training loss dropped at once.
* **The chosen checkpoint (1.05M steps) is not the lowest validation loss.** We
  kept a checkpoint every 10k steps and tested candidates in the simulator. The
  one that placed the most bricks was 1.05M. Validation loss measures how close
  the action is on average; the simulator rewards a few millimetres of precision
  at contact, which the average hides. This matches what others report for
  imitation learning in robotics (robomimic; the Diffusion Policy paper).

## The ACT variants

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="media/act_variants_dark.png">
    <img src="media/act_variants_light.png" alt="Validation L1 loss of three ACT variants: relative actions alone stays near 0.052; with image augmentation it reaches about 0.03; with 2x wrist images it is slightly lower. The learning-rate panel shows each run's restarts at lower learning rates." width="820">
  </picture>
</p>

| variant | validation L1 (best) | bricks placed in the simulator |
|---|---:|---:|
| relative actions | 0.052 | 81.9 % (700k) |
| + image augmentation (**final**) | 0.029 | **82.4 %** (1.05M) |
| + augmentation + 2× wrist images | 0.028 | 78.7 % (200k) |

* Image augmentation lowered the validation loss a lot (0.052 -> 0.029) but
  added only half a point in the simulator.
* Upsampling the wrist cameras 2× gave the lowest validation loss of all, but it
  diverged twice (restarted at 2e-5, then at 1e-5) and placed **fewer** bricks.
  Again: a lower validation loss did not mean a better policy.

## Diffusion Policy (MSE loss)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="media/diffusion_dark.png">
    <img src="media/diffusion_light.png" alt="Diffusion Policy: training MSE loss falls to 0.0007; validation MSE loss reaches 0.002 near 50k steps and then rises slowly. The learning rate warms up, then follows a cosine decay from 1e-4." width="820">
  </picture>
</p>

Diffusion Policy is trained with an MSE loss: it predicts the noise that was
added to the action chunk. The learning rate warms up and then follows a cosine
decay from 1e-4. Its losses are on a different scale from ACT's and cannot be
compared with them. Its validation MSE was lowest at 45k steps (0.0021) and then rose slowly.

In the simulator it placed only **29 %** of the bricks: its action chunks
drifted sideways by ~20 mm, far more than the ~2 mm the LEGO studs allow.
A small loss on noise prediction did not turn into precise motion.

## Training speed

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="media/training_speed_dark.png">
    <img src="media/training_speed_light.png" alt="ACT seconds per training step on one H100: 2.0 s with the LeRobot loader reading from the shared file system, 0.096 s with frames on the node's local disk, 0.044 s with the vectorised batch loader." width="820">
  </picture>
</p>

The first ACT run spent 98 % of each step waiting for data: the video frames were
read one by one from the cluster's shared file system. Two changes fixed it:

1. copy the pre-decoded frames to the compute node's local NVMe disk at the start
   of the job (87 GB in under 2 minutes): 2.0 -> 0.096 s per step;
2. replace the per-sample loader with a vectorised batch loader
   ([`run/hpc/fast_loader.py`](../run/hpc/fast_loader.py)): 0.096 -> 0.044 s per step.

Together: **45× faster** (data wait 98 % -> 1.4 %). This is what made the 1.75M
steps of the final run possible in the cluster's job time limits.
