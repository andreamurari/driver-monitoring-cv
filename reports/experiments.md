# Experiment log

Each row points to a config, a commit and a seed. Classifier metrics are on the
**validation** drivers (4 people), which were also used to pick the best epoch, so they
are slightly optimistic. The test set is used once, at the end of the project.

| Date | Run | Config | Commit | Seed | Split | Best epoch | Val log-loss | Val acc | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 2026-11-18 | resnet18_driver_s0 | configs/resnet18.yaml | 1b2228e | 0 | by driver | 7 | 0.4195 | 0.866 | baseline |
| 2026-11-18 | resnet18_random_s0 | configs/resnet18.yaml + `split: random` | 1b2228e | 0 | random by image | n/a | 0.0165 | 0.996 | leakage experiment only |
| 2026-11-18 | resnet18_driver_s1 | configs/resnet18_s1.yaml | a243f03 | 1 | by driver | 8 | 0.5156 | 0.844 | seed noise |
| 2026-11-18 | resnet18_aug-none_s0 | configs/resnet18_aug-none.yaml | a243f03 | 0 | by driver | 7 | 0.6820 | 0.778 | ablation: no augmentation |
| 2026-11-18 | resnet18_aug-flip_s0 | configs/resnet18_aug-flip.yaml | a243f03 | 0 | by driver | 8 | 0.4904 | 0.834 | ablation: flip, inconclusive |
| 2026-11-18 | resnet18_320_s0 | configs/resnet18_320.yaml | a243f03 | 0 | by driver | 7 | 0.2763 | 0.912 | best so far, new baseline |
| 2026-11-18 | resnet50_s0 | configs/resnet50.yaml | a243f03 | 0 | by driver | 4 | 0.5255 | 0.820 | overfits after epoch 4 |
| 2026-11-19 | vit_s16_s0 | configs/vit_s16.yaml | 8ef51d5 | 0 | by driver | 8 | 0.3600 | 0.903 | ViT recipe (lr 5e-5, wd 0.05) |
| 2026-11-19 | vit_s16_s1 | configs/vit_s16_s1.yaml | d61befa | 1 | by driver | 6 | 0.3468 | 0.896 | ViT seed noise |
| 2026-12-01 | resnet18_320_s1 | configs/resnet18_320_s1.yaml | ef158d7 | 1 | by driver | 4 | 0.3028 | 0.904 | 320 seed noise (gap 0.027) |

Environment: Kaggle, 1× Tesla T4, batch 64, 224 letterbox, 3 head epochs (lr 1e-3) +
5 fine-tuning epochs (lr 1e-4), AdamW, cosine schedule, no label smoothing.
Full metrics in `reports/metrics/`.

## Day 2: baseline and leakage

- **Leakage:** same model and config, only the split changes. With the split by driver
  (18 drivers in training, 4 unseen in validation) accuracy is 0.866; with a random split
  by image it reaches 0.996. The second number is inflated: every validation driver also
  appears in training, with near-identical frames, so the model recognises instead of
  generalising. A real system sees new people: the number to report is 0.866.
- **Head phase vs fine-tuning:** with the backbone frozen, validation accuracy stops at
  about 0.51; after fine-tuning it reaches 0.866. ImageNet features alone cannot separate
  very similar postures (phone in the right or left hand, phone or drink): the backbone
  has to adapt and learn to look at hands and objects.
- **Overfitting:** train accuracy 1.000 vs validation 0.866. Validation loss is lowest at
  epoch 7 (0.4195) and rises at epoch 8 (0.4404); the saved checkpoint is epoch 7. With
  train accuracy already at 100%, more epochs would not help: more regularisation and
  augmentation are needed (day 3), not longer training.
- **Noise:** the 1+1-epoch smoke test had scored 0.885, more than the full run (0.866).
  With only 4 validation drivers a 2-point difference can depend on who those drivers
  are: a single number is not enough to compare two configurations. More seeds are
  needed and, later, a grouped cross-validation.
- **Timing:** about 60 s per epoch with the backbone frozen and 68 s with full
  fine-tuning, even though the second updates thousands of times more parameters. The
  bottleneck is not the GPU but data loading on the CPU (reading and decoding 640x480
  JPEGs, resizing, augmentation). Possible fix: pre-resize the images.

## Day 3: ablations

Each run changes one thing relative to the baseline `resnet18_driver_s0`.
Main metric: validation log-loss (accuracy for reference).

| Run | What changes | Prediction | Result |
|---|---|---|---|
| resnet18_driver_s1 | seed 1 | similar | similar: measures the noise |
| resnet18_aug-none_s0 | no augmentation | worse | worse |
| resnet18_aug-flip_s0 | standard + flip with label swap | better | inconclusive |
| resnet18_320_s0 | resolution 320 | better | better |
| resnet50_s0 | ResNet50 | better | refuted: not better |

- **Noise (seed 0 vs seed 1):** same config; only the head's initial weights, the batch
  order and the augmentation draws change. Log-loss goes from 0.420 to 0.516 and accuracy
  from 0.866 to 0.844. A difference of this size (about 0.1 log-loss, 2 accuracy points)
  is not enough to call one configuration better. Two seeds underestimate the true noise:
  important decisions need more.
- **Augmentation:** without augmentation, log-loss rises to 0.682 and accuracy drops to
  0.778, well beyond the noise: with only 18 training drivers the model memorises (train
  accuracy 1.000), and colour and geometric augmentation is necessary. Flip with label
  swap gives 0.490 log-loss (better than seed 1) but 0.834 accuracy (one point below both
  seeds): the two metrics disagree and the difference is small, so the result is
  inconclusive.
- **Resolution:** at 320 (letterbox, long side 320) log-loss drops to 0.276 and accuracy
  rises to 0.912, well beyond the noise. It is the clearest result of the day: small
  details such as the phone, hands and cup take few pixels and get lost at 224. Cost:
  about twice the pixels per image, so slower training and inference.
- **ResNet50:** the best checkpoint is at epoch 4, the first fine-tuning epoch (0.526);
  afterwards validation loss climbs to 0.612 while train accuracy approaches 1.0. It
  overfits: 23 million parameters vs 11, with the same 18 drivers and the same learning
  rate. Compared with seed 1 the difference is within the noise: the "better" prediction
  is refuted, but it is not shown to be worse. With this recipe a larger model does not
  help; it would need a lower learning rate, fewer epochs or more regularisation.

## Day 4: ViT-S/16 vs ResNet

ViT-S/16 (`vit_small_patch16_224.augreg_in21k_ft_in1k`, timm) with the same pipeline as
the 224 baseline. Each model gets its standard recipe: the normalisation of its own
pretraining (ViT: mean/std 0.5) and, for the ViT, fine-tuning with lr 5e-5 and weight
decay 0.05.

Prediction: uncertain. First "ResNet18 stays better, too little data for a ViT", then
"20,000 images might be enough for fine-tuning". For seed 1: similar to seed 0.

| Model | Resolution | Params | Val log-loss (seed 0 / 1) | Val acc (seed 0 / 1) | CPU latency, median (p95) | s/epoch fine-tuning (T4) |
|---|---|---|---|---|---|---|
| ResNet18 | 224 | 11.2 M | 0.420 / 0.516 | 0.866 / 0.844 | 27 ms (29) | ~68 |
| ViT-S/16 | 224 | 21.7 M | 0.360 / 0.347 | 0.903 / 0.896 | 59 ms (62) | ~188 |
| ResNet50 | 224 | 23.5 M | 0.526 / n/a | 0.820 / n/a | 60 ms (63) | n/a |
| ResNet18 | 320 | 11.2 M | 0.276 / n/a | 0.912 / n/a | 50 ms (53) | n/a |

Latency: `python -m dms.benchmark`, batch 1, 4 threads, 100 runs after 20 warm-up runs,
laptop on mains power (on battery the times double and fluctuate). Details in
`reports/latency.json`.

- **Accuracy:** at 224 the ViT beats ResNet18 on both seeds and both metrics: log-loss
  0.360 and 0.347 vs 0.420 and 0.516, accuracy 0.903 and 0.896 vs 0.866 and 0.844. With a
  single seed the difference from the ResNet (0.06) was within the noise; the second seed
  confirms it. The gap between the two seeds is also much smaller (0.013 vs 0.096). The
  "too little data for a ViT" prediction is refuted: ImageNet-21k pretraining makes up for
  the 18 training drivers. The best model is still ResNet18 at 320 (0.276, one seed), and
  the ViT at 320 has not been tried.
- **Head phase:** with the backbone frozen the ViT reaches 0.63-0.64 validation accuracy,
  ResNet18 about 0.51. The pretrained ViT features already suit the task better before
  fine-tuning.
- **Noisy curves:** the ViT's validation loss swings during fine-tuning (seed 1: 0.37,
  0.61, 0.35, 0.42, 0.38). The best checkpoint is picked on the same validation set, so
  the reported number is somewhat optimistic, more so than for smooth curves.
- **Latency and cost:** on CPU the ViT takes 59 ms per image, like ResNet50 (60 ms) with a
  similar parameter count, and twice ResNet18 (27 ms). The parameter count alone does not
  decide speed. In training the ViT costs almost 3 times ResNet18 on a T4 (188 vs 68 s per
  fine-tuning epoch): with the ResNet the bottleneck was data loading, with the ViT it is
  the GPU. ResNet18 at 320 is both more accurate (one seed) and faster (50 ms) than the
  ViT at 224.
- **Limits of the comparison:** different recipes (standard normalisation, lr and weight
  decay for each model), so the measured gap also includes hyperparameters; only 2 seeds;
  4 validation drivers; checkpoint chosen on the same validation set. The final word will
  come from the test set and a grouped cross-validation.

## Day 7: first detector

| Date | Run | Config | Commit | Seed | Data | Test mAP@0.5 | Test mAP@0.5:0.95 | AP@0.5 phone / cup / hand / face |
|---|---|---|---|---|---|---|---|---|
| 2026-11-25 | yolo11n_batch1_s0 | configs/yolo11n.yaml | 254326b | 0 | 146 annotated images (100 / 23 / 23) | 0.741 | 0.380 | 0.663 / 0.587 / 0.950 / 0.764 |

YOLO11n fine-tuned from COCO weights, 640 px, 60 epochs, trained on CPU in 25 minutes;
the best checkpoint (on validation) is evaluated once on the detector's test split (23
images of the 4 test drivers).

- **Prediction confirmed:** hands and faces best, phones and cups worst. Phones and cups
  are small, have few examples (8 and 7 in the test split) and cups are often white on a
  bright background.
- **Small test split:** one phone found or missed moves its AP a lot; these numbers are a
  first estimate.
- **Faces:** AP 0.96 on validation but 0.76 on test; to be checked per driver.
- **Still improving:** validation mAP was still rising at epoch 60.

## Day 8: second annotation batch, and a contaminated test set

Targeted batch of 108 images from c1-c4 and c6 (phones and cups), pre-labelled by the
day-7 detector instead of YOLO-COCO + MediaPipe. Dataset: 254 images (172 / 41 / 41).

### Correcting own-model pre-labels

| Class | Kept | Deleted | Added | Moved |
|---|---|---|---|---|
| phone | 74 | 2 | 15 | 0 |
| cup | 65 | 3 | 4 | 0 |
| hand | 218 | 2 | 3 | 1 |
| face | 107 | 4 | 2 | 0 |

76 of 108 images were accepted without changes. Prediction "fewer corrections than batch 1"
confirmed; "mostly cups" refuted: the old detector mostly missed phones.

### The test set was contaminated

The 18 test images of batch 2 were also pre-labelled by the day-7 detector, and mostly
accepted unchanged. On them the old model was scored partly against its own predictions:

| Test subset | Labels | Old model mAP@0.5 | Old model mAP@0.5:0.95 |
|---|---|---|---|
| batch 1 (23 img) | COCO/MediaPipe draft, corrected | 0.741 | 0.380 |
| batch 2 (18 img) | own-model draft, corrected | 0.929 | **0.729** |
| batch 2 (18 img) | re-annotated from a COCO/MediaPipe draft | 0.802 | 0.432 |

On the contaminated test the new model looked worse on mAP@0.5:0.95 in every class (0.480
vs 0.535), including hands and faces that batch 2 did not target. The 18 images were
re-annotated with the batch-1 protocol (`scripts/subset_test.py` builds per-batch test
subsets). **Rule from now on: test images are never pre-labelled by a model under
evaluation, or by one of its ancestors.** It is the same kind of leakage as the random
split of day 2, through the labels instead of the images.

### Results on the clean test (41 images)

| Date | Run | Config | Commit | Seed | Train data | Test mAP@0.5 | Test mAP@0.5:0.95 | AP@0.5 phone / cup / hand / face |
|---|---|---|---|---|---|---|---|---|
| 2026-11-25 | yolo11n_batch1_s0 (re-evaluated) | configs/yolo11n.yaml | 254326b | 0 | 100 images | 0.752 | 0.392 | 0.555 / 0.684 / 0.960 / 0.810 |
| 2026-11-27 | yolo11n_batch2_s0 | configs/yolo11n_batch2.yaml | b6e6552 + config | 0 | 172 images | **0.789** | 0.376 | 0.638 / 0.752 / 0.940 / 0.827 |
| 2026-11-27 | yolo11n_batch2_s1 | configs/yolo11n_batch2_s1.yaml | 2950acb + config | 1 | 172 images | 0.773 | 0.375 | 0.576 / 0.735 / 0.953 / 0.829 |
| 2026-11-27 | yolo11n_batch1_s1 | configs/yolo11n_batch1_s1.yaml | 57f4ea8 | 1 | 100 images | 0.709 | 0.319 | 0.458 / 0.627 / 0.942 / 0.809 |

Metrics: `reports/metrics/yolo11n_batch1_s0_test41.json`, `yolo11n_batch2_s0_test.json`,
`yolo11n_batch2_s1_test.json`
(`train_yolo --eval-only` re-evaluates a trained model when the test set changes).

- **Seed noise:** mAP@0.5 0.789 and 0.773 (gap 0.016). Per class the phone moves most
  (0.638 vs 0.576: fewest boxes, most ambiguous), hands and faces barely move.
- **Batch 2 helps: +0.05 mAP@0.5** on the mean of two seeds per model (0.781 vs 0.731), and
  both batch-2 seeds beat both batch-1 seeds. The gain comes from the two targeted classes
  (phone +0.10, cup +0.09 on the means). The batch-1 model is also less stable across seeds
  (gap 0.043 vs 0.016): fewer training images, more noise.
- **mAP@0.5:0.95 -0.016**: within label noise (next point).
- **Face recall drops** in the Ultralytics summary (0.80 to 0.71 and 0.69, both seeds). The
  error analysis below shows it is 2 faces out of 41 at a fixed threshold: not a real effect.
- **Still improving:** validation mAP@0.5 was still rising at epoch 60 (0.84).

### Annotator consistency

The same 18 test images, annotated twice by the same person (own-model draft vs
COCO/MediaPipe draft), boxes matched by class and IoU >= 0.3:

| Class | Matched | Mean IoU | IoU < 0.75 | Only in 1st | Only in 2nd |
|---|---|---|---|---|---|
| phone | 12 | 0.64 | 9 | 2 | 5 |
| cup | 5 | 0.75 | 2 | 3 | 1 |
| hand | 36 | 0.76 | 17 | 0 | 0 |
| face | 18 | 0.75 | 10 | 0 | 0 |
| all | 71 | 0.73 | 38 | | |

- **Label noise caps mAP@0.5:0.95:** the annotator agrees with themselves at IoU 0.73 on
  average, more than half the time below 0.75. Above that threshold the metric measures
  label noise more than the model. **mAP@0.5 is the main detector metric from now on**;
  mAP@0.5:0.95 is reported with this caveat.
- **Anchoring hides objects:** starting from the own-model draft, 5 phones were missed,
  despite the 15 added by hand. Objects the draft does not propose are easy to overlook.
- **Phones are the most ambiguous class** (IoU 0.64: partly hidden by the hand, at the
  ear), and also the class where the detectors do worst.

### Detector error analysis

`python -m dms.detection.error_analysis --run <run>`: every true box and prediction (conf >=
0.25) gets one type: tp (same class, IoU >= 0.5), localization (same class, IoU 0.1-0.5),
wrong class, missed, background false positive. Per-box rows in
`reports/metrics/<run>_test_errors.csv`.

True boxes by type (old model / new model seed 0 / seed 1):

| Class | tp | localization | missed |
|---|---|---|---|
| phone (25) | 12 / 17 / 16 | 1 / 2 / 3 | 12 / 6 / 6 |
| cup (13) | 9 / 10 / 10 | 1 / 0 / 0 | 3 / 3 / 3 |
| hand (78) | 73 / 74 / 71 | 2 / 1 / 3 | 3 / 3 / 4 |
| face (41) | 33 / 31 / 31 | 2 / 3 / 3 | 6 / 7 / 7 |

Background false positives: 7 / 8 / 7. No wrong-class errors.

Recall per test driver (number of true boxes in brackets), new model seed 0:

| Driver | phone | cup | hand | face |
|---|---|---|---|---|
| p002 | 0.73 (11) | 0.50 (6) | 1.00 (31) | 0.94 (17) |
| p047 | 0.40 (5) | 1.00 (2) | 1.00 (12) | 1.00 (6) |
| p052 | - | 1.00 (3) | 1.00 (6) | 0.67 (3) |
| p072 | 0.78 (9) | 1.00 (2) | 0.86 (29) | **0.47 (15)** |

- **Batch 2 halved missed phones** (12 to 6), the gain behind the higher mAP@0.5. Cups and
  hands do not change.
- **Errors are misses, not misplaced boxes:** localization errors are few (6-9 of 157)
  and there are no class confusions. The detector either sees an object or not.
- **The face problem is one driver.** 7 to 9 of the 8-10 face errors in every model are
  driver p072 (face recall 0.40-0.53, against 0.94-1.00 for p002 and p047). The old model
  fails on the same driver, so batch 2 did not cause it. The face is in profile, against
  an overexposed side window, partly covered by long hair and close to the top edge of the
  frame. The 18 training drivers include few faces like this; MediaPipe also missed most
  such faces in the pre-labels, so they were drawn by hand.
- **Bias check (planned on day 6):** p072 is also a heavier-set driver, one of the groups
  where the pre-labels were expected to be weaker. With 4 test drivers we cannot separate
  pose, lighting and body type: this is a hypothesis for more drivers or a grouped
  cross-validation, not a conclusion.
- Phones of p072: recall 0.22 with the old model, 0.67-0.78 with the new one; batch 2
  helped most on the hardest driver.

### Detector ablations: resolution and model size

One change at a time from yolo11n_batch2_s0 (640 px, 2.6 M parameters, mAP@0.5 0.789; seed
gap 0.016). Inference time: Ultralytics test-time measure, CPU, batch 1.

| Run | Config | Commit | Change | Test mAP@0.5 | Test mAP@0.5:0.95 | AP@0.5 phone / cup / hand / face | Inference |
|---|---|---|---|---|---|---|---|
| yolo11n_batch2_960_s0 | configs/yolo11n_batch2_960.yaml | 57f4ea8 | imgsz 960 | 0.793 | 0.365 | 0.647 / 0.758 / 0.953 / 0.816 | 82 ms |
| yolo11s_batch2_s0 | configs/yolo11s_batch2.yaml | 57f4ea8 | yolo11s, 9.4 M params | 0.769 | 0.368 | 0.571 / 0.764 / 0.959 / 0.783 | 99 ms |

Reference yolo11n at 640: 36 ms.

- **960 px: no gain** (+0.004, a quarter of the seed gap) for 2.3x the inference time and
  2.2x the training time. The images are 640 px wide: going to 960 upscales them and adds
  no detail, so small phones and cups do not get easier.
- **yolo11s: no gain** (-0.020, about one seed gap) for 2.8x the inference time. It stopped
  early, best epoch 37 (patience 15): 3.6x the parameters on 172 images.
- **Conclusion:** at this size the detector is limited by data, not by model capacity or
  resolution. Batch 2 (+72 training images) moved mAP@0.5 by 0.05; the two ablations did
  not move it at all. The working detector stays **yolo11n at 640 px, trained on both
  batches**; the next gains have to come from data (faces in profile, phones).

## Day 9: does the detector help the classifier?

**Hypothesis.** At 320 px the classifier sees phones, cups and hands as a few dozen pixels.
Giving it what the detector finds should help the classes decided by small objects
(c1-c4 texting and phone calls, c6 drinking).

**Ablation ladder**, one step at a time, all on the 320 letterbox ResNet18 recipe:

1. Baseline: ResNet18 at 320 (`configs/resnet18_320.yaml`).
2. Baseline + a vector of detection metadata (per class: top confidence and normalised box
   coordinates), no crop pixels.
3. Baseline + metadata + detector crops through a second branch.

If step 2 already gives most of the gain, the value is in *where the detector found what*,
not in high-resolution pixels.

**Success criterion, fixed before any run** (2026-12-01):

- **Seed noise first.** The 0.1 log-loss gap measured on day 3 belongs to ResNet18 at 224;
  the 320 baseline has a single seed. A second seed (`configs/resnet18_320_s1.yaml`)
  measures the noise of the configuration we actually compare against.
- **Main criterion:** validation log-loss, mean of 2 seeds, better than the baseline mean
  by more than **2x the gap between the two baseline seeds**.
- **Consistency:** both seeds of the new model beat both baseline seeds (the same rule used
  for the detector on day 8). With 2 seeds the gap can be small by chance; this rule guards
  against a tiny threshold.
- **Diagnostic, not decisive:** per-class recall on c1-c4 and c6, where the hypothesis
  predicts the gain. Per-class numbers are noisier; they explain a result, they do not
  declare it.
- A gain between 1x and 2x the seed gap is reported as "promising, needs more seeds", not
  as a success. The test set stays untouched until the ladder is closed.

### Seed noise of the 320 baseline and the resulting threshold

| Run | Val log-loss | Val acc | Best epoch |
|---|---|---|---|
| resnet18_320_s0 | 0.2763 | 0.912 | 7 |
| resnet18_320_s1 | 0.3028 | 0.904 | 4 |
| mean | 0.2896 | 0.908 | |

- **Gap between seeds: 0.027**, about a quarter of the 0.096 measured at 224: reusing the
  224 noise would have set an unreachable threshold.
- **Thresholds**, from the criterion above: 2x gap = 0.053. A new model succeeds if the mean
  of its 2 seeds is **below 0.237** (0.2896 - 0.053) **and** both seeds are below **0.276**
  (the better baseline seed). A mean between 0.237 and 0.263 (1x to 2x the gap) is
  "promising, needs more seeds".
- Seed 1 peaks at the first fine-tuning epoch (4) and then oscillates between 0.30 and
  0.33; seed 0 improves until epoch 7. The best epoch is picked on validation, so these
  validation numbers are slightly optimistic, as for every run in this log.

### Does the detector see the right object in the right class?

Detector `yolo11n_batch2_s0` (best validation mAP@0.5, 0.840 vs 0.829 for seed 1; chosen
without the test), run once on all 22,424 images with conf >= 0.05
(`scripts/cache_detections.py`, cache in `data/detections/`, not versioned). Share of
images with at least one box, train + val drivers only (`scripts/detection_coverage.py`):

| Class | Phone >=0.25 | Phone >=0.5 | Cup >=0.25 | Cup >=0.5 | Hand >=0.25 | Face >=0.25 |
|---|---|---|---|---|---|---|
| c0 safe driving | 3.3 | 0.6 | 25.5 | 21.7 | 99.6 | 97.2 |
| c1 texting, right | **94.7** | 83.0 | 31.1 | 25.4 | 100.0 | 95.3 |
| c2 phone call, right | **93.1** | 73.0 | 28.2 | 25.0 | 100.0 | 99.3 |
| c3 texting, left | **92.5** | 76.2 | 28.6 | 24.0 | 100.0 | 95.8 |
| c4 phone call, left | **77.8** | 50.8 | 28.0 | 23.6 | 99.0 | 99.9 |
| c5 radio | 7.3 | 2.3 | 27.1 | 23.1 | 98.8 | 99.9 |
| c6 drinking | 7.6 | 3.4 | **91.2** | 71.7 | 100.0 | 99.6 |
| c7 reaching behind | 2.1 | 0.1 | 28.4 | 23.0 | 99.7 | 87.0 |
| c8 hair and makeup | 10.5 | 2.8 | 30.3 | 21.9 | 99.6 | 95.0 |
| c9 talking to passenger | 3.3 | 0.4 | 24.2 | 20.1 | 99.9 | 99.8 |

- **Phone:** a strong signal for c1-c3 (93-95% vs at most 10.5% elsewhere at 0.25). The 0.5
  threshold loses many (c2: 93% to 73%), so the low cache threshold was the right call.
  c4 is weaker (78%): in a left-hand call the phone is on the far side of the head.
- **Hands and faces** are in 95-100% of images of every class: their presence separates
  nothing, only their position can help. Exception: fewer faces in c7 (87%, head turned).
- **Cups outside c6 are real cups, not false positives.** Six train drivers (p012, p014,
  p015, p016, p081, p064) have a cup in 96-100% of their non-c6 images; 15 of the other 16
  drivers in 0-3% (p075: 20%). The 5,115 non-c6 cup boxes sit at the bottom right edge
  (median centre x 0.77, y 0.97), small (0.7% of the image), confidence 0.86: a cup in the
  cup holder. So "a cup is present" does not mean drinking; *where* it is does. The
  metadata vector needs box positions, and "top-confidence cup per image" would often
  pick the cup holder. None of these six drivers is in validation: a model could learn
  "cup at the bottom right = these cars", i.e. driver memorisation.
- **Cups in c6 are weaker on validation:** two of the four validation drivers have low cup
  recall in their own c6 images (p039 41%, p021 61%), against 70-100% for every train
  driver. The cup signal will be weaker on validation than on train.
- **c9 has no object of its own** (3% phones, hands and faces as everywhere). It caused
  158 of the 382 errors of the 320 baseline (day 5); the detector branch, as designed,
  cannot address it.

**Prediction, written before training:** a small overall gain, concentrated on c1-c3; little
on c4 (occluded phone) and c6 (weak cup signal on validation drivers); none on c9. The
overall gain may well stay below the 2x seed-noise threshold: if so, the per-class
recalls say whether the mechanism worked where it could.

### Baseline per-class recall: where is there room to gain?

Validation recall of the 320 baseline (`reports/metrics/resnet18_320_s{0,1}_val_detail.json`):

| Class | Seed 0 | Seed 1 | Mean | Gap |
|---|---|---|---|---|
| c0 safe driving | 0.874 | 0.978 | 0.926 | 0.105 |
| c1 texting, right | 0.872 | 0.830 | **0.851** | 0.042 |
| c2 phone call, right | 0.991 | 0.989 | 0.990 | 0.002 |
| c3 texting, left | 1.000 | 0.996 | 0.998 | 0.004 |
| c4 phone call, left | 0.982 | 0.998 | 0.990 | 0.015 |
| c5 radio | 0.978 | 0.945 | 0.962 | 0.033 |
| c6 drinking | 1.000 | 0.835 | **0.918** | 0.165 |
| c7 reaching behind | 0.964 | 0.958 | 0.961 | 0.006 |
| c8 hair and makeup | 0.801 | 0.907 | 0.854 | 0.107 |
| c9 talking to passenger | 0.647 | 0.609 | **0.628** | 0.038 |

- **c2, c3 and c4 are already at 0.99-1.00**: there is no room for the phone signal there,
  whatever the detector sees. Of the phone classes only **c1** (0.85) can gain. Its errors
  go to c6, c7 and c8 (seed 0: 6% c6, 4% c7; seed 1: 8% c7, 5% c8), classes where the
  detector finds a phone in 2-10% of images against 95% in c1: exactly what the phone slot
  should fix.
- **c6** loses 12% of its images to c8 on seed 1 (hand near the face in both); the cup
  slot can help, within the limit of the weak cup recall of p039 and p021.
- **Per-class recall is noisy**: the seed gap reaches 0.165 on c6 and about 0.1 on c0 and
  c8. It confirms per-class numbers as diagnostics only.

**Prediction, refined** (still before training): the gain can come almost only from c1 and
c6, about 900 of 4,347 validation images; c2-c4 have no room and c9 has no object. A mean
below 0.237 would therefore be a surprise; "promising" (0.237-0.263) or no gain is the
expected outcome. The check that matters: does c1 recall rise on both seeds?

### Step B: the metadata vector alone (no image)

Logistic regression on the 30 numbers (`scripts/meta_only_baseline.py`): standard scaler
fitted on train inside the pipeline, default C (not tuned on validation), train drivers to
fit, validation drivers to evaluate. **Accuracy 0.764, macro-F1 0.763, log-loss 0.797**:
far below the image baseline (0.908, 0.290), far above chance (0.10).

| Class | Metadata only | ResNet18 320 (mean of 2 seeds) |
|---|---|---|
| c0 safe driving | 0.558 | 0.926 |
| c1 texting, right | **0.892** | 0.851 |
| c2 phone call, right | 0.735 | 0.990 |
| c3 texting, left | 0.874 | 0.998 |
| c4 phone call, left | 0.817 | 0.990 |
| c5 radio | 0.848 | 0.962 |
| c6 drinking | 0.862 | 0.918 |
| c7 reaching behind | 0.729 | 0.961 |
| c8 hair and makeup | 0.560 | 0.854 |
| c9 talking to passenger | **0.718** | 0.628 |

- **The metadata alone beat the image on c1 and on c9.** The c9 part contradicts the
  prediction above ("c9 has no object"): the coverage table looked only at whether objects
  are *present*, while the coordinates of hands and face describe *posture*.
- **Largest coefficients** (comparable thanks to the scaler):
  c1 `phone1_conf` +1.97, `hand1_cy` +1.85, `phone1_cx` +1.50 (phone, hand low: expected);
  c6 `cup1_h` +3.72, `cup1_conf` +2.36, `cup2_w` +1.28 (cup: expected);
  c9 `hand1_cx` +2.52, `cup1_w` +1.65, `hand2_conf` +1.12 (hand position). `cup1_w` has no
  physical meaning for c9: possibly a shortcut through the six cup-holder drivers, i.e.
  driver memorisation; to keep an eye on.
- **The errors are complementary.** Validation images the image baseline gets wrong, and
  how many of them the metadata model gets right:

  | Class | Seed 0: image wrong / metadata right | Seed 1: image wrong / metadata right |
  |---|---|---|
  | c1 | 58 / 52 | 77 / 68 |
  | c6 | 0 / 0 | 74 / 53 |
  | c9 | 158 / 91 | 175 / 104 |

  The two models fail on different images: the condition for a fused model to beat both.
- **The c9 signal depends on the driver:** metadata-only c9 recall 0.91 (p022) and 0.89
  (p024) but 0.48 (p021) and 0.49 (p039).

**Prediction, corrected** (before training the two-branch model): the gain can come from
c1, c6 **and c9**; a mean below 0.237 is now plausible, not a surprise. Expect the c9 gain to
be uneven across validation drivers. The earlier "none on c9" was wrong because only object
presence had been checked, not positions. Relative features (hands relative to the face),
set aside earlier, become worth trying as a later step, since c9 is about posture.

## Next steps

- [x] Day 3: ResNet50, augmentation ablation, 224 vs 320
- [x] Save the best epoch and per-epoch history in `metrics.json`
- [x] Print the device when `train.py` starts
- [ ] Use 320 as the new baseline for later comparisons
- [ ] ResNet50 with a lower fine-tuning lr (e.g. 3e-5) or fewer epochs
- [ ] More seeds for flip before deciding whether to keep it
- [x] Measure CPU latency at 224 and 320
- [ ] ViT at 320 (interpolated position embeddings, `img_size=320` in timm): latency and accuracy
- [x] Second seed for ResNet18 at 320, before calling it the best model
- [ ] `--note` argument in `benchmark.py`, to record measurement conditions in the JSON
- [ ] Kaggle zip cell: rename the file every day, without `-j`
- [x] Detector: targeted annotation batch for phones and cups
- [x] Detector: second seed of yolo11n_batch2, to measure the noise on mAP@0.5
- [x] Detector: second seed of the batch-1 model, on the clean test
- [x] Detector ablations: imgsz 960, yolo11s
- [x] Detector: per-driver metrics and error types; check the face recall drop
- [ ] Faces in profile against bright windows (p072): targeted annotation from training drivers
- [ ] Detector: more epochs (validation mAP still rising at 60)
