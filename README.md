# Robusta coffee bean defect segmentation — Robust V3

Latest validated Team 02 model from the TESA Edge AI project: YOLO26n-seg
instance segmentation and seven-class classification, exported to NCNN FP32
for Raspberry Pi CPU inference.

Classes: `black`, `broken`, `good`, `husk`, `immature`, `parchment`, `shell`.

## Detection examples

Original saved **Robust V3 predictions**, with instance masks and `id:class`
labels. Colors and labels show the model output, not ground truth. Click an
image to view it at full resolution. The model weights were not changed.

### Raspberry Pi — synthetic Mixed arrangements

These are selected overlays from the 108-image Pi test described below.
Each row uses the same source beans in three different arrangements.

| Reference beans | Partial overlap | Touching | Very small gaps |
|---|---|---|---|
| 9 | ![Pi prediction: 9 beans with overlap](examples/pi/mixed_proximity_overlap_001.jpg) | ![Pi prediction: 9 touching beans](examples/pi/mixed_proximity_touching_001.jpg) | ![Pi prediction: 9 beans with tiny gaps](examples/pi/mixed_proximity_tiny_gap_001.jpg) |
| 30 | ![Pi prediction: 30 beans with overlap](examples/pi/mixed_proximity_overlap_003.jpg) | ![Pi prediction: 30 touching beans](examples/pi/mixed_proximity_touching_003.jpg) | ![Pi prediction: 30 beans with tiny gaps](examples/pi/mixed_proximity_tiny_gap_003.jpg) |

Matching the reference count does not mean every class is correct. Per-example
counts and class/IoU evaluation results are recorded in [examples/manifest.json](examples/manifest.json).

<details>
<summary>Counting failure example: 18 reference beans, 20 predicted instances</summary>

This overlapping arrangement produced extra predicted instances. The actual
Pi output has 17 reference objects matched at IoU >= 0.5 and 13 were also
assigned the correct class.

![Pi prediction showing over-counting under overlap](examples/pi/mixed_proximity_overlap_002.jpg)

</details>

<details>
<summary>Real-photo example: Mixed_grid6.jpg — 9 predicted beans</summary>

This is a real Day 3 validation photograph processed by V3 on the PC, rather
than a synthetic arrangement. It was used during model selection, so it is
shown for illustration rather than as an independent accuracy test.

![Robust V3 prediction on a real coffee bean photograph](examples/real_photo/Mixed_grid6.jpg)

</details>

## Model files

- `team_02_day3/weights/best.pt`: the final Robust V3 checkpoint.
- `team_02_day3/weights/{square,portrait,landscape}_ncnn_model/`: ready-to-run
  NCNN exports, using 640x640, 640x480, and 480x640 input shapes respectively.
- `team_02_day3/weights/config.json`: class mapping, thresholds and model checksums.
- `MODEL_CARD.json`: model provenance and evaluation scope.
- `PACKAGE_SHA256.json`: hashes of the original package files.

Weights and runtime code are byte-identical to the final Day 3 package tested
on Raspberry Pi. The model is weight averaging of the previous Robust V2
checkpoint and five late checkpoints; no additional inference layers were added.
`train.py` reproduces this final averaging step when the original source
checkpoints are available. Those earlier checkpoints and datasets are not included.

## Offline inference

Use Python 3.10 or newer and a 64-bit OS. On Raspberry Pi, activate a virtual
environment before installation. PyTorch is not required for NCNN inference.

```sh
python -m pip install -r team_02_day3/requirements.txt
python team_02_day3/infer.py --input /path/to/images --weights team_02_day3/weights --out /path/to/new_outputs
```

Input may be one JPG/JPEG/PNG image or a folder. Output includes instance-ID PNG
masks, per-bean class/polygon JSON, overlays and per-image count summaries.
Output filenames must be unique. Choose a new or empty output directory.

The offline client also saves a results JSON and a local repository ZIP:

```sh
python team_02_day3/client.py --input /path/to/images --work /path/to/new_run
```

No precomputed `outputs/` directory is required. Results are generated at runtime.

## Raspberry Pi validation

Recorded on 2026-11-20, using 108 synthetic Mixed images with overlap, touching
beans and very small gaps, containing 2,052 reference beans:

| Metric | Result |
|---|---:|
| Correct class with geometry match IoU >= 0.5 / all reference beans | 1,594 / 2,052 (77.68%) |
| Mean image IoU, penalizing extra/missing instances | 95.25% |
| Images with the exact reference count | 104 / 108 |
| Median decode + inference + postprocess | 373.5 ms |
| P95 decode + inference + postprocess | 417 ms |
| Maximum process RSS reported by the Pi test | 569.8 MiB |

These are synthetic rearrangements of source photos held out from optimizer
training. The source photos were previously used during model evaluation;
physical beans may also appear in other photographs. This is not an independent
new-bean test, organizer accuracy score, or a guarantee of field performance.

## HTTP / MQTT client

`team_02_day3/client.py` includes the organizer API v1 and MQTT v5/QoS1
integration used in the competition on 2026-11-20. It supports `--event` and
prompts for credentials locally. The URLs and rehearsal defaults are historical
competition settings; check the service owner's current settings before live use.
No credentials, training datasets or raw test-image collections are included.
A small selection of documented prediction overlays is included under `examples/`.

The package README records the original competition instructions and the
checkpoint averaging command. See `python team_02_day3/client.py --help`
and `python team_02_day3/infer.py --help` for command-line arguments.
