# Robusta coffee bean defect segmentation — Robust V3

Latest validated Team 02 model from the TESA Edge AI project: YOLO26n-seg
instance segmentation and seven-class classification, exported to NCNN FP32
for Raspberry Pi CPU inference.

Classes: `black`, `broken`, `good`, `husk`, `immature`, `parchment`, `shell`.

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
No credentials, training datasets, test images or generated results are included.

The package README records the original competition instructions and the
checkpoint averaging command. See `python team_02_day3/client.py --help`
and `python team_02_day3/infer.py --help` for command-line arguments.
