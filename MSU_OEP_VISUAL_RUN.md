# MSU-OEP webcam-only research experiment

## Review and build

Open [.oep-local/review.html](.oep-local/review.html) on the machine holding the
dataset. Review the full two minutes of each candidate. The page plays the silent
webcam window, identifies the original file and interval, and supplies a local
wearable-camera command when another view is needed. Approve a window only
when the available views provide adequate evidence of ordinary exam conduct
throughout. Mark incomplete, ambiguous, or audio-dependent windows uncertain.
Export the decisions CSV. Keep the report, previews, and review notes local.

Once the review is complete, run this from the workspace with the actual
export path. The builder checks that both labels can be represented in all
three subject-disjoint research splits before converting video.

```sh
python3 -B prepare_oep_visual.py finalize \
  "$HOME/Downloads/msu-oep-review-decisions.csv" data/msu-oep-webcam
```

The builder admits the 146 documented positive candidates and only explicitly
approved negative windows from the 31 review candidates. It excludes all 20
windows that could overlap code 6 under either endpoint convention, including
windows that also overlap a documented incident. The fixed 120-second grid
starts at recording zero, applies to both classes, and drops partial tails.
Positive labels use overlap with a documented incident and preserve normal
context inside a positive window. Diagnostic intervals use MMSS converted to
seconds, clipped to the window, with the recorded end second treated as
exclusive. Endpoint inclusivity is still undocumented. The review set is
robust to the two endpoint conventions. Keep the endpoint convention in mind
when interpreting clip localization.

The builder writes silent webcam MP4s using the same conversion settings for
both classes, binary and frame-level labels, window provenance, and separate
split files for seeds 0, 1 and 2. It checks for duplicate output video bytes and
publishes only a complete dataset. Evaluation uses the repository's
subject-grouped 70/10/20 target with each class required in all three splits.
The supplied split files are the deterministic result of the same splitter,
seeds, and label order used by training. One participant's windows never cross
partitions within a seed. At least three different participants must contribute
an approved negative, and the resulting split must remain feasible.

## Scope and deviations from the report

- The examined unit is a fixed 120-second webcam window with reviewed negative
  evidence. The report describes weak session labels and its original bag
  manifest is unavailable. The release differs from the paper in incident count
  and duration, and code 6 is omitted. Positive labels may describe incidents
  annotated using the original multiview or audio evidence. Negative decisions
  concern the reviewed window; they cannot certify activity outside available
  evidence. Report the performance for this scope and disclose the
  annotation/review asymmetry. Subject-independent splits target the same
  proportions but are recomputed on the final reviewed windows.
- Features are webcam embeddings (I3D and VideoMAE), face presence and landmark
  proxies, and YOLOv8n object detections. The separate WAV is omitted because
  synchronization is unverified. The dataset has no observed OS logs and this
  run uses no simulated OS events. The extraction masks those channels
  unavailable. Fusion still receives the visual query and observed object
  token, using the existing visual residual when no auxiliary is observed.
  Interpret constant-input audio-only and OS-only audit results as unavailable
  modality checks. This run cannot measure the benefit of audio, simulated OS
  events, or full multimodal fusion.
- The current code's existing differences remain unchanged. It uses
  MediaPipe/YOLOv8n in place of OpenFace/YOLOv7, uses the I3D ResNet-50 visual
  checkpoint with stride-8 context and VideoMAE's own input processor, and
  adapts 2048/768-dimensional raw embeddings instead of supplying two
  1024-dimensional feature streams. The encoder is a fresh CHEESE-inspired
  attention/GCN implementation with validation F1 selection and smoothed soft
  class weights. Equation 6.2 takes precedence over the appendix's swapped
  lambda labels. Evaluation preserves training RNG state.
- The existing refinement uses detached teacher-probability MSE, ten student
  epochs per round, and per-step EMA. The report pseudocode uses one student
  epoch and a per-round update. Current CMAF uses three separately masked
  auxiliary tokens, 64 dimensions per head, a visual residual, session BCE,
  and exact rounded 20% visual corruption. The existing research schedule
  uses 100 MIL epochs, the 1/2/4/8 sweep, three refinement rounds, entropy
  threshold 0.6, and up to 300 encoder and 100 fusion epochs with existing
  early stopping. Architecture, losses, and research settings are unchanged.
- The report used an A100 with Python 3.9. The planned T4 uses the verified
  Colab stack documented in the original runbook. Persistent feature caches
  and epoch-resume checkpoints are used. Final seeds, class counts, exclusions,
  backbone results, and observed modality coverage belong in the run report.

## Colab commands

These commands require an authorized GPU runtime, the model code at
`/content/aegis_id.py`, the verified dependencies from the original runbook, and
the approved persistent Drive mount. Place the converted MP4 files, binary
manifest and frame labels at the `msu-oep-webcam` dataset path below. Keep
review notes and source provenance local. No runtime or transfer is triggered
by preparing this document.

Extract and validate both backbone caches:

```sh
colab exec -s aegis-id-t4 --timeout 0 <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, "/content")
from aegis_id import Config, device_for, group_split, load_manifest, real_data

root = Path("/content/drive/MyDrive/Aegis-ID")
data = root / "data/msu-oep-webcam"
cache = root / "cache/msu-oep-webcam"
out = root / "results/msu-oep-webcam-research"
if (data / "os_events.csv").exists():
    raise ValueError("The webcam-only protocol requires no OS-event input")
sessions = load_manifest(data)
for seed in Config.profile("research").SEEDS:
    group_split(sessions, seed)
for backbone in ("i3d", "videomae"):
    cfg = Config.profile("research", MODE="real", BACKBONE=backbone,
                         DEVICE="cuda", DATA_DIR=data, CACHE_DIR=cache, OUT_DIR=out)
    features = real_data(cfg, device_for(cfg), sessions)
    if any(value["available"][..., 3:5].any().item() for value in features):
        raise ValueError("Unexpected audio or OS availability in webcam-only data")
    print(f"{backbone}: cached {len(features)} webcam sessions", flush=True)
PY
```

Train with the full existing research profile and persistent continuation:

```sh
colab exec -s aegis-id-t4 --timeout 0 <<'PY'
import subprocess
import sys

root = "/content/drive/MyDrive/Aegis-ID"
with subprocess.Popen([
    sys.executable, "-u", "/content/aegis_id.py", "--mode", "real",
    "--profile", "research", "--backbone", "i3d", "--device", "cuda", "--resume",
    "--data-dir", f"{root}/data/msu-oep-webcam",
    "--cache-dir", f"{root}/cache/msu-oep-webcam",
    "--out-dir", f"{root}/results/msu-oep-webcam-research",
], cwd="/content", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
    for line in process.stdout:
        print(line, end="", flush=True)
    if process.wait():
        raise subprocess.CalledProcessError(process.returncode, process.args)
PY
```
