# Aegis-ID real-data research run

## Obtain and prepare MSU-OEP

On December 8, 2026, the [dataset page](https://cvlab.cse.msu.edu/oep-dataset.html)
and [project page](https://www.cvlab.cse.msu.edu/project-OEP.html) timed out.
The [historical archive](https://www.cse.msu.edu/computervision/OEP_database.tar.gz)
redirected to the MSU CSE homepage. A GET returned HTML.

The lab's [relocated dataset page](https://cvlab.cs.unc.edu/oep-dataset.html)
and [project page](https://cvlab.cs.unc.edu/project-OEP.html) both link to the
[working official mirror](https://mirrors.egr.msu.edu/cvlab/OEP_database.tar.gz).
The mirror reported 11,843,806,019 bytes, and a ranged GET returned a valid
gzip header. The local download targets `.oep-local/OEP_database.tar.gz`.
Once the downloader finishes, verify and extract the release and probe the
recordings locally. Sparse files created by the range downloader can have an
apparent size much larger than the number of bytes downloaded.

```sh
python3 prepare_msu_oep.py extract .oep-local/OEP_database.tar.gz .oep-local/extracted
python3 prepare_msu_oep.py inventory '.oep-local/extracted/OEP database' .oep-local/inventory.json
```

The original paper describes 24 sessions with webcam, wearcam and audio
synchronized during capture, plus human-annotated incident start, end, and type.
Verify that the separately released AVI and WAV files retain that alignment.
Both the acting
and exam-taking cohorts included cheating behavior. About 80% of recorded time
was normal, which does not establish that any whole session was clean.
The archive's `OEP database/READ_ME.txt` documents `subject1` through
`subject24` folders with `gt.txt`, separate WAV audio, and filenames ending
in `1.avi` (webcam) and `2.avi` (wearcam). One inspected webcam AVI
header reports DIVX, 640 × 480, and 25 fps. The two inspected `gt.txt` files
are tab-delimited with four-digit times and numeric event codes. Subject15
has 15 incident rows and subject19 has 36. Both are from the exam-taking cohort.
Sample times are consistent with MMSS. The paper uses per-second ground
truth, but neither the inspected README nor the paper specifies how the four
digits encode those seconds, the endpoint convention, or audio offsets. The
inventory compares candidate encodings against the matching recording
durations. Compare the release-wide incident count and summed durations to
the paper's 569 incidents and 7,235 seconds, and check conversion around
minute boundaries against footage before signing off.
[Original paper, §§ III-A and IV](https://cvlab.cs.unc.edu/pdfs/Atoum_Chen_Liu_Hsu_Liu_OEP.pdf)

### Confirm release terms

The public listing requests citation. The inspected README contains no
explicit license or cloud-processing terms. It names Yousef Atoum
(atoumyou@msu.edu) for dataset questions. The current UNC directory lists
co-author Xiaoming Liu (liuxm@cs.unc.edu). Also ask the Aegis-ID report authors
for the exact source-to-bag manifest and subject split.
[UNC faculty directory](https://cs.unc.edu/person/xiaoming-liu/) · [Lab move announcement](https://cvlab.cse.msu.edu/)

Suggested message

> Dear Professor Liu, we are evaluating a weakly supervised online-exam
> integrity model and located the MSU-OEP archive through the UNC lab page.
> Could you confirm the release terms and share any documentation
> for subject IDs, incident timestamps, clean-recording coverage, and audio/video
> alignment? Would the terms permit processing the recordings in Google Colab
> and keeping derived features and model checkpoints in restricted Google Drive
> storage? If another custodian handles access, could you direct us to them?

### Derive bags from verified annotations

- Assign a complete original recording `1` if it contains any confirmed
  in-scope cheating interval. Assign it `0` only when complete annotation
  coverage establishes that no in-scope event occurred. Withhold a negative
  label for missing, ambiguous or incomplete annotations.
- If there are too few confirmed clean whole sessions, recover the report's
  original bag manifest first. As a separately declared evaluation, define a
  fixed grid of equal-duration non-overlapping windows from the recording
  start, independent of event boundaries. Use positive temporal overlap for
  label `1` and complete verified clean coverage for label `0`. Exclude
  windows with unresolved timing or coverage, and predeclare how to handle
  events visible only in the wearcam. Preserve normal footage inside positive
  bags. The CHEESE paper describes deriving 69 normal and 65 abnormal videos
  under its own event selection, but does not establish that the Aegis-ID
  report used those same bags or splits.
  [CHEESE, § V-A](https://arxiv.org/pdf/2402.06107#page=7)
- Assign one pseudonymous subject ID to all views, recordings and derived
  windows of a participant. Keep them in one split per seed. Audit source
  IDs and time ranges in addition to file hashes. For derived windows,
  intersect each incident with the window and subtract its start time before
  writing `frame_labels.csv`. Keep interval labels out of fitting.
- Use the original webcam timeline for the MP4, aligning the WAV by the
  documented offset and checking a synchronization point. Preserve the
  annotation codes in a provenance table. An Internet-use annotation
  establishes an incident, but does not establish a specific OS event.

Use exhaustive incident coverage documented for the recording or verified
by review. A coverage row attests that the source incident list is complete
for the entire interval. Withhold coverage where review finds an unlisted
incident or unresolved disagreement. The CSV records the evidence and
alignment checks.
Using all five source event categories defines a study of webcam/audio
predictability of original dual-camera ground truth. Wearcam-only evidence
may be unavailable to the model. The converter preserves the original event
types and emits observed OS features only if separately verified logs exist.

```text
subject_id,start_s,end_s,audio_offset_s,annotation_offset_s,evidence
```

Positive offsets mean time zero in the audio or annotation source occurs
later on the webcam timeline. Verify both offsets with synchronized cues at
the start and end of each covered span to rule out material clock drift.
Confirm coverage boundaries and choose the encoding and endpoint flags
only after those checks. The command below shows the proposed 120-second
fixed-window protocol if the MMSS and exclusive-end interpretation is
confirmed. The grid starts at zero, retains normal footage inside positive
bags, and excludes incomplete tail windows. If the report manifest becomes
available, use its protocol for the reproduction.

```sh
python3 prepare_msu_oep.py convert '.oep-local/extracted/OEP database' \
  .oep-local/reviewed-coverage.csv data/msu-oep \
  --window-seconds 120 --timestamp-unit mmss --end-exclusive
```

Omit `--window-seconds` to test whether the reviewed whole recordings
support all splits. The converter checks both classes for each group split
before transcoding and writes the per-seed split manifests, source-window
provenance, labels, interval annotations, and synchronized MP4s together.

### Alternative sources

| Dataset | Availability and fit |
| --- | --- |
| Proctor Net / Proctor Dataset | The linked Drive folder is reachable and lists numbered MP4 files. A follow-on paper describes clean and cheating material. Obtain the subject map, ground-truth index, and usage/cloud terms before considering the files eligible for training. [Dataset folder](https://drive.google.com/drive/folders/1HHbvISqvaPfZy8m1NHp8owtRrU8fCnXQ) · [Original paper](https://doi.org/10.1016/j.measurement.2022.112266) · [Dataset characterization](https://www.techscience.com/cmc/v85n2/63822/html) |
| Sun online-proctoring dataset | The paper reports video from 127 volunteers in simulated exam conditions and offers the data by author request. Ask whether the release includes the raw recordings, stable participant IDs, clean coverage and timed annotations. [Paper and data availability](https://link.springer.com/article/10.1007/s44163-026-02846-0) |
| HKUST mock exam recordings | The study collected 48 videos from 24 participants and mouse signals. The repository offers demo data upon request. Ask whether full recordings and synchronized event annotations can be shared for research. [Paper](https://yong-wang.org/publication/CHI2021-online-proctoring.pdf#page=5) · [Project repository](https://github.com/HKUST-VISLab/Visual-analytics-approach-online-proctoring) |
| Mendeley Cheating Scenario Dataset | CC BY 4.0. The source describes three subjects and 13 behavior classes. It lacks the documented session labels and subject coverage needed to establish the proposed research evaluation. [Dataset record](https://data.mendeley.com/datasets/mjrfmvsh7d/1) |

Prepare the data locally in the following layout.

| Path | Required columns or content |
| --- | --- |
| `videos/<session_id>.mp4` | One unique, decodable video per labeled session. Use the subject-facing stream and keep its synchronized audio when available. |
| `labels.csv` | `session_id,subject_id,label`. Use unique filename-safe session IDs, the same subject ID for every recording from that subject, and verified labels (0 for clean, 1 for cheating). |
| `frame_labels.csv` | Optional `session_id,start_s,end_s`. Use documented positive half-open intervals in seconds relative to the matching video. The evaluator treats other segments in an annotated session as negative. |
| `os_events.csv` | Optional `session_id,timestamp_s,event_type`. Supported types are `clipboard`, `task_switch`, `focus_loss`, `task_switch_or_focus_loss`, and `screenshot`. Leave the file absent if there are no verified OS records. |

Keep offsets aligned after any remuxing or trimming. Confirm the release
actually supplies both session classes and authoritative subject IDs. Missing
annotations alone cannot establish a clean session. If only mixed sessions
with timed incidents are available, obtain the original report's segmentation
and labeling protocol before creating bags.

Validate locally with the pipeline's own parser and split logic.

```sh
python3 -c 'from pathlib import Path; from aegis_id import Config, event_rows, group_split, load_manifest; p = Path("data"); sessions = load_manifest(p); event_rows(p, sessions); event_rows(p, sessions, diagnostics=True); print({seed: {split: len(ids) for split, ids in group_split(sessions, seed).items()} for seed in Config.profile("research").SEEDS})'
```

Each class must occur in at least three distinct subjects and in each
subject-disjoint train, validation and test split. The target proportions
are 70/10/20. The training entry point also
checks video hashes for duplicate contents before extraction.

## Launch from a prepared runtime

The earlier Colab session `aegis-id-t4` expired during local preparation.
Recreate a T4 session when ready to launch and upload the updated
`aegis_id.py`. The earlier uploaded Python entry point matched its local SHA-256.
NVIDIA reported 15,360 MiB of T4 memory and driver
580.82.07. PyTorch 2.14.1+cu130 and torchvision 0.29.1+cu130 passed a CUDA
forward/backward tensor check. FFmpeg and ffprobe 6.1.1 were present. The
existing real-data extractor initialized both pretrained backbones on CUDA
with MediaPipe 0.10.31, Ultralytics 8.3.70, PyTorchVideo 0.1.5, and Transformers
5.24.1. VideoMAE reported unused classification-head weights while loading
the feature model.

After approval for cloud processing of the recordings, place the prepared
dataset at the path below on an approved persistent mount. The command uses
that mount for feature caches and results, so they can survive runtime loss.

```sh
colab exec -s aegis-id-t4 --timeout 0 <<'PY'
import subprocess
import sys
from pathlib import Path

root = Path("/content/drive/MyDrive/Aegis-ID")
data = root / "data"
if not (data / "labels.csv").is_file():
    raise FileNotFoundError(data / "labels.csv")
command = [
    sys.executable, "-u", "/content/aegis_id.py", "--mode", "real",
    "--profile", "research", "--backbone", "i3d", "--device", "cuda", "--resume",
    "--data-dir", str(data),
    "--cache-dir", str(root / "cache/msu-oep"),
    "--out-dir", str(root / "results/msu-oep-research"),
]
with subprocess.Popen(command, cwd="/content", stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True) as process:
    for line in process.stdout:
        print(line, end="", flush=True)
    if process.wait():
        raise subprocess.CalledProcessError(process.returncode, command)
PY
```

The profile uses seeds 0, 1 and 2, both I3D and VideoMAE, and the configured
research ablations. It uses 100 MIL epochs with k = 1, 2, 4, 8, three UGGR
rounds at entropy 0.6, and up to 300 encoder epochs. The research profile uses
ten student epochs per refinement round and per-step EMA, while the report's
pseudocode shows one epoch and a per-round update. The encoder and fusion
retain their existing early stopping at 30 and 15 epochs without improvement.
The report specifies a single A100 40 GB and describes a separate injected-OS
evaluation. The planned T4 run evaluates observed modalities using the
existing implementation. It also retains the implementation's pretrained
backbone feature handling and adapter, documented in the repository README.
The cache stores completed features per video and backbone. If the VM is
lost, remount the same approved storage and relaunch with the same dataset,
software stack and command. `--resume` restores the last committed epoch
in each stage, including optimizer, RNG, batch generator, early stopping,
and UGGR's EMA teacher and round-start targets. An interrupted epoch or
incomplete feature file is recomputed. Use one writer per output directory.
CPU interruption tests compare the complete saved state bit for bit.
The existing CUDA determinism policy uses warn-only mode, so bitwise
equality on a T4 remains unverified.

## Storage and T4 workload estimate

- Local archive size is 11.84 GB. Reserve approximately 40 GB for the
  archive, extracted cameras and WAV files, and converted MP4s together.
  This is a planning allowance pending the complete inventory.
- The paper's 24 sessions at about 17 minutes each imply 6.8 hours of
  webcam data. At 25 fps and 16 frames per anchor, that is about 38,250
  anchors per backbone and 76,500 across the two backbones. The extractor
  decodes the video twice across backbones and samples object evidence every
  15 frames and face evidence at about 5 FPS in each pass. The three seeds
  reuse these caches.
- The pooled visual tensor payload is about 352 KiB per bag across both
  backbones (32 bins, widths 2048 and 768, float32), before auxiliary tensors
  and serialization. About 200 bags would occupy approximately 70 MiB of
  visual payload. Allow additional space for continuation, best checkpoints
  and diagnostics.
- At an illustrative end-to-end rate of 0.5× to 2× realtime per pass, the
  two extraction passes would take about 27.2 to 6.8 hours. This is a
  sensitivity range, not measured T4 throughput. After permissions are
  established, time one approved real recording with the original extractors
  and retain its cache for the full run.
