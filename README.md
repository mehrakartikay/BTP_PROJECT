# Aegis-ID

Research prototype for reviewing noisy online examination integrity signals.

## Implementation plan

Build and test the data contract and subject split, followed by the four training stages,
validation-only threshold selection, diagnostics and export. Implement observed-data
extractors and paired research experiments on the shared pipeline. Generate the notebook
from the canonical Python cells and verify a synthetic CPU smoke run.

The engineering specification takes precedence over the report. Equation 6.2 assigns
lambda1 to smoothness and lambda2 to sparsity, which Appendix A reverses. The teacher
term in Eq. 6.10 becomes detached-probability consistency. Algorithm 2's concatenated
auxiliary input becomes three tokens so attention can distinguish modalities. The
CHEESE-inspired encoder uses the specified public architecture and fresh training.
The report's rounded accuracy and stated false positive count are not reproduction targets.

## Architecture and data

`aegis_id.py` runs Top-k MIL with a stage-specific adapter, graph-weighted
UGGR inside an EMA teacher loop, a fresh attention/GCN encoder, and CMAF over
separate object, OS and audio tokens. The final encoder is frozen during fusion.
`Inference` also accepts a vision-only encoder. The rule-based risk recurrence
operates on observed flags and advances once per valid segment.

The default synthetic debug profile is a correctness check. The input generator
shares latent subjects and anomaly spans across simulated backbone variants.
The debug profile uses 48 sessions. Research uses 200 sessions and three seeds.
Use `Config.profile(...)` to override hyperparameters.

Real mode expects this layout and validates it before feature generation.

```text
data/
  videos/<session_id>.mp4
  labels.csv           session_id,subject_id,label
  os_events.csv        session_id,timestamp_s,event_type
  frame_labels.csv     session_id,start_s,end_s
```

Use binary session labels and timestamps in seconds on the video timeline.
OS events accept `clipboard`, `task_switch`, `focus_loss`,
`task_switch_or_focus_loss`, and `screenshot`. A session with no event row has
unknown OS coverage. An annotation row declares a positive half-open interval.
Clip diagnostics cover sessions with annotation rows and treat other valid
segments in those sessions as negative. Real input extraction opens observed
features only and rejects duplicate video bytes. It reads optional diagnostic
labels after fitting. No dataset is downloaded automatically.

Use CUDA and FFmpeg/ffprobe for uncached real extraction. I3D uses the
Kinetics-400 8×8 R50 checkpoint, samples eight frames with stride eight around
each 16-frame anchor, and pools features before the classifier. This preserves
the checkpoint's documented sampling rate in source frames with clamped
context at video boundaries. VideoMAE consumes contiguous 16-frame clips through
the checkpoint image processor and mean-pools its hidden states. Segment masks
describe whether a clip center fell into each equal-duration time bin. Sparse
videos can therefore have gaps in their validity mask.
[PyTorchVideo model zoo](https://pytorchvideo.readthedocs.io/en/latest/model_zoo.html).
[VideoMAE processor configuration](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics/blob/main/preprocessor_config.json).

MediaPipe Face Landmarker samples approximately 5 FPS. Pose uses a generic
face geometry and camera approximation. The bilateral iris offsets are gaze
proxies, and EAR and mouth aspect ratio are image-derived. Face features contain
nine means and nine standard deviations. No detection on a processed frame is
distinct from detector or sample failure. YOLOv8n checks every 15th frame for
phones, laptops and TVs as candidate evidence. Audio uses 25 ms RMS windows on
16 kHz mono PCM and marks a flag above a 0.2 active-window fraction.
[MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker).

## Lightweight local checks

```sh
python3 generate_notebook.py
python3 -m pytest -q
python3 aegis_id.py --device cpu --out-dir results/synthetic-debug
```

Use `--tiny` for a one-epoch smoke run with reduced dimensions.
For a new local environment install the core dependencies only. Real-mode
extractors belong in the CUDA environment.

```sh
python3 -m pip install torch==2.10.0 numpy==2.3.4 scikit-learn==1.8.0 pillow==12.1.0 pytest==8.3.5
```

## Colab workflow

Approval is required before provisioning or each expensive run, and before
uploading private videos or biometric inputs. First verify `colab version` in
a terminal with legitimate access to its configuration directory. Inside this
workspace the CLI's logging initialization was blocked by the sandbox.

With approval and a working CLI, the synthetic GPU debug path is as follows.
Use `colab install` for missing packages only, preserving the runtime's working
PyTorch/CUDA installation.

```sh
colab new -s aegis-debug --gpu T4
colab status -s aegis-debug
colab drivemount -s aegis-debug
colab upload -s aegis-debug aegis_id.py /content/aegis_id.py
colab ssh -s aegis-debug -- python -c 'import torch, sklearn, PIL; print(torch.__version__, torch.cuda.get_device_name())'
colab ssh -s aegis-debug -- python -u /content/aegis_id.py --mode synthetic --profile debug --device cuda --out-dir /content/drive/MyDrive/Aegis-ID/results/synthetic-debug
colab ssh -s aegis-debug -- tar -czf /content/aegis-debug.tar.gz -C /content/drive/MyDrive/Aegis-ID/results synthetic-debug
colab download -s aegis-debug /content/aegis-debug.tar.gz ./results/aegis-debug.tar.gz
colab stop -s aegis-debug
```

If the dependency probe reports a missing library, install its reference pin
using `colab install -s aegis-debug` and repeat the probe before training.
[Official Colab CLI documentation](https://github.com/googlecolab/google-colab-cli).

For manual execution, open `aegis_id.ipynb` in Colab, select an approved GPU
runtime, keep `NOTEBOOK_MODE="synthetic"` and `NOTEBOOK_PROFILE="debug"`,
then run all cells. The setup cell checks CUDA, mounts Drive, and installs
missing runtime dependencies. The final cell writes to
`MyDrive/Aegis-ID/results/synthetic-debug`. Download that folder's checkpoints
and metrics from Drive. For a separately approved real experiment, put the
manifest under `MyDrive/Aegis-ID/data`, change the mode in Cell 0, and confirm
both FFmpeg executables are available. Set `NOTEBOOK_BACKBONE` to switch the
primary backbone. The notebook is generated from the canonical source and
contains no stored execution outputs.

## Evaluation and artifacts

Per-seed manifests use deterministic group-aware candidate search. Splits are
shared across paired models and backbones. Normalization and target class
weights use training data only. MIL selects checkpoints and k by validation AUC,
breaking ties toward the earliest checkpoint and smaller k. The final encoder
selects on F1 at 0.5 and fusion selects on AUC. Evaluation scores are the mean of
the top three valid clip probabilities, with fewer clips used for shorter bags.

Both thresholds use score ≥ cutoff. Youden J ties choose the highest cutoff.
The high-recall rule chooses the highest cutoff at validation recall ≥ 0.95.
Threshold selection rejects validation splits missing either class. The test
protocol includes confusion counts, ROC-AUC, average precision, FAR@90,
and subject bootstrap intervals. Undefined numerical metrics are JSON null.
Annotation overlap uses pooled temporal IoU at a predeclared clip threshold
of 0.5. Post-fit target diagnostics are written with other results.

Research runs add the CHEESE-inspired baseline, fixed k sweeps, UGGR, CMAF,
parameter-matched concat, raw-query fusion, paired backbone gains, visual noise
tests, and audio-only and OS-only audits. Synthetic stress conditions retrain
with artificially easy negative OS data and with label-independent OS/audio.
The paired noise uses identical seeded draws for both fusion models and keeps
their fitted thresholds. Simulated backbones and simulated auxiliaries cannot
establish actual pretrained-backbone or real sensor performance.

Each run writes training history, configuration, normalized schema and training
statistics, best checkpoints, clip-target checkpoints, validation thresholds,
test predictions, bootstrap summaries, and PNG diagnostics. Pair encoder and
fusion checkpoints using `model_configs` in `results.json`. Reusable feature
caches are content-keyed and atomically replaced. Checkpoints can be loaded
for inference. Interrupted training can be relaunched using existing raw
feature caches. Launch with `--resume` to record training continuation state at
epoch boundaries and resume using the same output directory, data, and runtime stack.

## Deviations and test status

Stage 1 minimizes the report ranking equation with explicit padding rules.
The three adapters start independently with PyTorch initialization under the
same training seed. The GCN includes self-loops and row normalization.
UGGR uses a separate zero-diagonal propagation graph and freezes consistency
targets at round start. EMA defaults to per optimizer update and can be changed
to per-round. The final encoder starts fresh with weighted soft CE. CMAF uses
four 64-dimensional heads, a visual residual and an additional bag-level loss.
The training corruption replaces a rounded 20% of observed visual locations
with standard Gaussian noise. Real mode does not inject simulated system events.

The local Python 3.13 CPU environment verified PyTorch 2.10.0, NumPy 2.3.4,
scikit-learn 1.8.0, Pillow 12.1.0 and pytest 8.3.5. Matplotlib was unavailable
and the sandbox could not reach the package index, so local PNGs used Pillow.
The complete real-mode CUDA dependency set and model downloads still need a
runtime check. Colab, research and real-data runs are **NOT RUN**. The debug
results are **SIMULATED**. No private inputs were uploaded.

The current suite passed all 14 tests, including a tiny CPU run, checkpoint
reload and matched ablation training. The full default synthetic debug profile
completed on CPU with artifacts in `results/synthetic-debug/`.

The [synthetic debug diagnostic report](DIAGNOSTICS.md) records the teacher
warm-up controls, gradient audit, tiny-data fitting tests, and evaluation RNG
fix. The current suite passes 15 tests. The corrected CPU run is under
`results/synthetic-debug-rng-fixed/`.
