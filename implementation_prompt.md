# Aegis-ID — Implementation specification for Codex

## 1. Role and task

You are a senior ML research engineer. Implement Aegis-ID, a multimodal weakly supervised cheating-detection research pipeline for online examinations, using Python and PyTorch. Prioritise mathematical correctness, reproducibility, research fidelity, and honest evaluation over impressive metrics.

Read `report.pdf` in this directory completely before writing code. Treat Chapter 6, Algorithm 1, Algorithm 2, Chapter 7, Chapter 8, and Appendix A as the theoretical reference. This Markdown file is the engineering specification. Where the report is ambiguous or mathematically inconsistent, follow the explicit decisions in this file and document deviations in `README.md` and `results.json`. Do not invent missing CHEESE internals or claim exact reproduction.

## 2. Execution environment and agent workflow

- My local machine is an Apple M2 Mac. Keep source code in the current project directory. Use local CPU/MPS only for editing, syntax checks, unit tests and tiny smoke tests; do not run expensive training or real video extraction locally.
- Use Google Colab for GPU training and feature extraction. A T4 is the target for the debug run; larger GPUs may be needed for research runs. Do not guarantee a specific runtime or GPU availability.
- The Colab CLI is already installed according to the existing terminal session, but its remote execution has not been verified: sandbox permissions blocked writes to `~/.config/colab-cli/colab.log`. Inspect the installed CLI's help and verify its supported workflow. If necessary, request narrowly scoped approval for the legitimate CLI operation or ask me to configure it outside the sandbox. Do not disable sandbox protections globally, assume that permission was granted, or invent CLI commands.
- Ask for approval before provisioning a paid or compute-intensive runtime, starting each expensive run, uploading private data to a remote service, or making destructive changes. Do not ask for approval after every ordinary implementation stage. If remote execution is blocked, complete local code and tests, and provide a Colab-ready notebook with manual execution instructions.
- Never automatically download MSU-OEP or other datasets. Pretrained model weights and documented dependencies may be downloaded as needed in an approved runtime. Never request or embed secrets in source code. Do not upload raw examination videos or biometric data without explicit approval.
- Implement incrementally, in the same directory. First inspect the files, then write an implementation plan and identify any contradictions. Build and test each stage before connecting it to the next. Continue independently on unblocked stages; do not stop merely to deliver code in four chat messages.
- Do not alter a research equation or major hyperparameter silently. Explicitly document engineering defaults, deviations, and their rationale. If a material scientific decision is not covered here, request clarification rather than inventing experimental findings.

### Required deliverables

- `aegis_id.py`: canonical source, with numbered `# %%` cell markers, type hints, docstrings and meaningful tensor-shape assertions.
- `aegis_id.ipynb`: actual Colab-executable notebook generated from the canonical source; keep it in sync with the Python file. Ensure notebook-specific installation and Drive mounting work in Colab and are skipped or handled safely in local tests.
- `requirements.txt`: compatible, version-pinned dependencies; verify versions and imports in the environments available. Do not blindly reinstall a working Colab CUDA/PyTorch stack.
- `README.md`: architecture, setup, dataset manifest, exact run commands or notebook instructions, model/evaluation protocol, limitations, deviations from the report and test status.
- `tests/`: fast automated unit and integration tests.
- `results/` or configured Google Drive output directory: model checkpoints, split manifests, CSV metrics, PNG plots, JSON results, configuration snapshots and a Markdown experiment summary. Do not commit raw data or large checkpoints to Git.

## 3. Non-negotiable research requirements

- Support `CONFIG.MODE = "synthetic" | "real"`. Synthetic is the default. Both use the same model classes, training and evaluation functions, with dimensions inferred from dataset metadata. Only input generation/loading and explicitly declared modality availability differ.
- Support `CONFIG.PROFILE = "debug" | "research"`. Default to debug. A debug run is a correctness smoke test, not research evidence. Synthetic results must always be labelled SIMULATED; never present them as MSU-OEP performance.
- Never hardcode, fabricate, cherry-pick or force metrics to match the report's 93% accuracy or 100% recall. Every numerical result must come from actual execution. Mark unexecuted experiments as NOT RUN.
- Only session labels Y are available to training. Clip ground truth y* is reserved for diagnostics after fitting and must never be used for training, feature generation on real held-out data, checkpoint selection, thresholds, or hyperparameter selection. The synthetic generator may use its own latent anomaly spans to create simulated observations, but training must never access them.
- Split by subject before fitting any data-dependent preprocessing. No subject or session may occur across train/validation/test splits. Fit normalization, class weights and learned preprocessing on training data only. Select hyperparameters, checkpoints and decision thresholds on validation only. Test is for final evaluation.
- Treat system events, speech, gaze and object detections as noisy evidence, not proof of cheating. Final predictions support human review, not automatic punishment.
- Store progress, checkpoints and feature caches persistently. Cache keys must include source identity, backbone/checkpoint, preprocessing settings and feature schema; avoid stale or partially written caches. Save atomically where possible and validate cached tensor shapes.

## 4. Configuration

Use a typed dataclass. Store all hyperparameters centrally. Make all paths configurable, including `DATA_DIR`, `OUT_DIR`, `CACHE_DIR`, and local output fallback. In Colab use Drive for persistent artifacts. Seed Python, NumPy, PyTorch, CUDA and data-loader generators. Log device, package versions, seed, and deterministic settings; do not promise bitwise GPU reproducibility.

| Setting | Debug | Research |
|---|---:|---:|
| Seeds | [0] | [0,1,2] |
| Synthetic sessions | 48 (configurable) | approximately 200 |
| MIL epochs | 5 | 100 |
| k values | [1,4] | [1,2,4,8] |
| UGGR rounds | 1 | 3 |
| Student epochs per round | 2 | 10 (also allow report-faithful 1) |
| Final encoder max epochs | 10 | 300 |
| CMAF max epochs | 5 | 100 |
| Full ablations and leakage stress tests | Off | On |
| Bootstrap resamples | 100 | 1000 |

Other defaults (research values; allow overrides in CONFIG):

- `BACKBONE="i3d"` or `"videomae"`; `L=32`; `FEAT_DIM=1024`; `K_DEFAULT=4`.
- Split approximately 70/10/20 train/validation/test, subject-independent and class-stratified as feasible.
- MIL MLP 1024→512→32→1; ReLU, dropout 0.6, sigmoid. Adagrad lr 0.01; pair batches of up to 30 positive and 30 negative bags; sample with replacement where necessary.
- MIL smoothness and sparsity coefficients λ1=λ2=8e-5.
- UGGR EMA α=0.99, entropy threshold τ=0.6, consistency β=0.5, graph mixing λ=0.5, propagation floor ε=1e-3.
- Student/final encoder Adam lr=1e-4, weight decay=5e-4, batch size=16 sessions. Final encoder patience=30, validation session F1. In debug mode cap patience by the epoch budget.
- CMAF d_model=256, attention heads=4 (per-head dimension=64), modality dropout=0.2, Adam lr=3e-4, weight decay=5e-4, batch size=16 sessions, patience=15, validation session ROC-AUC.
- CMAF bag-level BCE coefficient=1.0 (engineering default; configurable). Keep refined clip target loss and bag-level loss separately logged.
- Risk decay γ=0.98 per valid segment; weights w_sys=3.0, w_obj=2.5, w_audio=1.5, w_gaze=1.0. These are rule-based engineering defaults, not learned parameters.
- Keep Kdet=15 and T=8 in CONFIG as report references only; explicitly state their original CHEESE behavior is not reproduced.

## 5. Architecture and tensor contract

A session is a bag of L=32 temporally ordered segments, each aggregating short video clips. Let Y∈{0,1} be the session label, y* the diagnostic clip label, y^a the initial MIL pseudo-label, and ŷ the refined label.

Training:

```text
Raw video embeddings -> trainable adapter -> Stage 1 Top-k MIL -> y^a
Video + facial features + y^a -> Stage 2 UGGR -> refined labels ŷ
Video + facial features + ŷ -> Stage 3 fresh visual encoder -> learned h_t
Frozen Stage 3 encoder h_t + object/system/audio tokens -> Stage 4 CMAF
                                      -> clip probabilities -> session score
Aligned violation indicators -> separate cumulative risk report
```

Inference uses the trained visual encoder and CMAF only (not training-time pseudo-label generation or UGGR). Support a vision-only encoder classifier when auxiliary inputs are unavailable or disabled.

Each dataset sample contains raw backbone features `[L,raw_dim]`, face features `[L,face_dim]`, face-presence indicators `[L,1]`, object features `[L,1]`, OS features `[L,4]`, audio features `[L,1]`, modality-availability masks, valid-segment mask `[L]`, segment timestamps, Y, and optional diagnostic y*. Batch tensors prepend dimension B. Keep diagnostic labels out of model forward calls and training targets. Exclude padding from attention, graph propagation, losses, scoring and metrics.

## 6. Notebook implementation order

### Cell 0 — Setup

Check environment and GPU. Install only compatible missing dependencies. Expected dependencies: torch, torchvision, transformers, scikit-learn, matplotlib, seaborn, pandas, opencv-python-headless, mediapipe, ultralytics, pytorchvideo, pytest; optionally use FFmpeg for audio extraction and webrtcvad if compatible. Prefer the specified energy-based VAD if optional speech packages fail. Document any additional dependency. Mount Drive in Colab. Print environment versions and status. No dataset downloads.

### Cell 1 — CONFIG and shared utilities

Implement the dataclass and execution profiles. Define seed handling, safe metric helpers, masked top-k session scoring (mean of highest min(3, number of valid segments) clip probabilities), threshold selection, device transfer and checkpoint helpers before any training stage needs them. Make local imports side-effect-free for tests.

### Cell 2 — Data audit and manifest

Real mode expects, but must not assume without checking:

```text
DATA_DIR/
  videos/<session_id>.mp4
  labels.csv                 # session_id, subject_id, label
  frame_labels.csv           # optional: session_id, start_s, end_s
  os_events.csv              # optional: session_id, timestamp_s, event_type
```

Provide one small `load_manifest()` adapter. Print actual directory structure (depth 2), file counts, anonymised schema/sample information, and validate matching video files, unique session IDs, valid labels, subject IDs, timestamps and split feasibility. If real layout differs, stop that real-data run with an actionable message; do not fabricate filenames or labels. Synthetic mode must work without any real files.

### Cell 3 — Feature extraction and caching

Real mode:

- Decode videos with OpenCV, preserve actual timestamps/FPS, convert BGR to RGB, form non-overlapping 16-frame clips. Handle corrupt files explicitly. Resize/crop to 224×224. Use the pretrained model's documented preprocessing, input layout, temporal sampling and normalization; do not blindly apply I3D normalization to VideoMAE.
- I3D: use a verified pretrained Kinetics-400 I3D implementation (prefer PyTorchVideo i3d_r50 if supported). Extract pooled penultimate embeddings, not classification logits. Verify actual output dimension with a forward pass (expected 2048 for i3d_r50).
- VideoMAE-B: frozen pretrained video encoder, e.g. `MCG-NJU/videomae-base-finetuned-kinetics` if available and appropriate. Extract and mean-pool hidden representations (expected 768), not classifier logits. Verify model API, checkpoint availability, processor settings and tensor shapes. Document alternatives if required rather than silently switching architectures.
- Both backbones frozen, evaluation mode, no gradients. Use batches of up to 8 clips and CUDA mixed precision where supported; reduce batch size on OOM. Cache raw features, not outputs of trainable adapters.
- Divide the entire session timeline into 32 contiguous segments, aggregate short-clip features by mean, and L2-normalize with numerical guards. If fewer than 32 valid clips exist, use padded positions with validity masks. Do not count repeated padding as real observations. Keep timestamp ranges for visual/audio/OS alignment and report localization resolution.
- Face pipeline: MediaPipe FaceMesh/Face Landmarker (document replacement for OpenFace 2.0) at approximately 5 fps. Compute head pose, left/right iris/gaze proxies, EAR, mouth aspect ratio; aggregate valid observations by mean/std. If no face is detected in an otherwise available video segment, set face-presence to zero and use safe missing values. Distinguish detector failure/missing video from actual absence. Infer face feature dimension from schema rather than padding to 245. Preserve raw EAR/gaze diagnostics separately from normalized model inputs.
- Object pipeline: YOLOv8n or verified compatible COCO detector (replacement for YOLOv7), sampled every 15th frame; flag phones and possible secondary displays. A laptop/TV detection alone is not proof that a device is unauthorized. Keep detections as candidate evidence.
- Audio: extract actual mono audio from video using FFmpeg or a verified equivalent, resample to 16 kHz, compute short-time RMS on normalized PCM (default threshold 0.02) and voiced/activity fraction per segment. If using energy only, call it energy-based acoustic activity, not a validated speech detector. `V_audio=1` if activity fraction >0.2. Align timestamps. If audio is absent, set availability mask false rather than fabricate audio.
- OS: load timestamped observed events if provided, align to segment boundaries, aggregate four binary channels `[clipboard, task_switch_or_focus_loss, screenshot, any]`. The fourth is derived from the first three. If no OS logs, mark the modality unavailable in the primary real experiment. No synthetic OS events in primary real evaluation.
- Cache per-session raw features and metadata to Drive, validate them, and skip complete matching caches on resume.

Synthetic mode:

- Generate approximately 200 sessions from approximately 60 subjects (debug can be smaller, with sufficient subjects per class), ~60/40 positive/negative, with subject-specific nuisance variation and some overlap between classes.
- Normal raw features drawn from noisy distributions; positive sessions have 1–3 contiguous anomalous spans covering 5–20% of valid segments with configurable mean shift (default s sampled from U(0.5,1.5)) in a shared latent subspace. Face features have correlated weaker shifts. Use a consistent latent data-generating process across both simulated backbones with distinct observation noise and projection dimensions; label all such comparisons SIMULATED BACKBONES. Do not infer VideoMAE superiority from this setup.
- Generate object, audio and OS signals with both true-event and benign-event rates, missing modalities and visually subtle positive sessions. The synthetic generator can use latent anomaly spans, but y* is never exposed to fitting. Save latent labels separately for diagnostics. Default positive OS event rate sampled from U(0.05,0.6) inside anomalous spans (some positives have zero events); negative benign rate U(0,0.15). Include overlap for audio and object channels too. Preserve availability flags and raw diagnostic values.

### Cell 4 — Split, normalize and create datasets

Use group-aware stratification (e.g. StratifiedGroupKFold-based logic or deterministic candidate group splits), targeting 70/10/20. Check both classes exist in each split; if impossible, report why instead of silently using a session-level random split. Print group and class counts. Use one saved split per seed, shared by every backbone, ablation and model for that seed. Across seeds, allow different deterministic group splits and initializations; clearly report that variability includes split variability. Use identical synthetic latent sessions for paired experiments.

Fit normalization on valid, available training observations only; use epsilon for zero variance. Transform validation/test using the saved train statistics. Preserve missing modality masks and do not let normalization create artificial evidence. Build DataLoaders. Keep primary real evaluation and label-conditioned simulation separate. If desired, add a separately labelled real-visual + simulated-OS stress experiment, never consulting real clip annotations to generate inputs. Explicitly declare the simulation dependence on session labels and do not call it leakage-free real validation.

### Cell 5 — Define all model classes

- `BackboneAdapter`: Linear raw_dim→1024 + LayerNorm, trainable. Stage 1 trains its own adapter jointly with MIL. Stage 2 and Stage 3 each have trainable adapters as part of their encoders; document initialization policy and keep it fixed across ablations. All learned adapters must be fit only on train data.
- `MILHead`: 1024→512→32→1, ReLU, dropout 0.6, sigmoid. Stage 1 uses backbone features through its adapter.
- `SessionEncoder`: adapter output + face features + face presence -> Linear to 256 -> one self-attention block (4 heads, dropout 0.1, positional information, padding mask) -> two-layer GCN (256→256→128, ReLU/dropout 0.3) -> 2-class logits. Expose 128-d contextual embeddings h_t. Build graph from a fixed representation of cached normalized visual embeddings, not ground-truth labels. Use adjacency with self-loops and row-normalization for the GCN; mask padding. This is a CHEESE-inspired encoder, not a reproduction of undocumented original internals.
- `CMAF` and parameter-comparable `ConcatFusion` (target parameter count within ±10%, report actual counts). Define raw-feature-query variant for ablation. Implement mask handling for missing channels and safe all-auxiliary-missing fallback.

### Cell 6 — Stage 1: Top-k distributional MIL

Implement report Eq. 6.1–6.2:

```text
L_rank = max(0, 1 - mean(topk(s_positive,k)) + mean(topk(s_negative,k)))
L_MIL  = L_rank + λ1 Σ_l (s_l-s_(l+1))² + λ2 Σ_l s_l
```

Only valid consecutive positive segments enter smoothness; sparsity is on valid positive segments. For short bags use min(k, valid length), and test equivalence to Sultani max-ranking at k=1. Test gradients through selected scores when hinge is active (regularizers can give other gradients). Train on paired positive/negative bags. Select checkpoints and k on validation session metrics only; for controlled ablations also report fixed k=4 and the full k sweep.

Generate TRAIN pseudo-labels from best MIL checkpoint in eval mode. Min-max normalize positive-bag scores over valid segments; if constant, retain bounded original scores rather than divide by zero. Negative-bag pseudo-labels are exactly zero. Store soft labels and optional hard labels at 0.5. Report score/span diagnostics where y* is available, but do not use them for selection. Never train on validation/test pseudo-labels.

### Cell 7 — Stage 2: Uncertainty-Guided Graph Refinement (UGGR)

Follow Algorithm 1 and Eqs. 6.3–6.9. Warm up a student SessionEncoder for one epoch using y^a; initialize teacher as a no-grad EMA copy in eval mode. Work per session, never propagate between subjects/splits. Refine only positive training bags; negative labels stay zero.

For each refinement round:

1. Teacher predicts p_i = probability of anomaly on each valid segment.
2. Binary Shannon entropy H_i = -p_i log2(p_i) - (1-p_i) log2(1-p_i), with numerical guards. H∈[0,1].
3. Confident C={i: H_i≤τ}, uncertain U={i: H_i>τ}.
4. For confident i, ŷ_i=(1-H_i)p_i+H_i y^a_i.
5. A_T(i,j)=exp(-|i-j|); A_F(i,j)=exp(cos(x_i,x_j)-1); A=λA_T+(1-λ)A_F. Mask padding and zero diagonal for label propagation. Use stable cosine normalization. For uncertain i, ŷ_i=Σ_{j∈C} A_ij ŷ_j / Σ_{j∈C} A_ij. If C is empty or denominator<ε, retain y^a_i. Keep graph propagation separate from the trainable GCN; do not misrepresent the weighted-average update as a learned GCN layer.
6. Train student for E_ROUND epochs with soft-target cross-entropy plus β MSE(student anomaly probability, detached teacher probability). Cache or recompute teacher targets consistently with the documented update schedule. Use EMA after each student optimizer update (document this engineering choice; allow per-round update for report comparison). Teacher receives no gradients. No use of test or validation labels in refinement.
7. Log |C|, |U|, entropy, fallback counts, label distribution, and available post-hoc clip AUC/MAE. Save labels and checkpoint each round.

Document Eq. 6.10 ambiguity: the report's teacher CE term does not clearly define a student consistency gradient. This implementation explicitly uses student-to-frozen-teacher consistency. The default 10 student epochs per refinement round is a configurable deviation from the report's one epoch. Return the last completed round's refined labels; never claim refinement improves labels unless metrics demonstrate it.

### Cell 8 — Stage 3: Final visual encoder

Train a fresh SessionEncoder from scratch on TRAIN refined soft labels, as specified in the revised engineering prompt. Use weighted soft-target CE (weights from training pseudo-label frequency with smoothing and guard for missing classes; log weights). Use validation session F1 for checkpointing (fixed provisional 0.5 score threshold, or explicitly configured validation-only threshold policy; keep it identical for all models). Save best checkpoint. The visual embedding used by fusion must come from this trained encoder, not the raw backbone. Test that the encoder is connected correctly.

### Cell 9 — Stage 4: Cross-Modal Attention Fusion

Freeze Stage 3 encoder and run it in eval mode. Use its 128-d h_t as the visual query, projected to d_model=256. Each of object `[1]`, system `[4]` and audio `[1]` is independently projected into a distinct key/value token. Add modality identity information if necessary. Use nn.MultiheadAttention (4 heads) over the three auxiliary tokens per valid segment. Do not concatenate auxiliaries into one attention token (single-key softmax is always 1).

Apply residual + LayerNorm and an MLP head with sigmoid clip probability. Explicitly pass modality masks to attention; a missing token must not act as observed zero. If all auxiliary tokens are unavailable, skip attention safely and use a visual-only residual path. If visual data is unavailable, use a learned missing-visual query or explicit availability-conditioned fallback; do not confuse absence with normality. Test all-missing edge cases and finite outputs. Modality dropout p=0.2 corrupts/replaces visual embeddings during training; log the exact policy and use the same corruption conditions for comparable baselines. Attention weights are not proof of sensor reliability.

Training: use weighted BCE with logits against refined soft clip labels (negative bags remain zero) plus configurable bag-level BCE on the differentiable masked top-3 mean of clip probabilities against Y. The bag-level term is necessary so visual pseudo-label noise does not completely suppress independent audio/system evidence. Clamp probabilities as needed for numerical stability; training uses no y*. Compute class weights on train only. Early-stop on validation ROC-AUC. Save best fusion checkpoint. This soft-target + bag supervision is a documented engineering extension to the report and supersedes the previous hard-only clip BCE specification.

Variants: `cmaf`, `concat`, `cmaf_raw` (raw adapted backbone + face features query), `none` (encoder logits only). Do not inadvertently train the frozen encoder. The raw-query ablation uses a clearly documented trainable projection/adapter and a matched training budget. For missing visual tests, use identical random corruptions and fixed validation thresholds for both CMAF and concat: 0%, 25%, 50%, 100% of valid segments replaced by controlled noise. Optionally also test actual mask-based dropout; do not call Gaussian noise a genuine camera occlusion dataset.

### Cell 10 — Cumulative risk reporting

Implement Eq. 6.14 with O(T) recurrence: `R_t = γ R_(t-1) + Σ_k w_k V_k(t)`, starting at zero. Test against the explicit weighted sum. Use observed indicators and availability masks. V_sys=any event; V_obj=object flag; V_audio=activity fraction>0.2; V_gaze=possible face absence or sustained low EAR (default raw EAR threshold 0.22, configurable persistence, not an isolated blink). Report unavailable evidence separately. Use segment timestamps and explain decay is per segment, not per second. Plot risk curves and violation counts for three reproducibly selected sessions. This is a rule-based review layer, separate from the learned classifier; do not call it a calibrated probability.

### Cell 11 — Evaluation

Session score = mean of top min(3, valid length) clip probabilities. Select two thresholds on validation data only: (a) maximize Youden J = TPR-FPR; (b) highest threshold meeting validation recall≥0.95 (maximize specificity under the recall constraint). Document ties, comparison convention and infeasible/undefined cases. Do not guarantee test recall. Define thresholds before final test evaluation.

For each seed, configuration and threshold, report test class counts, TN/FP/FN/TP (assert total), accuracy, balanced accuracy, precision, recall, specificity, F1, ROC-AUC, average precision (PR-AUC convention stated), and minimum FPR for TPR≥0.90 (FAR@90, diagnostic ROC statistic, not deployment threshold). Add majority-class baseline fitted on train. Report undefined metrics explicitly rather than invent numbers. Warn if specificity<0.5 or accuracy≤majority baseline+0.02.

Calculate bootstrap 95% CIs on test predictions using subject-level resampling to account for correlated sessions; skip and count resamples missing a class when metrics require both classes. Keep thresholds fixed. Report seed-level results and mean±SD, along with the number of valid runs. Do not treat overlapping test splits across seeds as independent samples. Produce confusion matrices, ROC and PR curves. Where true clip annotations exist, report masked clip ROC-AUC and temporal IoU using a validation-selected threshold or fixed predeclared threshold; do not tune on test annotations. Save predictions and split IDs for reproducibility (anonymized identifiers, no raw biometric data).

### Cell 12 — Ablation studies

Research profile only, all seeds, identical split per seed, data, comparison settings and training budgets where relevant. Cache reusable trained components without sharing test-tuned state. Define the experiment matrix before final testing.

A. CHEESE-inspired baseline: k=1, no UGGR, vision-only final encoder.
B. A + Top-k MIL, k∈{1,2,4,8} (k=1 can reuse A).
C. B + UGGR (fixed/default k or validation-selected k, clearly labelled).
D. C + CMAF.
E. Concat vs CMAF under controlled visual corruption.
F. I3D vs VideoMAE for A and D: compare absolute and relative gains per backbone using paired splits. In synthetic mode call them simulated backbones, not real pretrained feature comparisons.
G. CMAF trained visual embedding vs raw-feature query.

Report per-seed and aggregate CSV tables and bar plots; include ROC-AUC, F1, recall, specificity and parameter counts where appropriate. Do not assume any ablation improves performance. Report negative and inconclusive findings. The CHEESE-inspired baseline is not evidence of superiority over published CHEESE unless the original model is actually reproduced.

### Cell 13 — Leakage and robustness audit

- Assert subject-disjointness, training-only preprocessing, training target provenance, and validation-only selection. Inspect data construction for label-dependent features and duplicated sessions.
- Train simple system-only and audio-only classifiers on the same training splits and evaluate on held-out splits. Report their AUC alongside channel availability and class counts. AUC>0.95 is an audit trigger, not conclusive proof of leakage; lower AUC is not proof of leakage absence.
- For synthetic or separately labelled simulation stress experiments only, compare benign event distributions against the artificially easy setup where negative sessions have no OS events. Retrain both conditions using matching seeds. Also test label-independent OS/audio controls or shuffled auxiliary channels to check dependence. Explain that label-conditioned generation can inflate results even with overlapping class distributions.
- For primary real data use only observed modalities and missingness masks. No test labels or annotations may be used to manufacture model inputs. If real OS logs are absent, explicitly state that genuine system-integrity detection was not validated.

### Cell 14 — Export

Save checkpoint state_dicts, optimizer state where resume is supported, best epoch, configuration, schema, fitted preprocessing statistics, seed and split manifests, per-run metrics CSV, aggregated metrics CSV, ablation and audit tables, PNG plots, `results.json` and `experiment_summary.md`. JSON must distinguish synthetic, real observed data, and mixed simulation experiments, record skipped/unexecuted runs, limitations and deviations. Do not serialize NaN as invalid JSON; use null with explanation. Print actual artifact paths and completed stages. Only print success for operations that actually finished.

## 7. Required tests and completion criteria

Add fast tests for:

- Valid tensor shapes and finite outputs through all four stages, with variable batch size and padding.
- k=1 MIL loss equivalence, active-hinge gradients, smoothness/sparsity and constant-score pseudo-label handling.
- Entropy at p=0,0.5,1; confident interpolation; graph symmetry before normalization, masked propagation, no confident neighbors fallback; negative pseudo-label invariant.
- EMA update numerical correctness, no teacher gradients, no gradients through frozen Stage 3 encoder in CMAF.
- CMAF separate modality tokens, attention masks, absent modalities, no-auxiliary fallback and no NaNs.
- Risk recurrence equivalence; threshold highest-recall rule; confusion matrix consistency; no subject overlaps and no training access to held-out clip labels.
- Feature cache invalidation/resume, checkpoint reload and a tiny end-to-end synthetic CPU test. Validate the notebook cell ordering, generation and syntax.

Complete the implementation when source and notebook exist, local executable tests have passed or documented failures are explicitly listed, and the synthetic debug pipeline has been verified in an available environment. Colab GPU success must be reported separately and only after an actual run. Research runs and real dataset experiments require the data, compute and approvals; never claim completion or report metrics for those before execution.

At the end, provide a concise implementation status: files created, tests actually run (with pass/fail), unresolved blockers, report deviations, exact next Colab step, and which results are still unverified. The final model is a research prototype for human-reviewed exam-integrity evidence, not a validated production cheating detector.
