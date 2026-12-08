# Aegis-ID synthetic debug diagnostics

The investigation reproduced the selected MIL pseudo-labels, UGGR output, and CMAF
checkpoint parameters from the original CPU run. All figures and values below are
**SIMULATED**, from one seed and one subject split. Diagnostic clip truth was isolated
from production fitting and model selection. The supervised probes deliberately use
simulation truth in a separate fit on training subjects only.

## MIL optimization and localization

| k | Ranking objective, first → last epoch | Selected epoch | Validation bag AUC | Train clip AUC | Validation clip AUC | Test clip AUC |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.996 → 0.947 | 4 | 0.875 | 0.220 | 0.252 | 0.371 |
| 4 | 1.001 → 0.907 | 1 | 1.000 | 0.494 | 0.702 | 0.518 |

The selected k=4 checkpoint scored normal and anomalous training clips 0.476
and 0.472 on average. Within positive training bags the min-max pseudo-label
AUC was 0.474, MAE 0.480 and IoU at 0.5 was 0.095. Pooling in the forced-zero
negative bags raised AUC to 0.699, concealing poor localization inside positive
bags. The validation checkpoint criterion measures session ranking and can prefer
a checkpoint with weak clip localization. Diagnostic truth should remain outside
checkpoint selection. k=4 training and validation bag BCE rose from 0.696/0.550
to 1.180/1.084 as ranking loss fell. The MIL ranking objective does not calibrate
clip or bag probabilities.

## Teacher confidence and refinement

The first round used a teacher copied after one warm-up epoch, which was two
optimizer steps. Entropy ≤0.6 requires p≤0.1461 or p≥0.8539. On the 517 eligible
positive-bag clips the teacher predicted 0.454–0.542, with mean entropy 0.9986.
All clips were uncertain. The actual propagation matrix had exact symmetry, no
diagonal or padded edges, and valid off-diagonal weights from 0.098 to 0.577.
Those weights are above the 0.001 floor. The fallback was caused by the empty
confident set, and the pseudo-labels were bit-for-bit unchanged. The EMA updates
occur after the first partition and cannot explain that partition. Four observed
EMA steps matched the formula within 1.2e-7, updated teacher weights and left
the teacher in eval mode without gradients.

The controlled warm-up replay kept the seed, data, pseudo-labels, batch size and
optimizer fixed. The one-epoch diagnostic reproduced the production probabilities.

| Warm-up epochs | Steps | Train soft CE | Eligible probability range | Confident |
|---:|---:|---:|---:|---:|
| 0 | 0 | — | 0.493–0.537 | 0 |
| 1 | 2 | 0.712 | 0.454–0.542 | 0 |
| 2 | 4 | 0.660 | 0.392–0.538 | 0 |
| 4 | 8 | 0.605 | 0.306–0.523 | 0 |
| 8 | 16 | 0.548 | 0.224–0.499 | 0 |
| 16 | 32 | 0.497 | 0.205–0.502 | 0 |

The initial warm-up left the teacher near chance. Extending it reduced loss
and shifted scores downward, with no confident clips at any measured budget.
This supports retaining the report schedule for the next replication. It does
not establish whether a different objective or graph would improve refinement.
The immediate bottlenecks in this run are weak within-bag pseudo-labels and
teacher confidence. A future research comparison should predeclare validation-only
criteria and report confidence coverage and positive-bag pseudo-label diagnostics
separately. There is no evidence here for lowering the entropy threshold or
extending warm-up in the default configuration.

[Teacher probability](results/diagnostics/teacher-probability.png) ·
[Teacher entropy](results/diagnostics/teacher-entropy.png)

## Gradients, tiny-data fitting and representation

| Production step group | Steps | Minimum gradient L2 | Minimum parameter change L2 |
|---|---:|---:|---:|
| MIL k=1 | 5 | 0.929 | 2.712 |
| MIL k=4 | 5 | 0.545 | 3.633 |
| UGGR student | 6 | 0.409 | 0.090 |
| Final visual encoder | 20 | 0.252 | 0.059 |
| CMAF | 10 | 0.598 | 0.073 |

No optimizer parameter had an absent gradient on these steps. The frozen
encoder's parameters were bit-for-bit unchanged during CMAF training. The
embedding was finite with 126 of 128 dimensions varying on valid clips.
Zeroing it changed test clip probabilities by 0.0097 on average and reduced
session AUC from 0.625 to 0.542. Replacing it with an untrained encoder changed
probabilities by 0.0130, with the same test session AUC of 0.625. This verifies
the connection and score sensitivity. The matched AUC with random embeddings
leaves the benefit of training the encoder unresolved.

With four training bags, reduced widths (32) and 80 steps per objective,
eval-mode losses fell for MIL (1.007→0.003), student warm-up (0.652→0.382),
student CE plus frozen-teacher consistency (0.382→0.329), final encoder
(0.692→0.454), and CMAF (1.439→0.624). Each ranked the four training bags
perfectly. The student reached 3/4 accuracy at 0.5 and retained the UGGR fallback
even in this control. This demonstrates capacity to optimize the objectives on
tiny data. It provides no estimate of generalization.

On held-out subjects, supervised clip probes achieved AUC 0.770 for raw visual
features, 0.613 for facial features and 0.904 for audio. This verifies learnable
signal in the simulation, including around the explicitly label-conditioned
audio stream. The trained encoder embedding probe reached 0.629, versus
0.600 for the untrained encoder. The raw-input probe had stronger clip discrimination
than the trained representation on this split.

## Session prediction and calibration

Training had 19 positive and 13 negative sessions. Validation had four positive
and two negative sessions, and test had six positive and four negative sessions.
Both validation threshold rules locked at 0.6031 and classified all six
validation bags correctly. Test score medians were 0.5997 for positives and
0.6003 for negatives. That overlap produced TN=3, FP=1, FN=3, TP=3, test AUC
0.625 and 60% accuracy. At 0.5 every test bag was positive, also producing
60% accuracy while missing the entire negative class. AUC and class-specific
counts show the weakness that accuracy obscures.

Eval-mode training bag BCE fell from 0.640 to 0.474 for the visual encoder while
validation BCE rose from 0.675 to 0.718. For CMAF, training BCE fell from
0.653 to 0.593 while validation BCE went from 0.569 to 0.608 and AUC from 1.0
to 0.75. The chosen checkpoint was epoch one. The small validation set and
overlapping held-out scores explain the fragility of the selected threshold on
this split. No thresholds were tuned against test data.

[Epoch metrics and comparable bag BCE](results/diagnostics/learning_curves.csv) ·
[Loss plot](results/diagnostics/train-validation-bag-bce.png) ·
[Full audit](results/diagnostics/diagnostics.json)

## Confirmed regression and rerun

The previous unshuffled evaluation DataLoader consumed PyTorch's global RNG
when an iterator was created. Additional read-only evaluation passes changed
the subsequent training dropout draws and prevented checkpoint replay. The
correction uses deterministic index slicing for evaluation and retains the
seeded shuffled loader for training. The regression test checks that evaluation
batches preserve the global RNG state. No training hyperparameters changed.

The corrected default run still fell back on all 517 clips. Its test AUC stayed
0.625 and recall stayed 0.50. Accuracy moved from 60% to 70% because one of the
ten test bags changed from false positive to true negative. This is a threshold
sensitivity observation on the same split. All 15 tests passed.

```sh
python3 -m pytest -q
python3 diagnose_aegis_id.py --legacy-loader
python3 aegis_id.py --device cpu --out-dir results/synthetic-debug-rng-fixed
python3 diagnose_aegis_id.py --baseline results/synthetic-debug-rng-fixed --out results/diagnostics-rng-fixed
```

## Colab T4 debug readiness

The installed CLI's root callback configures file logging before running the
requested subcommand. Both `--logtostderr` and a writable `--config` still
attempt a write to `~/.config/colab-cli/colab.log`. The narrow request to run
only `colab version` with the required sandbox access was rejected automatically
because this session disallows shell escalation. The minimum access to clear
that probe is a write grant to the CLI's dedicated configuration directory.
A local terminal can run the probe independently while the workspace sandbox
stays in effect. A later CLI runtime operation also needs its normal Colab
authentication and connectivity. No credentials need to be shared.

After explicit T4 approval and CLI verification, use the debug commands in the
README. Provision only the synthetic debug session, confirm that it has CUDA and
a T4, use the existing compatible PyTorch installation, and save the run to
Drive. The source and notebook are ready. The run will log stage losses and
validation metrics, and the commands retrieve the artifact archive before
stopping the session. The notebook offers the same synthetic GPU debug run if
CLI access remains blocked. GPU, real-data and full research results remain
unverified. No remote runtime has been provisioned.
