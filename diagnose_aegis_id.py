"""CPU-only, fixed-seed diagnostics for the saved synthetic debug experiment."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import Tensor
from torch.optim import optimizer as optimizer_hooks
from torch.nn import functional as F

import aegis_id as a

CPU = torch.device("cpu")


def distribution(values: Tensor) -> dict:
    values = values.detach().float().flatten()
    return {"n": len(values), "mean": values.mean().item(), "sd": values.std(unbiased=False).item(),
            "p0_p05_p50_p95_p100": values.quantile(torch.tensor([0., .05, .5, .95, 1.])).tolist()}


def describe_clips(p: Tensor, y: Tensor, mask: Tensor) -> dict:
    p, y = p[mask].detach(), y[mask].bool()
    return {"auc": a.auc(y.numpy(), p.numpy()), "mae": (p - y.float()).abs().mean().item(),
            "brier": (p - y.float()).square().mean().item(),
            "iou_at_0_5": a.divide(int(((p >= .5) & y).sum()), int(((p >= .5) | y).sum())),
            "normal": distribution(p[~y]), "anomalous": distribution(p[y])}


def weak_losses(run: a.Run, predictor) -> dict:
    values = {}
    for name in ("train", "validation"):
        ids = run.split[name]
        scores = run.predict(ids, predictor)
        y = run.bags.y[ids]
        score = a.top_mean(scores, run.bags.data["valid"][ids])
        error = F.binary_cross_entropy(score.clamp(1e-6, 1 - 1e-6), y)
        values[f"{name}_eval_bag_bce"] = error.item()
    return values


class AuditRun(a.Run):
    """Observe production training via evaluation hooks and optimizer hooks."""

    def __init__(self, *args):
        super().__init__(*args)
        self.extra = {}
        self.first_prediction = None

    def validation(self, predictor):
        with torch.random.fork_rng(devices=[]):
            self.extra = weak_losses(self, predictor)
        return super().validation(predictor)

    def log(self, stage, epoch, **values):
        super().log(stage, epoch, **values, **self.extra)
        self.extra = {}

    @torch.no_grad()
    def predict(self, indices, predictor):
        scores = super().predict(indices, predictor)
        if self.first_prediction is None:
            self.first_prediction = scores
        return scores


class OptimizerAudit:
    """Capture each real optimizer step, including zero and absent gradients."""

    def __init__(self):
        self.rows = {}
        self.stage = ""
        self.before = []

    def pre(self, optimizer, *_):
        self.before = [(p, p.detach().clone()) for group in optimizer.param_groups for p in group["params"]]

    def post(self, *_):
        params = [p for p, _ in self.before]
        row = {"grad_l2": math.sqrt(sum(p.grad.detach().square().sum().item() for p in params if p.grad is not None)),
               "delta_l2": math.sqrt(sum((p.detach() - old).square().sum().item() for p, old in self.before)),
               "tensors": len(params), "none_grad": sum(p.grad is None for p in params),
               "zero_grad": sum(p.grad is not None and not p.grad.any().item() for p in params),
               "changed_tensors": sum(not torch.equal(p.detach(), old) for p, old in self.before)}
        self.rows.setdefault(self.stage, []).append(row)


def comparison(run: a.Run, before: Tensor, after: Tensor, truth: Tensor) -> dict:
    train = run.bags.train
    valid = run.bags.data["valid"][train]
    positive = valid & run.bags.y[train, None].bool()
    return {"changed_segments": int((before[valid] != after[valid]).sum()),
            "max_absolute_change": (before[valid] - after[valid]).abs().max().item(),
            "before_all": describe_clips(before, truth[train], valid),
            "after_all": describe_clips(after, truth[train], valid),
            "before_positive_bags": describe_clips(before, truth[train], positive),
            "after_positive_bags": describe_clips(after, truth[train], positive)}


def histogram(path: Path, title: str, label: str, observations: dict[str, Tensor]) -> None:
    bins = np.linspace(0, 1, 51)
    a.draw_plot(path, title, label, "Fraction of valid positive-bag clips",
                [(key, (bins[:-1] + bins[1:]) / 2, np.histogram(v.numpy(), bins)[0] / v.numel())
                 for key, v in observations.items()])


def warmup_sweep(run: a.Run, initial: Tensor, truth: Tensor, reference: Tensor, path: Path) -> list[dict]:
    """Extend the documented warm-up with identical targets and optimizer settings."""
    cfg, bags, train = run.cfg, run.bags, run.bags.train
    generator = a.seed_all(run.seed, cfg.CPU_THREADS)
    model = a.SessionEncoder(*bags.shape(), cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.ENCODER_LR, weight_decay=cfg.WEIGHT_DECAY)
    valid = bags.data["valid"][train]
    positive = valid & bags.y[train, None].bool()
    chosen_epochs = {0, 1, 2, 4, 8, 16}
    rows, probabilities, entropies = [], {}, {}
    for epoch in range(max(chosen_epochs) + 1):
        losses = []
        if epoch:
            model.train()
            for offsets in a.batches(torch.arange(len(train)), cfg.BATCH, generator):
                batch = bags.batch(train[offsets], CPU)
                loss = a.soft_ce(model(batch)[0], initial[offsets], batch["valid"])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
        if epoch not in chosen_epochs:
            continue
        model.eval()
        with torch.random.fork_rng(devices=[]):
            p = run.predict(train, lambda batch: model(batch)[0].softmax(-1)[..., 1])
        if epoch == 1:
            torch.testing.assert_close(p, reference)
        h = a.entropy(p)
        refined, stats = a.refine(initial, p, bags.data["graph"][train], valid, bags.y[train], cfg)
        rows.append({"epochs": epoch, "optimizer_steps": epoch * math.ceil(len(train) / cfg.BATCH),
                     "training_soft_ce": float(np.mean(losses)) if losses else None,
                     "probability": distribution(p[positive]), "entropy_distribution": distribution(h[positive]),
                     **stats, "pseudo_quality": comparison(run, initial, refined, truth)})
        if epoch in {0, 1, 8, 16}:
            probabilities[f"{epoch} epochs"] = p[positive]
            entropies[f"{epoch} epochs"] = h[positive]
    histogram(path / "teacher-probability.png", "SIMULATED · Teacher probability after warm-up", "Anomaly probability",
              probabilities)
    histogram(path / "teacher-entropy.png", "SIMULATED · Teacher entropy after warm-up", "Binary entropy (bits)",
              entropies)
    return rows


def supervised_probes(run: a.Run, truth: Tensor, embeddings: Tensor) -> dict:
    """Use an isolated oracle probe to test whether features contain signal."""
    bags = run.bags
    valid = bags.data["valid"]
    channel = bags.raw_features["available"]
    representations = {"raw": bags.raw_features["raw"], "face": bags.raw_features["face"],
                       "audio": bags.raw_features["audio"], "encoder": embeddings}
    report = {}
    for name, x in representations.items():
        observed = valid if name == "encoder" else valid & channel[..., a.CHANNELS[name]]
        if name == "face":
            observed = observed & bags.data["presence"].squeeze(-1).bool()
        ids = run.split["train"]
        mask = observed[ids]
        p = LogisticRegression(C=1, max_iter=300, class_weight="balanced").fit(x[ids][mask], truth[ids][mask])
        per_split = {}
        for part, ids in run.split.items():
            mask = observed[ids]
            target = truth[ids][mask].numpy()
            score = p.predict_proba(x[ids][mask])[:, 1]
            per_split[part] = {"oracle_clip_auc": a.auc(target, score),
                               "positives": int(target.sum()), "clips": len(target)}
        report[name] = per_split
    return report


def tiny_overfit(run: a.Run) -> dict:
    """Overfit four training bags through the production objectives and model classes."""
    cfg = replace(run.cfg, FEAT_DIM=32, D_MODEL=32)
    bags = run.bags
    train = bags.train
    labels = bags.y[train]
    ids = torch.cat((train[labels == 1][:2], train[labels == 0][:2]))
    y = bags.y[ids]
    batch = bags.batch(ids, CPU)
    valid = batch["valid"]
    a.seed_all(run.seed, cfg.CPU_THREADS)

    def measure(model, optimizer, objective, predict, steps=80):
        model.eval()
        with torch.no_grad():
            initial = objective().item()
        for _ in range(steps):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            objective().backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            last = objective().item()
            score = a.top_mean(predict(), valid)
        return {"steps": steps, "eval_objective_before": initial, "eval_objective_after": last,
                "bag_scores": score.tolist(), "bag_accuracy_at_0_5": float(((score >= .5) == y.bool()).float().mean()),
                "bag_auc": a.auc(y.numpy(), score.numpy())}

    mil = a.MIL(bags.shape()[0], cfg)
    mil_opt = torch.optim.Adagrad(mil.parameters(), lr=cfg.MIL_LR)

    def mil_objective():
        score = mil(batch)
        return a.mil_loss(score[:2], score[2:], valid[:2], valid[2:], 4, cfg.SMOOTHNESS, cfg.SPARSITY)

    out = {"sessions": ids.tolist(), "labels": y.tolist(),
           "mil": measure(mil, mil_opt, mil_objective, lambda: mil(batch))}
    with torch.no_grad():
        initial = a.pseudo_labels(mil(batch), valid, y)
    student = a.SessionEncoder(*bags.shape(), cfg)
    student_opt = torch.optim.Adam(student.parameters(), lr=cfg.ENCODER_LR, weight_decay=cfg.WEIGHT_DECAY)
    student_predict = lambda: student(batch)[0].softmax(-1)[..., 1]
    out["uggr_student_warmup_objective"] = measure(
        student, student_opt, lambda: a.soft_ce(student(batch)[0], initial, valid), student_predict)
    with torch.no_grad():
        teacher = student_predict()
        targets, out["uggr_partition"] = a.refine(initial, teacher, batch["graph"], valid, y, cfg)
    out["uggr_student_consistency"] = measure(
        student, student_opt, lambda: (a.soft_ce(student(batch)[0], targets, valid) +
                                      cfg.BETA * F.mse_loss(student_predict()[valid], teacher[valid])),
        student_predict)
    encoder = a.SessionEncoder(*bags.shape(), cfg)
    weights = a.soft_weights(targets, valid)
    encoder_opt = torch.optim.Adam(encoder.parameters(), lr=cfg.ENCODER_LR, weight_decay=cfg.WEIGHT_DECAY)

    def encoder_predict():
        return encoder(batch)[0].softmax(-1)[..., 1]

    out["encoder"] = measure(encoder, encoder_opt, lambda: a.soft_ce(encoder(batch)[0], targets, valid, weights),
                             encoder_predict)
    fusion = a.CMAF(cfg)
    model = a.Inference(encoder, fusion)
    fusion_opt = torch.optim.Adam(fusion.parameters(), lr=cfg.FUSION_LR, weight_decay=cfg.WEIGHT_DECAY)

    def fusion_objective():
        z = model.logits(batch)
        p = targets[valid]
        clip = (weights[1] * p * F.softplus(-z[valid]) + weights[0] * (1 - p) * F.softplus(z[valid])).mean()
        return clip + cfg.BAG_WEIGHT * F.binary_cross_entropy(a.top_mean(z.sigmoid(), valid), y)

    out["fusion"] = measure(model, fusion_opt, fusion_objective, lambda: model(batch))
    return out


def legacy_batches(indices, size, generator=None):
    """Reproduce the original unshuffled DataLoader RNG side effect for archived checkpoints."""
    loader = a.DataLoader(a.TensorDataset(torch.as_tensor(indices)), batch_size=size,
                          shuffle=generator is not None, generator=generator)
    for (ids,) in loader:
        yield ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("results/synthetic-debug"))
    parser.add_argument("--out", type=Path, default=Path("results/diagnostics"))
    parser.add_argument("--legacy-loader", action="store_true", help="Replay checkpoints generated before the RNG fix")
    args = parser.parse_args()
    if args.legacy_loader:
        with patch.object(a, "batches", legacy_batches):
            investigate(args)
    else:
        investigate(args)


def investigate(args) -> None:
    result = json.loads((args.baseline / "results.json").read_text())
    entry = result["runs"][0]
    cfg = a.Config()
    seed = entry["seed"]
    a.seed_all(seed, cfg.CPU_THREADS)
    sessions, data, truth_by_id = a.synthetic(cfg)
    truth = torch.stack([truth_by_id[item.session] for item in sessions])
    split = a.group_split(sessions, seed)
    bags = a.Bags(data, sessions, split["train"])
    run = AuditRun(cfg, bags, split, seed, CPU, args.out / "replayed")
    archive = args.baseline / f"seed-{seed}" / cfg.BACKBONE / cfg.SYNTH_CONDITION
    selected = entry["model_configs"]["D-cmaf"]
    audit = OptimizerAudit()
    ema_checks = []
    update = a.ema_update

    def verify_ema(teacher, student, alpha):
        old = [p.detach().clone() for p in teacher.parameters()]
        expected = [alpha * t + (1 - alpha) * s.detach() for t, s in zip(old, student.parameters())]
        update(teacher, student, alpha)
        tensors = list(teacher.parameters())
        error = max((p - e).abs().max().item() for p, e in zip(tensors, expected))
        ema_checks.append({"max_abs_error": error,
                           "changed": any(not torch.equal(p, t) for p, t in zip(tensors, old)),
                           "teacher_received_gradients": any(p.grad is not None or p.requires_grad for p in tensors),
                           "teacher_eval": not teacher.training})
        assert error < 1e-6

    pre = optimizer_hooks.register_optimizer_step_pre_hook(audit.pre)
    post = optimizer_hooks.register_optimizer_step_post_hook(audit.post)
    stage1, stages = {}, {}
    try:
        for k in cfg.K_VALUES:
            audit.stage = f"mil-k{k}"
            initial, auc_val = a.train_mil(run, k)
            state = torch.load(archive / f"mil-k{k}-targets.pt", weights_only=True)
            torch.testing.assert_close(initial, state["soft"])
            mil = a.MIL(bags.shape()[0], cfg).eval()
            run.restore(f"mil-k{k}", mil)
            stage1[str(k)] = {"checkpoint_epoch": torch.load(archive / f"mil-k{k}.pt", weights_only=True)["epoch"],
                              "validation_bag_auc": auc_val, "clip_scores": {}}
            for name, ids in split.items():
                valid = bags.data["valid"][ids]
                p = run.predict(ids, mil)
                stage1[str(k)]["clip_scores"][name] = describe_clips(p, truth[ids], valid)
                if name == "train":
                    stage1[str(k)]["pseudo_quality"] = comparison(run, initial, initial, truth)["before_positive_bags"]
            stages[k] = initial
        initial = stages[selected["k"]]
        audit.stage = "uggr"
        run.first_prediction = None
        with patch.object(a, "ema_update", verify_ema):
            refined, _ = a.train_refinement(run, initial, "replay")
        teacher_at_round_start = run.first_prediction
        state = torch.load(archive / f"k{selected['k']}-uggr-round1-targets.pt", weights_only=True)
        torch.testing.assert_close(refined, state["soft"])
        audit.stage = "encoder"
        encoder = a.train_encoder(run, refined, "replay-encoder")
        random_encoder = a.SessionEncoder(*bags.shape(), cfg).eval()
        encoder_before = {key: value.detach().clone() for key, value in encoder.state_dict().items()}
        audit.stage = "fusion"
        model = a.train_fusion(run, encoder, refined, "cmaf", "replay-fusion")
        saved = torch.load(archive / "D-cmaf.pt", weights_only=True)
        for key, value in model.fusion.state_dict().items():
            torch.testing.assert_close(value, saved["state_dict"][key])
        assert all(torch.equal(value, encoder.state_dict()[key]) for key, value in encoder_before.items())
    finally:
        pre.remove()
        post.remove()

    ids = np.arange(len(sessions))
    embeddings = run.predict(ids, lambda batch: encoder(batch)[1])
    activation = embeddings[bags.data["valid"]]
    connection = {"all_finite": bool(activation.isfinite().all()),
                  "feature_sd_mean": activation.std(0, unbiased=False).mean().item(),
                  "nonconstant_embedding_dimensions": int((activation.std(0, unbiased=False) > 1e-6).sum()),
                  "frozen_encoder_unchanged_during_fusion": True, "counterfactuals": {}}
    current_scores = {}
    cutoffs = json.loads((archive / "validation_thresholds.json").read_text())["D-cmaf"]
    for name, part in split.items():
        probabilities = run.predict(part, model)
        score = a.top_mean(probabilities, bags.data["valid"][part])
        y = bags.y[part]
        current_scores[name] = {"class_counts": {"negative": int((y == 0).sum()), "positive": int((y == 1).sum())},
                                "negative_scores": distribution(score[y == 0]), "positive_scores": distribution(score[y == 1]),
                                "thresholds": {label: a.evaluate(y.numpy(), score.numpy(), cutoff)
                                               for label, cutoff in cutoffs.items() | {"fixed_0_5": .5}.items()}}
        for mode in ("trained", "zeros", "random_encoder"):
            def predictor(batch):
                if mode == "trained":
                    return model(batch)
                context = random_encoder(batch)[1]
                if mode == "zeros":
                    context = torch.zeros_like(context)
                return model.fusion(context, batch).sigmoid().masked_fill(~batch["valid"], 0.)
            p = run.predict(part, predictor)
            s = a.top_mean(p, bags.data["valid"][part])
            connection["counterfactuals"].setdefault(name, {})[mode] = {
                "clip_mean_abs_change": (p - probabilities).abs().sum().item() / bags.data["valid"][part].sum().item(),
                "bag_auc": a.auc(y.numpy(), s.numpy()),
                "clip_auc": a.auc(truth[part][bags.data["valid"][part]].numpy(),
                                  p[bags.data["valid"][part]].numpy())}
    train = bags.train
    valid = bags.data["valid"][train]
    positive = valid & bags.y[train, None].bool()
    graph = a.adjacency(bags.data["graph"][train], valid, cfg.MIX, self_loops=False)
    pair_mask = valid[:, :, None] & valid[:, None, :] & ~torch.eye(cfg.L, dtype=torch.bool)
    h = a.entropy(teacher_at_round_start)
    grid = torch.linspace(0, .5, 100001)
    boundary = float(grid[a.entropy(grid).le(cfg.ENTROPY)][-1])
    synthetic_signal = supervised_probes(run, truth, embeddings)
    random_embeddings = run.predict(ids, lambda batch: random_encoder(batch)[1])
    synthetic_signal["untrained_encoder"] = supervised_probes(run, truth, random_embeddings)["encoder"]
    diagnostics = {
        "mode": "SIMULATED, post-fit diagnostics", "seed": seed, "baseline": str(args.baseline),
        "stage1": stage1, "optimizer_steps": audit.rows, "ema_steps": ema_checks,
        "graph": {"symmetry_error": (graph - graph.transpose(1, 2)).abs().max().item(),
                  "diagonal_nonzero": int(graph.diagonal(dim1=1, dim2=2).count_nonzero()),
                  "padding_nonzero": int(graph[~(valid[:, :, None] & valid[:, None, :])].count_nonzero()),
                  "off_diagonal": distribution(graph[pair_mask]),
                  "confident_threshold_p_low": boundary, "confident_threshold_p_high": 1 - boundary,
                  "score": distribution(teacher_at_round_start[positive]), "entropy": distribution(h[positive])},
        "pseudo_labels": comparison(run, initial, refined, truth),
        "warmup": warmup_sweep(run, initial, truth, teacher_at_round_start, args.out),
        "scores": current_scores, "encoder_connection": connection,
        "supervised_oracle_probes": synthetic_signal, "tiny_overfit": tiny_overfit(run),
    }
    a.save_json(args.out / "diagnostics.json", diagnostics)
    a.write_csv(args.out / "learning_curves.csv", run.history)
    a.draw_plot(args.out / "train-validation-bag-bce.png", "SIMULATED · Comparable session BCE",
                "Epoch index within stage", "Eval-mode session BCE",
                [(f"{stage} {split_name}", np.array([r["epoch"] for r in run.history if r["stage"] == stage]),
                  np.array([r[key] for r in run.history if r["stage"] == stage]))
                 for stage in ("mil-k1", "mil-k4", "replay-encoder", "replay-fusion")
                 for split_name, key in (("train", "train_eval_bag_bce"), ("val", "validation_eval_bag_bce"))])
    print(args.out / "diagnostics.json")


if __name__ == "__main__":
    main()
