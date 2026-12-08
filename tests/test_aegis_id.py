"""Fast mathematical, feature and integration checks."""
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

import aegis_id as a
from generate_notebook import ROOT, notebook


@pytest.fixture(scope="module")
def sample():
    cfg = a.Config(L=8, FEAT_DIM=32, D_MODEL=32, SESSIONS=24, SUBJECTS=12)
    a.seed_all(0, 2)
    sessions, features, truth = a.synthetic(cfg)
    split = a.group_split(sessions, 0)
    return cfg, sessions, features, truth, split, a.Bags(features, sessions, split["train"])


def test_mil_math_and_gradients():
    p = torch.tensor([[.2, .5, .8, 99.]], requires_grad=True)
    n = torch.tensor([[.1, .3, .4, 99.]], requires_grad=True)
    v = torch.tensor([[True, True, True, False]])
    assert a.mil_loss(p, n, v, v, 1, 0, 0).item() == pytest.approx(1 - .8 + .4)
    a.mil_loss(p, n, v, v, 2, 0, 0).backward()
    torch.testing.assert_close(p.grad, torch.tensor([[0., -.5, -.5, 0.]]))
    torch.testing.assert_close(n.grad, torch.tensor([[0., .5, .5, 0.]]))
    mask = torch.tensor([[True, False, True, False]])
    assert a.mil_loss(p, n, mask, v, 1, 3., 2.).item() == pytest.approx(.6 + 2)
    assert a.mil_loss(p, n, v, v, 1, 3., 2.).item() == pytest.approx(.6 + 3 * .18 + 2 * 1.5)
    assert a.top_mean(p, mask, 10).item() == pytest.approx(.5)


def test_pseudo_labels_keep_constant_and_zero_negative():
    scores = torch.tensor([[.3, .3, .9], [.7, .7, .6], [.2, .8, .4]])
    mask = torch.tensor([[True, True, False]] * 3)
    output = a.pseudo_labels(scores, mask, torch.tensor([1., 0., 1.]))
    torch.testing.assert_close(output, torch.tensor([[.3, .3, 0.], [0., 0., 0.], [0., 1., 0.]]))


def test_entropy_graph_and_propagation():
    torch.testing.assert_close(a.entropy(torch.tensor([0., .5, 1.])), torch.tensor([0., 1., 0.]))
    initial = torch.tensor([[.2, .7, .1, .9], [.2, .7, .1, .9], [.2, .7, .1, .9]])
    teacher = torch.tensor([[.95, .5, .5, 1.], [.5, .5, .5, .5], [.95, .5, .5, 1.]])
    valid = torch.tensor([[True, True, True, False]] * 3)
    raw = torch.randn(3, 4, 7)
    graph = a.adjacency(raw, valid, .5, False)
    torch.testing.assert_close(graph, graph.transpose(-1, -2))
    assert not graph[:, -1].any()
    assert not graph.diagonal(dim1=-1, dim2=-2).any()
    target, info = a.refine(initial, teacher, raw, valid, torch.tensor([1., 1., 0.]), a.Config())
    h = a.entropy(teacher[0, 0])
    expected = (1 - h) * teacher[0, 0] + h * initial[0, 0]
    torch.testing.assert_close(target[0, :3], expected.expand(3))
    torch.testing.assert_close(target[1, :3], initial[1, :3])
    assert not target[2].any() and not target[:, -1].any()
    assert info["fallback"] == 3


def test_ema_and_frozen_encoder(sample):
    cfg, _, _, _, _, bags = sample
    teacher = torch.nn.Linear(1, 1, bias=False).requires_grad_(False).eval()
    student = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        teacher.weight.fill_(2.)
        student.weight.fill_(6.)
    a.ema_update(teacher, student, .75)
    assert teacher.weight.item() == 3. and teacher.weight.grad is None
    encoder = a.SessionEncoder(*bags.shape(), cfg)
    model = a.Inference(encoder, a.CMAF(cfg)).train()
    batch = bags.batch(bags.train[:4], torch.device("cpu"))
    model(batch).sum().backward()
    assert not encoder.training and all(parameter.grad is None for parameter in encoder.parameters())
    assert model.fusion.query.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("batch_size", [1, 3])
def test_shapes_masks_and_embedding_connection(sample, batch_size):
    cfg, _, _, _, _, bags = sample
    batch = bags.batch(bags.train[:batch_size], torch.device("cpu"))
    valid = batch["valid"]
    mil = a.MIL(bags.shape()[0], cfg)
    encoder = a.SessionEncoder(*bags.shape(), cfg).eval()
    logits, embedding = encoder(batch)
    assert mil(batch).shape == valid.shape and logits.shape == (*valid.shape, 2)
    assert embedding.shape == (*valid.shape, 128)
    assert not embedding[~valid].any()
    cmaf = a.CMAF(cfg).eval()
    original = cmaf(embedding, batch)
    assert original.isfinite().all()
    assert not torch.equal(original[valid], cmaf(embedding + 1, batch)[valid])
    batch["available"][..., 2:] = False
    model = a.Inference(encoder, cmaf).eval()
    before = model(batch)
    for key in ("obj", "os", "audio"):
        batch[key].fill_(999.)
    torch.testing.assert_close(before, model(batch))
    batch["available"][:] = False
    assert model(batch).isfinite().all()


def test_attention_uses_three_tokens_and_masks(sample):
    cfg, _, _, _, _, bags = sample
    batch = bags.batch(bags.train[:1], torch.device("cpu"))
    batch["available"][..., 2:] = False
    batch["available"][0, 0, 3] = True
    fusion = a.CMAF(cfg).eval()
    captured = {}

    def hook(_module, args, kwargs):
        captured["tokens"] = args[1].shape[1]
        captured["mask"] = kwargs["key_padding_mask"]

    fusion.attention.register_forward_pre_hook(hook, with_kwargs=True)
    embedding = torch.zeros(1, cfg.L, 128)
    first = fusion(embedding, batch)
    batch["obj"].fill_(500.)
    second = fusion(embedding, batch)
    torch.testing.assert_close(first, second)
    assert captured["tokens"] == 3
    assert captured["mask"].tolist() == [[True, False, True]]


def test_risk_and_thresholds():
    flags = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [1., 0.]])
    valid = torch.tensor([True, True, False, True])
    weights = torch.tensor([3., 1.])
    output = a.risk_curve(flags, valid, .9, weights)
    hits = flags[valid] @ weights
    expected = torch.stack([sum(hits[j] * .9 ** (i - j) for j in range(i + 1)) for i in range(3)])
    torch.testing.assert_close(output[valid], expected)
    assert output[2] == 0
    y = np.array([0, 1, 0, 1, 1])
    score = np.array([.1, .8, .5, .65, .55])
    threshold = a.thresholds(y, score)["high_recall"]
    assert threshold == .55
    report = a.evaluate(y, score, threshold)
    assert report["tn"] == 2 and report["tp"] == 3 and report["far_at_90"] == 0.
    reversed_scores = np.array([.8, .1, .7, .2, .3], dtype=np.float32)
    above = a.thresholds(y, reversed_scores)["youden"]
    assert a.evaluate(y, reversed_scores, above)["tp"] == 0


def test_group_split_train_only_and_paired_synthetic(sample):
    cfg, sessions, features, truth, split, bags = sample
    subject_groups = [{sessions[i].subject for i in indices} for indices in split.values()]
    assert sum(map(len, subject_groups)) == len(set.union(*subject_groups))
    for group in split.values():
        assert {sessions[i].label for i in group} == {0, 1}
    assert not {"truth", "clip_labels", "y_star"}.intersection(bags.batch(bags.train, torch.device("cpu")))
    changed = [{key: value.clone() for key, value in row.items()} for row in features]
    for index in split["test"]:
        changed[index]["raw"].fill_(99.)
    after = a.Bags(changed, sessions, split["train"])
    torch.testing.assert_close(after.stats["raw"]["mean"], bags.stats["raw"]["mean"])
    paired, _, paired_truth = a.synthetic(replace(cfg, BACKBONE="videomae", SYNTH_CONDITION="independent"))
    assert paired == sessions
    assert all(torch.equal(value, paired_truth[key]) for key, value in truth.items())


def test_cache_resume_and_invalidation(tmp_path, sample):
    cfg, _, features, _, _, _ = sample
    value = features[0]
    video = tmp_path / "session.mp4"
    video.write_bytes(b"simulated contents")
    row = a.Session("session", "subject", 0, video)
    cfg = replace(cfg, CACHE_DIR=tmp_path)
    first = a.cache_path(row, cfg, None)
    assert first != a.cache_path(row, replace(cfg, AUDIO_RMS=.03), None)
    assert first != a.cache_path(row, cfg, [(0., 1)])
    video.write_bytes(b"new contents")
    assert first != a.cache_path(row, cfg, None)
    a.cached_features(first, cfg.L, 2048, lambda: value)
    a.cached_features(first, cfg.L, 2048, lambda: pytest.fail("Cache read did not resume"))
    first.write_bytes(b"partial payload")
    repaired = a.cached_features(first, cfg.L, 2048, lambda: value)
    torch.testing.assert_close(repaired["raw"], value["raw"])


def test_synthetic_end_to_end_and_checkpoint_reload(tmp_path, sample):
    cfg = replace(sample[0], OUT_DIR=tmp_path, DEVICE="cpu", MIL_EPOCHS=1, ENCODER_EPOCHS=1,
                  STUDENT_EPOCHS=1, FUSION_EPOCHS=1, BOOTSTRAP=4)
    result = a.execute(cfg)
    assert result["status"] == "COMPLETED" and result["experiment"] == "SIMULATED"
    item = result["runs"][0]
    path = a.Path(item["path"])
    assert (path / "predictions.csv").is_file() and (path / "D-cmaf-roc.png").is_file()
    selected = item["model_configs"]["D-cmaf"]
    encoder = a.SessionEncoder(2048, 18, cfg)
    fusion = a.CMAF(cfg)
    for module, key in ((encoder, "encoder_checkpoint"), (fusion, "fusion_checkpoint")):
        state = torch.load(path / selected[key], weights_only=True)
        module.load_state_dict(state["state_dict"])
        assert state["epoch"] == 1
    sessions, features, _ = a.synthetic(cfg)
    split = a.group_split(sessions, 0)
    bags = a.Bags(features, sessions, split["train"])
    out = a.Inference(encoder, fusion).eval()(bags.batch(torch.as_tensor(split["test"]), torch.device("cpu")))
    assert out.isfinite().all()


def test_notebook_generated_order_and_syntax():
    generated = notebook()
    assert generated == json.loads((ROOT / "aegis_id.ipynb").read_text())
    for index, cell in enumerate(generated["cells"]):
        assert cell["source"][0].startswith(f"# %% {index} —")
        compile("".join(cell["source"]), cell["id"], "exec")


def test_ablation_training_and_matched_corruptions(tmp_path, sample):
    cfg, sessions, _, _, split, bags = sample
    cfg = replace(cfg, MIL_EPOCHS=1, ENCODER_EPOCHS=1, STUDENT_EPOCHS=1,
                  FUSION_EPOCHS=1, ABLATIONS=True, K_VALUES=(1, 2, 4, 8))
    run = a.Run(cfg, bags, split, 0, torch.device("cpu"), tmp_path)
    plan = a.experiment_plan(cfg)
    models, _, chosen = a.fit_experiments(run, plan)
    assert set(models) == {"A-cheese-inspired", "B-top2", "B-top4", "B-top8", "C-uggr",
                           "D-cmaf", "E-concat", "G-raw-query"}
    assert chosen["model_configs"]["B-top4"]["k"] == 4
    assert models["E-concat"].encoder is models["D-cmaf"].encoder
    for name in ("D-cmaf", "E-concat", "G-raw-query"):
        result = run.predict(split["test"], lambda batch: models[name](batch, .5))
        assert result.isfinite().all()
    embedding = torch.zeros((1, 8, 128))
    valid = torch.tensor([[True, True, True, True, True, True, False, False]])
    generator = lambda: torch.Generator().manual_seed(7)
    first = a.corrupt_visual(embedding, valid, .5, generator())
    second = a.corrupt_visual(embedding, valid, .5, generator())
    torch.testing.assert_close(first, second)
    assert int(first.abs().sum(-1).gt(0).sum()) == 3
    assert len(a.channel_audit(run)) == 2


def test_real_manifest_and_observed_events(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "example.mp4").touch()
    (tmp_path / "labels.csv").write_text("session_id,subject_id,label\nexample,person,1\n")
    (tmp_path / "os_events.csv").write_text("session_id,timestamp_s,event_type\nexample,1.5,focus_loss\n")
    rows = a.load_manifest(tmp_path)
    assert len(rows) == 1
    assert a.event_rows(tmp_path, rows) == {"example": [(1.5, 1)]}
    (tmp_path / "os_events.csv").write_text("session_id,timestamp_s,event_type\nexample,-1,focus_loss\n")
    with pytest.raises(ValueError, match="Invalid OS timestamp"):
        a.event_rows(tmp_path, rows)


def test_evaluation_batches_preserve_training_rng():
    torch.manual_seed(42)
    before = torch.random.get_rng_state()
    indices = torch.tensor([8, 3, 1, 5, 2])
    batches = list(a.batches(indices, 2))
    assert [len(batch) for batch in batches] == [2, 2, 1]
    torch.testing.assert_close(torch.cat(batches), indices)
    torch.testing.assert_close(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("stage", ["mil-k1", "refine", "encoder", "fusion"])
def test_epoch_continuation_is_exact(sample, tmp_path, monkeypatch, stage):
    """Recreate a process at an epoch boundary and compare state bit for bit."""
    cfg, _, _, _, split, bags = sample
    cfg = replace(cfg, RESUME=True, MIL_EPOCHS=3, ROUNDS=2, STUDENT_EPOCHS=2,
                  ENCODER_EPOCHS=3, FUSION_EPOCHS=3, BATCH=8, EMA_INTERVAL="round")
    device = torch.device("cpu")
    targets = bags.y[bags.train, None].expand(-1, cfg.L).float() * .75

    def fit(path):
        run = a.Run(cfg, bags, split, 0, device, path, "checkpoint-unit-fixture")
        if stage == "mil-k1":
            a.train_mil(run, 1)
        elif stage == "refine":
            a.train_refinement(run, targets, "refine")
        elif stage == "encoder":
            a.train_encoder(run, targets, "encoder")
        else:
            a.seed_all(1, cfg.CPU_THREADS)
            encoder = a.SessionEncoder(*bags.shape(), cfg)
            a.train_fusion(run, encoder, targets, "cmaf", "fusion")
        return run.history

    expected_history = fit(tmp_path / "uninterrupted")
    save = a.Continuation.save

    class Interruption(Exception):
        pass

    def interrupt(self, **cursor):
        save(self, **cursor)
        if self.stage == stage and cursor["epoch"] == 1:
            raise Interruption

    with monkeypatch.context() as patch:
        patch.setattr(a.Continuation, "save", interrupt)
        with pytest.raises(Interruption):
            fit(tmp_path / "resumed")

    assert expected_history == fit(tmp_path / "resumed")
    expected = torch.load(tmp_path / "uninterrupted/continuation" / f"{stage}.pt", weights_only=True)
    actual = torch.load(tmp_path / "resumed/continuation" / f"{stage}.pt", weights_only=True)

    def equal(left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            assert len(left) == len(right)
            for first, second in zip(left, right):
                equal(first, second)
        else:
            assert left == right

    equal(expected, actual)
