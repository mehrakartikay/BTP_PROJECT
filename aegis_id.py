# %% 0 — Setup
"""Aegis-ID weakly supervised examination-integrity experiments."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import torch
from sklearn import metrics
from sklearn.model_selection import GroupShuffleSplit
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


# %% 1 — Configuration and utilities
@dataclass
class Config:
    """Experiment configuration. Use profile() to populate research defaults."""

    MODE: Literal["synthetic", "real"] = "synthetic"
    PROFILE: Literal["debug", "research"] = "debug"
    BACKBONE: Literal["i3d", "videomae"] = "i3d"
    DATA_DIR: Path = Path("data")
    OUT_DIR: Path = Path("results")
    CACHE_DIR: Path = Path("cache")
    DEVICE: str = "auto"
    SEEDS: tuple[int, ...] = (0,)
    DATA_SEED: int = 32
    SESSIONS: int = 48
    SUBJECTS: int = 24
    L: int = 32
    FEAT_DIM: int = 1024
    D_MODEL: int = 256
    HEADS: int = 4
    K_VALUES: tuple[int, ...] = (1, 4)
    K_DEFAULT: int = 4
    Kdet: int = 15
    T: int = 8
    MIL_EPOCHS: int = 5
    MIL_PAIRS: int = 30
    MIL_LR: float = 0.01
    SMOOTHNESS: float = 8e-5
    SPARSITY: float = 8e-5
    ROUNDS: int = 1
    STUDENT_EPOCHS: int = 2
    EMA: float = 0.99
    EMA_INTERVAL: Literal["step", "round"] = "step"
    ENTROPY: float = 0.6
    BETA: float = 0.5
    MIX: float = 0.5
    FLOOR: float = 1e-3
    ENCODER_EPOCHS: int = 10
    ENCODER_PATIENCE: int = 30
    ENCODER_LR: float = 1e-4
    FUSION_EPOCHS: int = 5
    FUSION_PATIENCE: int = 15
    FUSION_LR: float = 3e-4
    BATCH: int = 16
    WEIGHT_DECAY: float = 5e-4
    MODALITY_DROPOUT: float = 0.2
    BAG_WEIGHT: float = 1.0
    BOOTSTRAP: int = 100
    ABLATIONS: bool = False
    DECAY: float = 0.98
    RISK_WEIGHTS: tuple[float, ...] = (3., 2.5, 1.5, 1.)
    EAR: float = 0.22
    EAR_PERSISTENCE: int = 2
    AUDIO_RMS: float = 0.02
    AUDIO_ACTIVITY: float = 0.2
    FACE_FPS: float = 5.
    OBJECT_STRIDE: int = 15
    EXTRACT_BATCH: int = 8
    SHIFT: tuple[float, float] = (0.5, 1.5)
    SYNTH_CONDITION: str = "overlap"
    CPU_THREADS: int = 2
    RESUME: bool = False
    PLATEAU_INTERVAL: int = 0

    @classmethod
    def profile(cls, name: str, **kwargs) -> Config:
        """Construct an execution profile with optional overrides."""
        values = {}
        if name == "research":
            values.update(SEEDS=(0, 1, 2), SESSIONS=200, SUBJECTS=60, MIL_EPOCHS=100,
                          K_VALUES=(1, 2, 4, 8), ROUNDS=3, STUDENT_EPOCHS=10,
                          ENCODER_EPOCHS=300, FUSION_EPOCHS=100, BOOTSTRAP=1000,
                          ABLATIONS=True)
        elif name != "debug":
            raise ValueError(f"Unknown profile {name}")
        return cls(PROFILE=name, **(values | kwargs))


def seed_all(seed: int, threads: int) -> torch.Generator:
    """Seed training and loader randomness."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    return torch.Generator().manual_seed(seed)


def atomic(path: Path, write: Callable[[Path], None]) -> None:
    """Publish a complete file with an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as file:
        temporary = Path(file.name)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path: Path, value: object) -> None:
    atomic(path, lambda p: p.write_text(json.dumps(value, indent=2, default=str, allow_nan=False)))


def save_tensor(path: Path, value: dict) -> None:
    atomic(path, lambda p: torch.save(value, p))


def top_mean(scores: Tensor, mask: Tensor, k: int = 3) -> Tensor:
    """Pool the top min(k, valid count) scores per bag."""
    assert scores.ndim == 2 and scores.shape == mask.shape and k > 0
    width = min(k, scores.shape[1])
    values = scores.masked_fill(~mask, -torch.inf).topk(width).values
    count = mask.sum(-1).clamp(max=width)
    return values.masked_fill(~torch.isfinite(values), 0).sum(-1) / count.clamp_min(1)


def auc(y: np.ndarray, score: np.ndarray) -> float | None:
    return float(metrics.roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None


def thresholds(y: np.ndarray, score: np.ndarray, recall: float = .95) -> dict[str, float]:
    """Select validation cutoffs using inclusive comparisons, breaking ties high."""
    if len(np.unique(y)) != 2 or not np.isfinite(score).all() or not 0 < recall <= 1:
        raise ValueError("Threshold selection requires finite validation scores and both classes")
    score = np.asarray(score, dtype=np.float64)
    fpr, tpr, cut = metrics.roc_curve(y, score, drop_intermediate=False)
    cut[0] = np.nextafter(score.max().astype(np.float64), np.inf)
    return {"youden": float(cut[np.argmax(tpr - fpr)]),
            "high_recall": float(cut[np.flatnonzero(tpr >= recall)[0]])}


def anonymous(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:20]


# %% 2 — Manifest
@dataclass(frozen=True)
class Session:
    """Source identity and weak session label."""

    session: str
    subject: str
    label: int
    video: Path | None = None


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"Expected CSV at {path}")
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"{path.name} must contain {sorted(required)}")
        return list(reader)


def load_manifest(directory: Path) -> list[Session]:
    """Validate the real dataset layout without exposing original identifiers."""
    if not directory.is_dir():
        raise ValueError(f"Set DATA_DIR to the directory containing labels.csv and videos/: {directory}")
    print("Dataset layout, names withheld:", [
        (p.name if p.name in {"videos", "labels.csv", "frame_labels.csv", "os_events.csv"}
         else "<other>", len(list(p.iterdir())) if p.is_dir() else None)
        for p in sorted(directory.iterdir())], flush=True)
    rows = read_csv(directory / "labels.csv", {"session_id", "subject_id", "label"})
    result = []
    seen = set()
    for row in rows:
        sid, subject, label = (row[key].strip() for key in ("session_id", "subject_id", "label"))
        if not sid or Path(sid).name != sid or not subject or label not in {"0", "1"} or sid in seen:
            raise ValueError("labels.csv requires unique safe session IDs, subject IDs and binary labels")
        seen.add(sid)
        video = directory / "videos" / f"{sid}.mp4"
        if not video.is_file():
            raise ValueError(f"Missing matching video for anonymized session {anonymous(sid)}")
        result.append(Session(sid, subject, int(label), video))
    print("Manifest", {"sessions": len(result), "subjects": len({s.subject for s in result}),
                       "positives": sum(s.label for s in result)}, flush=True)
    return result


def event_rows(directory: Path, sessions: list[Session], diagnostics: bool = False) -> dict:
    name = "frame_labels.csv" if diagnostics else "os_events.csv"
    path = directory / name
    if not path.is_file():
        return {}
    known = {row.session for row in sessions}
    fields = {"start_s", "end_s"} if diagnostics else {"timestamp_s", "event_type"}
    output = {}
    aliases = {"clipboard": 0, "task_switch": 1, "focus_loss": 1,
               "task_switch_or_focus_loss": 1, "screenshot": 2}
    for row in read_csv(path, fields | {"session_id"}):
        sid = row["session_id"]
        if sid not in known:
            raise ValueError(f"{name} contains an unknown session ID")
        if diagnostics:
            start, end = float(row["start_s"]), float(row["end_s"])
            if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
                raise ValueError("Invalid frame annotation interval")
            item = (start, end)
        else:
            stamp = float(row["timestamp_s"])
            kind = row["event_type"].strip().lower()
            if not math.isfinite(stamp) or stamp < 0 or kind not in aliases:
                raise ValueError("Invalid OS timestamp or event type")
            item = (stamp, aliases[kind])
        output.setdefault(sid, []).append(item)
    return output


# %% 3 — Feature extraction and caching
FEATURES = ("raw", "face", "presence", "obj", "os", "audio", "available", "valid",
            "times", "ear")
SCHEMA = 3
I3D_WEIGHTS = "https://dl.fbaipublicfiles.com/pytorchvideo/model_zoo/kinetics/I3D_8x8_R50.pyth"
MAE_WEIGHTS = "MCG-NJU/videomae-base-finetuned-kinetics"
FACE_WEIGHTS = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                "face_landmarker/float16/1/face_landmarker.task")


def validate_features(value: dict[str, Tensor], length: int, raw_dim: int) -> None:
    """Check segment alignment, widths, masks and numerical validity."""
    widths = {"raw": raw_dim, "presence": 1, "obj": 1, "os": 4, "audio": 1,
              "available": 5, "times": 2, "face": 18}
    for key in FEATURES:
        width = widths.get(key)
        expected = (length,) if width is None else (length, width)
        if key not in value or value[key].shape != expected or not value[key].isfinite().all():
            raise ValueError(f"Invalid cached feature {key}, expected {expected}")
    if value["valid"].dtype != torch.bool or value["available"].dtype != torch.bool:
        raise ValueError("Feature masks must be boolean")
    if not value["valid"].any() or (value["available"] & ~value["valid"][:, None]).any():
        raise ValueError("Inconsistent feature masks")


def cached_features(path: Path, length: int, raw_dim: int,
                    extract: Callable[[], dict[str, Tensor]]) -> dict[str, Tensor]:
    """Reuse complete matching caches and regenerate invalid payloads."""
    if path.exists():
        try:
            value = torch.load(path, map_location="cpu", weights_only=True)
            validate_features(value, length, raw_dim)
            return value
        except (OSError, ValueError, RuntimeError, EOFError, TypeError, KeyError):
            print(f"Regenerating invalid cache {path.name}", flush=True)
        except Exception as exc:
            import pickle
            if not isinstance(exc, pickle.UnpicklingError):
                raise
    value = extract()
    validate_features(value, length, raw_dim)
    save_tensor(path, value)
    return value


def cache_path(session: Session, cfg: Config, events: list | None) -> Path:
    """Include source content, extractor settings, package versions and schema."""
    with session.video.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    identity = (digest, cfg.BACKBONE, I3D_WEIGHTS, MAE_WEIGHTS, FACE_WEIGHTS, "yolov8n.pt",
                cfg.L, cfg.FACE_FPS, cfg.OBJECT_STRIDE, cfg.AUDIO_RMS, SCHEMA,
                package_versions(), events)
    return cfg.CACHE_DIR / (anonymous(repr(identity)) + ".pt")


def synthetic(cfg: Config) -> tuple[list[Session], list[dict[str, Tensor]], dict[str, Tensor]]:
    """Generate paired latent sessions with backbone-specific observations."""
    if cfg.L < 6 or cfg.SESSIONS < cfg.SUBJECTS or cfg.SUBJECTS < 6:
        raise ValueError("Synthetic mode requires L >= 6 and at least six represented subjects")
    rng = np.random.default_rng(cfg.DATA_SEED)
    observation = np.random.default_rng(cfg.DATA_SEED + (100 if cfg.BACKBONE == "i3d" else 200))
    dim = 2048 if cfg.BACKBONE == "i3d" else 768
    projection = observation.normal(0, 1 / math.sqrt(12), (12, dim)).astype("float32")
    subjects = rng.normal(0, .45, (cfg.SUBJECTS, 12))
    order = rng.permutation(cfg.SESSIONS)
    labels = rng.permutation(np.arange(cfg.SESSIONS) < round(.6 * cfg.SESSIONS))
    sessions, features, truth = [], [], {}
    for i, group_order in enumerate(order):
        group = int(group_order % cfg.SUBJECTS)
        positive = bool(labels[i])
        session = Session(f"sim-{i:04d}", f"group-{group:03d}", int(positive))
        n = int(rng.integers(max(6, cfg.L * 3 // 4), cfg.L + 1))
        valid = np.arange(cfg.L) < n
        anomaly = np.zeros(cfg.L, dtype=bool)
        if positive:
            count = max(1, int(round(n * rng.uniform(.05, .2))))
            parts = int(rng.integers(1, min(3, count) + 1))
            widths = [len(piece) for piece in np.array_split(np.arange(count), parts)]
            gaps = rng.multinomial(n - count - parts + 1, np.full(parts + 1, 1 / (parts + 1)))
            start = gaps[0]
            for j, width in enumerate(widths):
                anomaly[start:start + width] = True
                start += width + 1 + gaps[j + 1]
        latent = rng.normal(0, 1, (cfg.L, 12)) + subjects[group]
        shift = rng.uniform(*cfg.SHIFT) * (.15 if rng.random() < .2 else 1.)
        latent[anomaly, :3] += shift
        raw = latent.astype("float32") @ projection + observation.normal(0, .55, (cfg.L, dim))
        raw = F.normalize(torch.tensor(raw, dtype=torch.float32), dim=-1)
        face = rng.normal(0, 1, (cfg.L, 18))
        face[:, :3] += .35 * latent[:, :3]
        presence = rng.random(cfg.L) > (.06 + .13 * anomaly)
        ear = np.clip(rng.normal(.29 - .035 * anomaly, .035), 0., 1.)
        face[:, 7] = ear
        object_draw, audio_noise, system_draw = (rng.random(cfg.L), rng.normal(0, .12, cfg.L),
                                                 rng.random((cfg.L, 3)))
        benign_rate, event_rate, zero_events = rng.uniform(0, .15), rng.uniform(.05, .6), rng.random() < .2
        os_rate = np.where(anomaly, event_rate, benign_rate)
        if positive and zero_events:
            os_rate = np.zeros(cfg.L)
        if cfg.SYNTH_CONDITION == "easy" and not positive:
            os_rate = np.zeros(cfg.L)
        if cfg.SYNTH_CONDITION == "independent":
            os_rate = np.full(cfg.L, .13)
        audio = np.clip(.16 + audio_noise + (.19 * anomaly if cfg.SYNTH_CONDITION != "independent" else 0), 0, 1)
        system = system_draw < (os_rate[:, None] / 3)
        availability = (rng.random((cfg.L, 5)) > [.0, .08, .1, .16, .1]) & valid[:, None]
        value = {"raw": raw, "face": torch.tensor(face * presence[:, None], dtype=torch.float32),
                 "presence": torch.tensor(presence[:, None], dtype=torch.float32),
                 "ear": torch.tensor(ear * presence, dtype=torch.float32),
                 "obj": torch.tensor((object_draw < .10 + .25 * anomaly)[:, None]).float(),
                 "os": torch.tensor(np.column_stack((system, system.any(1)))).float(),
                 "audio": torch.tensor(audio[:, None]).float(), "available": torch.tensor(availability),
                 "valid": torch.tensor(valid), "times": torch.arange(cfg.L)[:, None].float() + torch.tensor([0., 1.])}
        for key, column in (("raw", 0), ("face", 1), ("presence", 1), ("ear", 1),
                            ("obj", 2), ("os", 3), ("audio", 4)):
            value[key][~value["available"][:, column]] = 0
        validate_features(value, cfg.L, dim)
        sessions.append(session)
        features.append(value)
        truth[session.session] = torch.tensor(anomaly)
    return sessions, features, truth


def face_observation(landmarks, width: int, height: int, cv2) -> np.ndarray:
    """Return approximate pose, bilateral iris proxies, EAR and mouth ratio."""
    points = np.array([(p.x * width, p.y * height) for p in landmarks])
    indices = [1, 152, 33, 263, 61, 291]
    reference = np.array([(0, 0, 0), (0, 63.6, 12.5), (-43.3, -32.7, 26),
                          (43.3, -32.7, 26), (-28.9, 28.9, 24), (28.9, 28.9, 24)])
    camera = np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1.]])
    ok, rotation, _ = cv2.solvePnP(reference, points[indices], camera, np.zeros(4))
    pose = np.array(cv2.RQDecomp3x3(cv2.Rodrigues(rotation)[0])[0]) if ok else np.zeros(3)

    def distance(a: int, b: int) -> float:
        return float(np.linalg.norm(points[a] - points[b]))

    eyes = [(33, 133, 160, 159, 144, 145, 468), (263, 362, 387, 386, 373, 374, 473)]
    ear, gaze = [], []
    for a, b, c, d, e, f, iris in eyes:
        span = max(distance(a, b), 1e-6)
        ear.append((distance(c, e) + distance(d, f)) / (2 * span))
        gaze.extend((points[iris] - (points[a] + points[b]) / 2) / span)
    mouth = distance(13, 14) / max(distance(78, 308), 1e-6)
    return np.r_[pose, gaze, np.mean(ear), mouth]


def audio_activity(video: Path, boundaries: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute segment fractions of 25 ms audio windows above a PCM RMS threshold."""
    try:
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                "-show_entries", "stream=start_time", "-of", "json", str(video)],
                               check=True, capture_output=True)
    except FileNotFoundError as exc:
        raise RuntimeError("Real extraction requires FFmpeg and ffprobe on PATH") from exc
    streams = json.loads(probe.stdout)["streams"]
    length = len(boundaries) - 1
    values = np.zeros(length, dtype=np.float32)
    if not streams:
        return values, np.zeros(length, dtype=bool)
    output = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:a:0",
                             "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                            check=True, capture_output=True)
    pcm = np.frombuffer(output.stdout, dtype="<f4")
    offset = float(streams[0].get("start_time", 0))
    width = 400
    windows = pcm[:len(pcm) // width * width].reshape(-1, width)
    time = offset + (np.arange(len(windows)) + .5) * width / 16000
    index = np.searchsorted(boundaries, time, side="right") - 1
    keep = (index >= 0) & (index < length)
    index = index[keep]
    hit = np.sqrt(np.mean(windows[keep] ** 2, axis=1)) > threshold
    count = np.bincount(index, minlength=length)
    flagged = np.bincount(index, weights=hit, minlength=length)
    return (flagged / np.maximum(count, 1)).astype(np.float32), count > 0


class RealExtractor:
    """Frozen backbone plus observed face, object, audio and OS evidence."""

    def __init__(self, cfg: Config, device: torch.device):
        if device.type != "cuda":
            raise RuntimeError("Uncached real video features require an approved Colab CUDA runtime")
        import cv2
        import mediapipe as mp
        from ultralytics import YOLO

        self.cv2, self.mp, self.cfg, self.device = cv2, mp, cfg, device
        self.detector = YOLO("yolov8n.pt")
        from urllib.request import urlretrieve

        face_path = cfg.CACHE_DIR / "weights" / "face-landmarker-v1.task"
        if not face_path.is_file():
            atomic(face_path, lambda path: urlretrieve(FACE_WEIGHTS, path))
        self.face_options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(face_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
        )
        if cfg.BACKBONE == "i3d":
            from pytorchvideo.models.hub import i3d_r50

            self.model = i3d_r50(pretrained=True)
            self.model.blocks[-1] = nn.Identity()
            self.raw_dim = 2048
        else:
            from transformers import VideoMAEImageProcessor, VideoMAEModel

            self.processor = VideoMAEImageProcessor.from_pretrained(MAE_WEIGHTS)
            self.model = VideoMAEModel.from_pretrained(MAE_WEIGHTS, use_safetensors=True)
            self.raw_dim = 768
        self.model.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def embed(self, clips: list[list[np.ndarray]]) -> Tensor:
        """Return pooled hidden features and reduce the batch on CUDA OOM."""
        try:
            if self.cfg.BACKBONE == "videomae":
                pixels = self.processor(clips, return_tensors="pt").pixel_values.to(self.device)
            else:
                tiles = []
                for clip in clips:
                    for frame in clip:
                        h, w = frame.shape[:2]
                        resized = self.cv2.resize(frame, (round(w * 256 / min(h, w)),
                                                          round(h * 256 / min(h, w))))
                        y, x = (resized.shape[0] - 224) // 2, (resized.shape[1] - 224) // 2
                        tiles.append(resized[y:y+224, x:x+224])
                pixels = torch.from_numpy(np.stack(tiles)).to(self.device).float().div_(255)
                pixels = ((pixels - .45) / .225).reshape(len(clips), 8, 224, 224, 3)
                pixels = pixels.permute(0, 4, 1, 2, 3)
            with torch.autocast("cuda", dtype=torch.float16):
                if self.cfg.BACKBONE == "i3d":
                    hidden = self.model(pixels).mean((2, 3, 4))
                else:
                    hidden = self.model(pixel_values=pixels).last_hidden_state.mean(1)
            assert hidden.shape == (len(clips), self.raw_dim)
            return hidden.float().cpu()
        except torch.cuda.OutOfMemoryError:
            if len(clips) == 1:
                raise
        torch.cuda.empty_cache()
        middle = len(clips) // 2
        return torch.cat([self.embed(clips[:middle]), self.embed(clips[middle:])])

    def __call__(self, session: Session, events: list | None) -> dict[str, Tensor]:
        """Stream frame decoding and aggregate timestamped observations."""
        from collections import deque

        cv2, cfg = self.cv2, self.cfg
        capture = cv2.VideoCapture(str(session.video))
        if not capture.isOpened():
            raise ValueError(f"Cannot decode session {anonymous(session.session)}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0:
            capture.release()
            raise ValueError("Invalid video FPS")
        frames, stamps = deque(maxlen=80), deque(maxlen=80)
        clips, centers, embeddings = [], [], []
        visual_stamps, face_samples, obj_samples = [], [], []
        next_face = 0.
        frame_number, next_clip = 0, 0
        last_time = -1.

        def flush() -> None:
            if clips:
                embeddings.extend(self.embed(clips))
                visual_stamps.extend(centers)
                clips.clear()
                centers.clear()

        def queue_clip(start: int) -> None:
            base = frame_number - len(frames)
            offsets = (range(start - 24, start + 40, 8) if cfg.BACKBONE == "i3d"
                       else range(start, start + 16))
            clips.append([frames[min(len(frames) - 1, max(0, i - base))] for i in offsets])
            centers.append((stamps[start - base] + stamps[start + 15 - base]) / 2)
            if len(clips) >= min(8, cfg.EXTRACT_BATCH):
                flush()

        try:
            with self.mp.tasks.vision.FaceLandmarker.create_from_options(self.face_options) as mesh:
                while True:
                    ok, bgr = capture.read()
                    if not ok:
                        break
                    time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    if not math.isfinite(time) or time <= last_time:
                        time = max(frame_number / fps, last_time + 1 / fps)
                    last_time = time
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    frames.append(rgb)
                    stamps.append(time)
                    if time >= next_face:
                        next_face = time + 1 / cfg.FACE_FPS
                        try:
                            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
                            faces = mesh.detect(image).face_landmarks
                            value = face_observation(faces[0], rgb.shape[1], rgb.shape[0], cv2) if faces else None
                            face_samples.append((time, value))
                        except (RuntimeError, ValueError, IndexError, cv2.error) as exc:
                            print(f"Face detector unavailable at {time:.2f}s ({type(exc).__name__})", flush=True)
                    if frame_number % cfg.OBJECT_STRIDE == 0:
                        detections = self.detector.predict(bgr, device=str(self.device), verbose=False)[0]
                        classes = [detections.names[int(i)] for i in detections.boxes.cls.tolist()]
                        obj_samples.append((time, bool({"cell phone", "tv", "laptop"}.intersection(classes))))
                    frame_number += 1
                    required = 33 if cfg.BACKBONE == "i3d" else 16
                    if frame_number >= next_clip + required:
                        queue_clip(next_clip)
                        next_clip += 16
                while next_clip + 16 <= frame_number:
                    queue_clip(next_clip)
                    next_clip += 16
                flush()
        finally:
            capture.release()
        if not embeddings or (expected > 0 and frame_number < expected * .95):
            raise ValueError(f"Corrupt or too short video {anonymous(session.session)}")
        duration = last_time + 1 / fps
        bounds = np.linspace(0., duration, cfg.L + 1)

        def bin_at(time: float) -> int:
            return min(cfg.L - 1, max(0, int(np.searchsorted(bounds, time, side="right") - 1)))

        raw = torch.zeros(cfg.L, self.raw_dim)
        count = torch.zeros(cfg.L)
        for time, embedding in zip(visual_stamps, embeddings):
            index = bin_at(time)
            raw[index] += embedding
            count[index] += 1
        valid = count > 0
        raw = F.normalize(raw / count.clamp_min(1)[:, None], dim=-1)
        face, presence, ear = torch.zeros(cfg.L, 18), torch.zeros(cfg.L, 1), torch.zeros(cfg.L)
        face_ok = torch.zeros(cfg.L, dtype=torch.bool)
        for index in range(cfg.L):
            observations = [obs for time, obs in face_samples if bin_at(time) == index]
            face_ok[index] = bool(observations)
            detected = [obs for obs in observations if obs is not None]
            if detected:
                values = np.stack(detected)
                face[index] = torch.from_numpy(np.r_[values.mean(0), values.std(0)])
                presence[index] = 1.
                ear[index] = float(values[:, 7].mean())
        obj, obj_ok = torch.zeros(cfg.L, 1), torch.zeros(cfg.L, dtype=torch.bool)
        for time, detected in obj_samples:
            index = bin_at(time)
            obj[index] = max(float(obj[index].item()), float(detected))
            obj_ok[index] = True
        system = torch.zeros(cfg.L, 4)
        for time, channel in events or []:
            if time >= duration:
                raise ValueError("OS event timestamp exceeds decoded video duration")
            system[bin_at(time), channel] = 1.
        system[:, 3] = system[:, :3].amax(1)
        audio, audio_ok = audio_activity(session.video, bounds, cfg.AUDIO_RMS)
        available = torch.stack((valid, face_ok, obj_ok, torch.full_like(valid, events is not None),
                                 torch.from_numpy(audio_ok)), dim=-1) & valid[:, None]
        return {"raw": raw, "face": face, "presence": presence, "obj": obj, "os": system,
                "audio": torch.from_numpy(audio[:, None]), "valid": valid, "available": available,
                "times": torch.from_numpy(np.stack((bounds[:-1], bounds[1:]), axis=-1)).float(), "ear": ear,
                "source_fps": torch.tensor(fps, dtype=torch.float64),
                "clip_timestamps": torch.tensor(visual_stamps, dtype=torch.float64)}


def real_data(cfg: Config, device: torch.device, sessions: list[Session]) -> list[dict[str, Tensor]]:
    """Read cached or observed inputs. Diagnostic annotations are never opened here."""
    events = event_rows(cfg.DATA_DIR, sessions)
    extractor = None
    dim = 2048 if cfg.BACKBONE == "i3d" else 768
    values = []
    for session in sessions:
        observed = events.get(session.session)
        path = cache_path(session, cfg, observed)

        def extract() -> dict[str, Tensor]:
            nonlocal extractor
            if extractor is None:
                extractor = RealExtractor(cfg, device)
            return extractor(session, observed)

        values.append(cached_features(path, cfg.L, dim, extract))
    return values


# %% 4 — Split, normalize and create datasets
def group_split(sessions: list[Session], seed: int) -> dict[str, np.ndarray]:
    """Choose deterministic group splits with both classes and a 70/10/20 target."""
    y = np.array([row.label for row in sessions])
    groups = np.array([row.subject for row in sessions])
    if len(np.unique(groups)) < 3 or len(np.unique(y)) != 2:
        raise ValueError("Need at least three distinct subjects and both classes")
    if any(len(np.unique(groups[y == label])) < 3 for label in (0, 1)):
        raise ValueError("Each class must occur in at least three subjects")
    best = None
    target = np.array([.7, .1, .2])
    for remainder, test in GroupShuffleSplit(n_splits=96, test_size=.2, random_state=seed).split(y, y, groups):
        if len(np.unique(y[test])) < 2:
            continue
        for a, b in GroupShuffleSplit(n_splits=16, test_size=.125, random_state=seed).split(
                remainder, y[remainder], groups[remainder]):
            train, val = remainder[a], remainder[b]
            if min(len(np.unique(y[train])), len(np.unique(y[val]))) < 2:
                continue
            parts = train, val, test
            deviation = np.abs(np.array([len(i) / len(y) for i in parts]) - target).sum()
            stratification = sum(abs(y[i].mean() - y.mean()) for i in parts)
            objective = deviation + .25 * stratification
            if best is None or objective < best[0]:
                best = objective, parts
    if best is None:
        raise ValueError("Could not find a subject-disjoint 70/10/20 split with both classes")
    parts = dict(zip(("train", "validation", "test"), best[1]))
    assert len(np.unique(np.concatenate(list(parts.values())))) == len(y)
    group_sets = [set(groups[i]) for i in parts.values()]
    assert sum(map(len, group_sets)) == len(set.union(*group_sets))
    return parts


CHANNELS = {"raw": 0, "face": 1, "obj": 2, "os": 3, "audio": 4}


class Bags:
    """Stack inputs with separate weak labels and training-only transformations."""

    def __init__(self, features: list[dict[str, Tensor]], sessions: list[Session], train: np.ndarray):
        self.data = {key: torch.stack([item[key] for item in features]) for key in FEATURES}
        self.y = torch.tensor([row.label for row in sessions], dtype=torch.float32)
        self.stats = {}
        self.train = torch.as_tensor(train)
        self.raw_features = self.data.copy()
        self.data["graph"] = self.data["raw"].masked_fill(~self.data["available"][..., :1], 0)
        for key, column in CHANNELS.items():
            mask = self.data["available"][..., column] & self.data["valid"]
            if key == "face":
                mask = mask & self.data["presence"].squeeze(-1).bool()
            data = self.data[key]
            observed = data[self.train][mask[self.train]]
            mean = observed.mean(0) if len(observed) else torch.zeros(data.shape[-1])
            std = observed.std(0, unbiased=False) if len(observed) else torch.ones(data.shape[-1])
            std = torch.where(std < 1e-6, 1., std)
            self.stats[key] = {"mean": mean, "std": std, "count": len(observed)}
            self.data[key] = ((data - mean) / std).masked_fill(~mask[..., None], 0)

    def batch(self, indices: Tensor, device: torch.device) -> dict[str, Tensor]:
        return {key: value[indices].to(device) for key, value in self.data.items()}

    def shape(self) -> tuple[int, int]:
        return self.data["raw"].shape[-1], self.data["face"].shape[-1]


def batches(indices: np.ndarray | Tensor, size: int, generator: torch.Generator | None = None):
    """Iterate deterministic session indices without diagnostic targets."""
    indices = torch.as_tensor(indices)
    if generator is None:
        # Evaluation has no shuffling or workers, so it must not consume training RNG.
        yield from indices.split(size)
        return
    loader = DataLoader(TensorDataset(indices), batch_size=size, shuffle=True, generator=generator)
    for (ids,) in loader:
        yield ids


# %% 5 — Model classes
class BackboneAdapter(nn.Sequential):
    """Project raw backbone features into a shared trainable feature space."""

    def __init__(self, raw_dim: int, dim: int):
        super().__init__(nn.Linear(raw_dim, dim), nn.LayerNorm(dim))


class MILHead(nn.Sequential):
    """Score clips independently using the report MLP."""

    def __init__(self, dim: int):
        super().__init__(nn.Linear(dim, 512), nn.ReLU(), nn.Dropout(.6),
                         nn.Linear(512, 32), nn.ReLU(), nn.Dropout(.6),
                         nn.Linear(32, 1), nn.Sigmoid())


class MIL(nn.Module):
    """Stage-specific visual adapter and MIL scoring head."""

    def __init__(self, raw_dim: int, cfg: Config):
        super().__init__()
        self.adapter = BackboneAdapter(raw_dim, cfg.FEAT_DIM)
        self.head = MILHead(cfg.FEAT_DIM)

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        return self.head(self.adapter(batch["raw"])).squeeze(-1).masked_fill(~batch["valid"], 0.)


def adjacency(raw: Tensor, valid: Tensor, mix: float, self_loops: bool) -> Tensor:
    """Build the fixed, symmetric per-session graph before row normalization."""
    assert raw.ndim == 3 and raw.shape[:2] == valid.shape
    positions = torch.arange(raw.shape[1], device=raw.device)
    temporal = (-(positions[:, None] - positions).abs().float()).exp()
    unit = F.normalize(raw, dim=-1, eps=1e-8)
    visual = ((unit @ unit.transpose(-1, -2)).clamp(-1., 1.) - 1.).exp()
    result = (mix * temporal + (1 - mix) * visual)
    diagonal = torch.eye(raw.shape[1], device=raw.device, dtype=torch.bool)
    result = result.masked_fill(diagonal, float(self_loops))
    return result.masked_fill(~(valid[:, :, None] & valid[:, None, :]), 0.)


class SessionEncoder(nn.Module):
    """CHEESE-inspired self-attention and GCN, with 128-dimensional output."""

    def __init__(self, raw_dim: int, face_dim: int, cfg: Config):
        super().__init__()
        self.mix = cfg.MIX
        self.adapter = BackboneAdapter(raw_dim, cfg.FEAT_DIM)
        self.project = nn.Linear(cfg.FEAT_DIM + face_dim + 1, cfg.D_MODEL)
        self.position = nn.Parameter(torch.zeros(cfg.L, cfg.D_MODEL))
        nn.init.normal_(self.position, std=.02)
        self.attention = nn.MultiheadAttention(cfg.D_MODEL, cfg.HEADS, dropout=.1, batch_first=True)
        self.norm = nn.LayerNorm(cfg.D_MODEL)
        self.graph1 = nn.Linear(cfg.D_MODEL, cfg.D_MODEL)
        self.graph2 = nn.Linear(cfg.D_MODEL, 128)
        self.head = nn.Linear(128, 2)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        valid = batch["valid"]
        raw = batch["raw"]
        assert raw.ndim == 3 and raw.shape[:2] == valid.shape
        assert batch["presence"].shape == (*valid.shape, 1)
        visual = self.adapter(raw).masked_fill(~batch["available"][..., :1], 0.)
        vector = torch.cat((visual, batch["face"], batch["presence"]), dim=-1)
        projected = self.project(vector) + self.position[:raw.shape[1]]
        safe = valid.clone()
        safe[:, 0] |= ~valid.any(-1)
        attended, _ = self.attention(projected, projected, projected,
                                     key_padding_mask=~safe, need_weights=False)
        encoded = self.norm(projected + attended).masked_fill(~valid[..., None], 0.)
        graph = adjacency(batch["graph"], valid, self.mix, self_loops=True)
        graph = graph / graph.sum(-1, keepdim=True).clamp_min(1e-8)
        hidden = F.dropout(F.relu(self.graph1(graph @ encoded)), .3, self.training)
        output = F.relu(self.graph2(graph @ hidden)).masked_fill(~valid[..., None], 0.)
        return self.head(output).masked_fill(~valid[..., None], 0.), output


def corrupt_visual(visual: Tensor, valid: Tensor, fraction: float,
                   generator: torch.Generator | None = None) -> Tensor:
    """Replace an exact rounded fraction of valid locations with N(0,1) noise."""
    if not 0 <= fraction <= 1:
        raise ValueError("Corruption fraction must lie in [0, 1]")
    if fraction == 0:
        return visual
    result = visual.clone()
    for index, mask in enumerate(valid):
        available = mask.nonzero().flatten()
        count = round(len(available) * fraction)
        selected = available[torch.randperm(len(available), generator=generator)[:count].to(visual.device)]
        noise = torch.randn(count, visual.shape[-1], generator=generator).to(visual)
        result[index, selected] = noise
    return result


class Fusion(nn.Module):
    """Shared visual query, independent auxiliary projections, and output head."""

    def __init__(self, cfg: Config, raw_shape: tuple[int, int] | None = None):
        super().__init__()
        dim = cfg.D_MODEL
        self.adapter = BackboneAdapter(raw_shape[0], cfg.FEAT_DIM) if raw_shape else None
        query_size = cfg.FEAT_DIM + raw_shape[1] + 1 if raw_shape else 128
        self.query = nn.Linear(query_size, dim)
        self.missing = nn.Parameter(torch.zeros(dim))
        self.tokens = nn.ModuleList(nn.Linear(size, dim) for size in (1, 4, 1))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Linear(dim, dim // 2), nn.ReLU(), nn.Linear(dim // 2, 1))
        self.dropout = cfg.MODALITY_DROPOUT

    def forward(self, embedding: Tensor, batch: dict[str, Tensor], noise: float = 0.,
                generator: torch.Generator | None = None) -> Tensor:
        valid = batch["valid"]
        available = batch["available"] & valid[..., None]
        assert available.shape == (*valid.shape, 5) and embedding.shape == (*valid.shape, 128)
        if self.adapter is not None:
            embedding = torch.cat((self.adapter(batch["raw"]), batch["face"], batch["presence"]), -1)
        visual = available[..., 0]
        embedding = corrupt_visual(embedding, visual, self.dropout if self.training else noise, generator)
        query = torch.where(visual[..., None], self.query(embedding), self.missing)
        tokens = torch.stack([layer(batch[key]) for layer, key in zip(self.tokens, ("obj", "os", "audio"))], -2)
        observed = available[..., 2:]
        context = torch.zeros_like(query)
        active = observed.any(-1)
        if active.any():
            context[active] = self.combine(query[active], tokens[active], observed[active])
        return self.head(self.norm(query + context)).squeeze(-1).masked_fill(~valid, 0.)

    def combine(self, query: Tensor, tokens: Tensor, observed: Tensor) -> Tensor:
        raise NotImplementedError


class CMAF(Fusion):
    """Attend over three separately masked auxiliary tokens per segment."""

    def __init__(self, cfg: Config, raw_shape: tuple[int, int] | None = None):
        super().__init__(cfg, raw_shape)
        self.attention = nn.MultiheadAttention(cfg.D_MODEL, cfg.HEADS, batch_first=True)

    def combine(self, query: Tensor, tokens: Tensor, observed: Tensor) -> Tensor:
        result, _ = self.attention(query[:, None], tokens, tokens,
                                   key_padding_mask=~observed, need_weights=False)
        return result[:, 0]


class ConcatFusion(Fusion):
    """Parameter-comparable MLP over concatenated masked tokens and the query."""

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        dim = cfg.D_MODEL
        width = round(4 * dim / 5)
        self.concat = nn.Sequential(nn.Linear(4 * dim + 3, width), nn.ReLU(), nn.Linear(width, dim))

    def combine(self, query: Tensor, tokens: Tensor, observed: Tensor) -> Tensor:
        masked = tokens.masked_fill(~observed[..., None], 0.)
        return self.concat(torch.cat((query, masked.flatten(1), observed.to(query.dtype)), -1))


# %% 6 — Top-k MIL
def mil_loss(pos: Tensor, neg: Tensor, pos_mask: Tensor, neg_mask: Tensor, k: int,
             smoothness: float = 8e-5, sparsity: float = 8e-5) -> Tensor:
    """Margin ranking with adjacent-positive smoothness and valid-positive sparsity."""
    rank = F.relu(1 - top_mean(pos, pos_mask, k) + top_mean(neg, neg_mask, k))
    adjacent = pos_mask[:, 1:] & pos_mask[:, :-1]
    smooth = ((pos[:, 1:] - pos[:, :-1]).square() * adjacent).sum(-1)
    sparse = (pos * pos_mask).sum(-1)
    return (rank + smoothness * smooth + sparsity * sparse).mean()


def pseudo_labels(scores: Tensor, valid: Tensor, labels: Tensor) -> Tensor:
    """Min-max scale positive bags and zero negative bags and padding."""
    lower = scores.masked_fill(~valid, torch.inf).amin(1, keepdim=True)
    upper = scores.masked_fill(~valid, -torch.inf).amax(1, keepdim=True)
    width = upper - lower
    scaled = torch.where(width > 1e-8, (scores - lower) / width.clamp_min(1e-8), scores)
    return scaled.clamp(0, 1).masked_fill(~(valid & labels[:, None].bool()), 0.)


class Run:
    """Training state with explicit split and stage-specific checkpoint paths."""

    def __init__(self, cfg: Config, bags: Bags, split: dict, seed: int, device: torch.device,
                 path: Path, input_digest: str = ""):
        self.cfg, self.bags, self.split, self.seed, self.device, self.path = cfg, bags, split, seed, device, path
        self.history: list[dict] = []
        self.resume_identity = None
        if cfg.RESUME:
            settings = {k: v for k, v in asdict(cfg).items()
                        if k not in {"DATA_DIR", "CACHE_DIR", "OUT_DIR", "DEVICE", "RESUME"}}
            identity = {"config": settings, "input": input_digest, "seed": seed, "schema": SCHEMA,
                        "split": {name: list(map(int, ids)) for name, ids in split.items()},
                        "device": str(device), "torch": str(torch.__version__),
                        "packages": package_versions(), "python": list(sys.version_info[:3])}
            feature_hash = hashlib.sha256()
            for name, tensor in sorted(bags.data.items()):
                value = tensor.detach().cpu().contiguous().numpy()
                feature_hash.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
                feature_hash.update(memoryview(value).cast("B"))
            identity["features"] = feature_hash.hexdigest()
            if device.type == "cuda":
                identity["gpu"] = torch.cuda.get_device_name(device)
                identity["cuda_devices"] = torch.cuda.device_count()
                identity["cuda"] = torch.version.cuda
                identity["cudnn"] = torch.backends.cudnn.version()
            self.resume_identity = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def log(self, stage: str, epoch: int, **values) -> None:
        record = {"stage": stage, "epoch": epoch, **values}
        self.history.append(record)
        print(record, flush=True)
        save_json(self.path / "progress.json", self.history)

    def checkpoint(self, name: str, model: nn.Module, optimizer, epoch: int, **metadata) -> Path:
        path = self.path / (name + ".pt")
        save_tensor(path, {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "epoch": epoch, "seed": self.seed, "metadata": metadata})
        return path

    def restore(self, name: str, model: nn.Module) -> None:
        state = torch.load(self.path / (name + ".pt"), map_location=self.device, weights_only=True)
        model.load_state_dict(state["state_dict"])

    @torch.no_grad()
    def predict(self, indices: np.ndarray | Tensor, predictor: Callable) -> Tensor:
        return torch.cat([predictor(self.bags.batch(ids, self.device)).cpu()
                          for ids in batches(indices, self.cfg.BATCH)])

    def validation(self, predictor: Callable) -> tuple[np.ndarray, np.ndarray]:
        ids = self.split["validation"]
        clip = self.predict(ids, predictor)
        return self.bags.y[ids].numpy(), top_mean(clip, self.bags.data["valid"][ids]).numpy()


class Continuation:
    """Commit an epoch and its checkpoint-selection state in a single atomic file."""

    def __init__(self, run: Run, stage: str, model: nn.Module, optimizer,
                 generator: torch.Generator):
        self.run, self.stage = run, stage
        self.model, self.optimizer, self.generator = model, optimizer, generator
        self.path = run.path / "continuation" / f"{stage}.pt"
        self.best_checkpoint = None
        self.history_start = len(run.history)

    def load(self) -> dict:
        if self.run.resume_identity is None or not self.path.exists():
            return {}
        saved = torch.load(self.path, map_location="cpu", weights_only=True)
        if (saved["version"], saved["identity"], saved["stage"]) != (
            1, self.run.resume_identity, self.stage
        ):
            raise ValueError(f"Incompatible continuation checkpoint: {self.path}")
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.best_checkpoint = saved["best_checkpoint"]
        if self.best_checkpoint is not None:
            save_tensor(self.run.path / f"{self.stage}.pt", self.best_checkpoint)
        self.run.history.extend(saved["history"])
        save_json(self.run.path / "progress.json", self.run.history)
        random.setstate(saved["python_rng"])
        kind, values, index, gaussian, cached = saved["numpy_rng"]
        np.random.set_state((kind, np.array(values, dtype=np.uint32), index, gaussian, cached))
        torch.set_rng_state(saved["torch_rng"])
        if saved["cuda_rng"]:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        self.generator.set_state(saved["loader_rng"])
        return saved["cursor"]

    def save(self, *, improved: bool = False, **cursor) -> None:
        if self.run.resume_identity is None:
            return
        if improved:
            self.best_checkpoint = torch.load(self.run.path / f"{self.stage}.pt",
                                              map_location="cpu", weights_only=True)
        kind, values, index, gaussian, cached = np.random.get_state()
        save_tensor(self.path, {
            "version": 1, "identity": self.run.resume_identity, "stage": self.stage,
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "cursor": cursor, "best_checkpoint": self.best_checkpoint,
            "history": self.run.history[self.history_start:],
            "python_rng": random.getstate(),
            "numpy_rng": (kind, values.tolist(), index, gaussian, cached),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if self.run.device.type == "cuda" else [],
            "loader_rng": self.generator.get_state(),
        })


def train_mil(run: Run, k: int) -> tuple[Tensor, float]:
    """Fit one candidate k and generate pseudo-labels for train only."""
    cfg, bags = run.cfg, run.bags
    generator = seed_all(run.seed, cfg.CPU_THREADS)
    model = MIL(bags.shape()[0], cfg).to(run.device)
    optimizer = torch.optim.Adagrad(model.parameters(), lr=cfg.MIL_LR)
    train = bags.train
    positive, negative = train[bags.y[train] == 1], train[bags.y[train] == 0]
    size = min(cfg.MIL_PAIRS, max(len(positive), len(negative)))
    name = f"mil-k{k}"
    continuation = Continuation(run, name, model, optimizer, generator)
    saved = continuation.load()
    best = saved.get("best", -math.inf)
    for epoch in range(saved.get("epoch", 0) + 1, cfg.MIL_EPOCHS + 1):
        model.train()
        losses = []
        pair_count = max(len(positive), len(negative))
        paired_ids = []
        for pool in (positive, negative):
            order = torch.randperm(len(pool), generator=generator)
            extra = torch.randint(len(pool), (pair_count - len(pool),), generator=generator)
            paired_ids.append(pool[torch.cat((order, extra))])
        for pos_ids, neg_ids in zip(*(pool.split(size) for pool in paired_ids)):
            pos, neg = (bags.batch(ids, run.device) for ids in (pos_ids, neg_ids))
            loss = mil_loss(model(pos), model(neg), pos["valid"], neg["valid"], k,
                            cfg.SMOOTHNESS, cfg.SPARSITY)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        y, score = run.validation(model)
        value = auc(y, score)
        run.log(name, epoch, loss=float(np.mean(losses)), validation_auc=value,
                validation_accuracy=float(np.mean(y == (score >= .5))))
        improved = value > best
        if improved:
            best = value
            run.checkpoint(name, model, optimizer, epoch, k=k, validation_auc=value)
        continuation.save(epoch=epoch, best=best, improved=improved)
    run.restore(name, model)
    model.eval()
    scores = run.predict(train, model)
    targets = pseudo_labels(scores, bags.data["valid"][train], bags.y[train])
    save_tensor(run.path / f"{name}-targets.pt", {"indices": train, "soft": targets, "hard": targets >= .5})
    return targets, best


# %% 7 — Uncertainty-guided graph refinement
def entropy(p: Tensor) -> Tensor:
    """Binary Shannon entropy in bits with exact endpoints."""
    return (-(torch.special.xlogy(p, p) + torch.special.xlogy(1 - p, 1 - p)) / math.log(2)).clamp(0, 1)


def refine(initial: Tensor, teacher: Tensor, raw: Tensor, valid: Tensor, labels: Tensor,
           cfg: Config) -> tuple[Tensor, dict]:
    """Apply confident interpolation and uncertain graph-weighted propagation."""
    uncertainty = entropy(teacher)
    valid_positive = valid & labels[:, None].bool()
    confident = valid_positive & (uncertainty <= cfg.ENTROPY)
    uncertain = valid_positive & ~confident
    mixed = (1 - uncertainty) * teacher + uncertainty * initial
    weights = adjacency(raw, valid, cfg.MIX, self_loops=False) * confident[:, None, :]
    mass = weights.sum(-1)
    has_neighbor = mass >= cfg.FLOOR
    propagated = (weights @ mixed[..., None]).squeeze(-1) / mass.clamp_min(cfg.FLOOR)
    target = torch.where(confident, mixed, torch.where(uncertain & has_neighbor, propagated, initial))
    target = target.masked_fill(~valid_positive, 0.)
    return target, {"confident": int(confident.sum()), "uncertain": int(uncertain.sum()),
                    "fallback": int((uncertain & ~has_neighbor).sum()),
                    "entropy": float(uncertainty[valid_positive].mean()),
                    "soft_label_mean": float(target[valid].mean()),
                    "soft_label_std": float(target[valid].std(unbiased=False))}


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, alpha: float) -> None:
    """Update the detached teacher by exponential moving average."""
    for target, source in zip(teacher.parameters(), student.parameters()):
        target.lerp_(source, 1 - alpha)


def soft_weights(target: Tensor, valid: Tensor) -> Tensor:
    """Use Laplace-smoothed inverse soft class frequencies."""
    total = valid.sum().float()
    positive = target[valid].sum()
    return (total + 2) / (2 * torch.stack((total - positive + 1, positive + 1)))


def soft_ce(logits: Tensor, target: Tensor, valid: Tensor, weight: Tensor | None = None) -> Tensor:
    probabilities = torch.stack((1 - target, target), -1)
    if weight is not None:
        probabilities = probabilities * weight
    return -(probabilities[valid] * logits[valid].log_softmax(-1)).sum(-1).mean()


def train_refinement(run: Run, initial: Tensor, tag: str) -> tuple[Tensor, list[tuple[str, Tensor]]]:
    """Warm up, then train on round-start pseudo-labels and fixed teacher targets."""
    cfg, bags = run.cfg, run.bags
    generator = seed_all(run.seed, cfg.CPU_THREADS)
    model = SessionEncoder(*bags.shape(), cfg).to(run.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.ENCODER_LR, weight_decay=cfg.WEIGHT_DECAY)
    train = bags.train
    assert initial.shape == bags.data["valid"][train].shape
    refined = initial
    diagnostics = []

    def epoch(targets: Tensor, consistency: Tensor | None = None, teacher: nn.Module | None = None) -> float:
        model.train()
        losses = []
        for offsets in batches(torch.arange(len(train)), cfg.BATCH, generator):
            batch = bags.batch(train[offsets], run.device)
            valid = batch["valid"]
            logits, _ = model(batch)
            loss = soft_ce(logits, targets[offsets].to(run.device), valid)
            if consistency is not None:
                predicted = logits.softmax(-1)[..., 1][valid]
                stable = consistency[offsets].to(run.device)[valid]
                loss = loss + cfg.BETA * F.mse_loss(predicted, stable)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if teacher is not None and cfg.EMA_INTERVAL == "step":
                ema_update(teacher, model, cfg.EMA)
            losses.append(loss.item())
        return float(np.mean(losses))

    continuation = Continuation(run, tag, model, optimizer, generator)
    saved = continuation.load()
    if not saved:
        run.log(f"{tag}-warmup", 1, loss=epoch(initial))
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    if saved:
        teacher.load_state_dict(saved["teacher"])
        diagnostics = saved["diagnostics"]
        if diagnostics:
            refined = diagnostics[-1][1]
    else:
        continuation.save(round=1, epoch=0, teacher=teacher.state_dict(), diagnostics=diagnostics)
    for step in range(saved.get("round", 1), cfg.ROUNDS + 1):
        completed_epochs = saved.get("epoch", 0) if step == saved.get("round") else 0
        if completed_epochs:
            stable, refined, stats = saved["stable"], saved["refined"], saved["stats"]
        else:
            stable = run.predict(train, lambda batch: teacher(batch)[0].softmax(-1)[..., 1])
            refined, stats = refine(initial, stable, bags.data["graph"][train], bags.data["valid"][train],
                                    bags.y[train], cfg)
        for e in range(completed_epochs + 1, cfg.STUDENT_EPOCHS + 1):
            run.log(f"{tag}-round{step}", e, loss=epoch(refined, stable, teacher), **stats)
            continuation.save(round=step, epoch=e, teacher=teacher.state_dict(),
                              diagnostics=diagnostics, stable=stable, refined=refined, stats=stats)
        if cfg.EMA_INTERVAL == "round":
            ema_update(teacher, model, cfg.EMA)
        name = f"{tag}-round{step}"
        run.checkpoint(name, model, optimizer, cfg.STUDENT_EPOCHS, round=step)
        save_tensor(run.path / f"{name}-targets.pt", {"indices": train, "soft": refined,
                                                      "teacher": teacher.state_dict()})
        diagnostics.append((name, refined))
        continuation.save(round=step + 1, epoch=0, teacher=teacher.state_dict(), diagnostics=diagnostics)
    return refined, diagnostics


# %% 8 — Final visual encoder
def plateau_step(optimizer, cfg: Config, stale_epochs: int) -> None:
    """Apply an opt-in validation-plateau decay without extra resume state."""
    if cfg.PLATEAU_INTERVAL and stale_epochs and stale_epochs % cfg.PLATEAU_INTERVAL == 0:
        for group in optimizer.param_groups:
            group["lr"] *= .5


def train_encoder(run: Run, targets: Tensor, name: str) -> SessionEncoder:
    """Fit a fresh encoder, choosing the checkpoint by validation F1 at 0.5."""
    cfg, bags = run.cfg, run.bags
    generator = seed_all(run.seed, cfg.CPU_THREADS)
    train = bags.train
    assert targets.shape == bags.data["valid"][train].shape
    weight = soft_weights(targets, bags.data["valid"][train]).to(run.device)
    model = SessionEncoder(*bags.shape(), cfg).to(run.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.ENCODER_LR, weight_decay=cfg.WEIGHT_DECAY)
    continuation = Continuation(run, name, model, optimizer, generator)
    saved = continuation.load()
    best, best_epoch = saved.get("best", -math.inf), saved.get("best_epoch", 0)
    epochs = 0 if saved.get("stopped") else cfg.ENCODER_EPOCHS
    for epoch in range(saved.get("epoch", 0) + 1, epochs + 1):
        model.train()
        losses = []
        for offsets in batches(torch.arange(len(train)), cfg.BATCH, generator):
            batch = bags.batch(train[offsets], run.device)
            logits, _ = model(batch)
            loss = soft_ce(logits, targets[offsets].to(run.device), batch["valid"], weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        y, score = run.validation(lambda batch: model(batch)[0].softmax(-1)[..., 1])
        f1 = float(metrics.f1_score(y, score >= .5, zero_division=0))
        run.log(name, epoch, loss=float(np.mean(losses)), validation_f1=f1,
                validation_accuracy=float(np.mean(y == (score >= .5))), weights=weight.tolist())
        improved = f1 > best
        if improved:
            best, best_epoch = f1, epoch
            run.checkpoint(name, model, optimizer, epoch, validation_f1=f1)
        stopped = epoch - best_epoch >= min(cfg.ENCODER_PATIENCE, cfg.ENCODER_EPOCHS)
        if not stopped:
            plateau_step(optimizer, cfg, epoch - best_epoch)
        continuation.save(epoch=epoch, best=best, best_epoch=best_epoch, stopped=stopped, improved=improved)
        if stopped:
            break
    run.restore(name, model)
    return model.eval()


# %% 9 — Train cross-modal fusion
class Inference(nn.Module):
    """Run Stage 3 with optional Stage 4 fusion and return clip probabilities."""

    def __init__(self, encoder: SessionEncoder, fusion: Fusion | None = None):
        super().__init__()
        self.encoder = encoder.eval().requires_grad_(False)
        self.encoder.zero_grad(set_to_none=True)
        self.fusion = fusion

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def logits(self, batch: dict[str, Tensor], noise: float = 0.,
               generator: torch.Generator | None = None) -> Tensor:
        with torch.no_grad():
            logits, embedding = self.encoder(batch)
        if self.fusion is None:
            return logits[..., 1] - logits[..., 0]
        return self.fusion(embedding, batch, noise, generator)

    def forward(self, batch: dict[str, Tensor], noise: float = 0.,
                generator: torch.Generator | None = None) -> Tensor:
        return self.logits(batch, noise, generator).sigmoid().masked_fill(~batch["valid"], 0.)


def train_fusion(run: Run, encoder: SessionEncoder, targets: Tensor, variant: str,
                 name: str) -> Inference:
    """Fit fusion with weighted clip supervision and session-level BCE."""
    cfg, bags = run.cfg, run.bags
    generator = seed_all(run.seed, cfg.CPU_THREADS)
    if variant == "none":
        return Inference(encoder).eval()
    fusion = (ConcatFusion(cfg) if variant == "concat" else
              CMAF(cfg, bags.shape() if variant == "cmaf_raw" else None))
    model = Inference(encoder, fusion.to(run.device))
    train = bags.train
    assert targets.shape == bags.data["valid"][train].shape
    weight = soft_weights(targets, bags.data["valid"][train]).to(run.device)
    optimizer = torch.optim.Adam(fusion.parameters(), lr=cfg.FUSION_LR, weight_decay=cfg.WEIGHT_DECAY)
    continuation = Continuation(run, name, fusion, optimizer, generator)
    saved = continuation.load()
    best, best_epoch = saved.get("best", -math.inf), saved.get("best_epoch", 0)
    epochs = 0 if saved.get("stopped") else cfg.FUSION_EPOCHS
    for epoch in range(saved.get("epoch", 0) + 1, epochs + 1):
        model.train()
        clip_losses, bag_losses = [], []
        for offsets in batches(torch.arange(len(train)), cfg.BATCH, generator):
            ids = train[offsets]
            batch = bags.batch(ids, run.device)
            valid = batch["valid"]
            p = targets[offsets].to(run.device)[valid]
            logits = model.logits(batch, generator=generator)
            z = logits[valid]
            clip_loss = (weight[1] * p * F.softplus(-z) + weight[0] * (1 - p) * F.softplus(z)).mean()
            bag_score = top_mean(logits.sigmoid(), valid).clamp(1e-6, 1 - 1e-6)
            bag_loss = F.binary_cross_entropy(bag_score, bags.y[ids].to(run.device))
            optimizer.zero_grad(set_to_none=True)
            (clip_loss + cfg.BAG_WEIGHT * bag_loss).backward()
            optimizer.step()
            clip_losses.append(clip_loss.item())
            bag_losses.append(bag_loss.item())
        model.eval()
        y, score = run.validation(model)
        value = auc(y, score)
        validation_bag_loss = float(metrics.log_loss(y, np.clip(score, 1e-6, 1 - 1e-6), labels=[0, 1]))
        run.log(name, epoch, clip_loss=float(np.mean(clip_losses)), bag_loss=float(np.mean(bag_losses)),
                validation_bag_loss=validation_bag_loss, learning_rate=optimizer.param_groups[0]["lr"],
                validation_auc=value, validation_accuracy=float(np.mean(y == (score >= .5))),
                weights=weight.tolist())
        improved = value > best
        if improved:
            best, best_epoch = value, epoch
            run.checkpoint(name, fusion, optimizer, epoch, variant=variant, validation_auc=value)
        stopped = epoch - best_epoch >= min(cfg.FUSION_PATIENCE, cfg.FUSION_EPOCHS)
        if not stopped:
            plateau_step(optimizer, cfg, epoch - best_epoch)
        continuation.save(epoch=epoch, best=best, best_epoch=best_epoch, stopped=stopped, improved=improved)
        if stopped:
            break
    run.restore(name, fusion)
    return model.eval()


# %% 10 — Cumulative risk reporting
def risk_curve(indicators: Tensor, valid: Tensor, gamma: float, weights: Tensor) -> Tensor:
    """Evaluate exponentially decayed evidence per valid segment."""
    assert indicators.ndim == 2 and indicators.shape == (len(valid), len(weights))
    running = indicators.new_zeros((), dtype=weights.dtype)
    result = []
    for evidence, observed in zip(indicators.to(weights.dtype) @ weights, valid):
        running = torch.where(observed, gamma * running + evidence, running)
        result.append(torch.where(observed, running, torch.zeros_like(running)))
    return torch.stack(result)


def risk_evidence(batch: dict[str, Tensor], cfg: Config) -> tuple[Tensor, Tensor, Tensor]:
    """Return separate observed indicators, availability and decayed risk."""
    valid, available = batch["valid"], batch["available"]
    gaze_ok = available[:, 1] & valid
    present = batch["presence"][:, 0].bool()
    low = gaze_ok & present & (batch["ear"] < cfg.EAR)
    sustained = torch.zeros_like(low)
    consecutive = 0
    for i, flag in enumerate(low):
        consecutive = consecutive + 1 if flag else 0
        sustained[i] = consecutive >= cfg.EAR_PERSISTENCE
    observed = available[:, [3, 2, 4, 1]] & valid[:, None]
    flags = torch.stack((batch["os"][:, 3].bool(), batch["obj"][:, 0].bool(),
                         batch["audio"][:, 0] > cfg.AUDIO_ACTIVITY, ~present | sustained), -1) & observed
    return flags, observed, risk_curve(flags, valid, cfg.DECAY, torch.tensor(cfg.RISK_WEIGHTS))


# %% 11 — Evaluation
def divide(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def evaluate(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Compute threshold metrics and diagnostic continuous-score metrics."""
    scores = np.asarray(scores, dtype=np.float64)
    tn, fp, fn, tp = map(int, metrics.confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel())
    assert tn + fp + fn + tp == len(y)
    recall, specificity = divide(tp, tp + fn), divide(tn, tn + fp)
    two_classes = bool((tp + fn) and (tn + fp))
    far = None
    if two_classes:
        fpr, tpr, _ = metrics.roc_curve(y, scores, drop_intermediate=False)
        far = float(fpr[tpr >= .9].min())
    return {"negative": tn + fp, "positive": tp + fn, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": divide(tp + tn, len(y)),
            "balanced_accuracy": (recall + specificity) / 2 if two_classes else None,
            "precision": divide(tp, tp + fp), "recall": recall, "specificity": specificity,
            "f1": divide(2 * tp, 2 * tp + fp + fn), "roc_auc": auc(y, scores),
            "average_precision": float(metrics.average_precision_score(y, scores)) if two_classes else None,
            "far_at_90": far}


METRICS = ("accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1",
           "roc_auc", "average_precision", "far_at_90")


def bootstrap(y: np.ndarray, score: np.ndarray, groups: np.ndarray, cutoff: float,
              count: int, seed: int) -> dict:
    """Resample subjects with replacement and retain fixed decision thresholds."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    values = {key: [] for key in METRICS}
    missing_class = 0
    for _ in range(count):
        indices = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        result = evaluate(y[indices], score[indices], cutoff)
        missing_class += len(np.unique(y[indices])) < 2
        for key in values:
            if result[key] is not None:
                values[key].append(result[key])
    return {"missing_class_resamples": missing_class,
            "metrics": {key: {"ci95": np.percentile(v, [2.5, 97.5]).tolist() if v else None,
                              "valid_resamples": len(v)} for key, v in values.items()}}


def diagnostic_metrics(scores: Tensor, valid: Tensor, truth: dict, sessions: list[Session],
                       ids: np.ndarray | Tensor) -> dict:
    """Post-fit diagnostic clip AUC, MAE and pooled temporal IoU at fixed 0.5."""
    selected = [(i, truth[sessions[int(s)].session]) for i, s in enumerate(ids)
                if sessions[int(s)].session in truth]
    if not selected:
        return {"status": "NOT RUN", "reason": "No clip annotations for this split"}
    offsets, data = zip(*selected)
    mask = valid[list(offsets)]
    y = torch.stack(data)[mask].bool()
    p = scores[list(offsets)][mask]
    intersection = int((y & (p >= .5)).sum())
    union = int((y | (p >= .5)).sum())
    return {"clip_auc": auc(y.numpy(), p.numpy()), "clip_mae": float((y.float() - p).abs().mean()),
            "temporal_iou": divide(intersection, union), "cutoff": .5, "annotated_sessions": len(selected)}


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write record fields in first-appearance order."""
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))

    def write(destination: Path) -> None:
        with destination.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    atomic(path, write)


def draw_plot(path: Path, title: str, x_label: str, y_label: str,
              lines: list[tuple[str, np.ndarray, np.ndarray]], bars: bool = False) -> None:
    """Export plot PNGs, using Pillow for lightweight environments."""
    try:
        import matplotlib
    except ImportError:
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (850, 500), "white")
        draw = ImageDraw.Draw(image)
        draw.text((65, 12), title, fill="black")
        draw.text((65, 33), y_label, fill="black")
        draw.text((360, 466), x_label, fill="black")
        draw.line((72, 65, 72, 420, 805, 420), fill="black", width=2)
        xmax = max(1., max(float(np.max(x)) for _, x, _ in lines))
        ymax = max(1., max(float(np.max(y)) for _, _, y in lines))
        colors = ("#1a547b", "#a44926", "#267448", "#71538c", "#518911")
        for step in range(6):
            draw.text((24, 414 - 71 * step), f"{ymax * step / 5:.2f}", fill="black")
            draw.text((64 + 146 * step, 425), f"{xmax * step / 5:.2f}", fill="black")
        for i, (name, x, y) in enumerate(lines):
            color = colors[i % len(colors)]
            points = [(72 + 730 * float(a) / xmax, 420 - 355 * float(b) / ymax) for a, b in zip(x, y)]
            if bars:
                for a, b in points:
                    draw.rectangle((a - 6, b, a + 6, 420), fill=color)
            elif len(points) > 1:
                draw.line(points, fill=color, width=3)
            else:
                for a, b in points:
                    draw.ellipse((a - 3, b - 3, a + 3, b + 3), fill=color)
            draw.text((600, 35 + 14 * i), name, fill=color)
        atomic(path, lambda p: image.save(p))
        return
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    for name, x, y in lines:
        draw = axis.bar if bars else axis.plot
        draw(x, y, label=name)
    axis.set(title=title, xlabel=x_label, ylabel=y_label)
    axis.legend(loc="best")
    atomic(path, lambda p: fig.savefig(p, dpi=130))
    plt.close(fig)


def confusion_plot(path: Path, result: dict, title: str) -> None:
    """Plot the labelled 2x2 confusion matrix."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (520, 260), "white")
    draw = ImageDraw.Draw(image)
    draw.text((20, 15), title, fill="#171e27")
    draw.text((175, 43), "Predicted 0", fill="#171e27")
    draw.text((325, 43), "Predicted 1", fill="#171e27")
    draw.text((25, 93), "Actual 0", fill="#171e27")
    draw.text((25, 173), "Actual 1", fill="#171e27")
    for index, key in enumerate(("tn", "fp", "fn", "tp")):
        x, y = 140 + (index % 2) * 150, 65 + (index // 2) * 80
        draw.rectangle((x, y, x + 145, y + 75), fill="#d5eadf" if index in (0, 3) else "#f6e1d7")
        draw.text((x + 32, y + 28), f"{key.upper()} {result[key]}", fill="#171e27")
    atomic(path, lambda p: image.save(p))


def final_evaluation(run: Run, sessions: list[Session], models: dict[str, Inference],
                     truth: dict, simulation: str) -> tuple[list[dict], dict]:
    """Lock validation thresholds before scoring test and export held-out predictions."""
    test = run.split["test"]
    train = run.split["train"]
    locked = {name: thresholds(*run.validation(model)) for name, model in models.items()}
    save_json(run.path / "validation_thresholds.json", locked)
    y = run.bags.y[test].numpy()
    groups = np.array([anonymous(sessions[i].subject) for i in test])
    valid = run.bags.data["valid"][test]
    majority = int(run.bags.y[train].mean() > .5)
    baseline = evaluate(y, np.full(len(y), majority, dtype=float), .5)
    results, predictions, detail = [], [], {"majority_class": majority, "majority_baseline": baseline}
    for name, model in models.items():
        corruption = (0., .25, .5, 1.) if run.cfg.ABLATIONS and name in {"D-cmaf", "E-concat"} else (0.,)
        for fraction in corruption:
            tag = name if fraction == 0 else f"{name}-noise{fraction:g}"
            generator = torch.Generator().manual_seed(run.seed + 171)
            clip = run.predict(test, lambda batch: model(batch, fraction, generator))
            score = top_mean(clip, valid).numpy()
            detail[tag] = {"diagnostics": diagnostic_metrics(clip, valid, truth, sessions, test)}
            for mode, cutoff in locked[name].items():
                result = evaluate(y, score, cutoff)
                warnings = []
                if result["specificity"] is not None and result["specificity"] < .5:
                    warnings.append("Specificity below 0.50")
                if result["accuracy"] <= baseline["accuracy"] + .02:
                    warnings.append("Accuracy within 0.02 of or below the training-majority baseline")
                if warnings:
                    print(tag, mode, warnings, flush=True)
                trainable = (sum(p.numel() for p in model.fusion.parameters()) if model.fusion else 0)
                row = {"experiment": simulation, "seed": run.seed, "backbone": run.cfg.BACKBONE,
                       "condition": run.cfg.SYNTH_CONDITION, "model": name, "noise": fraction,
                       "threshold_policy": mode, "threshold": cutoff, "fusion_parameters": trainable,
                       "total_parameters": sum(p.numel() for p in model.parameters()), **result}
                results.append(row)
                detail[tag][mode] = {"metrics": row, "warnings": warnings,
                                     "bootstrap": bootstrap(y, score, groups, cutoff, run.cfg.BOOTSTRAP, run.seed)}
                confusion_plot(run.path / f"{tag}-{mode}-confusion.png", result, f"{simulation} {tag} {mode}")
                for index, row_id in enumerate(test):
                    predictions.append({"model": tag, "session": anonymous(sessions[row_id].session),
                                        "subject": groups[index], "label": int(y[index]),
                                        "score": float(score[index]), "threshold_policy": mode,
                                        "prediction": int(float(score[index]) >= cutoff)})
            fpr, tpr, _ = metrics.roc_curve(y, score)
            precision, recall, _ = metrics.precision_recall_curve(y, score)
            draw_plot(run.path / f"{tag}-roc.png", f"{simulation} {tag} ROC", "False positive rate",
                      "True positive rate", [("Test", fpr, tpr), ("Chance", np.array([0., 1.]), np.array([0., 1.]))])
            draw_plot(run.path / f"{tag}-pr.png", f"{simulation} {tag} precision–recall", "Recall",
                      "Precision", [("Test", recall, precision)])
    write_csv(run.path / "predictions.csv", predictions)
    return results, detail


# %% 12 — Ablation plan
def experiment_plan(cfg: Config, secondary: bool = False) -> dict[str, tuple[int | None, bool, str]]:
    """Declare the matched experiment matrix before model fitting and final testing."""
    primary = {"D-cmaf": (None, True, "cmaf")}
    if not cfg.ABLATIONS:
        return primary
    baseline = {"A-cheese-inspired": (1, False, "none")}
    if secondary:
        return baseline | primary
    sweep = {f"B-top{k}": (k, False, "none") for k in sorted(set(cfg.K_VALUES) | {cfg.K_DEFAULT}) if k != 1}
    return baseline | sweep | {"C-uggr": (None, True, "none")} | primary | {
        "E-concat": (None, True, "concat"), "G-raw-query": (None, True, "cmaf_raw")}


def fit_experiments(run: Run, plan: dict) -> tuple[dict[str, Inference], list[tuple[str, Tensor]], dict]:
    """Reuse matching stage outputs with no dependence on test predictions."""
    candidates = sorted(set(run.cfg.K_VALUES) | {k for k, _, _ in plan.values() if k is not None})
    mil = {k: train_mil(run, k) for k in candidates}
    best = max(candidates, key=lambda k: (mil[k][1], -k))
    diagnostic = [(f"mil-k{k}", value[0]) for k, value in mil.items()]
    models, paired = {}, {}
    selected = {}
    for name, (requested, uggr, variant) in plan.items():
        k = best if requested is None else requested
        selected[name] = {"k": k, "uggr": uggr, "fusion": variant}
        key = k, uggr
        if key not in paired:
            target = mil[k][0]
            tag = f"k{k}-{'uggr' if uggr else 'mil'}"
            if uggr:
                target, rounds = train_refinement(run, target, tag)
                diagnostic.extend(rounds)
            encoder_name = f"{tag}-encoder"
            paired[key] = train_encoder(run, target, encoder_name), target, encoder_name
        encoder, target, encoder_name = paired[key]
        selected[name]["encoder_checkpoint"] = f"{encoder_name}.pt"
        if variant != "none":
            selected[name]["fusion_checkpoint"] = f"{name}.pt"
        models[name] = train_fusion(run, encoder, target, variant, name)
    if {"D-cmaf", "E-concat"} <= models.keys():
        counts = [sum(p.numel() for p in models[name].fusion.parameters()) for name in ("D-cmaf", "E-concat")]
        assert abs(counts[1] / counts[0] - 1) <= .1, counts
    return models, diagnostic, {"model_configs": selected, "selected_k": best,
                                "mil_validation_auc": {k: item[1] for k, item in mil.items()}}


# %% 13 — Leakage and robustness audit
def channel_audit(run: Run) -> list[dict]:
    """Test simple system-only and audio-only classifiers on held-out subjects."""
    from sklearn.linear_model import LogisticRegression

    result = []
    train, test = (run.split[name] for name in ("train", "test"))
    features = run.bags.raw_features
    assert set(run.bags.train.tolist()) == set(train.tolist())
    y = run.bags.y.numpy()
    for key in ("os", "audio"):
        available = features["available"][..., CHANNELS[key]] & features["valid"]
        value = features[key].masked_fill(~available[..., None], 0.)
        avg = value.sum(1) / available.sum(1).clamp_min(1)[:, None]
        inputs = torch.cat((avg, value.amax(1), available.float().mean(1)[:, None]), -1).numpy()
        model = LogisticRegression(random_state=run.seed).fit(inputs[train], y[train])
        score = model.predict_proba(inputs[test])[:, 1]
        value_auc = auc(y[test], score)
        result.append({"seed": run.seed, "backbone": run.cfg.BACKBONE, "channel": key,
                       "condition": run.cfg.SYNTH_CONDITION, "test_auc": value_auc,
                       "audit_trigger": value_auc is not None and value_auc > .95,
                       "train_available_sessions": int(available[train].any(1).sum()),
                       "test_available_sessions": int(available[test].any(1).sum()),
                       "test_positive": int(y[test].sum()), "test_negative": int((1-y[test]).sum())})
    return result


# %% 14 — Export and entry points
DEVIATIONS = [
    "The CHEESE-inspired model uses a specified attention/GCN encoder with fresh adapters; Kdet and T are references.",
    "Equation 6.2 assigns lambda1 to smoothness and lambda2 to sparsity, resolving inconsistent appendix labels.",
    "Evaluation batching preserves the training RNG state so logging and prediction cadence cannot affect dropout.",
    "UGGR uses detached teacher-probability MSE for Eq. 6.10, cached at round start, with per-step EMA by default.",
    "Research defaults to ten student epochs per refinement round; one epoch and per-round EMA are configurable.",
    "Stage 3 starts fresh and uses smoothed soft class weights and validation F1 at 0.5.",
    "CMAF attends over three auxiliary tokens at head dimension 64 and adds residual and session BCE.",
    "Fusion trains with exact rounded per-session Gaussian replacements at 20% of observed visual positions.",
    "MediaPipe Face Landmarker and YOLOv8n substitute for OpenFace and YOLOv7. Audio uses energy-based acoustic activity.",
    "I3D uses 8 frames at stride 8 around each non-overlapping 16-frame anchor; boundary context is clamped.",
    "VideoMAE uses its own pretrained image processor on contiguous 16-frame anchors.",
    "Real inputs contain observed OS events only; sessions without event rows have unknown OS availability.",
]
LIMITATIONS = [
    "Scores support human review. Modality events are noisy signals and risk is not a calibrated probability.",
    "Synthetic auxiliaries are label-conditioned by construction and may inflate performance even with overlap.",
    "Simulated backbones cannot establish empirical superiority of either pretrained extractor.",
    "Seed-level SD includes split and initialization variability; overlapping test splits are not independent.",
    "Average precision uses the step-weighted convention, FAR@90 is diagnostic, and undefined metrics are null.",
    "Real localization resolution is the segment width, and partially decoded final clips are excluded.",
    "No fairness, external validation, or real-world operational performance is established.",
]
PACKAGES = ("torch", "torchvision", "numpy", "scikit-learn", "pandas", "matplotlib", "seaborn",
            "pillow", "opencv-python-headless", "mediapipe", "ultralytics", "pytorchvideo", "transformers", "pytest")


def package_versions() -> dict[str, str | None]:
    result = {}
    for package in PACKAGES:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def device_for(cfg: Config) -> torch.device:
    """Resolve the requested accelerator and reject local real/research training."""
    name = cfg.DEVICE if cfg.DEVICE != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot see a CUDA runtime")
    if (cfg.PROFILE == "research" or cfg.MODE == "real") and device.type != "cuda":
        raise RuntimeError("Real or research execution requires an approved Colab CUDA runtime")
    return device


def real_truth(cfg: Config, sessions: list[Session], features: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Read optional real clip ground truth after fitting and align intervals."""
    intervals = event_rows(cfg.DATA_DIR, sessions, diagnostics=True)
    truth = {}
    for row, value in zip(sessions, features):
        if row.session not in intervals:
            continue
        times = value["times"]
        diagnostic = torch.zeros_like(value["valid"])
        for start, end in intervals[row.session]:
            if end > float(times[-1, 1]) + 1e-3:
                raise ValueError("Frame annotation exceeds the decoded video duration")
            diagnostic |= (times[:, 0] < end) & (times[:, 1] > start)
        truth[row.session] = diagnostic
    return truth


def save_risk(run: Run, sessions: list[Session], label: str) -> None:
    """Choose a seeded test sample and export aligned evidence and availability."""
    rng = np.random.default_rng(run.seed + 613)
    test = run.split["test"]
    selected = rng.choice(test, min(3, len(test)), replace=False)
    names = ("system", "object", "audio", "gaze")
    rows = []
    for index in selected:
        batch = {key: value[index] for key, value in run.bags.raw_features.items()}
        risk_flags, observed, risk = risk_evidence(batch, run.cfg)
        valid, times = batch["valid"], batch["times"]
        tag = anonymous(sessions[index].session)
        for i in valid.nonzero().flatten().tolist():
            rows.append({"session": tag, "start_s": float(times[i, 0]), "end_s": float(times[i, 1]),
                         "risk": float(risk[i]), **{name: int(risk_flags[i, j]) for j, name in enumerate(names)},
                         **{name + "_available": bool(observed[i, j]) for j, name in enumerate(names)}})
        draw_plot(run.path / f"risk-{tag}.png", f"{label} • Decayed evidence • {tag}",
                  "Segment start (seconds)", "Risk (rule-based)", [("Risk", times[valid, 0].numpy(), risk[valid].numpy())])
        draw_plot(run.path / f"evidence-{tag}.png", f"{label} • Evidence counts • {tag}",
                  "Channel (1 system, 2 object, 3 audio, 4 gaze)", "Segment count",
                  [("Flagged", np.arange(1, 5), risk_flags.sum(0).numpy())], bars=True)
    write_csv(run.path / "risk.csv", rows)


def aggregate_rows(rows: list[dict]) -> list[dict]:
    """Group matching experiments and summarize seed-level variability."""
    keys = ("experiment", "backbone", "condition", "model", "noise", "threshold_policy")
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    aggregate = []
    for key, records in groups.items():
        item = dict(zip(keys, key))
        for metric in (*METRICS, "fusion_parameters", "total_parameters"):
            values = [record[metric] for record in records if record[metric] is not None]
            item[metric + "_mean"] = float(np.mean(values)) if values else None
            item[metric + "_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            item[metric + "_runs"] = len(values)
        aggregate.append(item)
    return aggregate


def backbone_gains(rows: list[dict]) -> list[dict]:
    """Compute paired absolute and baseline-relative changes from A to D."""
    flat = {(r["seed"], r["backbone"], r["model"], r["threshold_policy"]): r for r in rows
            if r["condition"] == "overlap" and r["noise"] == 0}
    result = []
    for (seed, backbone, model, threshold), baseline in flat.items():
        if model != "A-cheese-inspired":
            continue
        enhanced = flat.get((seed, backbone, "D-cmaf", threshold))
        if enhanced is None:
            continue
        for key in ("roc_auc", "f1", "recall", "specificity"):
            before, after = baseline[key], enhanced[key]
            gain = after - before if before is not None and after is not None else None
            result.append({"seed": seed, "backbone": backbone, "threshold_policy": threshold,
                           "metric": key, "experiment": baseline["experiment"],
                           "baseline": before, "enhanced": after, "absolute_gain": gain,
                           "relative_gain": gain / before if gain is not None and before else None})
    return result


def execute(cfg: Config) -> dict:
    """Run an experiment with a single writer for persistent continuation state."""
    if not cfg.RESUME:
        if any(cfg.OUT_DIR.glob("seed-*/*/*/continuation/*.pt")):
            raise ValueError("This output directory contains continuation state. Use --resume or a new output directory.")
        return _execute(cfg)
    import fcntl

    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (cfg.OUT_DIR / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is running in this output directory") from exc
        return _execute(cfg)


def _execute(cfg: Config) -> dict:
    """Fit the declared experiment, evaluate once and export reproducible artifacts."""
    device = device_for(cfg)
    environment = {"python": sys.version, "packages": package_versions(), "device": str(device),
                   "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                   "deterministic_algorithms": "warn_only", "cudnn_benchmark": False}
    print("Environment", environment, flush=True)
    label = "SIMULATED" if cfg.MODE == "synthetic" else "REAL OBSERVED"
    root = cfg.OUT_DIR
    root.mkdir(parents=True, exist_ok=True)
    save_json(root / "config.json", asdict(cfg))
    save_json(root / "environment.json", environment)
    results = {"status": "RUNNING", "experiment": label, "profile": cfg.PROFILE, "runs": [],
               "deviations": DEVIATIONS, "limitations": LIMITATIONS,
               "unexecuted": {"colab_gpu": "NOT RUN" if device.type != "cuda" else "RUNNING",
                              "real_observed": "NOT RUN" if cfg.MODE != "real" else "RUNNING",
                              "mixed_simulation": "NOT RUN", "research": "RUNNING" if cfg.ABLATIONS else "NOT RUN"}}
    save_json(root / "results.json", results)
    input_hash = hashlib.sha256()
    if cfg.RESUME and (source_path := globals().get("__file__")) and Path(source_path).is_file():
        with Path(source_path).open("rb") as source_file:
            input_hash.update(hashlib.file_digest(source_file, "sha256").digest())
    if cfg.MODE == "synthetic":
        sessions, first_features, synthetic_truth = synthetic(cfg)
    elif cfg.MODE == "real":
        sessions, synthetic_truth = load_manifest(cfg.DATA_DIR), {}
        first_features = None
        seen = set()
        for session in sessions:
            with session.video.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if digest in seen:
                raise ValueError("Duplicate video contents detected across manifest sessions")
            seen.add(digest)
            if cfg.RESUME:
                input_hash.update(json.dumps([session.session, session.subject, session.label, digest]).encode())
        if cfg.RESUME:
            path = cfg.DATA_DIR / "os_events.csv"
            if path.is_file():
                input_hash.update(path.read_bytes())
    else:
        raise ValueError(f"Unknown input mode {cfg.MODE}")
    splits = {seed: group_split(sessions, seed) for seed in cfg.SEEDS}
    for seed, group in splits.items():
        manifest = {name: [{"session": anonymous(sessions[i].session), "subject": anonymous(sessions[i].subject),
                            "label": sessions[i].label} for i in ids] for name, ids in group.items()}
        save_json(root / f"seed-{seed}" / "split.json", manifest)
        print("Split", seed, {name: {"sessions": len(rows), "subjects": len({r["subject"] for r in rows}),
                                    "positive": sum(r["label"] for r in rows),
                                    "negative": sum(1 - r["label"] for r in rows)} for name, rows in manifest.items()},
              flush=True)
    variants = [cfg]
    if cfg.ABLATIONS:
        other = "videomae" if cfg.BACKBONE == "i3d" else "i3d"
        variants.append(replace(cfg, BACKBONE=other))
        if cfg.MODE == "synthetic" and cfg.SYNTH_CONDITION == "overlap":
            variants.extend(replace(cfg, SYNTH_CONDITION=condition) for condition in ("easy", "independent"))
    matrix = [(item, experiment_plan(item, index != 0) if item.SYNTH_CONDITION == "overlap"
               else {"D-cmaf": (None, True, "cmaf")}) for index, item in enumerate(variants)]
    save_json(root / "experiment_matrix.json",
              [{"backbone": item.BACKBONE, "condition": item.SYNTH_CONDITION, "models": plan}
               for item, plan in matrix])
    rows, audits = [], []
    for config, plan in matrix:
        if cfg.MODE == "synthetic":
            source, features, truth = (sessions, first_features, synthetic_truth) if config is cfg else synthetic(config)
            assert source == sessions and all(torch.equal(truth[key], synthetic_truth[key]) for key in truth)
        else:
            features, truth = real_data(config, device, sessions), {}
        for seed, split in splits.items():
            run_label = ("SIMULATED BACKBONES" if cfg.MODE == "synthetic" and cfg.ABLATIONS else label)
            path = root / f"seed-{seed}" / config.BACKBONE / config.SYNTH_CONDITION
            bags = Bags(features, sessions, split["train"])
            save_json(path / "config.json", asdict(config))
            save_tensor(path / "preprocessing.pt", {"statistics": bags.stats, "fit_indices": bags.train,
                                                    "schema": SCHEMA, "raw_dim": bags.shape()[0],
                                                    "face_dim": bags.shape()[1]})
            run = Run(config, bags, split, seed, device, path, input_hash.hexdigest())
            models, intermediate, selected = fit_experiments(run, plan)
            if cfg.MODE == "real":
                truth = real_truth(config, sessions, features)
            else:
                save_tensor(path / "diagnostic_labels.pt", {anonymous(key): value for key, value in truth.items()})
            diagnostic = {name: diagnostic_metrics(value, bags.data["valid"][bags.train], truth, sessions, bags.train)
                          for name, value in intermediate}
            metrics_rows, evaluation = final_evaluation(run, sessions, models, truth, run_label)
            os_observed = bool(bags.raw_features["available"][..., 3].any())
            audit = channel_audit(run) if cfg.ABLATIONS else []
            audits.extend(audit)
            save_risk(run, sessions, run_label)
            write_csv(path / "training_metrics.csv", run.history)
            write_csv(path / "metrics.csv", metrics_rows)
            rows.extend(metrics_rows)
            entry = {"seed": seed, "backbone": config.BACKBONE, "condition": config.SYNTH_CONDITION,
                     "label": run_label, "path": str(path), "observed_os_available": os_observed,
                     "system_integrity": ("Genuine OS detection not validated: no observed logs"
                                          if cfg.MODE == "real" and not os_observed else "See modality audit"),
                     **selected, "post_fit_target_diagnostics": diagnostic, "evaluation": evaluation,
                     "audit": audit, "status": "COMPLETED"}
            results["runs"].append(entry)
            save_json(root / "results.json", results)
    aggregate = aggregate_rows(rows)
    results["aggregate"] = aggregate
    write_csv(root / "metrics.csv", rows)
    write_csv(root / "aggregate.csv", aggregate)
    if cfg.ABLATIONS:
        write_csv(root / "ablation.csv", rows)
        write_csv(root / "backbone_gains.csv", backbone_gains(rows))
        write_csv(root / "audit.csv", audits)
        for metric in ("roc_auc", "f1", "recall", "specificity"):
            chart = [row for row in aggregate if row["threshold_policy"] == "youden"
                     and row["condition"] == "overlap" and row[metric + "_mean"] is not None]
            if chart:
                draw_plot(root / f"ablation-{metric}.png", f"{run_label} • Ablations",
                          "Experiment configuration", metric,
                          [(f"{row['backbone']} {row['model']} {row['noise']:g}",
                            np.array([i + 1]), np.array([row[metric + "_mean"]])) for i, row in enumerate(chart)],
                          bars=True)
    results["unexecuted"] = {key: "COMPLETED" if status == "RUNNING" else status
                             for key, status in results["unexecuted"].items()}
    results["status"] = "COMPLETED"
    save_json(root / "results.json", results)
    lines = [f"# {label} Aegis-ID experiment", "", f"Profile **{cfg.PROFILE}**. Completed runs **{len(results['runs'])}**.",
             "", "See `metrics.csv`, `aggregate.csv` and `results.json` for computed results.",
             "", "## Run status", "", *[f"- {key}: {value}" for key, value in results["unexecuted"].items()],
             "", "## Limitations", "", *[f"- {item}" for item in LIMITATIONS]]
    atomic(root / "experiment_summary.md", lambda p: p.write_text("\n".join(lines) + "\n"))
    print(f"Completed {label} {cfg.PROFILE} experiment. Artifacts: {root.resolve()}", flush=True)
    return results


def main() -> None:
    """Command-line entry point for local development and Colab execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "real"), default="synthetic")
    parser.add_argument("--profile", choices=("debug", "research"), default="debug")
    parser.add_argument("--backbone", choices=("i3d", "videomae"), default="i3d")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--resume", action="store_true", help="Persist and resume training at epoch boundaries")
    parser.add_argument("--tiny", action="store_true", help="Minimal synthetic correctness run")
    args = parser.parse_args()
    config = Config.profile(args.profile, MODE=args.mode, BACKBONE=args.backbone, DEVICE=args.device,
                            DATA_DIR=args.data_dir, OUT_DIR=args.out_dir, CACHE_DIR=args.cache_dir,
                            RESUME=args.resume)
    if args.tiny:
        if args.profile != "debug" or args.mode != "synthetic":
            parser.error("--tiny requires synthetic debug mode")
        config = replace(config, L=8, FEAT_DIM=32, D_MODEL=32, MIL_EPOCHS=1, STUDENT_EPOCHS=1,
                         ENCODER_EPOCHS=1, FUSION_EPOCHS=1, BOOTSTRAP=8)
    execute(config)


if __name__ == "__main__":  # notebook omits the CLI entry point
    main()
