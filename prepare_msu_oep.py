"""Extract, inspect, and convert the official MSU-OEP release locally."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile

from audit_msu_oep import avi_info

ARCHIVE_SIZE = 11843806019
ROOT = "OEP database"
SUBJECT = re.compile(r"subject(?:[1-9]|1[0-9]|2[0-4])")
EVENTS = {
    1: "book, notes, or paper",
    2: "talking to a person in the room",
    3: "Internet use",
    4: "calling a friend",
    5: "phone or other device use",
}
ACTORS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 20, 21, 22, 23, 24}


def extract(archive, destination):
    """Verify gzip/TAR and publish the unpacked tree only after a complete pass."""
    if archive.stat().st_size != ARCHIVE_SIZE:
        raise ValueError("Archive size does not match the official mirror")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        stage = Path(work) / "release"
        stage.mkdir()
        seen = set()
        with gzip.open(archive, "rb") as stream:
            with tarfile.open(fileobj=stream, mode="r|") as tar:
                for member in tar:
                    name = PurePosixPath(member.name)
                    parts = name.parts
                    if (not parts or parts[0] != ROOT or ".." in parts
                            or not (member.isdir() or member.isfile())):
                        raise ValueError(f"Unsafe archive member: {member.name!r}")
                    target = stage.joinpath(*parts)
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                        continue
                    key = tuple(part.casefold() for part in parts)
                    if key in seen:
                        raise ValueError(f"Duplicate archive member: {member.name!r}")
                    seen.add(key)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output)
            while stream.read(1024 * 1024):
                pass
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        (stage / "archive.sha256").write_text(f"{digest}  {archive.name}\n")
        stage.rename(destination)
    print("Archive SHA-256", digest)


def recordings(root, strict=True):
    """Match one camera pair and WAV per documented participant directory."""
    subjects = sorted((path for path in root.iterdir() if SUBJECT.fullmatch(path.name)),
                      key=lambda path: int(path.name[7:]))
    if strict and len(subjects) != 24:
        raise ValueError(f"Expected 24 participant folders, found {len(subjects)}")
    for folder in subjects:
        by_role = {role: [] for role in ("webcam", "wearcam", "audio", "annotations")}
        for path in folder.iterdir():
            name = path.name.lower()
            for role, suffix in (("webcam", "1.avi"), ("wearcam", "2.avi"),
                                 ("audio", ".wav"), ("annotations", "gt.txt")):
                if path.is_file() and name.endswith(suffix):
                    by_role[role].append(path)
        if strict and any(len(paths) != 1 for paths in by_role.values()):
            counts = {name: len(paths) for name, paths in by_role.items()}
            raise ValueError(f"{folder.name}: expected one file per role, found {counts}")
        yield folder.name, {role: paths[0] for role, paths in by_role.items() if len(paths) == 1}


def probe(path):
    command = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    result = json.loads(subprocess.check_output(command))
    return result["streams"], result["format"]


def stream_duration(stream, container):
    duration = float(stream.get("duration") or container["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid media duration")
    return duration


def video_info(path):
    streams, container = probe(path)
    video = next(stream for stream in streams if stream["codec_type"] == "video")
    with path.open("rb") as file:
        header = avi_info(file.read(65536))
    frame_count = video.get("nb_frames", "")
    return {
        "bytes": path.stat().st_size, "container": container["format_name"],
        "codec": video["codec_name"], "codec_tag": video["codec_tag_string"],
        "width": video["width"], "height": video["height"],
        "fps": video["avg_frame_rate"], "duration_s": stream_duration(video, container),
        "frames": int(frame_count) if frame_count.isdecimal() else header.get("frames"),
        "embedded_audio": any(s["codec_type"] == "audio" for s in streams),
    }


def audio_info(path):
    streams, container = probe(path)
    audio = next(stream for stream in streams if stream["codec_type"] == "audio")
    return {
        "bytes": path.stat().st_size, "container": container["format_name"],
        "codec": audio["codec_name"], "sample_rate": int(audio["sample_rate"]),
        "channels": audio["channels"], "duration_s": stream_duration(audio, container),
    }


def annotation_rows(path, errors=None):
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 3 or not all(re.fullmatch(r"[0-9]+", field) for field in fields):
            if errors is not None:
                errors.append({"line": number, "raw": line})
                continue
            raise ValueError(f"{path.parent.name} annotation line {number} has invalid syntax")
        rows.append(fields)
    return rows


def seconds(raw, unit):
    value = int(raw)
    if unit == "seconds":
        return value
    minutes, seconds = divmod(value, 100)
    if seconds >= 60:
        raise ValueError(f"Invalid MMSS timestamp {raw}")
    return 60 * minutes + seconds


def inventory(source, out):
    records = []
    for subject, files in recordings(source, strict=False):
        record = {"subject_id": subject, "cohort": "acting" if int(subject[7:]) in ACTORS else "exam"}
        record["missing_or_ambiguous_roles"] = sorted({"webcam", "wearcam", "audio", "annotations"} - files.keys())
        for name, function in (("webcam", video_info), ("wearcam", video_info), ("audio", audio_info)):
            if name in files:
                try:
                    record[name] = function(files[name])
                except (ValueError, KeyError, StopIteration, subprocess.CalledProcessError) as exc:
                    record.setdefault("probe_errors", {})[name] = type(exc).__name__
        errors = []
        rows = annotation_rows(files["annotations"], errors) if "annotations" in files else []
        record["unparsed_annotation_lines"] = errors
        record["incidents"] = [{"start_raw": a, "end_raw": b, "type": int(k),
                                "meaning": EVENTS.get(int(k))} for a, b, k in rows]
        for unit in ("mmss", "seconds") if "webcam" in record and "annotations" in files else ():
            try:
                spans = [(seconds(a, unit), seconds(b, unit)) for a, b, _ in rows]
                duration = record["webcam"]["duration_s"]
                record[f"{unit}_out_of_bounds"] = sum(not 0 <= a < b <= duration for a, b in spans)
                record[f"{unit}_incident_seconds"] = sum(b - a for a, b in spans)
            except ValueError:
                record[f"{unit}_out_of_bounds"] = None
        records.append(record)
    payload = {
        "subjects": records, "incident_count": sum(len(r["incidents"]) for r in records),
        "webcam_seconds": sum(r.get("webcam", {}).get("duration_s", 0) for r in records),
        "wearcam_seconds": sum(r.get("wearcam", {}).get("duration_s", 0) for r in records),
        "audio_seconds": sum(r.get("audio", {}).get("duration_s", 0) for r in records),
        "written_bytes": sum(path.stat().st_size for path in source.rglob("*") if path.is_file()),
        "release_documents": sorted(path.name for path in source.iterdir() if path.is_file()),
    }
    webcams = [r["webcam"] for r in records if "webcam" in r]
    if webcams and all(item["frames"] is not None for item in webcams):
        payload["webcam_frames"] = sum(item["frames"] for item in webcams)
        payload["full_16_frame_anchors_per_backbone"] = sum(item["frames"] // 16 for item in webcams)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=out.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(payload, file, indent=2)
            file.write("\n")
            file.close()
            temporary.replace(out)
        finally:
            temporary.unlink(missing_ok=True)


def reviewed_intervals(path):
    """Read manually verified annotation coverage and alignment for each subject."""
    grouped = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            subject = row["subject_id"]
            offset = float(row["audio_offset_s"])
            annotation_offset = float(row["annotation_offset_s"])
            start, end = float(row["start_s"]), float(row["end_s"])
            source = row["evidence"].strip()
            if (not SUBJECT.fullmatch(subject) or not source or
                    not all(map(math.isfinite, (offset, annotation_offset, start, end))) or not 0 <= start < end):
                raise ValueError("Coverage requires a subject, offsets, interval and evidence")
            current = grouped.setdefault(subject, (offset, annotation_offset, []))
            if current[:2] != (offset, annotation_offset):
                raise ValueError(f"Inconsistent timeline alignment for {subject}")
            current[2].append((start, end, source))
    return grouped


def fully_covered(start, end, coverage):
    covered = start
    for left, right, _ in sorted(coverage):
        if left > covered:
            break
        covered = max(covered, right)
        if covered >= end:
            return True
    return False


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def transcode(video, audio, destination, start, end, offset):
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-n",
        "-ss", f"{start:.6f}", "-i", str(video),
        "-ss", f"{start - offset:.6f}", "-i", str(audio),
        "-t", f"{end - start:.6f}", "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(destination),
    ], check=True)
    streams, container = probe(destination)
    for kind in ("video", "audio"):
        stream = next(s for s in streams if s["codec_type"] == kind)
        if abs(stream_duration(stream, container) - (end - start)) > 0.15:
            raise ValueError(f"{destination.name} has unexpected {kind} duration")


def convert(args):
    from aegis_id import Config, Session, event_rows, group_split, load_manifest

    reviewed = reviewed_intervals(args.coverage)
    bags, labels, frame_labels, provenance = [], [], [], []
    for subject, files in recordings(args.source):
        if subject not in reviewed:
            continue
        offset, annotation_offset, coverage = reviewed[subject]
        duration = video_info(files["webcam"])["duration_s"]
        audio_duration = audio_info(files["audio"])["duration_s"]
        incidents = []
        for raw_start, raw_end, raw_type in annotation_rows(files["annotations"]):
            onset, stop = (seconds(raw, args.timestamp_unit) + annotation_offset
                           for raw in (raw_start, raw_end))
            stop += int(args.end_inclusive)
            kind = int(raw_type)
            if kind not in EVENTS or not 0 <= onset < stop <= duration:
                raise ValueError(f"{subject} has an unrecognized or out-of-bounds annotation")
            incidents.append((onset, stop, kind))
        if any(end > duration for _, end, _ in coverage):
            raise ValueError(f"{subject} coverage extends beyond its webcam recording")
        width = args.window_seconds
        windows = [(i * width, (i + 1) * width) for i in range(int(duration // width))] if width else [(0, duration)]
        for index, (start, end) in enumerate(windows):
            if not fully_covered(start, end, coverage):
                continue
            if start < offset or end - offset > audio_duration:
                raise ValueError(f"{subject} window {index} exceeds verified audio overlap")
            overlaps = [(max(start, a) - start, min(end, b) - start, k)
                        for a, b, k in incidents if a < end and b > start]
            session = f"oep-{subject[7:]}-{index:04d}"
            label = int(bool(overlaps))
            labels.append((session, subject, label))
            bags.append((files, session, start, end, offset))
            provenance.append({"session_id": session, "subject_id": subject, "start_s": start, "end_s": end,
                               "audio_offset_s": offset, "annotation_offset_s": annotation_offset,
                               "coverage": coverage, "incidents": overlaps})
            frame_labels.extend((session, a, b) for a, b, _ in overlaps)

    sessions = [Session(session, subject, label) for session, subject, label in labels]
    splits = {seed: group_split(sessions, seed) for seed in Config.profile("research").SEEDS}
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temporary:
        stage = Path(temporary) / "dataset"
        (stage / "videos").mkdir(parents=True)
        for files, session, start, end, offset in bags:
            transcode(files["webcam"], files["audio"], stage / "videos" / f"{session}.mp4", start, end, offset)
        write_csv(stage / "labels.csv", ("session_id", "subject_id", "label"), labels)
        write_csv(stage / "frame_labels.csv", ("session_id", "start_s", "end_s"), frame_labels)
        (stage / "provenance.json").write_text(json.dumps({
            "timestamp_unit": args.timestamp_unit, "inclusive_end": args.end_inclusive,
            "window_seconds": args.window_seconds, "bags": provenance,
        }, indent=2) + "\n")
        validated = load_manifest(stage)
        event_rows(stage, validated, diagnostics=True)
        seen = set()
        for session in validated:
            with session.video.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if digest in seen:
                raise ValueError("The converted dataset contains duplicate video bytes")
            seen.add(digest)
        for seed, split in splits.items():
            write_csv(stage / f"split-seed-{seed}.csv", ("split", "session_id", "subject_id", "label"),
                      ((name, *labels[i]) for name, indexes in split.items() for i in indexes))
        stage.rename(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    unpack = sub.add_parser("extract")
    unpack.add_argument("archive", type=Path)
    unpack.add_argument("destination", type=Path)
    inspect = sub.add_parser("inventory")
    inspect.add_argument("source", type=Path, help="Path to the extracted OEP database folder")
    inspect.add_argument("out", type=Path)
    build = sub.add_parser("convert")
    build.add_argument("source", type=Path)
    build.add_argument("coverage", type=Path, help="CSV with independently verified coverage and alignment")
    build.add_argument("out", type=Path)
    build.add_argument("--timestamp-unit", choices=("mmss", "seconds"), required=True)
    build.add_argument("--window-seconds", type=int, help="Fixed full windows aligned to recording start")
    boundary = build.add_mutually_exclusive_group(required=True)
    boundary.add_argument("--end-inclusive", action="store_true", help="The last annotated second is included")
    boundary.add_argument("--end-exclusive", action="store_true", help="The last timestamp ends the interval")
    args = parser.parse_args()
    if args.action == "extract":
        extract(args.archive, args.destination)
    elif args.action == "inventory":
        inventory(args.source, args.out)
    else:
        if args.window_seconds is not None and args.window_seconds <= 0:
            parser.error("--window-seconds must be positive")
        convert(args)


if __name__ == "__main__":
    main()
