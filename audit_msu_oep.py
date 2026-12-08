"""Inventory the official MSU-OEP archive locally without extracting recordings."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import PurePosixPath
import re
import struct
import tarfile


def avi_info(header):
    """Read container metadata from the AVI header when present."""
    main = header.find(b"avih")
    stream = header.find(b"strh")
    if main < 0 or stream < 0 or len(header) < max(main + 48, stream + 16):
        return {}
    period, _, _, _, frames, _, _, _, width, height = struct.unpack_from(
        "<10I", header, main + 8
    )
    return {
        "size": [width, height],
        "fps": round(1_000_000 / period, 4) if period else None,
        "frames": frames,
        "duration_s": frames * period / 1_000_000 if period and frames else None,
        "handler": header[stream + 12:stream + 16].decode("ascii", errors="replace"),
    }


def read_annotations(data):
    """Summarize raw intervals and assess two candidate time encodings."""
    rows = []
    invalid_lines = []
    for number, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if (len(fields) != 3 or not all(field.isdecimal() for field in fields)):
            invalid_lines.append(number)
            continue
        start, end, kind = map(int, fields)
        rows.append((start, end, kind))

    return {
        "rows": len(rows),
        "invalid_lines": invalid_lines,
        "event_types": dict(Counter(kind for _, _, kind in rows)),
        "non_increasing_intervals": sum(start >= end for start, end, _ in rows),
        "max_end_raw": max((end for _, end, _ in rows), default=None),
        "mmss_compatible": all(
            start % 100 < 60 and end % 100 < 60 for start, end, _ in rows
        ),
    }


def audit(path):
    subjects = defaultdict(lambda: {"roles": Counter(), "videos": {}})
    documents = []
    unexpected_files = Counter()
    with gzip.open(path, "rb") as compressed:
        with tarfile.open(fileobj=compressed, mode="r|", encoding="utf-8") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                parts = PurePosixPath(member.name).parts
                if len(parts) == 2 and parts[0] == "OEP database":
                    documents.append(parts[-1])
                    continue
                if len(parts) != 3 or parts[0] != "OEP database" or not re.fullmatch(
                    r"subject[0-9]+", parts[1]
                ):
                    unexpected_files[PurePosixPath(member.name).suffix.lower()] += 1
                    continue
                subject = subjects[parts[1]]
                filename = parts[2].lower()
                if filename == "gt.txt":
                    role = "annotations"
                    subject[role] = read_annotations(archive.extractfile(member).read())
                elif filename.endswith(("1.avi", "2.avi")):
                    role = "webcam" if filename.endswith("1.avi") else "wearcam"
                    subject["videos"][role] = avi_info(archive.extractfile(member).read(65536))
                elif filename.endswith(".wav"):
                    role = "audio"
                else:
                    role = f"other:{PurePosixPath(filename).suffix}"
                subject["roles"][role] += 1
        # Read the gzip trailer so a truncated or corrupt download fails.
        while compressed.read(1024 * 1024):
            pass

    for subject in subjects.values():
        summary = subject.get("annotations", {})
        last = summary.get("max_end_raw")
        duration = subject["videos"].get("webcam", {}).get("duration_s")
        if last is not None and duration is not None:
            summary["raw_seconds_fit_webcam"] = last <= duration
            if summary["mmss_compatible"]:
                summary["mmss_fit_webcam"] = (last // 100 * 60 + last % 100) <= duration

    return {
        "documents": sorted(documents),
        "unexpected_file_extensions": unexpected_files,
        "subjects": dict(subjects),
        "subjects_with_incidents": sum(
            subject.get("annotations", {}).get("rows", 0) > 0
            for subject in subjects.values()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
