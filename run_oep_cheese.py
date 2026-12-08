"""Run the reviewed CHEESE-inspired webcam cohort with the research profile."""
import argparse
import csv
from pathlib import Path
import subprocess

from aegis_id import Config, device_for, execute, group_split, load_manifest, real_data

PRIOR_TEST_SUBJECTS = {"subject1", "subject20", "subject21", "subject23", "subject24"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "cache-dir", "out-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--features-only", action="store_true")
    args = parser.parse_args()
    cfg = Config.profile("research", MODE="real", DEVICE="cuda", BACKBONE="i3d",
                         ABLATIONS=False, RESUME=True, DATA_DIR=args.data_dir,
                         CACHE_DIR=args.cache_dir, OUT_DIR=args.out_dir)
    if args.data_dir.name != "msu-oep-cheese-inspired":
        raise ValueError("Use the separately finalized CHEESE-inspired dataset")
    if args.cache_dir.name != "msu-oep-cheese-inspired" or args.out_dir.name != "msu-oep-cheese-inspired":
        raise ValueError("Use dedicated CHEESE-inspired feature and results directories")
    if (args.data_dir / "os_events.csv").exists():
        raise ValueError("This webcam dataset requires OS masking")
    sessions = load_manifest(args.data_dir)
    if any(s.subject in PRIOR_TEST_SUBJECTS or not s.session.startswith("cheese-") for s in sessions):
        raise ValueError("Manifest contains a quarantined subject or a different dataset")
    for seed in cfg.SEEDS:
        expected = group_split(sessions, seed)
        assignment = {sessions[i].session: name for name, ids in expected.items() for i in ids}
        with (args.data_dir / f"split-seed-{seed}.csv").open(newline="") as file:
            actual = {r["session_id"]: r["split"] for r in csv.DictReader(file)}
        if actual != assignment:
            raise ValueError(f"Remote split differs from the reviewed split for seed {seed}")
    for session in sessions:
        probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a",
                                         "-show_entries", "stream=index", "-of", "csv=p=0",
                                         str(session.video)])
        if probe.strip():
            raise ValueError("This webcam dataset requires audio masking")
    if args.features_only:
        features = real_data(cfg, device_for(cfg), sessions)
        if any(entry["available"][..., 3:5].any().item() for entry in features):
            raise ValueError("Unexpected observed audio or OS input")
        print(f"Cached {len(features)} CHEESE-inspired I3D feature files", flush=True)
    else:
        execute(cfg)


if __name__ == "__main__":
    main()
