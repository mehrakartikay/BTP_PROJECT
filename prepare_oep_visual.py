"""Review MSU-OEP candidates and prepare approved webcam-only experiments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
from html import escape
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

from prepare_msu_oep import EVENTS, annotation_rows, recordings, seconds, write_csv

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".oep-local"
WINDOW = 120


@dataclass(frozen=True)
class Window:
    id: str
    subject: str
    webcam: Path
    wearcam: Path
    start: int
    end: int
    incidents: tuple


def screen():
    inventory = json.loads((LOCAL / "inventory.json").read_text())
    durations = {row["subject_id"]: row["webcam"]["duration_s"] for row in inventory["subjects"]}
    positive, candidates, excluded = [], [], []
    for subject, paths in recordings(LOCAL / "extracted/OEP database"):
        incidents = [(seconds(a, "mmss"), seconds(b, "mmss"), int(k))
                     for a, b, k in annotation_rows(paths["annotations"])]
        if any(k not in {*EVENTS, 6} or not 0 <= a < b <= durations[subject] for a, b, k in incidents):
            raise ValueError(f"Unrecognized or out-of-bounds annotation for {subject}")
        for index in range(int(durations[subject] // WINDOW)):
            start = WINDOW * index
            end = start + WINDOW
            overlaps = [(max(a, start) - start, min(b, end) - start, k)
                        for a, b, k in incidents if a < end and start < b]
            possible = [(a, b, k) for a, b, k in incidents if a < end and start < b + 1]
            window = Window(f"oep-{subject[7:]}-{index:04d}", subject, paths["webcam"],
                            paths["wearcam"], start, end, tuple(overlaps))
            if any(k == 6 for _, _, k in possible):
                excluded.append(window)
            elif overlaps:
                positive.append(window)
            elif not possible:
                candidates.append(window)
    return positive, candidates, excluded


def render(window, destination):
    """Encode the original webcam timeline with a consistent silent MP4 recipe."""
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        clip = Path(temporary) / "video.mp4"
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error",
            "-ss", str(window.start), "-i", str(window.webcam),
            "-t", str(window.end - window.start), "-map", "0:v:0", "-an",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart", str(clip),
        ], check=True)
        probe = subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration",
            "-of", "json", str(clip),
        ])
        streams = json.loads(probe)["streams"]
        if (len(streams) != 1 or streams[0]["codec_type"] != "video"
                or abs(float(streams[0]["duration"]) - (window.end - window.start)) > 0.05):
            raise ValueError(f"Unexpected output duration or streams for {window.id}")
        clip.replace(destination)


def timecode(seconds):
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def report(target):
    positive, candidates, excluded = screen()
    previews = target.parent / "review-clips"
    previews.mkdir(parents=True, exist_ok=True)
    cards = []
    ids = []
    for row in candidates:
        ids.append(row.id)
        webcam = escape(os.path.relpath(row.webcam, target.parent))
        wearcam_command = escape(shlex.join([
            "ffplay", "-ss", str(row.start), "-t", str(WINDOW), "-autoexit", str(row.wearcam)
        ]))
        cards.append(f"""
<article data-id="{row.id}">
<h2>{row.subject} · {timecode(row.start)}–{timecode(row.end)}</h2>
<p><code>{row.id}</code> · <a href="{row.webcam.as_uri()}">Original webcam AVI</a></p>
<p class="path">{webcam}</p>
<video controls preload="none" width="480" src="review-clips/{row.id}.mp4"></video>
<details><summary>Review the wearable camera locally</summary>
<p><code>{wearcam_command}</code></p></details>
<label>Decision <select class="decision">
<option value="">Pending</option><option value="clean">Approve as clean</option>
<option value="reject">Reject</option><option value="uncertain">Uncertain</option>
</select></label>
<label>Review notes <input class="notes" placeholder="Optional notes"></label>
</article>""")
    template = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MSU-OEP clean-window review</title>
<style>
body{font:16px/1.55 system-ui,sans-serif;margin:2rem auto;padding:0 1rem;max-width:970px;background:#f5f7fa;color:#182238}
article{background:white;padding:1rem 1.4rem;margin:1rem 0;border:1px solid #d5deea;border-radius:8px}
video{display:block;max-width:100%;background:#162232}button,select,input{font:inherit;padding:.35rem .5rem;margin:.35rem}
.path,code{overflow-wrap:anywhere}details{margin:.65rem 0}
</style>
<h1>MSU-OEP clean-window review</h1>
<p>Watch each complete window. Approve only when the available visual evidence is sufficient to judge it clean. Check the wearable view where needed. Mark uncertain if the view is incomplete, behavior is ambiguous, or audio or screen evidence would be needed.</p>
<p>The review MP4 starts at the listed timestamp and contains webcam video only. Decisions stay in this browser where local storage is available. Export the CSV to save and hand off your decisions.</p>
<p id="progress" aria-live="polite"></p><button id="export">Export decisions CSV</button>
__CARDS__
<script>
const cards = [...document.querySelectorAll("article")];
const key = "msu-oep-webcam-review-v1";
let saved = {};
try { saved = JSON.parse(localStorage.getItem(key) || "{}"); } catch {}
function decisions() {
  return Object.fromEntries(cards.map(card => [card.dataset.id, {
    decision: card.querySelector(".decision").value,
    notes: card.querySelector(".notes").value
  }]));
}
function update() {
  const values = decisions();
  try { localStorage.setItem(key, JSON.stringify(values)); } catch {}
  const reviewed = Object.values(values).filter(row => row.decision).length;
  const clean = Object.values(values).filter(row => row.decision === "clean").length;
  document.querySelector("#progress").textContent =
    reviewed + "/" + cards.length + " reviewed · " + clean + " approved clean";
}
for (const card of cards) {
  if (saved[card.dataset.id]) {
    card.querySelector(".decision").value = saved[card.dataset.id].decision;
    card.querySelector(".notes").value = saved[card.dataset.id].notes;
  }
  card.addEventListener("input", update);
}
document.querySelector("#export").onclick = () => {
  const quote = value => '"' + value.replaceAll('"','""') + '"';
  const rows = Object.entries(decisions()).map(([id, row]) =>
    [id, row.decision, row.notes].map(quote).join(","));
  const url = URL.createObjectURL(new Blob(
    [["session_id,decision,notes", ...rows].join("\\r\\n") + "\\r\\n"],
    {type:"text/csv"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "msu-oep-review-decisions.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
update();
</script>"""
    target.write_text(template.replace("__CARDS__", "".join(cards)), encoding="utf-8")
    print(f"Screen: {len(positive)} positive candidates, {len(candidates)} review windows, "
          f"{len(excluded)} code-6 exclusions. Review: {target}", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda row: render(row, previews / f"{row.id}.mp4"), candidates))
    print(f"Rendered {len(ids)} local review clips.")


def read_decisions(decision_file, allowed, decisions):
    with decision_file.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            key, value = row["session_id"], row["decision"]
            if key not in allowed or key in decisions or value not in {"", "clean", "reject", "uncertain"}:
                raise ValueError("Unknown, duplicate or invalid review decision")
            decisions[key] = (value, row.get("notes", ""))


def build(decision_file, output, annotation_only=False):
    from aegis_id import Config, Session, event_rows, group_split, load_manifest

    positive, candidates, _ = screen()
    allowed = {row.id for row in candidates}
    decisions = {}
    if not annotation_only:
        read_decisions(decision_file, allowed, decisions)
    negative = (candidates if annotation_only else
                [row for row in candidates if decisions.get(row.id, ("", ""))[0] == "clean"])
    selection = [(row, 1) for row in positive] + [(row, 0) for row in negative]
    sessions = [Session(row.id, row.subject, label) for row, label in selection]
    cfg = Config.profile("research")
    splits = {seed: group_split(sessions, seed) for seed in cfg.SEEDS}
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        videos = stage / "videos"
        videos.mkdir(parents=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda item: render(item[0], videos / f"{item[0].id}.mp4"), selection))
        write_csv(stage / "labels.csv", ("session_id", "subject_id", "label"),
                  ((row.id, row.subject, label) for row, label in selection))
        write_csv(stage / "frame_labels.csv", ("session_id", "start_s", "end_s"),
                  ((row.id, start, end) for row, label in selection for start, end, _ in row.incidents))
        for seed, partitions in splits.items():
            write_csv(stage / f"split-seed-{seed}.csv", ("split", "session_id", "subject_id", "label"),
                      ((split, sessions[i].session, sessions[i].subject, sessions[i].label)
                       for split, indices in partitions.items() for i in indices))
        (stage / "provenance.json").write_text(json.dumps([
            {"session_id": row.id, "subject_id": row.subject, "source_start_s": row.start,
             "source_end_s": row.end, "incidents": row.incidents,
             "label_basis": ("documented incident" if label else
                             "unannotated exploratory negative" if annotation_only else "manual clean review"),
             "review": decisions.get(row.id)} for row, label in selection
        ], indent=2) + "\n", encoding="utf-8")
        confirmed = load_manifest(stage)
        event_rows(stage, confirmed, diagnostics=True)
        seen = set()
        for session in confirmed:
            with session.video.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest in seen:
                raise ValueError("Duplicate MP4 contents")
            seen.add(digest)
        stage.rename(output)
    status = "annotation-only exploratory" if annotation_only else "manually reviewed"
    print(f"Final {status} dataset: {len(positive)} positive, {len(negative)} negative. {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    review = modes.add_parser("review")
    review.add_argument("--out", type=Path, default=LOCAL / "review.html")
    finalize = modes.add_parser("finalize")
    finalize.add_argument("decisions", type=Path)
    finalize.add_argument("output", type=Path)
    exploratory = modes.add_parser("exploratory")
    exploratory.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "review":
        report(args.out)
    elif args.mode == "exploratory":
        build(None, args.output, annotation_only=True)
    else:
        build(args.decisions, args.output)


if __name__ == "__main__":
    main()
