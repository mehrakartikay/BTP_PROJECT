"""Build and review the separate CHEESE-inspired webcam dataset."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import shutil
import tempfile

from prepare_msu_oep import annotation_rows, recordings, seconds, write_csv
from prepare_oep_visual import LOCAL, ROOT, Window, render, timecode

REVIEW = LOCAL / "cheese-inspired-review"
OUTPUT = ROOT / "data/msu-oep-cheese-inspired"
PRIOR_SPLIT = ROOT / "data/msu-oep-exploratory/split-seed-0.csv"
CATEGORY = {2: "Another Person", 5: "Device"}


def candidates():
    inventory = json.loads((LOCAL / "inventory.json").read_text())
    durations = {r["subject_id"]: int(r["webcam"]["duration_s"]) for r in inventory["subjects"]}
    with PRIOR_SPLIT.open(newline="") as file:
        exposed = {r["subject_id"] for r in csv.DictReader(file) if r["split"] == "test"}
    if exposed != {"subject1", "subject20", "subject21", "subject23", "subject24"}:
        raise ValueError("The previously inspected seed-0 test subject list changed")

    pairs = []
    for subject, paths in recordings(LOCAL / "extracted/OEP database"):
        end = durations[subject]
        events = sorted((seconds(a, "mmss"), seconds(b, "mmss") + 1, int(k))
                        for a, b, k in annotation_rows(paths["annotations"]))
        blocks, last_end = [], -100
        for a, b, k in events:
            if blocks and a - last_end < 20:
                blocks[-1].append((a, b, k))
                last_end = max(last_end, b)
            else:
                blocks.append([(a, b, k)])
                last_end = b

        positive = []
        for block in blocks:
            start, stop = block[0][0] - 10, max(b for _, b, _ in block) + 10
            if 0 <= start < stop <= end and {k for _, _, k in block} <= CATEGORY.keys():
                positive.append((start, stop, block))

        forbidden = [(a - 2, b + 2) for a, b, _ in events] + [(a, b) for a, b, _ in positive]
        gaps, edge = [], 0
        for a, b in sorted(forbidden):
            if a > edge:
                gaps.append((edge, a))
            edge = max(edge, b)
        if edge < end:
            gaps.append((edge, end))

        for index, (start, stop, block) in enumerate(positive):
            length = stop - start
            options = []
            for i, (left, right) in enumerate(gaps):
                if right - left >= length:
                    location = min(max(start, left), right - length)
                    options.append((abs(location - start), location, i))
            if not options:
                continue
            _, location, index_gap = min(options)
            left, right = gaps.pop(index_gap)
            gaps.extend(((left, location), (location + length, right)))
            gaps.sort()
            stem = f"cheese-{subject[7:]}-{index:03d}"
            pair = (
                Window(stem + "-p", subject, paths["webcam"], paths["wearcam"], start, stop, tuple(block)),
                Window(stem + "-n", subject, paths["webcam"], paths["wearcam"], location, location + length, ()),
            )
            pairs.append(pair)
    return pairs, exposed


def stage_review():
    pairs, exposed = candidates()
    if len(pairs) != 49:
        raise ValueError(f"Expected the audited 49 pairs, got {len(pairs)}")
    videos = REVIEW / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    rows = []
    for positive, negative in pairs:
        excluded = positive.subject in exposed
        categories = ", ".join(sorted({CATEGORY[k] for _, _, k in positive.incidents}))
        parts = [f"<section><h2>{positive.subject} · {categories}</h2>"]
        if excluded:
            parts.append("<p>Previously inspected test subject. This pair is excluded from the next experiment.</p>")
        for clip, title in ((positive, "Positive visibility"), (negative, "Negative coverage")):
            options = (
                '<select aria-label="Review decision"><option value="">Pending</option>'
                '<option value="approve">Approve</option><option value="reject">Reject</option>'
                '<option value="uncertain">Uncertain</option></select>'
                if not excluded else ""
            )
            event_times = (
                "<p>Annotated source intervals: " +
                ", ".join(f"{timecode(a)}–{timecode(b)} ({CATEGORY[k]})"
                          for a, b, k in clip.incidents) + "</p>" if clip.incidents else ""
            )
            parts.append(f"""
<article data-id="{clip.id}">
<h3>{title} · {timecode(clip.start)}–{timecode(clip.end)}</h3>
<p><code>{escape(str(clip.webcam.relative_to(LOCAL)))}</code></p>
{event_times}
<video controls preload="none" width="420" src="videos/{clip.id}.mp4"></video>
{options}
</article>""")
        rows.append("".join(parts) + "</section>")
    (REVIEW / "review.html").write_text(HTML.replace("__ROWS__", "".join(rows)), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = [clip for pair in pairs for clip in pair if not (videos / f"{clip.id}.mp4").exists()]
        list(pool.map(lambda clip: render(clip, videos / f"{clip.id}.mp4"), pending))
    eligible = [p for p, _ in pairs if p.subject not in exposed]
    print(f"Staged {2*len(pairs)} candidate clips. {len(eligible)} pairs across "
          f"{len({x.subject for x in eligible})} subjects are eligible for review.")


def finalize(csv_path):
    from aegis_id import Config, Session, group_split, load_manifest

    pairs, exposed = candidates()
    eligible = [(p, n) for p, n in pairs if p.subject not in exposed]
    ids = {clip.id for pair in eligible for clip in pair}
    decisions = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        for r in csv.DictReader(file):
            key, vote = r["session_id"], r["decision"]
            if key not in ids or key in decisions or vote not in {"", "approve", "reject", "uncertain"}:
                raise ValueError("Review CSV contains a duplicate, quarantined, or invalid decision")
            decisions[key] = vote
    approved = [(p, n) for p, n in eligible
                if decisions.get(p.id) == decisions.get(n.id) == "approve"]
    selection = [(clip, label) for pair in approved for clip, label in zip(pair, (1, 0))]
    sessions = [Session(w.id, w.subject, label) for w, label in selection]
    splits = {seed: group_split(sessions, seed) for seed in Config.profile("research").SEEDS}
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as work:
        stage = Path(work) / "dataset"
        videos = stage / "videos"
        videos.mkdir(parents=True)
        hashes = set()
        for w, _ in selection:
            source = REVIEW / "videos" / f"{w.id}.mp4"
            with source.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if digest in hashes:
                raise ValueError("Duplicate output video bytes")
            hashes.add(digest)
            shutil.copy2(source, videos / source.name)
        write_csv(stage / "labels.csv", ("session_id", "subject_id", "label"),
                  ((w.id, w.subject, label) for w, label in selection))
        for seed, split in splits.items():
            write_csv(stage / f"split-seed-{seed}.csv", ("split", "session_id", "subject_id", "label"),
                      ((name, sessions[i].session, sessions[i].subject, sessions[i].label)
                       for name, indices in split.items() for i in indices))
            print(seed, {name: dict(Counter(sessions[i].label for i in ids))
                         for name, ids in split.items()}, flush=True)
        (stage / "provenance.json").write_text(json.dumps(
            {"protocol": "CHEESE-inspired MSU-OEP",
             "quarantined_prior_test_subjects": sorted(exposed),
             "windows": [{"session_id": w.id, "subject_id": w.subject, "label": label,
                          "start_s": w.start, "end_s": w.end, "source_incidents": w.incidents}
                         for w, label in selection]}, indent=2) + "\n", encoding="utf-8")
        load_manifest(stage)
        stage.rename(OUTPUT)
    print(f"Finalized {len(approved)} positive and {len(approved)} negative bags at {OUTPUT}")


HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CHEESE-inspired MSU-OEP review</title>
<style>
body{font:16px/1.5 system-ui;margin:2rem auto;padding:0 1rem;max-width:1040px;color:#172335}
section{border:1px solid #c7d3dd;padding:1rem;margin:1rem 0;background:#f6f8fa}
article{display:inline-block;width:48%;vertical-align:top}video{max-width:100%;display:block;margin:.4rem 0}code{overflow-wrap:anywhere}
select,button{font:inherit;padding:.35rem}
@media(max-width:760px){article{width:100%}}
</style>
<h1>CHEESE-inspired MSU-OEP review</h1>
<p>Review each pair in full. Approve the positive only when the annotated category is genuinely visible in the webcam and the remaining footage provides ordinary exam context. A head turn alone does not establish interaction. Approve the negative only when the webcam gives sufficient coverage throughout and no incident is visible. Mark incomplete or ambiguous evidence uncertain. A pair is accepted only when both clips are approved.</p>
<p>Decisions are stored locally in this browser where available. Export the CSV to save your decisions. Clips are silent. Prior test subjects are shown for provenance and cannot be approved.</p>
<p id="progress" aria-live="polite"></p><button id="export">Export review decisions</button>
__ROWS__
<script>
const key = "cheese-oep-visibility-v1";
const selects = [...document.querySelectorAll("article select")];
const id = select => select.closest("article").dataset.id;
let values = {};
try { values = JSON.parse(localStorage.getItem(key) || "{}"); } catch {}
function refresh() {
  const count = selects.filter(select => select.value).length;
  document.querySelector("#progress").textContent = count + "/" + selects.length + " eligible clips reviewed";
}
for (const select of selects) {
  select.value = values[id(select)] || "";
  select.addEventListener("change", () => {
    values[id(select)] = select.value;
    try { localStorage.setItem(key, JSON.stringify(values)); } catch {}
    refresh();
  });
}
document.querySelector("#export").onclick = () => {
  const csv = ["session_id,decision", ...selects.map(s => id(s) + "," + s.value)].join("\\r\\n") + "\\r\\n";
  const url = URL.createObjectURL(new Blob([csv], {type:"text/csv"}));
  const anchor = document.createElement("a");
  anchor.href = url; anchor.download = "msu-oep-cheese-decisions.csv";
  anchor.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
};
refresh();
</script>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="task", required=True)
    modes.add_parser("review")
    final = modes.add_parser("finalize")
    final.add_argument("decisions", type=Path)
    args = parser.parse_args()
    if args.task == "review":
        stage_review()
    else:
        finalize(args.decisions)


if __name__ == "__main__":
    main()
