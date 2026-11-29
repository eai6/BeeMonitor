"""The 2024 paper archive on Hugging Face (memory/85).

The pure parts of ``manage.py export_hf_release``: which rows and clips go in,
how they are anonymised, where each file goes in the dataset, and the scan that
refuses to publish a name that should not be there. No Django, S3 or Hub here,
so the tests can run it on the paper's CSVs.
"""

from __future__ import annotations

import csv
import json
import re
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The two sites of the paper, as the paper names them. Every other site
# (Location1, Location2) is left out of the archive.
SITES = {"mendels": "Site 1", "natalies": "Site 2",
         # nesting.csv spells them as people's names
         "Mendels": "Site 1", "Natalie": "Site 2"}
TITLE_PREFIX = {"mendels": "site_1", "natalies": "site_2"}

# Never published, whatever the table: platform ids, device names, coordinates,
# and error text (which can quote keys and hosts).
DROP = {"run_id", "video_id", "device_id", "device_name", "location", "time_source",
        "filename_time", "failure_detail", "next_step", "error", ""}
REVIEWER_COLUMNS = ("reviewed_by",)
TITLE_COLUMNS = ("video_title", "exit_clip", "entry_clip")
SITE_COLUMNS = ("site_name", "site")
TABLES = ("trips", "review_events", "review_trips", "review_clips", "nesting")

# Strings that must not appear anywhere in what is uploaded (case-insensitive),
# on top of the reviewers' usernames.
FORBIDDEN = ("mendel", "natalie", "location1", "location2")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def fields_of(rows: list[dict]) -> list[str]:
    seen: "OrderedDict[str, None]" = OrderedDict()
    for r in rows:
        for k in r:
            seen.setdefault(k, None)
    return list(seen)


def site_of(row: dict) -> str | None:
    """The row's site as it is in the data, or None for a table with no site."""
    for col in SITE_COLUMNS:
        if col in row:
            return row[col]
    return None


def in_archive(row: dict) -> bool:
    """Rows of the two sites only; a table with no site column keeps every row."""
    site = site_of(row)
    return site is None or site in SITES


class Anonymiser:
    """Reviewers become reviewer_1..n in order of first appearance; sites
    become Site 1 / Site 2 and clip titles start site_1_ / site_2_."""

    def __init__(self):
        self.reviewers: "OrderedDict[str, str]" = OrderedDict()

    def reviewer(self, value: str) -> str:
        out = []
        for name in filter(None, (v.strip() for v in (value or "").split(";"))):
            if name not in self.reviewers:
                self.reviewers[name] = f"reviewer_{len(self.reviewers) + 1}"
            out.append(self.reviewers[name])
        return ";".join(out)

    @staticmethod
    def title(value: str) -> str:
        for old, new in TITLE_PREFIX.items():
            if value.startswith(old + "_"):
                return new + value[len(old):]
        return value

    def row(self, row: dict) -> dict:
        out = {}
        for k, v in row.items():
            if k is None or k in DROP:
                continue
            if k in REVIEWER_COLUMNS:
                v = self.reviewer(v)
            elif k in SITE_COLUMNS:
                v = SITES.get(v, v)
            elif k in TITLE_COLUMNS:
                v = self.title(v)
            out[k] = v
        return out


def rename_sites(obj):
    """Sites and clip titles renamed anywhere in a JSON-like value, keys too:
    a training job's record keys its held-out days by site (``mendels``)."""
    if isinstance(obj, dict):
        return {rename_sites(k): rename_sites(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rename_sites(v) for v in obj]
    if isinstance(obj, str):
        return SITES.get(obj) or Anonymiser.title(obj)
    return obj


def site_folder(site: str) -> str:
    """``Site 1`` -> ``site_1``."""
    return site.lower().replace(" ", "_")


def clip_path(site: str, date: str, title: str, storage_key: str = "") -> str:
    """Where a clip goes in the dataset, from its published (renamed) fields."""
    ext = Path(storage_key).suffix.lower() or ".mp4"
    return f"videos/{site_folder(site)}/{date}/{title}{ext}"


def build_tables(data: Path, out: Path, anon: Anonymiser) -> dict[str, int]:
    """Write the anonymised tables of the two sites to ``out/tables``."""
    counts = {}
    for name in TABLES:
        src = data / f"{name}.csv"
        if not src.exists():
            continue
        rows = [anon.row(r) for r in read_csv(src) if in_archive(r)]
        write_csv(out / "tables" / f"{name}.csv", rows, fields_of(rows))
        counts[name] = len(rows)
    return counts


def build_metadata(files: list[dict], cv_titles: set[str], videos: dict[str, dict],
                   anon: Anonymiser) -> tuple[list[dict], list[dict], dict[str, int]]:
    """One row per clip of the two sites.

    ``videos`` maps a video_id to ``{storage_key, file_size_bytes}``
    (from the database). Returns (metadata rows, the private plan of what to
    copy: ``{path, key, size}``, why clips were left out).
    """
    rows, plan, skipped = [], [], {}
    seen = set()
    for raw in files:
        if not in_archive(raw):
            continue
        v = videos.get(str(raw.get("video_id", "")))
        why = None
        if v is None or not v.get("storage_key"):
            why = "not in the database, or no stored file"
        elif "://" in v["storage_key"]:
            # A clip linked from someone's own bucket (s3://their-bucket/key,
            # apps/videos/frames.py). A clip *copied in* from a connected
            # source also has a source_id, but its key is in our bucket.
            why = "kept in someone else's bucket"
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        row = anon.row(raw)
        path = clip_path(row["site_name"], row["date"], row["video_title"], v["storage_key"])
        if path in seen:
            raise ValueError(f"two clips would both be {path}")
        seen.add(path)
        rows.append({"file_name": path, **row,
                     "in_cv_evaluation": str(raw["video_title"] in cv_titles).lower()})
        plan.append({"path": path, "key": v["storage_key"],
                     "size": int(v.get("file_size_bytes") or 0)})
    return rows, plan, skipped


def site_day_groups(plan: list[dict]) -> "OrderedDict[str, list[dict]]":
    """The clips to copy, grouped by ``videos/<site>/<date>``: one commit each."""
    groups: "OrderedDict[str, list[dict]]" = OrderedDict()
    for c in sorted(plan, key=lambda c: c["path"]):
        groups.setdefault(str(Path(c["path"]).parent), []).append(c)
    return groups


def forbidden_terms(reviewers) -> list[str]:
    return [t.lower() for t in (*FORBIDDEN, *reviewers) if t]


def scan_text(text: str, terms: list[str]) -> list[str]:
    """The forbidden terms (and any email address) found in ``text``."""
    low = text.lower()
    hits = [t for t in terms if t in low]
    hits += sorted(set(EMAIL.findall(text)))
    return hits


def scan_folder(root: Path, terms: list[str]) -> dict[str, list[str]]:
    """Every data file and every path under ``root`` that names someone.

    The READMEs are not scanned: they are our own text, and they link the
    repositories by their owner's name (eai6/...), which is also a reviewer's.
    """
    found = {}
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        hits = scan_text(rel, terms)
        if p.is_file() and p.suffix in {".csv", ".json", ".yaml", ".txt"}:
            hits += scan_text(p.read_text(errors="replace"), terms)
        if hits:
            found[rel] = sorted(set(hits))
    return found


def notebook_text(raw: bytes | str) -> str:
    """A notebook's code, text and printed output, for the name scan. Images
    (base64) are left out: they can't name anyone, and their letters can
    spell a short username by chance."""
    parts = []
    for cell in json.loads(raw).get("cells", []):
        parts.append("".join(cell.get("source", "")))
        for out in cell.get("outputs", []):
            parts.append("".join(out.get("text", "")))
            for kind, value in out.get("data", {}).items():
                if kind.startswith("text/") or kind.endswith("json"):
                    parts.append("".join(value) if isinstance(value, list) else json.dumps(value))
    return "\n".join(parts)


def render(template: str, **values) -> str:
    for k, v in values.items():
        template = template.replace("{{" + k + "}}", str(v))
    return template


def yolo_split(filenames: list[str], val_percent: int) -> set[str]:
    """The validation frames, as the platform's trainer picks them
    (sagemaker_backend/train.py:_build_dataset): sort by file name, the last
    ``val_percent`` per cent are validation."""
    names = sorted(filenames)
    if len(names) < 5:
        return set(names)
    pct = min(90, max(1, int(val_percent)))
    n_val = max(1, len(names) * pct // 100)
    return set(names[len(names) - n_val:])
