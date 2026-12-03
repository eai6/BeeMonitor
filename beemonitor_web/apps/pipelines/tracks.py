"""One row per track: when it was seen, and what it was.

The tracking table is one row per track per frame, and the worker's species /
marker vote rides in ``summary_stats.identification.by_track``. Neither is the
table people actually analyse: "track 12 was an Osmia lignaria, marker 4, here
from 00:12 to 00:31". This builds that for the job page, its download and the
batch download — so species and marker IDs are in the data without a separate
per-crop votes file.

The same identity columns are joined onto tracking, events and interaction
rows, keyed by their track id. Every CSV people download is built here or in
``primitives.export_rows`` (memory/60): times, not frames, and the worker's
internal column names translated.
"""

from __future__ import annotations

# The track's species and marker, as the models called them (memory/60): no
# confidence floor, no "unidentified" — the confidence is a column, and the
# reader filters on it.
IDENTITY_FIELDS = ["species", "species_confidence", "species_votes",
                   "species_vote_share", "group", "group_share", "counted",
                   "marker_id", "marker_votes", "marker_vote_share"]
TRACK_FIELDS = (["track_id", "chunk", "start_time", "end_time", "start_clip_sec",
                 "end_clip_sec", "duration_sec"] + IDENTITY_FIELDS)

# The Tracking CSV people download: the worker's per-frame table with times
# added and its internal columns translated (memory/60).
TRACKING_FIELDS = (["frame", "timestamp", "clip_sec", "track_id", "chunk", "detected",
                    "x1", "y1", "x2", "y2", "cx", "cy", "confidence"] + IDENTITY_FIELDS
                   + ["marker_method", "marker_confidence"])
DETECTION_FIELDS = ["frame", "timestamp", "clip_sec", "x1", "y1", "x2", "y2",
                    "cx", "cy", "confidence", "class"]

_ID_KEYS = ("track_id", "track", "tid", "object_id")
_FRAME_KEYS = ("frame_number", "frame", "frame_num", "frame_idx")


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _key(value):
    """A track id as the string by_track is keyed by ("12", not "12.0")."""
    n = _number(value)
    if n is None:
        return str(value) if value not in (None, "") else None
    return str(int(n)) if n == int(n) else str(n)


def _first(row, keys):
    for k in keys:
        if row.get(k) not in (None, ""):
            return row[k]
    return None


def by_track_of(result):
    """``{track_id: vote}`` from a job result (dict or JobResult)."""
    stats = (result.get("summary_stats") if isinstance(result, dict)
             else getattr(result, "summary_stats", None)) or {}
    return (stats.get("identification") or {}).get("by_track") or {}


def with_groups(by_track, run):
    """``by_track`` with each track's insect group from the run's Identify
    Species node (memory/65): ``group``, ``group_share`` and ``counted``."""
    from .regroup import group_step

    if run is None:
        return by_track
    _i, step = group_step(run)
    if step is None:
        return by_track
    groups = ((run.context or {}).get(step["id"]) or {}).get("track_groups") or {}
    out = {k: dict(v) for k, v in (by_track or {}).items()}
    for tid, g in groups.items():
        out.setdefault(str(tid), {}).update(
            group=g.get("group"), group_share=g.get("share"), counted=g.get("counted"))
    return out


def identity(vote):
    """Identity columns for one track's vote."""
    vote = vote or {}
    out = dict.fromkeys(IDENTITY_FIELDS, "")
    taxon, conf = vote.get("taxon"), _number(vote.get("taxon_confidence"))
    if taxon:
        out.update(species=taxon,
                   species_confidence=round(conf, 4) if conf is not None else "",
                   species_votes=vote.get("taxon_votes", ""),
                   species_vote_share=vote.get("taxon_vote_share", ""))
    if vote.get("group"):
        out.update(group=vote["group"], group_share=vote.get("group_share", ""),
                   counted="yes" if vote.get("counted", True) else "no")
    if vote.get("marker") not in (None, ""):
        out.update(marker_id=vote["marker"], marker_votes=vote.get("marker_votes", ""),
                   marker_vote_share=vote.get("marker_vote_share", ""))
    return out


def _detected(row):
    """Whether a tracking row was a detection. A CSV from before the column
    existed says nothing, and every row counts (memory/60)."""
    value = row.get("detected")
    if value in (None, ""):
        return True
    n = _number(value)
    return bool(n) if n is not None else True


def _sec(frame, fps):
    return round(float(frame) / float(fps), 3) if fps and frame is not None else ""


def chunk_of(row, tid):
    """Which piece of the clip (from 1) a track came from (memory/90): a long
    clip is tracked in chunks. The row's own ``chunk`` when it has one; for a
    clip merged before that column, its old id (chunk i's track n was
    i × 1,000,000 + n); else 1, a clip tracked in one piece."""
    own = row.get("chunk") if row else None
    if own not in (None, ""):
        return int(_number(own) or 1)
    n = _number(tid)
    if n is not None and n >= 1_000_000:
        return int(n // 1_000_000) + 1
    return 1


def tracking_export(rows, by_track, fps, start=None):
    """The worker's tracking rows as the Tracking CSV columns."""
    from apps.videos import timing

    out = []
    for row in rows or []:
        frame = _number(_first(row, _FRAME_KEYS))
        sec = _sec(frame, fps)
        tid = _key(_first(row, _ID_KEYS))
        det = row.get("detected")
        line = {
            "frame": int(frame) if frame is not None else "",
            "timestamp": timing.timestamp_at(start, sec) if start and sec != "" else "",
            "clip_sec": sec,
            "track_id": int(_number(tid)) if tid and _number(tid) is not None else tid,
            "chunk": chunk_of(row, tid) if tid else "",
            "detected": "" if det in (None, "") else int(_number(det) or 0),
            **{k: row.get(k, "") for k in ("x1", "y1", "x2", "y2", "cx", "cy")},
            # A predicted row repeats its last detection's confidence in older
            # files; it was not this frame's, so it is not reported as one.
            "confidence": row.get("confidence", "") if _detected(row) else "",
        }
        line.update(identity(by_track.get(tid) if tid else None))
        line["marker_method"] = row.get("bee_id_method", "") or ""
        line["marker_confidence"] = row.get("bee_id_confidence", "") if line["marker_id"] != "" else ""
        out.append(line)
    return out


def detections_export(rows, fps, start=None):
    """The worker's raw detections as the Detections CSV columns."""
    from apps.videos import timing

    out = []
    for row in rows or []:
        frame = _number(_first(row, _FRAME_KEYS))
        sec = _sec(frame, fps)
        out.append({
            "frame": int(frame) if frame is not None else "",
            "timestamp": timing.timestamp_at(start, sec) if start and sec != "" else "",
            "clip_sec": sec,
            **{k: row.get(k, "") for k in ("x1", "y1", "x2", "y2", "cx", "cy", "confidence")},
            "class": row.get("taxon", "") or row.get("class", ""),
        })
    return out


def track_rows(tracking_rows, by_track=None, fps=None, start=None):
    """One row per track: when it was first and last DETECTED, and what it was."""
    from apps.videos import timing

    by_track = by_track or {}
    spans, chunks = {}, {}
    for row in tracking_rows or []:
        tid = _key(_first(row, _ID_KEYS))
        frame = _number(_first(row, _FRAME_KEYS))
        if tid is None or frame is None:
            continue
        chunks.setdefault(tid, chunk_of(row, tid))
        s = spans.setdefault(tid, None)
        if not _detected(row):
            continue          # a lost insect's predicted position is not when it was seen
        if s is None:
            spans[tid] = s = {"first": frame, "last": frame}
        s["first"], s["last"] = min(s["first"], frame), max(s["last"], frame)
    # A track that voted but left no tracking rows still belongs in the table.
    for tid in by_track:
        spans.setdefault(str(tid), None)

    def order(t):
        n = _number(t)
        return (n is None, n if n is not None else 0, str(t))

    rows = []
    for tid in sorted(spans, key=order):
        s = spans[tid]
        row = dict.fromkeys(TRACK_FIELDS, "")
        n = _number(tid)
        row["track_id"] = int(n) if n is not None and n == int(n) else tid
        row["chunk"] = chunks.get(tid) or chunk_of(None, tid)
        if s and fps:
            first, last = _sec(s["first"], fps), _sec(s["last"], fps)
            row.update(start_clip_sec=first, end_clip_sec=last,
                       duration_sec=round(last - first, 3),
                       start_time=timing.timestamp_at(start, first) if start else "",
                       end_time=timing.timestamp_at(start, last) if start else "")
        row.update(identity(by_track.get(tid)))
        rows.append(row)
    return rows


def batch_track_rows(sources, read_csv, provenance):
    """Every clip's tracks, with where they came from.

    ``sources`` are ``aggregate.collect_sources`` dicts; ``read_csv`` reads a
    processed-bucket CSV to dict rows; ``provenance`` gives a clip's columns.
    """
    from apps.videos import timing

    out = []
    for src in sources:
        result = src.get("result") or {}
        path = result.get("tracking_csv_path")
        by_track = by_track_of(result)
        if not path and not by_track:
            continue
        start = timing.clip_start(src["video"]) if src.get("video") else None
        rows = track_rows(read_csv(path) if path else [], by_track, src.get("fps"), start)
        prov = provenance(src)
        for row in rows:
            out.append({**prov, **row})
    return out


def primitive_with_identity(kind, rows, by_track, fps=None, start=None, reviews=None,
                            added=None):
    """Saved events / interactions rows as their CSV columns, with the insect's
    species and marker — and, when two insects met, the other one's
    (``with_species``, ``with_marker_id``). A reference has no identity.

    ``reviews`` (``review.event_summaries``, or for interactions
    ``interaction_review.summaries``) fills a row's review columns;
    ``added`` (``review.added_rows``, or ``interaction_review.added_rows``)
    appends what reviewers said the system missed, as rows with review = added
    (memory/62 §3b, memory/88)."""
    from . import primitives
    from .review import event_key, review_columns

    saved = primitives.normalized(kind, rows)
    out = []
    for raw, row in zip(saved, primitives.export_rows(kind, rows, fps, start)):
        merged = dict(row)
        if kind == "events":
            merged.update(review_columns(reviews or {}, event_key(raw)))
        elif reviews:
            from .interaction_review import interaction_key
            from .interaction_review import review_columns as interaction_columns

            merged.update(interaction_columns(reviews, interaction_key(raw), row, fps))
        merged.update(identity(by_track.get(_key(row.get("track_id")))))
        if kind == "interactions":
            near = row.get("relation") == primitives.NEAR
            other = identity(by_track.get(_key(row.get("with")))) if near else {}
            merged.update(with_species=other.get("species", ""),
                          with_marker_id=other.get("marker_id", ""))
        out.append(merged)
    if kind == "events" and added:
        for a in added:
            row = {"frame": a["frame"], "track_id": a["track_id"], "action": a["action"],
                   "reference": a["reference"], "at_edge": None}
            if a["action"] == "stay" and a.get("end_frame") is not None and fps:
                row["end_frame"] = a["end_frame"]
                row["duration_sec"] = round((a["end_frame"] - a["frame"]) / float(fps), 3)
            exported = dict(primitives.export_rows("events", [row], fps, start)[0])
            exported.update(identity(by_track.get(_key(a["track_id"])) if a["track_id"] else None))
            exported.update(review="added", reviewed_by=a["user"], review_notes=a["note"])
            out.append(exported)
        out.sort(key=lambda r: (r.get("clip_sec") is None, r.get("clip_sec") or 0))
    if kind == "interactions" and added:
        # Interactions reviewers said the system missed (memory/88).
        for a in added:
            row = {"start_frame": a["start_frame"], "end_frame": a["end_frame"],
                   "track_id": a["track_id"], "with": a["with"], "relation": a["relation"],
                   "duration_sec": (round((a["end_frame"] - a["start_frame"] + 1) / float(fps), 3)
                                    if fps else "")}
            exported = dict(primitives.export_rows("interactions", [row], fps, start)[0])
            exported.update(identity(by_track.get(_key(a["track_id"])) if a["track_id"] else None))
            near = a["relation"] == primitives.NEAR
            other = identity(by_track.get(_key(a["with"]))) if near else {}
            exported.update(with_species=other.get("species", ""),
                            with_marker_id=other.get("marker_id", ""),
                            review="added", reviewed_by=a["user"], review_notes=a["note"],
                            true_start_clip_sec=exported.get("start_clip_sec", ""),
                            true_end_clip_sec=exported.get("end_clip_sec", ""))
            out.append(exported)
        out.sort(key=lambda r: (r.get("start_clip_sec") is None, r.get("start_clip_sec") or 0))
    return out
