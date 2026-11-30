"""
Block registry for the BeeMonitor visual pipeline builder (Phase 1).

Ported from the pan-APA Workshop builder and re-themed for ecological video/image
analysis. Each block declares its display metadata, its typed input/output *ports*
(the artifact type that flows on an edge), the backend that runs it, and the config
fields the UI renders.

The block schema is intentionally the same shape as the Workshop's ``BLOCK_REGISTRY``
so the editor UI + engine dispatch carry over unchanged. Two additions for BeeMonitor:

* a richer **artifact-type** vocabulary (Video / ROI / Detections / Tracks / Events /
  Observations / Table) alongside the scalar types, and
* a ``backend`` value of ``"gpu"`` for steps that run as async SageMaker ``analysis.Job``s
  (vs ``"local"`` steps that run inline in the request/advance cycle).

See ``memory/23_pipeline_builder_port_design.md`` for the design.
"""

import json as _json

from . import taxon_groups as _groups

# ── Artifact types (edge "port" types) ────────────────────────────────────────
# Ordered roughly by how data flows through an ecological pipeline. ``any`` matches
# every type; ``none`` means the port is absent (source/sink blocks).
ARTIFACT_TYPES = {
    "none":         "Nothing",
    "video":        "Video",
    "photo":        "Photo",
    "frames":       "Image set / frames",
    "roi":          "Region(s) of interest",
    "detections":   "Per-frame detections",
    "tracks":       "Tracks (trajectories)",
    "events":       "Events (foraging trips / interactions)",
    "trips":        "Trips",
    "observations": "Observations (taxa + counts)",
    "table":        "Table (rows for export / plot)",
    # scalar types carried over from the Workshop builder
    "text":         "Text",
    "image":        "Image",
    "data":         "Structured data",
    "any":          "Any",
}


def types_compatible(upstream_out, downstream_in):
    """Return True if an edge from ``upstream_out`` into ``downstream_in`` is legal.

    ``any`` on either side matches everything; otherwise the types must be equal.
    ``none`` only matches ``none``/``any`` (a source feeding a sink is nonsensical
    but harmless). This is the enforcement the Workshop builder lacked.
    """
    if upstream_out == "any" or downstream_in == "any":
        return True
    return upstream_out == downstream_in


def accepted_types(block_type):
    """Every artifact type a block's primary input will take.

    Most blocks accept exactly their ``input_type``. Analyzers declare an
    ``accepts`` list instead, because the same node reads either tracks (from the
    MOT module) or raw detections (straight from the Detector) — the branch the
    design doc calls for. ``input_type`` stays scalar so the editor's type chip
    (``t-<type>``) and port labels keep rendering one canonical type.
    """
    block = BLOCK_REGISTRY.get(block_type, {})
    return block.get("accepts") or [block.get("input_type", "none")]



# ── MOT tracker settings (memory/43) ─────────────────────────────────────────
# Each tracker's key settings, shown on the MOT node only while that tracker is
# selected. Names carry a prefix because two trackers can share a parameter
# name (BeeTrack's and OC-SORT's iou_threshold); executors.tracker_settings()
# strips it. ByteTrack and BoT-SORT share the "byte_" set. Defaults are each
# tracker's own; a value left at its default isn't sent, so it can't change a
# job's cache key.
TRACKER_SETTING_PREFIX = {
    "beetrack": ("beetrack_",),
    "bytetrack": ("byte_",),
    "botsort": ("byte_", "botsort_"),
    "ocsort": ("ocsort_",),
    "sfsort": ("sfsort_",),
}


def _tf(name, label, default, show, field_type="number", choices=None, worker_default=None,
        help=""):
    field = {"name": name, "label": label, "field_type": field_type, "required": False,
             "default": default, "choices": choices,
             "show_if": {"field": "tracker", "value": show}}
    if help:
        field["help"] = help
    if worker_default is not None:
        # The worker's own value when nothing is sent. Set where the builder's
        # default differs from it, so the builder's default is still sent.
        field["worker_default"] = worker_default
    return field


TRACKER_FIELDS = [
    # 2.0 / 1.0 rather than the library's 0.5 / 0.3 (tuned on bee hotels, where
    # a bee leaving the frame is gone). On a 10-minute pollen-assay clip with
    # ~6 bees in view, 0.5 / 0.3 split them into 304 tracks, median 1.8 s; most
    # replacement tracks began ~1.1 s after the last detection, 9 px from where
    # the old one ended — the same bee, missed for a second.
    #
    # One lost-track setting. BeeTrack had two that did the same job — keep a
    # lost track 2 s, then "revive" it from a dead pool for 1 s more under a
    # stricter radius. Replayed on four pollen-assay clips, keeping it 3 s with
    # no revive stage gave as few tracks or fewer on every clip (103-114 vs
    # 112-117), so the revive stage is off (executors.tracker_settings) and
    # the one setting covers the whole time.
    _tf("beetrack_max_age_seconds", "Keep a lost track (seconds)", 3.0, "beetrack",
        worker_default=0.5,
        help="How long the tracker keeps looking for a bee it has stopped seeing — "
             "behind something, out of focus, a missed detection. If the bee is "
             "seen again within this time it keeps its id; after it, it would get "
             "a new one."),
    # 0.2 s: on four pollen-assay clips it took tracks from 105-115 to 58-87,
    # most of the drop being sub-second flickers, with id swaps 0-1 per clip.
    # (It split real bees until tentative tracks were matched after confirmed
    # ones — bee_tracker.update.) The waiting frames are reported once the
    # track is confirmed, so a bee's first moments are not lost.
    _tf("beetrack_min_hits_seconds", "Confirm a track after (seconds)", 0.2, "beetrack",
        worker_default=0.0,
        help="How long something must keep being detected before it gets an id. "
             "Filters flickers of noise (a shadow detected for a frame or two). "
             "A real bee's frames from that wait are kept once it is confirmed. "
             "0 = a single detection is enough."),
    # Lost tracks jumping to another bee (memory/71). Off by default: as before.
    _tf("beetrack_lost_search", "Lost-track search", "frames", "beetrack", field_type="select",
        choices=[{"value": "frames", "label": "Grows each frame lost (as before)"},
                 {"value": "speed", "label": "Follows its speed (a bee that stopped stays put)"}],
        help="How far a lost track may reach for a detection. Growing each frame lets a bee "
             "that went into a tube take another bee a few tubes away; following its speed "
             "keeps a stopped bee's reach small and a fast one's wide, and looks for a fast "
             "one ahead of it, not behind."),
    _tf("beetrack_stay_in_reference", "A track lost at a tube stays at that tube", "off",
        "beetrack", field_type="select",
        choices=[{"value": "off", "label": "Off"},
                 {"value": "on", "label": "On: found again only at that tube"}],
        help="A bee that went into a tube comes back out of the same one: a detection at "
             "another tube, or nearer another tube, is a new bee, not the lost track."),
    _tf("beetrack_match_distance_multiplier", "Max jump (bee widths)", 8.0, "beetrack",
        help="The farthest a track may reach for a detection, in bee widths."),
    # Which saved detections the tracker uses (memory/86). The detection node's
    # confidence decides what the GPU saves; this one decides what is tracked,
    # and changing it re-tracks on the web from detections.csv, no GPU. Web
    # only: never sent to the worker (executors._pipeline_tracker_settings).
    _tf("beetrack_min_confidence", "Track detections from confidence", 0.0, "beetrack",
        help="Only detections at or above this confidence are tracked; the rest stay "
             "saved, so it can be changed later without a new GPU run. It can't go "
             "below the detection node's confidence, since nothing lower was saved: "
             "set that low (around 0.1) to choose here. 0 = every saved detection."),
    # BeeTrack matches by distance, not overlap: this value is the detector's
    # duplicate-box (NMS) overlap on the worker, so changing it needs the GPU
    # (memory/69).
    _tf("beetrack_iou_threshold", "Detector duplicate-box overlap (IoU)", 0.25, "beetrack",
        help="How much two detected boxes may overlap before the detector keeps "
             "only one. Applied when detecting, so changing it needs a new GPU run."),

    _tf("byte_track_high_thresh", "High-score threshold", 0.25, "bytetrack,botsort"),
    _tf("byte_track_low_thresh", "Low-score threshold (second pass)", 0.1, "bytetrack,botsort"),
    _tf("byte_new_track_thresh", "New-track threshold", 0.25, "bytetrack,botsort"),
    # Seconds, like every duration here; the worker turns them into frames with
    # each clip's own fps. Always sent (worker_default can never match), since
    # the library's own value is in frames.
    _tf("byte_track_buffer_seconds", "Keep a lost track (seconds)", 1.2, "bytetrack,botsort",
        worker_default=-1.0),
    _tf("byte_match_thresh", "Match threshold", 0.8, "bytetrack,botsort"),
    _tf("botsort_gmc_method", "Camera-motion compensation", "sparseOptFlow", "botsort",
        field_type="select", choices=[
            {"value": "sparseOptFlow", "label": "Sparse optical flow"},
            {"value": "orb", "label": "ORB features"},
            {"value": "none", "label": "None (fixed camera)"}]),

    _tf("ocsort_det_thresh", "Detection threshold", 0.25, "ocsort"),
    _tf("ocsort_max_age_seconds", "Keep a lost track (seconds)", 1.2, "ocsort",
        worker_default=-1.0),
    _tf("ocsort_min_hits_seconds", "Confirm a track after (seconds)", 0.12, "ocsort",
        worker_default=-1.0),
    _tf("ocsort_iou_threshold", "Match overlap (IoU)", 0.3, "ocsort"),
    _tf("ocsort_delta_t_seconds", "Velocity look-back (seconds)", 0.12, "ocsort",
        worker_default=-1.0),
    _tf("ocsort_inertia", "Direction-consistency weight", 0.2, "ocsort"),

    _tf("sfsort_high_th", "High-score threshold", 0.6, "sfsort"),
    _tf("sfsort_low_th", "Low-score threshold", 0.1, "sfsort"),
    _tf("sfsort_new_track_th", "New-track threshold", 0.7, "sfsort"),
    _tf("sfsort_match_th_first", "First-pass match threshold", 0.67, "sfsort"),
    _tf("sfsort_match_th_second", "Second-pass match threshold", 0.3, "sfsort"),
    _tf("sfsort_central_timeout", "Keep a lost track (frames; blank = 1 s)", None, "sfsort"),
]

BLOCK_REGISTRY = {
    # ── Input ─────────────────────────────────────────────────────────────────
    "input.video": {
        "display_name": "Video Input",
        "description": "The video the pipeline runs on. The specific clip is chosen "
                       "at run time (Processing → Run on videos), not here — a "
                       "pipeline is a reusable template.",
        "category": "input",
        "icon": "🎞️",
        "input_type": "none",
        "output_type": "video",
        "backend": "local",
        # No config — the video is injected per run (engine.steps_with_video).
        "config_fields": [],
    },
    "input.photo": {
        "display_name": "Photo Input",
        "description": "The photo the pipeline runs on: a unit's photos or ones "
                       "you uploaded (JPEG, PNG, TIFF, HEIC). Chosen at run time "
                       "from Videos → Photos. Detect, Reference, Detection count "
                       "and Identify species work on photos; tracking and the "
                       "blocks built on it need a video.",
        "category": "input",
        "icon": "🖼️",
        "input_type": "none",
        "output_type": "photo",
        "backend": "local",
        # No config — the photo is injected per run (engine.steps_with_video).
        "config_fields": [],
    },
    "input.image_set": {
        "display_name": "Image Set",
        "description": "A set of images / frames (e.g. motion crops) to analyse.",
        "category": "input",
        "icon": "🖼️",
        "input_type": "none",
        "output_type": "frames",
        "backend": "local",
        "config_fields": [
            {
                "name": "source",
                "label": "Source",
                "field_type": "select",
                "required": True,
                "default": "device_crops",
                "choices": [
                    {"value": "device_crops", "label": "Device motion crops"},
                    {"value": "upload", "label": "Uploaded images"},
                ],
            },
        ],
    },

    # ── Region of interest ────────────────────────────────────────────────────
    "roi.nest_layout": {
        "display_name": "Use Bee-Hotel ROI + Nest Tubes",
        "description": "Use the device's saved ROI and nest-tube layout drawn in the ROI editor.",
        "category": "roi",
        "icon": "📐",
        "input_type": "video",
        "output_type": "roi",
        "backend": "local",
        "config_fields": [
            {
                "name": "source",
                "label": "Layout source",
                "field_type": "select",
                "required": True,
                "default": "device",
                "choices": [
                    {"value": "device", "label": "The video's device layout"},
                ],
            },
        ],
    },
    "roi.draw": {
        "display_name": "Draw Region(s)",
        "description": "Draw one or more regions of interest (e.g. a flower, a nest entrance).",
        "category": "roi",
        "icon": "✏️",
        "input_type": "video",
        "output_type": "roi",
        "backend": "local",
        "config_fields": [
            {
                "name": "regions",
                "label": "Regions (JSON)",
                "field_type": "textarea",
                "required": False,
                "default": "[]",
                "choices": None,
            },
        ],
    },

    # ── Detect ────────────────────────────────────────────────────────────────
    "detect.nest": {
        "display_name": "Detect Nest / Hotel",
        "description": "Detect nest holes / bee-hotel tubes and cluster them into a layout.",
        "category": "detect",
        "icon": "🏨",
        "input_type": "video",
        "output_type": "roi",
        "backend": "gpu",
        "config_fields": [
            {
                "name": "confidence",
                "label": "Confidence Threshold",
                "field_type": "number",
                "required": False,
                "default": 0.5,
                "choices": None,
            },
            {
                "name": "nest_model",
                "label": "Model",
                "field_type": "nest_model",  # UI renders the custom-model picker (populated at render)
                "required": False,
                "default": "",
                "choices": None,
            },
        ],
    },
    "detect.bee": {
        "display_name": "Detect Objects",
        "description": "Detect objects in each frame. YOLO = fast, bee/wasp/nest "
                       "classes. SAM 3 = open-vocabulary, text-prompt any organism "
                       "(much slower). Emits per-frame detections.",
        "category": "detect",
        "icon": "🐝",
        "input_type": "video",
        "output_type": "detections",
        "backend": "gpu",
        "config_fields": [
            {
                "name": "confidence",
                "label": "Confidence Threshold",
                "field_type": "number",
                "required": False,
                "default": 0.4,
                "choices": None,
            },
            {
                # YOLO = fast, trained classes. SAM 3 = open-vocabulary text prompt.
                "name": "detector",
                "label": "Detector",
                "field_type": "select",
                "required": False,
                "default": "yolo",
                "choices": [
                    {"value": "yolo", "label": "YOLO (fast)"},
                    {"value": "sam3", "label": "SAM 3 (text prompt, slow)"},
                ],
            },
            {
                # Grounding prompt used when detector == sam3. Only shown for SAM 3.
                "name": "text_prompt",
                "label": "SAM 3 prompt",
                "field_type": "text",
                "required": False,
                "default": "bee",
                "choices": None,
                "show_if": {"field": "detector", "value": "sam3"},
            },
            {
                # Only shown when Detector = YOLO.
                "name": "bee_model",
                "label": "Model (YOLO)",
                "field_type": "bee_model",  # UI renders the custom-model picker (populated at render)
                "required": False,
                "default": "",
                "choices": None,
                "show_if": {"field": "detector", "value": "yolo"},
            },
        ],
    },

    # ── Module 1 — Detector ───────────────────────────────────────────────────
    # Finds the organisms to track/count AND the reference objects (bee hotel,
    # nest tubes, a flower) that the analyzers measure activity against. The
    # reference used to be separate roi.* nodes; folding it in here is what makes
    # the three-module abstraction hold.
    "detect.objects": {
        "display_name": "Detect",
        "description": "Detect one class of thing in the video — an insect to "
                       "track, or a reference object to measure activity "
                       "against. Use one node per class: a Detect(bee) feeding "
                       "MOT, a Detect(nest tube) feeding an analyzer's reference "
                       "port. Every Detect node on the same video shares a single "
                       "GPU pass, so adding classes costs no extra compute.",
        "category": "detect",
        "icon": "🎯",
        "input_type": "video",
        "accepts": ["video", "photo"],
        "output_type": "detections",
        "backend": "gpu",
        "config_fields": [
            {
                "name": "model_family",
                "label": "Detector",
                "field_type": "select",
                "required": False,
                "default": "yolo",
                "choices": [
                    {"value": "yolo", "label": "YOLO (fast)"},
                    {"value": "sam3", "label": "SAM 3 (text prompt, slow)"},
                ],
            },
            {
                # The class this node detects. One field for both detectors on
                # purpose: for YOLO it selects which trained class to keep, for
                # SAM 3 it *is* the grounding prompt. Either way it ends up as the
                # detection's label — the tracking CSV's `taxon` column — which is
                # how each node picks its own rows out of the shared GPU result.
                "name": "label",
                "label": "Detect what?",
                # A dropdown of the picked model's classes (memory/82); free
                # text for SAM 3, where it is the prompt, and for a model whose
                # classes aren't known.
                "field_type": "model_class",
                "model_field": "object_model",
                "text_when": {"field": "model_family", "value": "sam3"},
                "required": True,
                "default": "bee",
                "choices": None,
            },
            {
                "name": "object_model",
                "label": "Model (YOLO)",
                # Built-in bee and nest models, then the user's (memory/82).
                "field_type": "yolo_model",
                "required": False,
                "default": "",
                "choices": None,
                "show_if": {"field": "model_family", "value": "yolo"},
            },
            {
                "name": "confidence",
                "label": "Confidence Threshold",
                "field_type": "number",
                "required": False,
                "default": 0.4,
                "choices": None,
            },
            {
                # Static things — nest tubes, flowers — don't move, so watching
                # every frame buys nothing. A 10-min clip is ~18,000 frames;
                # 20 samples is 0.1% of the work for the same answer. Sampled
                # mode can't feed MOT (frames are too far apart to associate),
                # so wire it straight to an analyzer.
                "name": "analyse",
                "label": "Frames to analyse",
                "field_type": "select",
                "required": False,
                "default": "every_frame",
                "choices": [
                    {"value": "every_frame", "label": "Every frame (needed for tracking)"},
                    {"value": "sampled", "label": "Sampled frames (fast — static objects)"},
                ],
            },
            {
                "name": "sample_seconds",
                "label": "Sample every (seconds)",
                "field_type": "number",
                "required": False,
                "default": 1.2,
                "choices": None,
                "show_if": {"field": "analyse", "value": "sampled"},
            },
            {
                "name": "max_frames",
                "label": "Max frames to sample",
                "field_type": "number",
                "required": False,
                "default": 20,
                "choices": None,
                "show_if": {"field": "analyse", "value": "sampled"},
            },
        ],
    },

    # ── Reference geometry (not a detection) ──────────────────────────────────
    # A reference is either the layout saved on the device page (its ROI and
    # reference objects, drawn in the ROI editor there) or objects a Detect node
    # finds — wired to the analyzer's reference port. There is no drawing in the
    # pipeline: the "drawn" source stays only so pipelines saved with it run.
    "reference.layout": {
        "display_name": "Reference — Tubes and ROI",
        "description": "Each clip's ROI and reference objects (nest holes, flags, "
                       "tubes, flowers…). Saved: the clip's own layout if it has "
                       "one, else its site's, else its unit's (the version in use "
                       "when it was recorded). Found by a model: what a YOLO model "
                       "finds in a few frames of each clip, numbered as a grid of "
                       "rows and columns (row by row from the top left) or as "
                       "found; no drawing is used. The ROI stays the saved one. "
                       "No GPU either way (memory/83).",
        "category": "roi",
        "icon": "📐",
        "input_type": "video",
        "accepts": ["video", "photo"],
        "output_type": "roi",
        "backend": "local",
        "config_fields": [
            {
                "name": "source",
                "label": "Source",
                "field_type": "select",
                "required": True,
                "default": "device_layout",
                "choices": [
                    # Value kept: saved pipelines use it. memory/52.
                    {"value": "device_layout", "label": "The clip's saved ROI + reference objects (clip, site or unit)"},
                    {"value": "detected", "label": "Found by a model"},
                ],
            },
            {
                "name": "tube_model",
                "label": "Tube model",
                "field_type": "yolo_model",
                "required": False,
                "default": "builtin:nest",
                "choices": None,
                "show_if": {"field": "source", "value": "detected"},
            },
            {
                "name": "tube_class",
                "label": "Tube class",
                "field_type": "model_class",
                "model_field": "tube_model",
                "prefer": "tube",
                "required": False,
                "default": "",
                "choices": None,
                "show_if": {"field": "source", "value": "detected"},
            },
            {
                "name": "tube_frames",
                "label": "Frames a clip",
                "help": "Tubes don't move: a few frames spread over the clip are enough. "
                        "More frames, longer on CPU; at most 30. Changing it finds every "
                        "clip's tubes again.",
                "field_type": "number",
                "required": False,
                "default": 8,
                "choices": None,
                "show_if": {"field": "source", "value": "detected"},
            },
            {
                "name": "tube_confidence",
                "label": "Confidence",
                "field_type": "number",
                "required": False,
                "default": 0.4,
                "choices": None,
                "show_if": {"field": "source", "value": "detected"},
            },
            {
                "name": "arrangement",
                "label": "Numbered",
                "help": "Grid: row by row from the top left; extra boxes are left out and a "
                        "missed one is placed from its row and column. As found: every box, "
                        "in reading order, for references that aren't a grid.",
                "field_type": "select",
                "required": False,
                "default": "grid",
                "choices": [
                    {"value": "grid", "label": "As a grid of rows and columns"},
                    {"value": "found", "label": "As found (not a grid)"},
                ],
                "show_if": {"field": "source", "value": "detected"},
            },
            {
                "name": "rows",
                "label": "Rows",
                "field_type": "number",
                "required": False,
                "default": 6,
                "choices": None,
                "show_if": {"field": "arrangement", "value": "grid"},
            },
            {
                "name": "columns",
                "label": "Columns",
                "field_type": "number",
                "required": False,
                "default": 10,
                "choices": None,
                "show_if": {"field": "arrangement", "value": "grid"},
            },
            {
                "name": "regions",
                "label": "Regions (JSON)",
                "field_type": "textarea",
                "required": False,
                "default": "[]",
                "choices": None,
                "show_if": {"field": "source", "value": "drawn"},
            },
        ],
    },

    # ── Module 2 — MOT ────────────────────────────────────────────────────────
    "track.mot": {
        "display_name": "MOT — Track Objects",
        "description": "Multi-object tracking: associate per-frame detections "
                       "into trajectories. Runs inside the Detector's GPU pass — "
                       "this module picks the algorithm and hands tracks to the "
                       "analyzers.",
        "category": "track",
        "icon": "🛰️",
        "input_type": "detections",
        "output_type": "tracks",
        "backend": "local",
        "config_fields": [
            {
                "name": "tracker",
                "label": "Tracking algorithm",
                "field_type": "select",
                "required": False,
                "default": "beetrack",
                "choices": [
                    {"value": "beetrack", "label": "BeeTrack (default)"},
                    {"value": "bytetrack", "label": "ByteTrack"},
                    {"value": "botsort", "label": "BoT-SORT"},
                    {"value": "ocsort", "label": "OC-SORT"},
                    {"value": "sfsort", "label": "SFSORT"},
                ],
            },
            *TRACKER_FIELDS,
        ],
    },

    # ── Track (legacy) ────────────────────────────────────────────────────────
    "track.bee": {
        "display_name": "Track Objects (MOT)",
        "description": "Multi-object tracking — turn per-frame detections into trajectories. "
                       "Detect with YOLO (fast) or SAM 3 (type any prompt: bee, hoverfly, beetle).",
        "category": "track",
        "icon": "🛰️",
        "input_type": "video",
        "output_type": "tracks",
        "backend": "gpu",
        "config_fields": [
            {
                "name": "confidence",
                "label": "Detection Confidence",
                "field_type": "number",
                "required": False,
                "default": 0.4,
                "choices": None,
            },
            {
                # YOLO = fast, bee/wasp/nest classes. SAM 3 = open-vocabulary,
                # text-prompt any organism; much slower (per-frame transformer).
                "name": "detector",
                "label": "Detector",
                "field_type": "select",
                "required": False,
                "default": "yolo",
                "choices": [
                    {"value": "yolo", "label": "YOLO (fast)"},
                    {"value": "sam3", "label": "SAM 3 (text prompt, slow)"},
                ],
            },
            {
                # Grounding prompt used when detector == sam3 (e.g. "bee",
                # "hoverfly", "beetle"). Becomes the track's taxon label.
                # Only shown when Detector = SAM 3.
                "name": "text_prompt",
                "label": "SAM 3 prompt",
                "field_type": "text",
                "required": False,
                "default": "bee",
                "choices": None,
                "show_if": {"field": "detector", "value": "sam3"},
            },
            {
                # Only shown when Detector = YOLO.
                "name": "bee_model",
                "label": "Model (YOLO)",
                "field_type": "bee_model",  # UI renders the custom-model picker (populated at render)
                "required": False,
                "default": "",
                "choices": None,
                "show_if": {"field": "detector", "value": "yolo"},
            },
        ],
    },

    # ── Analyze ───────────────────────────────────────────────────────────────
    # Two primitives, not four questions. An Event is a boundary crossing; an
    # Interaction is an episode of proximity or contact. Foraging trips,
    # visitation counts and dwell times are reads over those two tables — see
    # memory/35. The question-shaped blocks below them still run, so no saved
    # pipeline breaks, but they are not offered for new work.
    "analyze.events": {
        "display_name": "Events",
        "description": "When an insect came out of a reference (exit), went into "
                       "one (enter), or started and ended in one without leaving "
                       "it (stay) — a bee appearing from a nest tube, disappearing "
                       "into one, or turning round at its entrance. Judged from the "
                       "first and last place each track was detected, against the "
                       "references this pipeline defines. Passing over a reference "
                       "is an interaction, not an event.",
        "category": "analyze",
        "icon": "🚪",
        "input_type": "tracks",
        "accepts": ["tracks", "detections"],
        "output_type": "events",
        "backend": "local",
        "config_fields": [
            {
                # Grows every reference by this many body lengths (the long
                # side of the insect's own box), so an insect whose centre is
                # just outside a small tube's outline still counts as at it.
                "name": "padding_bl",
                "label": "Padding around each reference (body lengths)",
                "help": ("0 = the insect's centre must be inside the reference's "
                         "outline. 0.5 = within half a body length of it."),
                "field_type": "number",
                "required": False,
                "default": 0,
                "choices": None,
            },
            {
                # Where a track starts and ends. Detections only (memory/60)
                # misses a bee that flew off once the detector lost it: its
                # last detection is at the tube, so it reads as an entry.
                "name": "track_rows",
                "label": "Track start and end from",
                "field_type": "select",
                "required": False,
                "default": "detected",
                "choices": [
                    {"value": "detected", "label": "Detections only"},
                    {"value": "all", "label": "Whole trajectory (detections and predictions)"},
                ],
                "help": "Whole trajectory includes where the tracker predicted the insect "
                        "went after (or before) it was detected.",
            },
            {
                # memory/72: an exit flying down past the tube below, its last
                # detection on it, read as an entry there.
                "name": "entry_settle_seconds",
                "label": "Entry: at the tube at least (seconds)",
                "field_type": "number",
                "required": False,
                "default": 0,
                "choices": None,
                "help": "An entry counts only if the insect's last moments are at the tube "
                        "this long. Stops an insect flying past a tube from counting as "
                        "going in. 0 = off. Try 0.2.",
            },
            {
                "name": "exit_settle_seconds",
                "label": "Exit: at the tube at least (seconds)",
                "field_type": "number",
                "required": False,
                "default": 0,
                "choices": None,
                "help": "An exit counts only if the insect's first moments are at the tube "
                        "this long. Insects often take off at once, so keep this low. "
                        "0 = off. Try 0 or 0.1.",
            },
        ],
    },
    "analyze.trips": {
        "display_name": "Trips",
        "description": "How exits and entries are paired into trips: each exit with "
                       "the next event at its tube, when that is an entry, on the "
                       "same day, each entry used once. One track leaving a tube and "
                       "going back in is no trip: the bee turned round in view. Trips "
                       "run across clips, so "
                       "these rules are read when a batch's trips are worked out; "
                       "changing them needs no re-run and no Update. Each trip gets "
                       "a type: Tube hop when one track links its exit or entry to "
                       "a tube, otherwise Direct.",
        "category": "analyze",
        "icon": "🔁",
        "input_type": "events",
        "accepts": ["events"],
        "output_type": "trips",
        "backend": "local",
        # Rules for the batch, not a measurement of a clip: not a swap for one.
        "swappable": False,
        "config_fields": [
            {
                "name": "min_trip_seconds",
                "label": "Shortest trip (seconds)",
                "field_type": "number",
                "required": False,
                "default": "",
                "choices": None,
                "help": "Blank = no minimum. A shorter pair isn't a trip, e.g. a bee "
                        "turning round at the tube.",
            },
            {
                "name": "max_trip_minutes",
                "label": "Longest trip (minutes)",
                "field_type": "number",
                "required": False,
                "default": "",
                "choices": None,
                "help": "Blank = no maximum within the day. A longer pair isn't a trip.",
            },
        ],
    },
    "analyze.interactions": {
        "display_name": "Interactions",
        "description": "When two things were together, and for how long — insect "
                       "with insect, or insect with a reference (which is what a "
                       "visit is). One row per episode, with its duration.",
        "category": "analyze",
        "icon": "🤝",
        "input_type": "tracks",
        "accepts": ["tracks", "detections"],
        "output_type": "table",
        "backend": "local",
        "config_fields": [
            {
                "name": "interaction_type",
                "label": "Interaction type",
                "field_type": "select",
                "required": False,
                "default": "all",
                "choices": [
                    {"value": "all", "label": "All"},
                    {"value": "organism_organism", "label": "Insect ↔ insect"},
                    {"value": "organism_reference", "label": "Insect ↔ reference (visits)"},
                ],
            },
            {
                # Seconds, turned into frames with each clip's own fps: the
                # same setting then means the same time on any camera.
                "name": "gap_seconds",
                "label": "Rejoin if back within (seconds)",
                "help": ("Not the tracker: this is about one bee's contact. If a bee "
                         "steps out of a reference (or out of range of another bee) "
                         "and comes back within this time, it stays one interaction "
                         "instead of two. The tracker keeps the bee's id either way."),
                "field_type": "number",
                "required": False,
                "default": 0.6,
                "choices": None,
            },
            {
                # Shorter episodes are dropped: a bee crossing a tube for a
                # few frames, a box flickering onto a neighbour. 0 keeps all.
                # Applied after the gap tolerance has joined a returning bee's
                # episode back together, so it filters contacts, not pieces.
                "name": "min_seconds",
                "label": "Minimum interaction length (seconds)",
                "help": ("0 keeps every contact, a quick pass-over included — its "
                         "duration is in the CSV to filter on."),
                "field_type": "number",
                "required": False,
                "default": 0,
                "choices": None,
            },
            {
                # Insect-to-reference: grows each reference, as on Events.
                "name": "padding_bl",
                "label": "Padding around each reference (body lengths)",
                "field_type": "number",
                "required": False,
                "default": 0,
                "choices": None,
            },
            {
                # Insect-to-insect: in body lengths, the long side of the two
                # insects' boxes averaged, so the same setting means the same
                # closeness near the lens and far from it (memory/60).
                "name": "proximity_bl",
                "label": "Insect ↔ insect radius (body lengths)",
                "field_type": "number",
                "required": False,
                "default": 2,
                "choices": None,
            },
        ],
    },
    "analyze.foraging_trips": {
        "display_name": "Foraging Trips",
        "description": "Retired: runs as Events (memory/60). Trips are read from "
                       "the events table by the user.",
        "category": "analyze",
        "icon": "🌻",
        "input_type": "tracks",
        "accepts": ["tracks", "detections"],
        "output_type": "events",
        "backend": "local",
        "config_fields": [],
    },
    "analyze.visitation": {
        "display_name": "Visitation Count",
        "description": "Count unique tracks visiting the reference object (a "
                       "flower, a nest tube, anything the Detector found), plus "
                       "how long each stayed.",
        "category": "analyze",
        "icon": "🔢",
        "input_type": "tracks",
        "accepts": ["tracks", "detections"],
        "output_type": "table",
        "backend": "local",
        "config_fields": [],
    },
    "analyze.interaction": {
        "display_name": "Interactions",
        "description": "Proximity interactions — insect-to-insect, and "
                       "insect-to-reference (e.g. a bee at a nest tube) — with "
                       "their durations.",
        "category": "analyze",
        "icon": "🤝",
        "input_type": "tracks",
        "accepts": ["tracks", "detections"],
        "output_type": "table",
        "backend": "local",
        "config_fields": [
            {
                "name": "interaction_type",
                "label": "Interaction type",
                "field_type": "select",
                "required": False,
                "default": "all",
                "choices": [
                    {"value": "all", "label": "All"},
                    {"value": "organism_organism", "label": "Insect ↔ insect"},
                    {"value": "organism_reference", "label": "Insect ↔ reference"},
                ],
            },
        ],
    },
    "analyze.detection_count": {
        "display_name": "Detection Count",
        "description": "Count detections rather than trips or visits — total, "
                       "per frame, or binned over time. Wire it straight to the "
                       "Detector when you only need 'how much was there', not "
                       "who went where.",
        "category": "analyze",
        "icon": "#️⃣",
        "input_type": "detections",
        "accepts": ["detections", "tracks"],
        "output_type": "table",
        "backend": "local",
        "config_fields": [
            {
                "name": "metric",
                "label": "Metric",
                "field_type": "select",
                "required": True,
                "default": "total",
                "choices": [
                    # For static objects the first two are what you want:
                    # counting raw detections multiplies each object by the
                    # number of frames that saw it.
                    {"value": "distinct", "label": "Distinct objects (dedupe across frames)"},
                    {"value": "modal", "label": "Most common per-frame count"},
                    {"value": "total", "label": "Totals"},
                    {"value": "per_frame", "label": "Per frame"},
                    {"value": "over_time", "label": "Over time"},
                ],
            },
            {
                "name": "iou_threshold",
                "label": "Overlap to treat as the same object",
                "field_type": "number",
                "required": False,
                "default": 0.5,
                "choices": None,
                "show_if": {"field": "metric", "value": "distinct"},
            },
            {
                "name": "bin_seconds",
                "label": "Bin size (seconds)",
                "field_type": "number",
                "required": False,
                "default": 5,
                "choices": None,
                "show_if": {"field": "metric", "value": "over_time"},
            },
        ],
    },
    "analyze.colony_activity": {
        "display_name": "Colony Activity",
        "description": "Occupancy / motion-over-time series from tracks (optionally within an ROI).",
        "category": "analyze",
        "icon": "🏗️",
        "input_type": "tracks",
        "output_type": "table",
        "backend": "local",
        "config_fields": [
            {
                "name": "metric",
                "label": "Metric",
                "field_type": "select",
                "required": True,
                "default": "occupancy",
                "choices": [
                    {"value": "occupancy", "label": "Occupancy over time"},
                    {"value": "motion", "label": "Detections over time"},
                ],
            },
        ],
    },

    # ── Identify ──────────────────────────────────────────────────────────────
    "identify.species": {
        "display_name": "Identify Species",
        "description": "Name the species of each tracked insect, and its group "
                       "(bees, wasps, ants…). After tracking, every saved crop of "
                       "a track is classified; each name is looked up to its "
                       "family and the crops vote on a group. Wire it between "
                       "MOT and Events to count only the groups you keep; tracks "
                       "with no clear group are always counted. Changing the "
                       "groups recounts with no GPU-hours; changing the model "
                       "re-runs tracking.",
        "category": "identify",
        "icon": "🔬",
        "input_type": "tracks",
        "accepts": ["tracks", "detections"],
        "output_type": "tracks",
        "backend": "local",
        "config_fields": [
            {
                # Every crop votes its top-1 — no confidence floor: on small
                # crops a floor left whole runs with no species at all. How firm
                # a call is shows as its vote share instead.
                "name": "model",
                "label": "Model",
                "field_type": "select",
                "required": False,
                "default": "beemachine",
                "choices": [
                    {"value": "beemachine", "label": "BeeMachine (354 bee taxa)"},
                    {"value": "bioclip", "label": "BioCLIP (species near the device)"},
                ],
            },
            # No confidence floor (memory/60): each track's species and its
            # confidence go in the CSV, and the reader filters on it.
            # Groups (memory/65): worked out on the web from the per-crop
            # readings, so none of these change the GPU job.
            {
                "name": "group_filter",
                "label": "Filter by insect group",
                "field_type": "select",
                "required": False,
                "default": "on",
                "choices": [
                    {"value": "on", "label": "On: leave out the groups ticked"},
                    {"value": "off", "label": "Off: name groups, count every track"},
                ],
            },
            {
                "name": "leave_out",
                "label": "Leave out these groups",
                "field_type": "group_checklist",
                "required": False,
                "default": _json.dumps(_groups.DEFAULT_LEAVE_OUT),
                # The default grouping's groups; a node's own come from its
                # grouping field.
                "choices": [{"value": g, "label": g} for g in _groups.BUILTIN],
                "show_if": {"field": "group_filter", "value": "on"},
                "help": "Tracks of a ticked group are not counted by the analyzers "
                        "wired after this node. Tracks with no clear group are "
                        "always counted.",
            },
            {
                "name": "agree_share",
                "label": "Call a group when this share of crops agree",
                "field_type": "number",
                "required": False,
                "default": 0.5,
                "choices": None,
                "help": "0.5 = half of a track's crops must name the same group, "
                        "and at least 3 crops must be read; otherwise the track is "
                        "unclear and counted.",
            },
            {
                # The groups and the taxa in each (memory/66), edited on the
                # grouping page; the node shows a summary and the link.
                "name": "grouping",
                "label": "Grouping",
                "field_type": "grouping",
                "required": False,
                "default": "",
                "choices": None,
                "help": "Which taxa make up each group. Edit it on its own page: "
                        "add groups, move a species, genus or family between them.",
            },
        ],
    },
    "identify.marker": {
        "display_name": "Read Bee Marker (QR / Colour)",
        "description": "Read which individual each track is, from its paint "
                       "mark. After tracking, every saved crop of a track is "
                       "decoded and votes; the track takes the marker with the "
                       "most votes. Videos analysed before this read their stored "
                       "crops instead. Printed tag (ArUco / QR) decoding is not "
                       "implemented yet.",
        "category": "identify",
        "icon": "🏷️",
        "input_type": "tracks",
        "accepts": ["tracks", "detections"],
        "output_type": "table",
        "backend": "local",
        "config_fields": [
            {
                "name": "marker_type",
                "label": "Marker Type",
                "field_type": "select",
                "required": True,
                "default": "auto",
                "choices": [
                    {"value": "auto", "label": "Auto (try every decoder)"},
                    {"value": "color", "label": "Colour paint mark"},
                    # No decoder behind these two yet — labelled so choosing one
                    # is an informed choice, not a silent no-op.
                    {"value": "number", "label": "Number / ArUco tag (not yet available)"},
                    {"value": "qr", "label": "QR / data-matrix tag (not yet available)"},
                ],
            },
        ],
    },

    # ── Filter ────────────────────────────────────────────────────────────────
    "filter.roi": {
        "display_name": "Filter by ROI",
        "description": "Keep only tracks/detections inside the region(s) of interest.",
        "category": "filter",
        "icon": "🧲",
        "input_type": "tracks",
        "output_type": "tracks",
        "backend": "local",
        "config_fields": [],
    },
    "filter.confidence": {
        "display_name": "Filter by Confidence",
        "description": "Drop detections/tracks below a confidence threshold.",
        "category": "filter",
        "icon": "🎚️",
        "input_type": "any",
        "output_type": "any",
        "backend": "local",
        "config_fields": [
            {
                "name": "min_confidence",
                "label": "Minimum Confidence",
                "field_type": "number",
                "required": True,
                "default": 0.5,
                "choices": None,
            },
        ],
    },
    "filter.taxon": {
        "display_name": "Filter by Taxon",
        "description": "Keep only observations of a given taxon / rank.",
        "category": "filter",
        "icon": "🧬",
        "input_type": "observations",
        "output_type": "observations",
        "backend": "local",
        "config_fields": [
            {
                "name": "taxon",
                "label": "Taxon name",
                "field_type": "text",
                "required": False,
                "default": "",
                "choices": None,
            },
        ],
    },
    "filter.time": {
        "display_name": "Filter by Time Window",
        "description": "Restrict to a time-of-day / date window.",
        "category": "filter",
        "icon": "⏱️",
        "input_type": "any",
        "output_type": "any",
        "backend": "local",
        "config_fields": [
            {
                "name": "start",
                "label": "Start (HH:MM or ISO)",
                "field_type": "text",
                "required": False,
                "default": "",
                "choices": None,
            },
            {
                "name": "end",
                "label": "End (HH:MM or ISO)",
                "field_type": "text",
                "required": False,
                "default": "",
                "choices": None,
            },
        ],
    },

    # ── Output ────────────────────────────────────────────────────────────────
    "output.table": {
        "display_name": "Table / CSV",
        "description": "Render the result as a table and offer a CSV download.",
        "category": "output",
        "icon": "📄",
        "input_type": "any",
        "output_type": "none",
        "backend": "local",
        "config_fields": [],
    },
    "output.chart": {
        "display_name": "Chart",
        "description": "Visualise data as a bar, line, or pie chart.",
        "category": "output",
        "icon": "📈",
        "input_type": "table",
        "output_type": "none",
        "backend": "local",
        "status": "beta",  # passes the table through; no rendered chart yet
        "config_fields": [
            {
                "name": "chart_type",
                "label": "Chart Type",
                "field_type": "select",
                "required": True,
                "default": "bar",
                "choices": [
                    {"value": "bar", "label": "Bar Chart"},
                    {"value": "line", "label": "Line Chart"},
                    {"value": "pie", "label": "Pie Chart"},
                ],
            },
        ],
    },
    "output.summary": {
        "display_name": "Ecological Summary",
        "description": "Generate a natural-language summary of the results.",
        "category": "output",
        "icon": "📝",
        "input_type": "any",
        "output_type": "none",
        "backend": "local",
        "status": "beta",  # passes upstream through; no generated summary yet
        "config_fields": [],
    },
    "output.dataset": {
        "display_name": "Export Dataset",
        "description": "Export crops + labels as a training dataset (YOLO / classification).",
        "category": "output",
        "icon": "📦",
        "input_type": "any",
        "output_type": "none",
        "backend": "local",
        "status": "beta",  # passes upstream through; no dataset written yet
        "config_fields": [
            {
                "name": "format",
                "label": "Format",
                "field_type": "select",
                "required": True,
                "default": "yolo",
                "choices": [
                    {"value": "yolo", "label": "YOLO detection"},
                    {"value": "classification", "label": "Classification (folders)"},
                ],
            },
        ],
    },
}


# ── Legacy blocks (superseded by the three-module refactor, 2026-07) ──────────
# The builder collapsed to Video → Detector → MOT → Analyzer (+ Identity), which
# absorbed these: the roi.* nodes became the Detector's ``reference_source``,
# detect.bee/track.bee became detect.objects + track.mot, and the filter/output
# nodes were never more than pass-throughs (see the executors).
#
# They stay in BLOCK_REGISTRY on purpose. ``get_block`` — which the engine, the
# executors and the canvas rebuild all go through — keeps resolving them, so every
# pipeline saved before the refactor still validates, opens with its edges intact
# and runs. They are simply absent from the palette, so no *new* pipeline can be
# built on them. Do not delete these entries without a data migration.
_LEGACY_BLOCKS = (
    "input.image_set",
    "roi.nest_layout", "roi.draw",
    "detect.nest", "detect.bee", "track.bee",
    "analyze.colony_activity",
    # Superseded by analyze.events + analyze.interactions (2026-09). Each was a
    # question rather than a measurement, so every new question meant another
    # block, another aggregator and another panel. They still execute — and now
    # compute through the primitives, so a re-run of an old pipeline agrees with
    # a new one on the same clip.
    "analyze.foraging_trips", "analyze.visitation", "analyze.interaction",
    "filter.roi", "filter.confidence", "filter.taxon", "filter.time",
    "output.table", "output.chart", "output.summary", "output.dataset",
)

for _legacy_type in _LEGACY_BLOCKS:
    BLOCK_REGISTRY[_legacy_type]["hidden"] = True


CATEGORY_META = {
    "input":    {"name": "Input",           "slug": "input",    "icon": "📥", "order": 0},
    "roi":      {"name": "Reference",       "slug": "roi",      "icon": "📐", "order": 3},
    "detect":   {"name": "1 · Detect",      "slug": "detect",   "icon": "🎯", "order": 2},
    "track":    {"name": "2 · Track (MOT)", "slug": "track",    "icon": "🛰️", "order": 4},
    "analyze":  {"name": "3 · Analyze",     "slug": "analyze",  "icon": "📊", "order": 5},
    "identify": {"name": "Identity",        "slug": "identify", "icon": "🔬", "order": 6},
    "filter":   {"name": "Filter",          "slug": "filter",   "icon": "🧲", "order": 7},
    "output":   {"name": "Output",          "slug": "output",   "icon": "📤", "order": 8},
}


def get_categories(include_hidden=False):
    """Return an ordered list of categories, each with its blocks (for the palette).

    Blocks marked ``hidden`` are legacy: they still execute and still render on the
    canvas (``serialize_blocks``/``get_block`` keep returning them, so pipelines
    built before the module refactor open and run unchanged), but they are not
    offered for new work. A category whose blocks are all hidden is dropped
    entirely rather than rendering an empty accordion.
    """
    cats = {}
    for block_type, block in BLOCK_REGISTRY.items():
        if block.get("hidden") and not include_hidden:
            continue
        cat_key = block["category"]
        if cat_key not in cats:
            meta = CATEGORY_META.get(
                cat_key, {"name": cat_key.title(), "slug": cat_key, "icon": "📦", "order": 99}
            )
            cats[cat_key] = {**meta, "blocks": []}
        cats[cat_key]["blocks"].append({
            "type": block_type,
            "name": block["display_name"],
            "icon": block["icon"],
            "description": block["description"],
            **block,
        })
    return sorted(
        (c for c in cats.values() if c["blocks"]),
        key=lambda c: c.get("order", 99),
    )


def get_block(block_type):
    """Return a block definition or None."""
    return BLOCK_REGISTRY.get(block_type)


# ── Named ports (Phase 2 — the DAG canvas) ────────────────────────────────────
# Most blocks have a single input port named after their input_type; a few take
# several typed inputs (e.g. a video AND its ROI). Port *order* is stable and maps
# to Drawflow's input_1, input_2, … The executors that read specific ports
# (foraging/visitation/colony read ``tracks``) rely on these names.
# The reference port accepts either saved geometry (reference.layout -> roi) or a
# Detect node aimed at the reference class (-> detections). That equivalence is
# what makes "one node per detection class" work: nest tubes are just another
# class, and the analyzer doesn't care which way you got them.
_REFERENCE_PORT = {"name": "rois", "type": "roi", "optional": True,
                   "accepts": ["roi", "detections"]}

_MULTI_INPUT_PORTS = {
    "detect.objects":          [{"name": "video", "type": "video"}],
    "reference.layout":        [{"name": "video", "type": "video"}],
    "track.mot":               [{"name": "detections", "type": "detections"}],
    "analyze.events":          [{"name": "tracks", "type": "tracks",
                                 "accepts": ["tracks", "detections"]},
                                _REFERENCE_PORT],
    "analyze.interactions":    [{"name": "tracks", "type": "tracks",
                                 "accepts": ["tracks", "detections"]},
                                _REFERENCE_PORT],
    "analyze.interaction":     [{"name": "tracks", "type": "tracks",
                                 "accepts": ["tracks", "detections"]},
                                _REFERENCE_PORT],
    "analyze.detection_count": [{"name": "detections", "type": "detections",
                                 "accepts": ["detections", "tracks"]},
                                _REFERENCE_PORT],
    "identify.marker":         [{"name": "tracks", "type": "tracks",
                                 "accepts": ["tracks", "detections"]}],
    "identify.species":        [{"name": "tracks", "type": "tracks",
                                 "accepts": ["tracks", "detections"]}],
    "detect.bee":              [{"name": "video", "type": "video"}],
    "detect.nest":             [{"name": "video", "type": "video"}],
    "track.bee":               [{"name": "video", "type": "video"},
                                {"name": "rois", "type": "roi", "optional": True}],
    "analyze.foraging_trips":  [{"name": "tracks", "type": "tracks",
                                 "accepts": ["tracks", "detections"]},
                                _REFERENCE_PORT],
    "analyze.visitation":      [{"name": "tracks", "type": "tracks",
                                 "accepts": ["tracks", "detections"]},
                                _REFERENCE_PORT],
    "analyze.colony_activity": [{"name": "tracks", "type": "tracks"},
                                {"name": "rois", "type": "roi", "optional": True}],
}


def get_input_ports(block_type):
    """Return the ordered list of input ports [{name, type, optional?}] for a block."""
    if block_type in _MULTI_INPUT_PORTS:
        return _MULTI_INPUT_PORTS[block_type]
    block = BLOCK_REGISTRY.get(block_type, {})
    in_type = block.get("input_type", "none")
    if in_type == "none":
        return []
    return [{"name": "in", "type": in_type}]


def num_output_ports(block_type):
    """1 if the block emits an artifact, else 0."""
    block = BLOCK_REGISTRY.get(block_type, {})
    return 0 if block.get("output_type", "none") == "none" else 1


def serialize_blocks():
    """A JSON-safe dict of every block for the canvas palette + node rendering."""
    out = {}
    for block_type, block in BLOCK_REGISTRY.items():
        out[block_type] = {
            "type": block_type,
            "display_name": block["display_name"],
            "description": block["description"],
            "category": block["category"],
            "icon": block["icon"],
            "input_type": block["input_type"],
            "output_type": block["output_type"],
            "accepts": accepted_types(block_type),
            "input_ports": get_input_ports(block_type),
            "num_out": num_output_ports(block_type),
            "config_fields": block.get("config_fields", []),
            # Legacy block: still renders + runs on the canvas, but is not in the
            # palette. The editor tags these nodes so it's clear why.
            "hidden": bool(block.get("hidden")),
            # "beta" = the block runs but doesn't yet produce a full deliverable
            # (surfaced as a palette badge so "valid graph" != "graph that does
            # everything" is visible).
            "status": block.get("status", "ready"),
        }
    return out


def get_blocks_by_category(category, include_hidden=True):
    """Return all blocks in a given category (legacy blocks included by default)."""
    return {
        bt: block for bt, block in BLOCK_REGISTRY.items()
        if block["category"] == category
        and (include_hidden or not block.get("hidden"))
    }


# Blocks that need movement over time, so never follow a Photo Input.
NEEDS_VIDEO = {
    "track.mot": "tracking links an insect across frames",
    "track.bee": "tracking links an insect across frames",
    "analyze.events": "entries and exits are measured across frames",
    "analyze.interactions": "an interaction lasts over several frames",
    "analyze.interaction": "an interaction lasts over several frames",
    "analyze.foraging_trips": "trips are measured across frames",
    "analyze.visitation": "a visit lasts over several frames",
    "analyze.colony_activity": "activity is measured over time",
    "identify.marker": "markers are read along a track",
}


def photo_errors(steps):
    """Pipelines start from a video OR a photo; on a photo, only blocks that make
    sense for a single image (memory/45)."""
    kinds = {s.get("block_type") for s in steps}
    if "input.photo" not in kinds:
        return []
    errors = []
    if "input.video" in kinds:
        errors.append("A pipeline starts from a Video Input or a Photo Input, not both.")
    for i, s in enumerate(steps):
        why = NEEDS_VIDEO.get(s.get("block_type"))
        if why:
            name = BLOCK_REGISTRY.get(s["block_type"], {}).get("display_name", s["block_type"])
            errors.append(f"Step {i + 1} ({name}) needs a video — {why}. "
                          f"Use a Video Input for it.")
    return errors


def pipeline_input_kind(steps) -> str:
    """'photo' when the pipeline starts from a Photo Input, else 'video'."""
    return "photo" if any(s.get("block_type") == "input.photo" for s in steps or []) else "video"


def validate_steps(steps):
    """Validate a list of pipeline steps; return a list of human-readable errors.

    Enforces (a) known block types, (b) required config present, and (c) port-type
    compatibility along each declared edge. A step's upstream is either the id(s) in
    its ``inputs`` map or, absent that, the previous step (linear default).
    """
    errors = []
    by_id = {s.get("id"): s for s in steps if s.get("id")}

    for i, step in enumerate(steps):
        block_type = step.get("block_type", "")
        block = BLOCK_REGISTRY.get(block_type)
        if not block:
            errors.append(f"Step {i + 1}: unknown block '{block_type}'.")
            continue

        # Required config fields
        config = step.get("config", {})
        for field in block.get("config_fields", []):
            if field.get("required") and config.get(field["name"], "") in ("", None):
                errors.append(
                    f"Step {i + 1} ({block['display_name']}): '{field['label']}' is required."
                )

        # Port-type compatibility
        in_type = block.get("input_type", "none")
        if in_type == "none":
            continue
        # A block may accept several artifact types (analyzers take tracks OR
        # detections); in_type is only the canonical one used for display.
        in_types = accepted_types(block_type)

        def _accepts(up_out):
            return any(types_compatible(up_out, t) for t in in_types)

        upstreams = step.get("inputs")
        if upstreams:
            # Multi-input: a step may pull several ports (e.g. a video AND its ROI).
            # Require every referenced step to exist and at least one port to satisfy
            # the block's declared input type.
            matched = False
            for port, up_id in upstreams.items():
                up = by_id.get(up_id)
                if not up:
                    errors.append(f"Step {i + 1}: input '{port}' points to a missing step.")
                    continue
                up_block = BLOCK_REGISTRY.get(up.get("block_type", ""), {})
                if _accepts(up_block.get("output_type", "none")):
                    matched = True
            if upstreams and not matched:
                errors.append(
                    f"Step {i + 1} ({block['display_name']}): needs a "
                    f"'{' or '.join(in_types)}' input but none of its connected "
                    f"steps produce one."
                )
        elif i == 0:
            errors.append(
                f"Step {i + 1} ({block['display_name']}): needs an input but is first."
            )
        else:
            prev = steps[i - 1]
            prev_block = BLOCK_REGISTRY.get(prev.get("block_type", ""), {})
            prev_out = prev_block.get("output_type", "none")
            if not _accepts(prev_out):
                errors.append(
                    f"Step {i + 1} ({block['display_name']}): expects "
                    f"'{' or '.join(in_types)}' but the previous step produces "
                    f"'{prev_out}'."
                )
    return errors + photo_errors(steps)
