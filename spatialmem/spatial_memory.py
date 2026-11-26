"""Scene-memory loading and deterministic geometry for VSI-Bench answering.

Loads the SpatialLM layout + aligned point cloud + per-frame evidence dirs +
sparse per-frame point observations produced by the SpatialMem build pipeline
under <work>/scenes/<scene>/ and exposes pure-python /
numpy geometry used by answer_from_memory.py.  No GPU, no LLM here.

Layout file semantics (verified empirically on scene0207_02 / 42897528 /
0d2ee665be):
  wall_i=Wall(x1,y1,z1,x2,y2,z2,height,thickness)      metric meters
  door_i=Door(wall_k,cx,cy,cz,width,height)            center position
  window_i=Window(wall_k,cx,cy,cz,width,height)        center position
  bbox_i=Bbox(class,cx,cy,cz,rot_z,sx,sy,sz)           rot_z in RADIANS
                                                       (-3.1416 = pi, -1.5708
                                                       = pi/2), sizes are
                                                       full extents in meters
                                                       quantized to 1/32 m
                                                       (bed 1.97 m, sofa
                                                       2.59 m, walls 2.92 m
                                                       high -- all sane).
The `<scene>_images_layout.txt` file is the METRIC one (wall coords at room
scale, floor near z=0); `<scene>_images_layout_inverse.txt` is in the
SpatialLM native (y-up) frame and is NOT used.

Frame-evidence semantics (verified):
  images/000001.jpg .. 000064.jpg          uniformly sampled, order = time
  <label>_boxes/000013.jpg_boxes.txt       normalized boxes; MAY BE `[]`
                                           (frame jpg saved w/o detection),
                                           so only non-empty box files count
                                           as appearance evidence
  <label>_describe/000013.jpg, <label>_000013.txt   DAM crops/text; sparse
  anno_result_image/<label>/               same *_boxes.txt convention
  sparse/points3D.txt                      100k points, mean track length 1.0
                                           => every 3D point belongs to ONE
                                           source frame (col 9 = IMAGE_ID,
                                           and IMAGE_ID == frame number)
  sparse points are in the pre-alignment (VGGT) frame; the similarity to the
  aligned/layout frame is  X_aligned = s * R_floor @ X_orig + T  with R_floor
  from transformation_parameters.txt and (s, T) recovered from point-cloud
  moments (validated: recovered s matches the recorded `scale:` field on
  scene0645_00 to 6 decimals).
"""

from __future__ import annotations

import ast
import math
import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

FRAME_RE = re.compile(r"(\d{4,8})")

# ---------------------------------------------------------------- layout ----


@dataclass
class Obj:
    """One memory object: a SpatialLM bbox or a door/window pseudo-box."""

    label: str
    cx: float
    cy: float
    cz: float
    rot: float  # radians around z
    sx: float
    sy: float
    sz: float
    kind: str = "bbox"  # bbox | door | window | sweep
    index: int = 0
    conf: float = 1.0        # detector confidence (sweep objects only)
    n_views: int = 0         # multi-view support (sweep objects only)
    first_frame: int = -1    # first sighting frame (sweep objects only)

    @property
    def volume(self) -> float:
        return max(self.sx, 1e-3) * max(self.sy, 1e-3) * max(self.sz, 1e-3)

    @property
    def max_dim(self) -> float:
        return max(self.sx, self.sy, self.sz)

    def corners_xy(self) -> List[Tuple[float, float]]:
        return obb_corners_xy(self.cx, self.cy, self.sx, self.sy, self.rot)

    def z_interval(self) -> Tuple[float, float]:
        return (self.cz - self.sz / 2.0, self.cz + self.sz / 2.0)


@dataclass
class Layout:
    walls: List[dict] = field(default_factory=list)
    doors: List[Obj] = field(default_factory=list)
    windows: List[Obj] = field(default_factory=list)
    boxes: List[Obj] = field(default_factory=list)


def _wall_angle(w: dict) -> float:
    return math.atan2(w["y2"] - w["y1"], w["x2"] - w["x1"])


def parse_layout(path: str) -> Layout:
    """Parse a SpatialLM metric layout txt (see module docstring)."""
    lay = Layout()
    if not os.path.isfile(path):
        return lay
    with open(path) as f:
        for line in f:
            line = line.strip()
            m = re.match(r"^(\w+)=(Wall|Door|Window|Bbox)\((.*)\)$", line)
            if not m:
                continue
            _, typ, args_s = m.groups()
            args = [a.strip() for a in args_s.split(",")]
            try:
                if typ == "Wall":
                    v = [float(a) for a in args[:8]]
                    lay.walls.append(dict(x1=v[0], y1=v[1], z1=v[2],
                                          x2=v[3], y2=v[4], z2=v[5],
                                          height=v[6], thickness=v[7]))
                elif typ in ("Door", "Window"):
                    wall_ref = args[0]
                    v = [float(a) for a in args[1:6]]
                    lst = lay.doors if typ == "Door" else lay.windows
                    widx = None
                    wm = re.match(r"wall_(\d+)$", wall_ref)
                    if wm:
                        widx = int(wm.group(1))
                    lst.append(Obj(label=typ.lower(), cx=v[0], cy=v[1],
                                   cz=v[2], rot=0.0, sx=v[3], sy=0.1,
                                   sz=v[4], kind=typ.lower(), index=len(lst)))
                    # rotation fixed after all walls parsed (below)
                    lst[-1]._wall_idx = widx  # type: ignore[attr-defined]
                elif typ == "Bbox":
                    cls = args[0]
                    v = [float(a) for a in args[1:8]]
                    lay.boxes.append(Obj(label=cls, cx=v[0], cy=v[1], cz=v[2],
                                         rot=v[3], sx=v[4], sy=v[5], sz=v[6],
                                         kind="bbox", index=len(lay.boxes)))
            except (ValueError, IndexError):
                continue
    # orient doors/windows along their wall
    for lst in (lay.doors, lay.windows):
        for o in lst:
            widx = getattr(o, "_wall_idx", None)
            if widx is not None and widx < len(lay.walls):
                o.rot = _wall_angle(lay.walls[widx])
    return lay


# ------------------------------------------------------------------- PLY ----

_PLY_DTYPES = {
    "double": "<f8", "float64": "<f8", "float": "<f4", "float32": "<f4",
    "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
    "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
}


def load_ply_xyz(path: str) -> Optional[np.ndarray]:
    """Minimal binary-little-endian PLY vertex reader -> (N,3) float64 xyz."""
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        header: List[str] = []
        while True:
            line = f.readline()
            if not line:
                return None
            header.append(line.decode("ascii", "replace").strip())
            if header[-1] == "end_header":
                break
        n_vertex = 0
        fields: List[Tuple[str, str]] = []
        in_vertex = False
        fmt_ok = False
        for h in header:
            if h.startswith("format"):
                fmt_ok = "binary_little_endian" in h
            elif h.startswith("element"):
                parts = h.split()
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    n_vertex = int(parts[2])
            elif h.startswith("property") and in_vertex:
                _, dt, name = h.split()[:3]
                fields.append((name, _PLY_DTYPES.get(dt, "<f4")))
        if not fmt_ok or n_vertex == 0 or not fields:
            return _load_ply_open3d(path)
        dtype = np.dtype(fields)
        buf = f.read(dtype.itemsize * n_vertex)
        if len(buf) < dtype.itemsize * n_vertex:
            n_vertex = len(buf) // dtype.itemsize
        arr = np.frombuffer(buf[: dtype.itemsize * n_vertex], dtype=dtype)
        try:
            return np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)
        except (KeyError, ValueError):
            return _load_ply_open3d(path)


def _load_ply_open3d(path: str) -> Optional[np.ndarray]:
    try:
        import open3d as o3d

        pc = o3d.io.read_point_cloud(path)
        pts = np.asarray(pc.points)
        return pts if len(pts) else None
    except Exception:
        return None


# -------------------------------------------------------------- geometry ----


def obb_corners_xy(cx: float, cy: float, sx: float, sy: float,
                   rot: float) -> List[Tuple[float, float]]:
    hx, hy = sx / 2.0, sy / 2.0
    c, s = math.cos(rot), math.sin(rot)
    out = []
    for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        x, y = dx * hx, dy * hy
        out.append((cx + c * x - s * y, cy + s * x + c * y))
    return out


def _sat_separated(A: Sequence[Tuple[float, float]],
                   B: Sequence[Tuple[float, float]]) -> bool:
    """True if a separating axis exists between convex polygons A and B."""
    for poly in (A, B):
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            nx, ny = -(y2 - y1), (x2 - x1)
            pa = [nx * px + ny * py for px, py in A]
            pb = [nx * px + ny * py for px, py in B]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return True
    return False


def _seg_seg_dist(p1, p2, p3, p4) -> float:
    """Min distance between 2D segments p1p2 and p3p4."""

    def clamp(t):
        return max(0.0, min(1.0, t))

    def pt_seg(px, py, ax, ay, bx, by):
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else clamp(((px - ax) * dx + (py - ay) * dy) / L2)
        qx, qy = ax + t * dx, ay + t * dy
        return math.hypot(px - qx, py - qy)

    return min(
        pt_seg(p1[0], p1[1], p3[0], p3[1], p4[0], p4[1]),
        pt_seg(p2[0], p2[1], p3[0], p3[1], p4[0], p4[1]),
        pt_seg(p3[0], p3[1], p1[0], p1[1], p2[0], p2[1]),
        pt_seg(p4[0], p4[1], p1[0], p1[1], p2[0], p2[1]),
    )


def rect_dist_2d(A: Sequence[Tuple[float, float]],
                 B: Sequence[Tuple[float, float]]) -> float:
    """Min distance between two convex quads; 0 if they intersect/contain."""
    if not _sat_separated(A, B):
        return 0.0
    best = float("inf")
    n, m = len(A), len(B)
    for i in range(n):
        for j in range(m):
            d = _seg_seg_dist(A[i], A[(i + 1) % n], B[j], B[(j + 1) % m])
            if d < best:
                best = d
    return best


def surface_distance(a: Obj, b: Obj) -> float:
    """Exact closest-surface distance between two z-rotated boxes (meters)."""
    dxy = rect_dist_2d(a.corners_xy(), b.corners_xy())
    alo, ahi = a.z_interval()
    blo, bhi = b.z_interval()
    dz = max(0.0, blo - ahi, alo - bhi)
    return math.hypot(dxy, dz)


def center_distance(a: Obj, b: Obj) -> float:
    return math.sqrt((a.cx - b.cx) ** 2 + (a.cy - b.cy) ** 2 + (a.cz - b.cz) ** 2)


def egocentric_angle_deg(a_xy, b_xy, c_xy) -> Optional[float]:
    """Angle of C seen from A when facing B. +left / -right, 0 = dead ahead."""
    fx, fy = b_xy[0] - a_xy[0], b_xy[1] - a_xy[1]
    if math.hypot(fx, fy) < 1e-9:
        return None
    vx, vy = c_xy[0] - a_xy[0], c_xy[1] - a_xy[1]
    fwd = vx * fx + vy * fy
    left = vx * (-fy) + vy * fx
    if abs(fwd) < 1e-12 and abs(left) < 1e-12:
        return None
    return math.degrees(math.atan2(left, fwd))


def heading_angle_deg(heading_xy, target_vec_xy) -> Optional[float]:
    """Signed angle from a heading vector to a target vector (+left/-right)."""
    hx, hy = heading_xy
    if math.hypot(hx, hy) < 1e-9:
        return None
    vx, vy = target_vec_xy
    if math.hypot(vx, vy) < 1e-9:
        return None
    fwd = vx * hx + vy * hy
    left = vx * (-hy) + vy * hx
    return math.degrees(math.atan2(left, fwd))


# --------------------------------------------------------- hulls / areas ----


def convex_hull(points: np.ndarray) -> List[Tuple[float, float]]:
    """Andrew monotone chain over (N,2) points -> CCW hull vertex list."""
    pts = sorted(set(map(tuple, np.round(points, 4))))
    if len(pts) <= 2:
        return list(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[Tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: List[Tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def polygon_area(poly: Sequence[Tuple[float, float]]) -> float:
    if len(poly) < 3:
        return 0.0
    s = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def grid_filter_xy(points_xy: np.ndarray, cell: float = 0.10,
                   min_pts: int = 3) -> np.ndarray:
    """Drop isolated flyer points: keep points in cells holding >= min_pts."""
    if len(points_xy) == 0:
        return points_xy
    ij = np.floor(points_xy / cell).astype(np.int64)
    _, inv, counts = np.unique(ij, axis=0, return_inverse=True,
                               return_counts=True)
    return points_xy[counts[inv] >= min_pts]


def grid_occupancy_area(points_xy: np.ndarray, cell: float = 0.15,
                        min_pts: int = 2) -> float:
    if len(points_xy) == 0:
        return 0.0
    ij = np.floor(points_xy / cell).astype(np.int64)
    _, counts = np.unique(ij, axis=0, return_counts=True)
    return float((counts >= min_pts).sum()) * cell * cell


# --------------------------------------------- alignment / sparse tracks ----


def read_transform_params(scene_dir: str) -> Optional[dict]:
    """Parse transformation_parameters.txt -> {R (3,3), floor_z, scale?}."""
    p = os.path.join(scene_dir, "transformation_parameters.txt")
    if not os.path.isfile(p):
        return None
    out: dict = {}
    try:
        for line in open(p):
            k, _, v = line.partition(":")
            k, v = k.strip(), v.strip()
            if k == "R_floor":
                out["R"] = np.array(ast.literal_eval(v), dtype=np.float64)
            elif k in ("floor_z", "best_angle", "scale"):
                out[k] = float(v)
    except (OSError, ValueError, SyntaxError):
        return None
    return out if "R" in out else None


def read_points3d_tracks(scene_dir: str):
    """points3D.txt -> (xyz (N,3) in the ORIGINAL frame, frame_id (N,)).

    Every point has track length 1: column 9 is its source IMAGE_ID which
    equals the frame number of images/00000K.jpg (verified).
    """
    p = os.path.join(scene_dir, "sparse", "points3D.txt")
    if not os.path.isfile(p):
        return None, None
    xyz, fid = [], []
    try:
        with open(p) as f:
            for line in f:
                if line.startswith("#"):
                    continue
                t = line.split()
                if len(t) >= 10:
                    xyz.append((float(t[1]), float(t[2]), float(t[3])))
                    fid.append(int(t[8]))
    except (OSError, ValueError):
        return None, None
    if not xyz:
        return None, None
    return np.array(xyz), np.array(fid, dtype=np.int64)


# ---------------------------------------------------------- scene memory ----


# Sweep augmentation switch. Read from the environment so that worker
# processes (which re-import this module) inherit the setting.
USE_SWEEP = os.environ.get("SPATIALMEM_NO_SWEEP", "") != "1"


def _frame_index(v) -> int:
    """Frame id from an int or a filename such as 000038.jpg."""
    if isinstance(v, (int, float)):
        return int(v)
    if isinstance(v, str):
        m = re.search(r"(\d{3,8})", v)
        if m:
            return int(m.group(1))
    return -1


def parse_sweep(path: str) -> List[Obj]:
    """Open-vocabulary detection-sweep objects (v2 augmentation layer).

    Axis-aligned boxes in the SAME metric frame as the SpatialLM layout;
    already suppressed against same-class layout boxes upstream, so layout
    and sweep objects can be pooled without double counting."""
    if not os.path.isfile(path):
        return []
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception:
        return []
    out: List[Obj] = []
    for i, o in enumerate(data.get("objects", [])):
        try:
            cx, cy, cz = (float(v) for v in o["center"])
            sx, sy, sz = (float(v) for v in o["size"])
        except (KeyError, TypeError, ValueError):
            continue
        out.append(Obj(label=str(o.get("label", "")).strip().lower(),
                       cx=cx, cy=cy, cz=cz, rot=0.0,
                       sx=max(sx, 1e-3), sy=max(sy, 1e-3), sz=max(sz, 1e-3),
                       kind="sweep", index=i,
                       conf=float(o.get("conf", 0.0)),
                       n_views=int(o.get("n_views", 0)),
                       first_frame=_frame_index(o.get("first_frame"))))
    return out


class SceneMemory:
    """All memory artifacts of one scene, lazily loaded."""

    def __init__(self, scene_dir: str):
        self.scene_dir = scene_dir
        self.scene = os.path.basename(scene_dir.rstrip("/"))
        self.layout = parse_layout(
            os.path.join(scene_dir, f"{self.scene}_images_layout.txt"))
        self.sweep: List[Obj] = (
            parse_sweep(os.path.join(scene_dir,
                                     f"{self.scene}_sweep_objects.json"))
            if USE_SWEEP else [])
        self._ply: Optional[np.ndarray] = None
        self._ply_loaded = False
        self._evidence: Optional[Dict[str, List[int]]] = None
        self._sim_counts: Optional[Dict[str, int]] = None
        self._descriptions: Optional[Dict[str, str]] = None
        self._track_firsts: Optional[Dict[str, int]] = None
        self._transform_note: Optional[str] = None
        self._describe_texts: Optional[Dict[str, Dict[int, str]]] = None

    # ---- label vocabulary / objects ----

    @property
    def labels(self) -> List[str]:
        vocab = {b.label for b in self.layout.boxes}
        vocab |= {o.label for o in getattr(self, "sweep", [])}
        vocab |= set(self.evidence_frames().keys())
        if self.layout.doors:
            vocab.add("door")
        if self.layout.windows:
            vocab.add("window")
        return sorted(vocab)

    def instances(self, labels: Sequence[str],
                  prefer_layout: bool = False) -> List[Obj]:
        """Matching objects, layout first then sweep.

        prefer_layout=True returns only layout objects when any exist: the
        sweep boxes come from sparse-correspondence lifting and are cruder,
        so metric-extent questions should not see them unless nothing else
        matches."""
        lset = set(labels)
        out = [b for b in self.layout.boxes if b.label in lset]
        if "door" in lset:
            out.extend(self.layout.doors)
        if "window" in lset:
            out.extend(self.layout.windows)
        if prefer_layout and out:
            return out
        out.extend(o for o in getattr(self, "sweep", [])
                   if o.label in lset)
        return out

    def count(self, labels: Sequence[str]) -> int:
        """Honest instance count from memory: layout boxes (+doors/windows),
        raised to the max number of simultaneous per-frame detections, raised
        to 1 if only describe/crop evidence exists for a matched label."""
        n = len(self.instances(labels))
        sim = self.sim_counts()
        ev = self.evidence_frames()
        for lab in labels:
            n = max(n, sim.get(lab, 0))
            if lab in ev and ev[lab]:
                n = max(n, 1)
        return n

    # ---- point cloud ----

    @property
    def points(self) -> Optional[np.ndarray]:
        if not self._ply_loaded:
            self._ply = load_ply_xyz(
                os.path.join(self.scene_dir, f"{self.scene}_images_aligned.ply"))
            self._ply_loaded = True
        return self._ply

    def floor_points_xy(self, band_below: float = 0.25,
                        band_above: float = 0.30) -> Optional[np.ndarray]:
        """xy of points near the floor.  Floor height is anchored at the 5th
        z-percentile (floors are only approximately at z=0 across scenes:
        c4c04e6d6c has its floor near z=-0.75)."""
        pts = self.points
        if pts is None or len(pts) < 50:
            return None
        z = pts[:, 2]
        z0 = float(np.percentile(z, 5))
        sel = (z >= z0 - band_below) & (z <= z0 + band_above)
        return pts[sel][:, :2]

    def room_area(self) -> dict:
        """Floor-area estimates (m^2), all lower bounds of the true area:
          walls  -- convex hull of SpatialLM wall endpoints (misses undetected
                    walls),
          allpts -- convex hull of ALL flyer-filtered cloud points in xy
                    (misses unscanned parts of the room),
          hull   -- convex hull of near-floor points only (weakest: floors
                    are heavily occluded by furniture),
          grid   -- occupancy area (diagnostic only).
        The recommended estimate is max(walls, allpts): the tightest
        available lower bound (see answer_from_memory.handle_room_size)."""
        out = dict(hull=None, hull_raw=None, grid=None, walls=None,
                   allpts=None, n_floor_pts=0)
        wall_pts = []
        for w in self.layout.walls:
            wall_pts.append((w["x1"], w["y1"]))
            wall_pts.append((w["x2"], w["y2"]))
        if len(wall_pts) >= 3:
            out["walls"] = polygon_area(convex_hull(np.array(wall_pts)))
        pts = self.points
        if pts is not None and len(pts) >= 100:
            axy = grid_filter_xy(pts[:, :2], cell=0.10, min_pts=5)
            if len(axy) >= 20:
                out["allpts"] = polygon_area(convex_hull(axy))
        fxy = self.floor_points_xy()
        if fxy is not None and len(fxy) >= 20:
            out["n_floor_pts"] = int(len(fxy))
            out["hull_raw"] = polygon_area(convex_hull(fxy))
            filt = grid_filter_xy(fxy, cell=0.10, min_pts=3)
            if len(filt) >= 20:
                out["hull"] = polygon_area(convex_hull(filt))
            else:
                out["hull"] = out["hull_raw"]
            out["grid"] = grid_occupancy_area(fxy, cell=0.15, min_pts=2)
        return out

    # ---- per-frame evidence (appearance order / counting) ----

    def _scan_evidence(self):
        """Populate _evidence (label -> sorted frame ids with REAL evidence)
        and _sim_counts (label -> max simultaneous boxes in one frame).

        Real evidence per frame:
          * a `*_boxes.txt` in `<label>_boxes/` or `anno_result_image/<label>/`
            that parses to a NON-EMPTY list (empty `[]` files exist and mean
            "frame saved, nothing detected" -- they do NOT count), or
          * any frame-numbered file in `<label>_describe/` (DAM crops/text
            are only written for real detections).
        """
        ev: Dict[str, set] = {}
        sim: Dict[str, int] = {}

        def add_boxfile(label: str, path: str, fn: str):
            m = FRAME_RE.search(fn)
            if not m:
                return
            try:
                with open(path) as f:
                    data = ast.literal_eval(f.read().strip() or "[]")
            except (OSError, ValueError, SyntaxError):
                data = []
            if isinstance(data, list) and len(data) > 0:
                ev.setdefault(label, set()).add(int(m.group(1)))
                sim[label] = max(sim.get(label, 0), len(data))

        try:
            entries = os.listdir(self.scene_dir)
        except OSError:
            entries = []
        for d in entries:
            full = os.path.join(self.scene_dir, d)
            if not os.path.isdir(full):
                continue
            if d.endswith("_boxes"):
                label = d[: -len("_boxes")]
                for fn in os.listdir(full):
                    if fn.endswith("_boxes.txt"):
                        add_boxfile(label, os.path.join(full, fn), fn)
            elif d.endswith("_describe"):
                label = d[: -len("_describe")]
                for fn in os.listdir(full):
                    m = FRAME_RE.search(fn)
                    if m:
                        ev.setdefault(label, set()).add(int(m.group(1)))
        anno = os.path.join(self.scene_dir, "anno_result_image")
        if os.path.isdir(anno):
            for label in os.listdir(anno):
                sub = os.path.join(anno, label)
                if not os.path.isdir(sub):
                    continue
                for fn in os.listdir(sub):
                    if fn.endswith("_boxes.txt"):
                        add_boxfile(label, os.path.join(sub, fn), fn)
        self._evidence = {k: sorted(v) for k, v in ev.items()}
        self._sim_counts = sim

    def evidence_frames(self) -> Dict[str, List[int]]:
        if self._evidence is None:
            self._scan_evidence()
        return self._evidence

    def sim_counts(self) -> Dict[str, int]:
        if self._sim_counts is None:
            self._scan_evidence()
        return self._sim_counts

    # ---- sparse-track first appearance ----

    def track_first_frames(self, min_pts: int = 8,
                           expand: float = 0.10) -> Dict[str, int]:
        """label -> first frame whose OWN sparse points land inside any
        instance box of that label (>= min_pts points in that single frame).

        Every sparse point belongs to exactly one source frame, so this is
        direct, occlusion-aware "the camera saw this object surface" evidence
        recovered purely from the memory (no detector involved)."""
        if self._track_firsts is not None:
            return self._track_firsts
        firsts: Dict[str, int] = {}
        xyz, pfid = read_points3d_tracks(self.scene_dir)
        tr = read_transform_params(self.scene_dir)
        if xyz is None or tr is None or not self.layout.boxes:
            self._track_firsts = firsts
            return firsts
        # moment-based similarity to the aligned/layout frame
        ali = self.points
        if ali is None or len(ali) < 100:
            self._track_firsts = firsts
            return firsts
        ro = (tr["R"] @ xyz.T).T
        co, ca = ro.mean(0), ali.mean(0)
        so = float(np.sqrt(((ro - co) ** 2).sum(1).mean()))
        sa = float(np.sqrt(((ali - ca) ** 2).sum(1).mean()))
        if so < 1e-9:
            self._track_firsts = firsts
            return firsts
        s = sa / so
        rec = tr.get("scale")
        if rec and abs(s / rec - 1.0) > 0.05:
            self._transform_note = (f"moment scale {s:.3f} vs recorded "
                                    f"{rec:.3f}; using recorded")
            s = rec
        T = ca - s * co
        P = s * ro + T

        by_label: Dict[str, List[Obj]] = {}
        for b in self.layout.boxes:
            by_label.setdefault(b.label, []).append(b)
        for label, objs in by_label.items():
            inside = np.zeros(len(P), dtype=bool)
            for o in objs:
                c, sn = math.cos(-o.rot), math.sin(-o.rot)
                dx, dy = P[:, 0] - o.cx, P[:, 1] - o.cy
                lx = c * dx - sn * dy
                ly = sn * dx + c * dy
                m = ((np.abs(lx) <= o.sx / 2 + expand)
                     & (np.abs(ly) <= o.sy / 2 + expand)
                     & (np.abs(P[:, 2] - o.cz) <= o.sz / 2 + expand))
                inside |= m
            if not inside.any():
                continue
            fids, counts = np.unique(pfid[inside], return_counts=True)
            hit = fids[counts >= min_pts]
            if len(hit):
                firsts[label] = int(hit.min())
        self._track_firsts = firsts
        return firsts

    def first_appearance(self, labels: Sequence[str]) -> Optional[int]:
        """First frame with ANY appearance evidence for any of the labels:
        min over (a) sparse-track points inside the object box and (b)
        per-frame detector evidence files."""
        ev = self.evidence_frames()
        tf = self.track_first_frames()
        firsts = [ev[l][0] for l in labels if l in ev and ev[l]]
        firsts += [tf[l] for l in labels if l in tf]
        lset = set(labels)
        firsts += [o.first_frame for o in getattr(self, "sweep", [])
                   if o.label in lset and o.first_frame >= 0]
        return min(firsts) if firsts else None

    # ---- per-frame describe texts (secondary appearance evidence) ----

    def describe_texts(self) -> Dict[str, Dict[int, str]]:
        """label -> {frame -> DAM text}.  Sources: `<label>_describe/
        <label>_NNNNNN.txt` files and the aggregate `*descriptions.txt`
        files whose lines are prefixed 'NNNNNN: '."""
        if getattr(self, "_describe_texts", None) is not None:
            return self._describe_texts
        out: Dict[str, Dict[int, str]] = {}
        try:
            entries = os.listdir(self.scene_dir)
        except OSError:
            entries = []
        line_re = re.compile(r"^(\d{4,8})\s*[:：]\s*(.+)$")
        for d in entries:
            if not d.endswith("_describe"):
                continue
            label = d[: -len("_describe")]
            full = os.path.join(self.scene_dir, d)
            per = out.setdefault(label, {})
            for fn in sorted(os.listdir(full)):
                if not fn.endswith(".txt"):
                    continue
                path = os.path.join(full, fn)
                try:
                    with open(path) as f:
                        content = f.read()
                except OSError:
                    continue
                m = FRAME_RE.search(fn)
                if m:  # per-frame file
                    fr = int(m.group(1))
                    per[fr] = (per.get(fr, "") + " " + content.strip()).strip()
                else:  # aggregate file with 'NNNNNN: text' lines
                    for line in content.splitlines():
                        lm = line_re.match(line.strip())
                        if lm:
                            fr = int(lm.group(1))
                            per[fr] = (per.get(fr, "") + " "
                                       + lm.group(2).strip()).strip()
        self._describe_texts = out
        return out

    @staticmethod
    def _mention_patterns(variants: Sequence[str]) -> List[re.Pattern]:
        pats: List[re.Pattern] = []
        seen = set()
        for v in variants:
            v = v.strip().lower().replace("_", " ")
            for base in {v, v[:-1] if v.endswith("s") else v}:
                if base and base not in seen:
                    seen.add(base)
                    pats.append(re.compile(r"\b" + re.escape(base) + r"s?\b",
                                           re.I))
        return pats

    def mention_first_frame(self, variants: Sequence[str]) -> Optional[int]:
        """First frame whose DAM text (any label) mentions one of `variants`
        (word-boundary, optional plural s).  Weak textual evidence used only
        when a category has no detection/track evidence."""
        pats = self._mention_patterns(variants)
        if not pats:
            return None
        best: Optional[int] = None
        for _, frames in self.describe_texts().items():
            for fr, text in frames.items():
                if best is not None and fr >= best:
                    continue
                if any(p.search(text) for p in pats):
                    best = fr
        return best

    def mention_labels(self, variants: Sequence[str]) -> List[str]:
        """Labels whose DAM texts mention one of `variants` -- used as
        location hints for entities absent from the layout ('tv' mentioned
        in tv_cabinet descriptions => tv is on/near the tv_cabinet)."""
        pats = self._mention_patterns(variants)
        if not pats:
            return []
        out = []
        for label, frames in self.describe_texts().items():
            blob = " ".join(frames.values())
            if any(p.search(blob) for p in pats):
                out.append(label)
        return sorted(out)

    # ---- descriptions ----

    def descriptions(self) -> Dict[str, str]:
        """label -> one DAM description snippet (first available)."""
        if self._descriptions is not None:
            return self._descriptions
        desc: Dict[str, str] = {}
        try:
            entries = os.listdir(self.scene_dir)
        except OSError:
            entries = []
        for d in sorted(entries):
            if not d.endswith("_describe"):
                continue
            label = d[: -len("_describe")]
            full = os.path.join(self.scene_dir, d)
            for fn in sorted(os.listdir(full)):
                if fn.endswith(".txt"):
                    try:
                        with open(os.path.join(full, fn)) as f:
                            txt = f.read().strip()
                        if txt:
                            desc[label] = txt[:300]
                            break
                    except OSError:
                        continue
        self._descriptions = desc
        return desc

    # ---- serialization for LLM fallbacks ----

    def serialize_layout(self, max_desc: int = 0) -> str:
        L = self.layout
        lines = ["Metric coordinates in meters; z is up; floor near the "
                 "lowest z values."]
        lines.append("WALLS (segments x1,y1 -> x2,y2, height):")
        for i, w in enumerate(L.walls):
            lines.append(f"  wall_{i}: ({w['x1']:.2f},{w['y1']:.2f}) -> "
                         f"({w['x2']:.2f},{w['y2']:.2f}) h={w['height']:.2f}")
        if L.doors:
            lines.append("DOORS (center x,y,z, width, height, on wall):")
            for i, d in enumerate(L.doors):
                widx = getattr(d, "_wall_idx", None)
                lines.append(f"  door_{i}: ({d.cx:.2f},{d.cy:.2f},{d.cz:.2f}) "
                             f"w={d.sx:.2f} h={d.sz:.2f} wall={widx}")
        if L.windows:
            lines.append("WINDOWS (center x,y,z, width, height):")
            for i, wd in enumerate(L.windows):
                lines.append(f"  window_{i}: ({wd.cx:.2f},{wd.cy:.2f},"
                             f"{wd.cz:.2f}) w={wd.sx:.2f} h={wd.sz:.2f}")
        lines.append("OBJECTS (class, center x,y,z, size sx,sy,sz, "
                     "rotation_z rad):")
        for b in L.boxes:
            lines.append(f"  {b.label}: ({b.cx:.2f},{b.cy:.2f},{b.cz:.2f}) "
                         f"size=({b.sx:.2f},{b.sy:.2f},{b.sz:.2f}) "
                         f"rot={b.rot:.2f}")
        if max_desc > 0:
            desc = self.descriptions()
            if desc:
                lines.append("OBJECT DESCRIPTIONS:")
                for k, v in list(desc.items())[:max_desc]:
                    lines.append(f"  {k}: {v[:200]}")
        return "\n".join(lines)


def scene_ok(scene_dir: str) -> bool:
    """True if the scene's build_report.json exists and says status ok."""
    import json

    p = os.path.join(scene_dir, "build_report.json")
    if not os.path.isfile(p):
        return False
    try:
        with open(p) as f:
            return json.load(f).get("status") == "ok"
    except (OSError, ValueError):
        return False
