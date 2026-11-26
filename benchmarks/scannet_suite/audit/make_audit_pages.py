#!/usr/bin/env python3
"""
make_audit_pages.py — build self-contained HTML pages for human audit of
auto-generated GT episodes (12 ScanNet scenes).

Per scene:
  - relation + retrieval samples come from <scene>_verify.csv (already 20% seeded).
  - description items: first 15 rows of the CSV description section.
For every audited object we pick the best camera frame(s) by projecting the
axis-aligned 3D box into candidate frames (every 5th posed image), ranking by
projected visible area * in-frame fraction, with a depth-based occlusion check.
Crops (box drawn) are embedded as base64 JPEG into one HTML per scene.

Results schema is compatible with eval/gt/verify_results.json:
  key "<scene>|rel|<A>|<B>|<relation_gt>"  -> {verdict, corr, query, gt}
  key "<scene>|ret|<target>"               -> {verdict, corr, query, gt}
  key "<scene>|desc|<object>"              -> {verdict, corr, query, gt, color:[...]}
verdicts: ok / no / fix (desc additionally uses "skip" for unrenderable items).

Usage:
  python make_audit_pages.py [--scenes scene0207_02 ...] [--sanity]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
from spatialmem import paths  # noqa: E402

import os, sys, csv, json, math, base64, argparse
import numpy as np
import cv2

GT_DIR   = paths.SUITE_GT
IMG_ROOT = paths.SCANNET_POSED
GT_BOX_JSON = paths.SCANNET_GT_BOXES
OUT_DIR  = paths.AUDIT

FRAME_STRIDE = 5          # take every 5th available posed frame
N_DESC       = 15         # description items kept per scene
MAX_DIM      = 480        # crop max dimension (px)
JPEG_Q       = 70
MIN_INFRAME_FRAC = 0.15   # minimum in-frame fraction to accept a frame
MARGIN       = 0.30       # crop margin around projected 2D box
MIN_CROP     = 260        # minimum crop side in source pixels

BOX_COLOR   = (60, 220, 60)    # BGR green
LABEL_BG    = (30, 30, 30)


# ---------------------------------------------------------------- geometry --
def load_matrix(path):
    return np.loadtxt(path).reshape(4, 4)


class SceneFrames:
    """Lazy access to posed frames of one scene."""

    def __init__(self, scene):
        self.dir = os.path.join(IMG_ROOT, scene)
        self.K = load_matrix(os.path.join(self.dir, "intrinsic.txt"))
        self.axis_align = load_matrix(os.path.join(self.dir, "axis_align_matrix.txt"))
        self.align_inv = np.linalg.inv(self.axis_align)
        names = sorted(f[:-4] for f in os.listdir(self.dir) if f.endswith(".jpg"))
        self.frames = []      # (name, world2cam 4x4)
        for name in names[::FRAME_STRIDE]:
            pose = load_matrix(os.path.join(self.dir, name + ".txt"))
            if not np.all(np.isfinite(pose)):
                continue
            self.frames.append((name, np.linalg.inv(pose)))
        img0 = cv2.imread(os.path.join(self.dir, names[0] + ".jpg"))
        self.h, self.w = img0.shape[:2]
        self._img_cache, self._depth_cache = {}, {}

    def image(self, name):
        if name not in self._img_cache:
            self._img_cache = {name: cv2.imread(os.path.join(self.dir, name + ".jpg"))}
        return self._img_cache[name]

    def depth(self, name):
        if name not in self._depth_cache:
            d = cv2.imread(os.path.join(self.dir, name + ".png"), cv2.IMREAD_UNCHANGED)
            if len(self._depth_cache) > 200:
                self._depth_cache = {}
            self._depth_cache[name] = d
        return self._depth_cache[name]


def box_corners(box):
    c = np.asarray(box["center"], float)
    s = np.asarray(box["size"], float) / 2.0
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return c + signs * s   # (8,3) in axis-ALIGNED world


BOX_EDGES = [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7),
             (0, 4), (1, 5), (2, 6), (3, 7)]


def project_box(sf, box, w2c):
    """Project axis-aligned box into one frame. Returns (uv 8x2, z 8) or None."""
    pts = box_corners(box)                                   # aligned world
    h = np.hstack([pts, np.ones((8, 1))])
    un = (sf.align_inv @ h.T).T[:, :3]                       # UNALIGNED world
    cam = (w2c @ np.hstack([un, np.ones((8, 1))]).T).T[:, :3]
    z = cam[:, 2]
    if z.min() < 0.05:
        return None
    fx, fy, cx, cy = sf.K[0, 0], sf.K[1, 1], sf.K[0, 2], sf.K[1, 2]
    uv = np.stack([fx * cam[:, 0] / z + cx, fy * cam[:, 1] / z + cy], axis=1)
    return uv, z


def occlusion_visibility(sf, name, uv, z):
    """Cheap depth check: is the box center region visible (not occluded)?"""
    d = sf.depth(name)
    if d is None:
        return 1.0
    dh, dw = d.shape[:2]
    u = float(np.clip(uv[:, 0].mean() * dw / sf.w, 4, dw - 5))
    v = float(np.clip(uv[:, 1].mean() * dh / sf.h, 4, dh - 5))
    patch = d[int(v) - 4:int(v) + 5, int(u) - 4:int(u) + 5].astype(float) / 1000.0
    patch = patch[patch > 0.05]
    if patch.size == 0:
        return 1.0
    z_near = float(z.min())
    return 1.0 if float(np.median(patch)) >= z_near - 0.30 else 0.25


def score_frame(sf, box, name, w2c):
    pr = project_box(sf, box, w2c)
    if pr is None:
        return None
    uv, z = pr
    x0, y0 = uv.min(axis=0)
    x1, y1 = uv.max(axis=0)
    full = max(x1 - x0, 1.0) * max(y1 - y0, 1.0)
    cx0, cy0 = max(x0, 0), max(y0, 0)
    cx1, cy1 = min(x1, sf.w), min(y1, sf.h)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    clip = (cx1 - cx0) * (cy1 - cy0)
    frac = clip / full
    if frac < MIN_INFRAME_FRAC:
        return None
    score = clip * frac * occlusion_visibility(sf, name, uv, z)
    return {"name": name, "score": score, "uv": uv, "bbox": (x0, y0, x1, y1)}


def best_frames(sf, box, k=1, min_sep=4):
    """Top-k frames for a box, forcing viewpoint separation (frame-list index)."""
    scored = []
    for i, (name, w2c) in enumerate(sf.frames):
        r = score_frame(sf, box, name, w2c)
        if r:
            r["i"] = i
            scored.append(r)
    scored.sort(key=lambda r: -r["score"])
    picked = []
    for r in scored:
        if all(abs(r["i"] - p["i"]) >= min_sep for p in picked):
            picked.append(r)
        if len(picked) == k:
            break
    return picked


# --------------------------------------------------------------- rendering --
def render_crop(sf, hit, label, out_png=None):
    img = sf.image(hit["name"]).copy()
    uv = hit["uv"].astype(int)
    for a, b in BOX_EDGES:
        cv2.line(img, tuple(uv[a]), tuple(uv[b]), BOX_COLOR, 3, cv2.LINE_AA)
    x0, y0, x1, y1 = hit["bbox"]
    mw, mh = (x1 - x0) * MARGIN, (y1 - y0) * MARGIN
    x0, y0, x1, y1 = x0 - mw, y0 - mh, x1 + mw, y1 + mh
    if x1 - x0 < MIN_CROP:
        cx = (x0 + x1) / 2; x0, x1 = cx - MIN_CROP / 2, cx + MIN_CROP / 2
    if y1 - y0 < MIN_CROP:
        cy = (y0 + y1) / 2; y0, y1 = cy - MIN_CROP / 2, cy + MIN_CROP / 2
    x0, y0 = int(max(x0, 0)), int(max(y0, 0))
    x1, y1 = int(min(x1, sf.w)), int(min(y1, sf.h))
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    scale = MAX_DIM / max(crop.shape[:2])
    if scale < 1.0:
        crop = cv2.resize(crop, (max(int(crop.shape[1] * scale), 1),
                                 max(int(crop.shape[0] * scale), 1)),
                          interpolation=cv2.INTER_AREA)
    cv2.rectangle(crop, (0, 0), (10 + 9 * len(label), 24), LABEL_BG, -1)
    cv2.putText(crop, label, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (240, 240, 240), 1, cv2.LINE_AA)
    if out_png:
        cv2.imwrite(out_png, crop)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


# ------------------------------------------------------------------- data --
def read_csv_rows(scene):
    rows = []
    with open(os.path.join(GT_DIR, f"{scene}_verify.csv")) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def load_episodes(scene):
    eps = {}
    for task in ("relation", "retrieval", "description"):
        eps[task] = json.load(open(os.path.join(GT_DIR, f"{scene}_{task}.json")))
    return eps


def build_items(scene, gt_boxes):
    """Assemble audit items with crops for one scene."""
    sf = SceneFrames(scene)
    eps = read_csv_rows(scene)
    epj = load_episodes(scene)
    boxes = gt_boxes.get(f"scannet/{scene}", [])

    def box_by_oid(oid):
        if oid is None or oid >= len(boxes):
            return None
        b = boxes[oid]
        return {"center": b[:3], "size": b[3:6]}

    rel_eps = {(f"{e['A']}|{e['B']}", e["query"]): e for e in epj["relation"]}
    ret_eps = {(e["target"], e["query"]): e for e in epj["retrieval"]}
    desc_eps = {e["object"]: e for e in epj["description"]}

    items, no_crop = [], 0
    box_frame_cache = {}

    def crops_for(oid, inline_box, label, k=1):
        nonlocal no_crop
        box = inline_box or box_by_oid(oid)
        if box is None:
            return []
        ck = (round(box["center"][0], 3), round(box["center"][1], 3),
              round(box["center"][2], 3), k)
        if ck not in box_frame_cache:
            box_frame_cache[ck] = best_frames(sf, box, k=k)
        out = []
        for hit in box_frame_cache[ck]:
            uri = render_crop(sf, hit, label)
            if uri:
                out.append({"img": uri, "frame": hit["name"], "label": label})
        return out

    n_desc_kept = 0
    for row in eps:
        task, rid, query, gt = row["task"], row["id"], row["query"], row["gt_proposal"]
        if task == "relation":
            e = rel_eps.get((rid, query))
            if e is None:
                print(f"  [warn] relation row not matched: {rid} / {query[:50]}")
                continue
            key = f"{scene}|rel|{e['A']}|{e['B']}|{e['relation_gt']}"
            crops = (crops_for(e.get("A_objectId"), None, e.get("A_label", e["A"])) +
                     crops_for(e.get("B_objectId"), None, e.get("B_label", e["B"])))
            items.append({"kind": "relation", "key": key, "query": query,
                          "gt": e.get("gt_answer", gt), "crops": crops})
            if not crops:
                no_crop += 1
        elif task == "retrieval":
            e = ret_eps.get((rid, query))
            if e is None:
                print(f"  [warn] retrieval row not matched: {rid} / {query[:50]}")
                continue
            key = f"{scene}|ret|{e['target']}"
            crops = crops_for(e.get("target_objectId"), e.get("target_box"),
                              e.get("target_label", e["target"]))
            items.append({"kind": "retrieval", "key": key, "query": query,
                          "gt": gt, "crops": crops})
            if not crops:
                no_crop += 1
        elif task == "description":
            if n_desc_kept >= N_DESC:
                continue
            e = desc_eps.get(rid)
            if e is None:
                print(f"  [warn] description row not matched: {rid}")
                continue
            n_desc_kept += 1
            key = f"{scene}|desc|{e['object']}"
            crops = crops_for(e.get("objectId"), e.get("box"),
                              e.get("label", e["object"]), k=2)
            items.append({"kind": "description", "key": key,
                          "query": f"What color is the {e.get('label', rid)}?",
                          "gt": gt, "label": e.get("label", rid), "crops": crops})
            if not crops:
                no_crop += 1
    return items, no_crop


# ------------------------------------------------------------------- html --
PAGE_TMPL = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Audit __SCENE__</title>
<style>
 body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#14161a;color:#e8e8e8}
 header{position:sticky;top:0;background:#1d2026;padding:8px 16px;display:flex;gap:14px;align-items:center;z-index:5;border-bottom:1px solid #333}
 header h1{font-size:15px;margin:0;color:#9ecbff}
 #prog{flex:1;font-size:13px;color:#aaa}
 #bar{height:5px;background:#333;border-radius:3px;overflow:hidden;flex:2}
 #barfill{height:100%;background:#2c7;width:0}
 button{border:1px solid #555;background:#262a31;color:#e8e8e8;border-radius:6px;padding:6px 12px;cursor:pointer;font-size:13px}
 button:hover{background:#33383f}
 #card{max-width:1060px;margin:16px auto;padding:0 16px}
 .kind{display:inline-block;font-size:11px;padding:2px 8px;border-radius:4px;margin-right:8px;text-transform:uppercase;letter-spacing:.5px}
 .kind.relation{background:#274060;color:#9ecbff}.kind.retrieval{background:#4a3a15;color:#ffd479}.kind.description{background:#274427;color:#9fdf9f}
 .q{font-size:19px;margin:10px 0 4px;line-height:1.35}
 .gt{font-size:13px;color:#b6b6b6;margin-bottom:10px;white-space:pre-wrap}
 .imgs{display:flex;gap:10px;flex-wrap:wrap;margin:8px 0 14px}
 .imgs figure{margin:0;text-align:center}
 .imgs img{max-height:400px;max-width:480px;border-radius:6px;border:1px solid #333;display:block}
 .imgs figcaption{font-size:12px;color:#999;margin-top:3px}
 .verdict{display:flex;gap:10px;flex-wrap:wrap}
 .verdict button{font-size:15px;padding:10px 18px}
 .verdict button.sel{outline:2px solid #fff}
 .b-ok{background:#1d4d34}.b-no{background:#5a2323}.b-amb{background:#5a4a1d}
 .b-ok.sel{background:#2c7;color:#fff}.b-no.sel{background:#e44;color:#fff}.b-amb.sel{background:#e0a020;color:#111}
 kbd{background:#333;border-radius:3px;padding:1px 6px;font-size:11px;color:#ccc;margin-left:6px}
 .palette{display:flex;gap:8px;flex-wrap:wrap;max-width:820px}
 .chip{border:1px solid #555;border-radius:16px;padding:7px 13px;cursor:pointer;font-size:14px;display:flex;align-items:center;gap:6px;background:#20242a}
 .chip .sw{width:14px;height:14px;border-radius:50%;border:1px solid #888;display:inline-block}
 .chip.sel{outline:2px solid #2c7;background:#173325}
 #other{background:#20242a;color:#eee;border:1px solid #555;border-radius:6px;padding:7px;width:180px;font-size:14px}
 .nav{margin-top:18px;display:flex;gap:10px;align-items:center;color:#888;font-size:12px}
 .note{margin-top:10px}
 .note input{background:#20242a;color:#eee;border:1px solid #555;border-radius:6px;padding:6px;width:420px;font-size:13px}
 .nocrop{padding:18px;background:#33261d;border:1px dashed #a06030;border-radius:8px;color:#e0b080;font-size:14px;margin:8px 0 14px}
 #help{font-size:12px;color:#777;margin-top:22px;line-height:1.7}
 #donebox{display:none;background:#173325;border:1px solid #2c7;border-radius:8px;padding:14px;margin-top:14px;font-size:14px}
</style></head><body>
<header><h1>__SCENE__</h1><div id="prog"></div><div id="bar"><div id="barfill"></div></div>
<button onclick="prev()">◀ prev</button><button onclick="next()">next ▶</button>
<button onclick="exportJSON()" style="background:#1d4d34">⬇ Export results</button></header>
<div id="card"></div>
<script>
const SCENE="__SCENE__";
const ITEMS=__ITEMS__;
const COLORS=[["a","white","#f5f5f5"],["b","black","#222"],["c","gray","#9a9a9a"],["d","brown","#8a5a2b"],
 ["e","beige","#e2d3b3"],["f","red","#d04040"],["g","orange","#e08030"],["h","yellow","#e6d040"],
 ["i","green","#4caf50"],["j","blue","#4a7fd4"],["k","purple","#9060c0"],["l","pink","#e080b0"]];
const LSKEY="audit___SCENE___v1";
let state={idx:0,results:{}};
try{const s=localStorage.getItem(LSKEY); if(s) state=JSON.parse(s);}catch(e){}
if(state.idx>=ITEMS.length) state.idx=ITEMS.length-1;
function save(){localStorage.setItem(LSKEY,JSON.stringify(state));}
function doneCount(){return ITEMS.filter(it=>state.results[resKey(it)]&&state.results[resKey(it)].done).length;}
function resKey(it){return it.key+(it.dup?("#"+it.dup):"");}
// mark duplicate keys (retrieval same target twice) so both cards keep answers
(function(){const seen={};ITEMS.forEach(it=>{if(seen[it.key]!=null){seen[it.key]++;it.dup=seen[it.key];}else seen[it.key]=0;});})();
function setVerdict(it,verdict,corr){
  state.results[resKey(it)]={verdict:verdict,corr:corr||"",query:it.query,gt:it.gt,done:true};
  if(it.kind==="description") state.results[resKey(it)].color=[];
  save();render();setTimeout(next,120);}
function setColors(it,colors,other,advance){
  const e={verdict:colors.length||other?"ok":"skip",corr:other||"",query:it.query,gt:it.gt,
           color:other?colors.concat(["other:"+other]):colors.slice(),done:advance||undefined};
  const old=state.results[resKey(it)]||{};e.done=advance?true:old.done;
  state.results[resKey(it)]=e;save();
  if(advance){render();setTimeout(next,120);}else renderHeader();}
function skipItem(it){state.results[resKey(it)]={verdict:"skip",corr:"no projectable frame",
  query:it.query,gt:it.gt,color:it.kind==="description"?[]:undefined,done:true};save();render();setTimeout(next,120);}
function next(){if(state.idx<ITEMS.length-1){state.idx++;save();render();}else{render(true);}}
function prev(){if(state.idx>0){state.idx--;save();render();}}
function renderHeader(){
  const d=doneCount();
  document.getElementById("prog").textContent=`item ${state.idx+1}/${ITEMS.length} — ${d} done`;
  document.getElementById("barfill").style.width=(100*d/ITEMS.length)+"%";}
function esc(s){return (s||"").replace(/&/g,"&amp;").replace(/</g,"&lt;");}
function render(showDone){
  renderHeader();
  const it=ITEMS[state.idx],res=state.results[resKey(it)]||{};
  let h=`<span class="kind ${it.kind}">${it.kind}</span><span style="color:#777;font-size:12px">${esc(it.key)}</span>`;
  h+=`<div class="q">${esc(it.query)}</div><div class="gt">auto GT: ${esc(it.gt)}</div>`;
  if(it.crops.length){h+=`<div class="imgs">`+it.crops.map(c=>
    `<figure><img src="${c.img}"><figcaption>${esc(c.label)} — frame ${c.frame}</figcaption></figure>`).join("")+`</div>`;}
  else h+=`<div class="nocrop">No projectable frame found for this object — judge from text only, or press <b>0</b> to skip/drop.</div>`;
  if(it.kind==="relation"){
    h+=`<div class="verdict">
      <button class="b-ok ${res.verdict==="ok"?"sel":""}" onclick="setVerdict(ITEMS[state.idx],'ok')">correct<kbd>1</kbd></button>
      <button class="b-no ${res.verdict==="no"&&res.corr==="wrong"?"sel":""}" onclick="setVerdict(ITEMS[state.idx],'no','wrong')">wrong<kbd>2</kbd></button>
      <button class="b-amb ${res.verdict==="no"&&res.corr==="ambiguous"?"sel":""}" onclick="setVerdict(ITEMS[state.idx],'no','ambiguous')">ambiguous / drop<kbd>3</kbd></button></div>`;
  }else if(it.kind==="retrieval"){
    h+=`<div class="verdict">
      <button class="b-ok ${res.verdict==="ok"?"sel":""}" onclick="setVerdict(ITEMS[state.idx],'ok')">unique &amp; correct<kbd>1</kbd></button>
      <button class="b-no ${res.verdict==="no"?"sel":""}" onclick="setVerdict(ITEMS[state.idx],'no','wrong/ambiguous')">wrong / ambiguous<kbd>2</kbd></button></div>`;
  }else{
    const sel=(res.color||[]).filter(c=>!c.startsWith("other:"));
    const oth=((res.color||[]).find(c=>c.startsWith("other:"))||"").slice(6);
    h+=`<div class="palette">`+COLORS.map(([k,name,hex])=>
      `<span class="chip ${sel.includes(name)?"sel":""}" data-color="${name}" onclick="toggleChip('${name}')">
       <span class="sw" style="background:${hex}"></span>${name}<kbd>${k}</kbd></span>`).join("")+
      `<input id="other" placeholder="mixed / other…" value="${esc(oth)}" onkeydown="event.stopPropagation();if(event.key==='Enter'){confirmDesc();}" oninput="descChanged()"></div>
      <div class="verdict" style="margin-top:14px">
      <button class="b-ok" onclick="confirmDesc()">confirm &amp; next<kbd>Enter</kbd></button>
      <button class="b-amb" onclick="skipItem(ITEMS[state.idx])">skip<kbd>0</kbd></button></div>`;
  }
  if(it.kind!=="description"&&!it.crops.length)
    h+=`<div class="verdict" style="margin-top:10px"><button class="b-amb" onclick="skipItem(ITEMS[state.idx])">skip (no image)<kbd>0</kbd></button></div>`;
  h+=`<div class="nav">←/→ navigate · verdict keys auto-advance · progress autosaves (localStorage) · Export when finished</div>`;
  if(showDone||doneCount()===ITEMS.length)
    h+=`<div id="donebox" style="display:block">All ${ITEMS.length} items done? Click <b>⬇ Export results</b> (top right) and move the file to <code>&lt;work&gt;/audit/results/</code>.</div>`;
  document.getElementById("card").innerHTML=h;}
function toggleChip(name){
  const it=ITEMS[state.idx],res=state.results[resKey(it)]||{color:[]};
  let sel=(res.color||[]).filter(c=>!c.startsWith("other:"));
  const oth=((res.color||[]).find(c=>c.startsWith("other:"))||"").slice(6);
  if(sel.includes(name)) sel=sel.filter(c=>c!==name); else sel.push(name);
  setColors(it,sel,document.getElementById("other")?document.getElementById("other").value.trim():oth,false);
  render();}
function descChanged(){const it=ITEMS[state.idx];
  const res=state.results[resKey(it)]||{color:[]};
  const sel=(res.color||[]).filter(c=>!c.startsWith("other:"));
  setColors(it,sel,document.getElementById("other").value.trim(),false);}
function confirmDesc(){const it=ITEMS[state.idx];
  const res=state.results[resKey(it)]||{color:[]};
  const sel=(res.color||[]).filter(c=>!c.startsWith("other:"));
  setColors(it,sel,document.getElementById("other").value.trim(),true);}
function exportJSON(){
  const out={};
  ITEMS.forEach(it=>{
    const r=state.results[resKey(it)];if(!r)return;
    const e={verdict:r.verdict,corr:r.corr||"",query:r.query,gt:r.gt};
    if(r.color!==undefined)e.color=r.color;
    if(out[it.key]){ // duplicate downstream key (same retrieval target twice): "no" wins
      if(out[it.key].verdict!=="no"&&e.verdict==="no")out[it.key]=e;
    }else out[it.key]=e;});
  const blob=new Blob([JSON.stringify(out,null,1)],{type:"application/json"});
  const a=document.createElement("a");a.href=URL.createObjectURL(blob);
  a.download=`audit_${SCENE}_results.json`;a.click();}
document.addEventListener("keydown",ev=>{
  if(ev.target.tagName==="INPUT")return;
  const it=ITEMS[state.idx];
  if(ev.key==="ArrowRight"){next();return;} if(ev.key==="ArrowLeft"){prev();return;}
  if(ev.key==="0"){skipItem(it);return;}
  if(it.kind==="relation"){
    if(ev.key==="1")setVerdict(it,"ok");else if(ev.key==="2")setVerdict(it,"no","wrong");
    else if(ev.key==="3")setVerdict(it,"no","ambiguous");}
  else if(it.kind==="retrieval"){
    if(ev.key==="1")setVerdict(it,"ok");else if(ev.key==="2")setVerdict(it,"no","wrong/ambiguous");}
  else{const c=COLORS.find(c=>c[0]===ev.key);
    if(c){toggleChip(c[1]);return;}
    if(ev.key==="Enter"||ev.key===" "){ev.preventDefault();confirmDesc();}
    if(ev.key==="m"){const o=document.getElementById("other");if(o)o.focus();ev.preventDefault();}}});
render();
</script></body></html>
"""

INDEX_TMPL = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>SpatialMem ScanNet-suite GT audit</title>
<style>body{{font-family:-apple-system,Segoe UI,Helvetica,sans-serif;background:#14161a;color:#e8e8e8;max-width:860px;margin:30px auto;padding:0 16px}}
a{{color:#9ecbff}} table{{border-collapse:collapse;width:100%;margin:16px 0}}
td,th{{border:1px solid #333;padding:7px 10px;font-size:14px;text-align:left}}
th{{background:#1d2026}} code{{background:#242830;padding:1px 5px;border-radius:4px}}
li{{margin:5px 0;font-size:14px}}</style></head><body>
<h1>GT audit — 12 ScanNet scenes</h1>
<p>Total: <b>{tot_rel}</b> relation + <b>{tot_ret}</b> retrieval + <b>{tot_desc}</b> description
= <b>{tot}</b> items (~{est_min:.0f} min at 15/15/20&thinsp;s per item).</p>
<table><tr><th>scene</th><th>relation</th><th>retrieval</th><th>description (color)</th><th>no-crop</th><th>page</th></tr>
{rows}</table>
<h2>How to audit</h2>
<ol>
<li>Open a scene page. One item per screen; progress autosaves in the browser (localStorage) — you can close and resume.</li>
<li><b>Relation</b>: <kbd>1</kbd>=correct, <kbd>2</kbd>=wrong, <kbd>3</kbd>=ambiguous/drop (auto-advances).</li>
<li><b>Retrieval</b>: <kbd>1</kbd>=unique &amp; correct, <kbd>2</kbd>=wrong/ambiguous.</li>
<li><b>Description (color)</b>: toggle colors with keys <kbd>a</kbd>–<kbd>l</kbd> (white black gray brown beige red orange yellow green blue purple pink), <kbd>m</kbd> focuses the free-text "mixed/other" field; <kbd>Enter</kbd> confirms &amp; advances. Multi-select allowed.</li>
<li><kbd>0</kbd> skips an item (use for cards with no image); <kbd>←</kbd>/<kbd>→</kbd> navigate.</li>
<li>When a scene is done, click <b>⬇ Export results</b> and save the downloaded
<code>audit_&lt;scene&gt;_results.json</code> into <code>&lt;work&gt;/audit/results/</code>.</li>
</ol>
</body></html>
"""


def write_scene_page(scene, items, out_path):
    html = (PAGE_TMPL.replace("__SCENE__", scene)
                     .replace("__ITEMS__", json.dumps(items, separators=(",", ":"))))
    with open(out_path, "w") as f:
        f.write(html)
    return os.path.getsize(out_path)


# ------------------------------------------------------------------ sanity --
def sanity(scene="scene0207_02"):
    os.makedirs(os.path.join(OUT_DIR, "samples"), exist_ok=True)
    sf = SceneFrames(scene)
    ret = json.load(open(os.path.join(GT_DIR, f"{scene}_retrieval.json")))
    e = ret[0]
    hits = best_frames(sf, e["target_box"], k=3)
    print(f"sanity {scene} target={e['target']} hits={[(h['name'], round(h['score'])) for h in hits]}")
    for j, h in enumerate(hits):
        p = os.path.join(OUT_DIR, "samples", f"sanity_{scene}_{e['target'].replace('#','_')}_{j}.png")
        render_crop(sf, h, e["target_label"], out_png=p)
        print("  wrote", p)


# -------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--sanity", action="store_true")
    args = ap.parse_args()
    if args.sanity:
        sanity()
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "results"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "samples"), exist_ok=True)
    scenes = args.scenes or sorted(
        f[:-len("_verify.csv")] for f in os.listdir(GT_DIR) if f.endswith("_verify.csv"))
    gt_boxes = json.load(open(GT_BOX_JSON))
    rows, tots = [], {"relation": 0, "retrieval": 0, "description": 0, "nocrop": 0}
    for scene in scenes:
        print(f"== {scene}")
        items, no_crop = build_items(scene, gt_boxes)
        out = os.path.join(OUT_DIR, f"audit_{scene}.html")
        size = write_scene_page(scene, items, out)
        n = {k: sum(1 for it in items if it["kind"] == k) for k in
             ("relation", "retrieval", "description")}
        for k in n:
            tots[k] += n[k]
        tots["nocrop"] += no_crop
        print(f"   rel={n['relation']} ret={n['retrieval']} desc={n['description']} "
              f"no-crop={no_crop} size={size/1e6:.1f}MB")
        rows.append(f"<tr><td>{scene}</td><td>{n['relation']}</td><td>{n['retrieval']}</td>"
                    f"<td>{n['description']}</td><td>{no_crop}</td>"
                    f"<td><a href='audit_{scene}.html'>audit_{scene}.html</a> "
                    f"({size/1e6:.1f} MB)</td></tr>")
    tot = tots["relation"] + tots["retrieval"] + tots["description"]
    est = (tots["relation"] * 15 + tots["retrieval"] * 15 + tots["description"] * 20) / 60
    with open(os.path.join(OUT_DIR, "index.html"), "w") as f:
        f.write(INDEX_TMPL.format(rows="\n".join(rows), tot_rel=tots["relation"],
                                  tot_ret=tots["retrieval"], tot_desc=tots["description"],
                                  tot=tot, est_min=est))
    print(f"TOTAL rel={tots['relation']} ret={tots['retrieval']} desc={tots['description']} "
          f"no-crop={tots['nocrop']} est={est:.0f} min")


if __name__ == "__main__":
    main()
