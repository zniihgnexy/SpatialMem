#!/usr/bin/env python3
"""
Build a self-contained HTML ground-truth verification page.

For each scene it renders a top-view floor plan (walls + labelled object boxes +
entrance marker) as inline SVG, then lists every relation / retrieval / description
episode with an OK / NO / FIX toggle. Clicking a row highlights the involved
entities on the floor plan (key usability win for the viewpoint-dependent lateral
relations). Judgements autosave to localStorage; "Export" downloads verify_results.json.

Open eval/gt/verify.html in any browser (VS Code preview, or scp to a laptop).
stdlib only. Run after gen_gt.py:  python eval/make_verifier.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import os, sys, json, glob, html

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_gt import parse_layout, SCENES, entrance_frame  # noqa: E402

GT = paths.EGO_GT
PLAN = 420  # svg px


def _bounds(walls, objects):
    xs, ys = [], []
    for w in walls.values():
        xs += [w["p1"][0], w["p2"][0]]; ys += [w["p1"][1], w["p2"][1]]
    for o in objects.values():
        xs.append(o["c"][0]); ys.append(o["c"][1])
    if not xs:
        return 0, 1, 0, 1
    return min(xs), max(xs), min(ys), max(ys)


def render_svg(scene, walls, doors, windows, objects):
    minx, maxx, miny, maxy = _bounds(walls, objects)
    span = max(maxx - minx, maxy - miny, 1e-3)
    pad = 36
    scale = (PLAN - 2 * pad) / span
    def sx(x): return pad + (x - minx) * scale
    def sy(y): return PLAN - (pad + (y - miny) * scale)   # flip y
    parts = [f'<svg viewBox="0 0 {PLAN} {PLAN}" class="plan" id="plan-{scene}">']
    # walls (each carries data-oid so 'attached' relations can highlight them)
    for w in walls.values():
        parts.append(
            f'<line data-oid="{w["id"]}" x1="{sx(w["p1"][0]):.1f}" '
            f'y1="{sy(w["p1"][1]):.1f}" x2="{sx(w["p2"][0]):.1f}" '
            f'y2="{sy(w["p2"][1]):.1f}" class="wall"/>')
    # windows / doors as markers on their wall position
    for d in list(doors.values()):
        parts.append(f'<circle data-oid="{d["id"]}" cx="{sx(d["c"][0]):.1f}" '
                     f'cy="{sy(d["c"][1]):.1f}" r="5" class="door"/>')
    for wn in windows.values():
        parts.append(f'<circle data-oid="{wn["id"]}" cx="{sx(wn["c"][0]):.1f}" '
                     f'cy="{sy(wn["c"][1]):.1f}" r="5" class="win"/>')
    # objects as labelled rects
    for o in objects.values():
        cx, cy, _ = o["c"]; sxx, syy, _ = o["size"]
        x = sx(cx - sxx / 2); y = sy(cy + syy / 2)
        w = sxx * scale; h = syy * scale
        parts.append(
            f'<g data-oid="{o["id"]}" class="obj">'
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w,4):.1f}" '
            f'height="{max(h,4):.1f}"/>'
            f'<text x="{sx(cx):.1f}" y="{sy(cy):.1f}">{html.escape(o["label"])}</text>'
            f'</g>')
    # entrance marker + view direction
    (ex, ey), fwd, _ = entrance_frame(doors, objects)
    parts.append(f'<circle cx="{sx(ex):.1f}" cy="{sy(ey):.1f}" r="6" class="entry"/>')
    parts.append(f'<line x1="{sx(ex):.1f}" y1="{sy(ey):.1f}" '
                 f'x2="{sx(ex+fwd[0]*0.6):.1f}" y2="{sy(ey+fwd[1]*0.6):.1f}" '
                 f'class="viewdir"/>')
    parts.append(f'<text x="{sx(ex):.1f}" y="{sy(ey)+16:.1f}" class="entrytxt">entrance</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _load(scene, kind):
    p = os.path.join(GT, f"{scene}_{kind}.json")
    return json.load(open(p)) if os.path.exists(p) else []


def rows_for_scene(scene):
    out = []
    for e in _load(scene, "relation"):
        key = f"{scene}|rel|{e['A']}|{e['B']}|{e['relation_gt']}"
        flag = "needs-verify" if e["needs_verify"] else "auto"
        out.append((key, "relation", e["A"], e["B"], e["query"],
                    e["gt_answer"], flag))
    for e in _load(scene, "retrieval"):
        key = f"{scene}|ret|{e['target']}"
        out.append((key, "retrieval", e["target"], "",
                    e["query"], "path: " + " → ".join(e["path_gt"]),
                    "needs-verify"))
    for e in _load(scene, "description"):
        key = f"{scene}|desc|{e['object']}"
        gt = f"color={e['color_gt']}  loc={e['loc_gt']}"
        out.append((key, "description", e["object"], "",
                    f"True color/location of {e['label']}?", gt, "needs-verify"))
    return out


def build():
    sections = []
    total = 0
    for scene, cfg in SCENES.items():
        lay = [p for p in glob.glob(os.path.join(cfg["dir"], "*layout*.txt"))
               if "inverse" not in p]
        if not lay:
            continue
        walls, doors, windows, objects = parse_layout(sorted(lay)[0])
        svg = render_svg(scene, walls, doors, windows, objects)
        rows = rows_for_scene(scene)
        total += len(rows)
        tr = []
        for key, task, a, b, q, gt, flag in rows:
            k = html.escape(key, quote=True)
            tr.append(
                f'<tr data-key="{k}" data-a="{html.escape(a)}" '
                f'data-b="{html.escape(b)}" data-scene="{scene}" '
                f'onclick="focusRow(this)">'
                f'<td class="tk {task}">{task}</td>'
                f'<td>{html.escape(q)}</td>'
                f'<td class="gt">{html.escape(gt)}</td>'
                f'<td class="flag {flag}">{flag}</td>'
                f'<td class="verdict" onclick="event.stopPropagation()">'
                f'<button class="ok" onclick="setv(this,\'ok\')">OK</button>'
                f'<button class="no" onclick="setv(this,\'no\')">NO</button>'
                f'<button class="fix" onclick="setv(this,\'fix\')">FIX</button>'
                f'<input class="corr" placeholder="correction / note"/></td></tr>')
        sections.append(
            f'<section><h2>{scene} <span class="cnt">({len(rows)} episodes)</span></h2>'
            f'<div class="planwrap">{svg}</div>'
            f'<table><thead><tr><th>task</th><th>query</th><th>GT proposal</th>'
            f'<th>flag</th><th>verdict</th></tr></thead><tbody>'
            + "".join(tr) + "</tbody></table></section>")

    page = f"""<!doctype html><html><head><meta charset="utf-8">
<title>SpatialMem GT verification</title><style>
body{{font:14px/1.5 system-ui,sans-serif;margin:0;background:#f6f7f9;color:#1a1a1a}}
header{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 18px;z-index:10}}
h1{{font-size:17px;margin:0 0 4px}} .hint{{color:#555;font-size:12px}}
button#exp{{background:#2c7;color:#fff;border:0;padding:7px 14px;border-radius:6px;cursor:pointer;font-weight:600}}
#prog{{font-weight:600;margin-left:12px}}
section{{margin:18px;background:#fff;border:1px solid #e2e2e2;border-radius:8px;padding:14px}}
h2{{font-size:15px;margin:0 0 8px}} .cnt{{color:#888;font-weight:400;font-size:12px}}
.planwrap{{float:right;margin:0 0 8px 16px}}
svg.plan{{width:420px;height:420px;background:#fafafa;border:1px solid #eee;border-radius:6px}}
.wall{{stroke:#333;stroke-width:2}} .obj rect{{fill:#cfe3ff;stroke:#5b8fd6;stroke-width:1}}
.obj text{{font-size:9px;fill:#234;text-anchor:middle;dominant-baseline:middle}}
.door{{fill:#e8a13c}} .win{{fill:#46b0a8}} .entry{{fill:#e0563b}} .viewdir{{stroke:#e0563b;stroke-width:2}}
.entrytxt{{font-size:9px;fill:#e0563b;text-anchor:middle}}
.hl-a rect,.hl-a{{fill:#ffd1c2!important;stroke:#e0401c!important;stroke-width:3!important}}
.hl-b rect,.hl-b{{fill:#fff0b3!important;stroke:#d6a400!important;stroke-width:3!important}}
table{{border-collapse:collapse;width:100%}} th,td{{border-bottom:1px solid #eee;padding:5px 7px;text-align:left;vertical-align:top}}
th{{font-size:11px;color:#666;text-transform:uppercase}}
tr[data-key]{{cursor:pointer}} tr[data-key]:hover{{background:#f0f6ff}}
.tk{{font-size:11px;font-weight:600;border-radius:4px;padding:1px 5px;white-space:nowrap}}
.tk.relation{{background:#eef}} .tk.retrieval{{background:#efe}} .tk.description{{background:#fee}}
.gt{{color:#444;font-size:12px}} .flag{{font-size:11px}} .flag.auto{{color:#2a2}} .flag.needs-verify{{color:#c70}}
.verdict button{{border:1px solid #ccc;background:#fff;border-radius:5px;padding:2px 7px;cursor:pointer;margin-right:3px;font-size:12px}}
.verdict button.sel.ok{{background:#2c7;color:#fff;border-color:#2c7}}
.verdict button.sel.no{{background:#e44;color:#fff;border-color:#e44}}
.verdict button.sel.fix{{background:#e0a020;color:#fff;border-color:#e0a020}}
.corr{{display:none;margin-top:4px;width:90%;padding:3px;border:1px solid #ccc;border-radius:4px}}
.verdict.showcorr .corr{{display:block}}
</style></head><body>
<header><h1>SpatialMem ground-truth verification
<button id="exp" onclick="exportJSON()">⬇ Export verify_results.json</button>
<span id="prog"></span></h1>
<div class="hint">Click a row → the two entities highlight on the floor plan (red = A, yellow = B; orange dot = entrance / viewpoint for "from the entrance" relations). Mark <b>OK</b> if the GT proposal is correct, <b>NO</b> if wrong, <b>FIX</b> to type the correct answer. Lateral (left/right/front/behind) are the ones that most need checking. Autosaves locally.</div></header>
{''.join(sections)}
<script>
const KEY='spatialmem_gt_v1'; let state=JSON.parse(localStorage.getItem(KEY)||'{{}}');
function prog(){{const n=Object.keys(state).length;document.getElementById('prog').textContent=n+' / {total} judged';}}
function restore(){{document.querySelectorAll('tr[data-key]').forEach(tr=>{{
  const s=state[tr.dataset.key]; if(!s)return; const v=tr.querySelector('.verdict');
  const btn=v.querySelector('button.'+s.verdict); if(btn)btn.classList.add('sel');
  if(s.verdict==='fix'){{v.classList.add('showcorr');v.querySelector('.corr').value=s.corr||'';}}
}});prog();}}
function setv(btn,v){{const td=btn.parentElement,tr=td.parentElement;
  td.querySelectorAll('button').forEach(b=>b.classList.remove('sel'));btn.classList.add('sel');
  td.classList.toggle('showcorr',v==='fix');
  state[tr.dataset.key]={{verdict:v,corr:td.querySelector('.corr').value,
    query:tr.children[1].textContent,gt:tr.children[2].textContent}};
  td.querySelector('.corr').oninput=e=>{{state[tr.dataset.key].corr=e.target.value;save();}};
  save();}}
function save(){{localStorage.setItem(KEY,JSON.stringify(state));prog();}}
let cur=null;
function focusRow(tr){{document.querySelectorAll('.hl-a,.hl-b').forEach(e=>e.classList.remove('hl-a','hl-b'));
  const svg=document.getElementById('plan-'+tr.dataset.scene); if(!svg)return;
  const a=svg.querySelector('[data-oid="'+tr.dataset.a+'"]'); if(a)a.classList.add('hl-a');
  const b=svg.querySelector('[data-oid="'+tr.dataset.b+'"]'); if(b)b.classList.add('hl-b');}}
function exportJSON(){{const blob=new Blob([JSON.stringify(state,null,2)],{{type:'application/json'}});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='verify_results.json';a.click();}}
restore();
</script></body></html>"""
    out = os.path.join(GT, "verify.html")
    with open(out, "w") as f:
        f.write(page)
    print(f"wrote {out}  ({total} episodes across {len(sections)} scenes)")


if __name__ == "__main__":
    build()
