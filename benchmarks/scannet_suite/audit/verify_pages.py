#!/usr/bin/env python3
"""Post-build check: crop coverage per page + export 3 sample crops as PNGs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
from spatialmem import paths  # noqa: E402

import json, re, os, base64
import numpy as np, cv2

AUD = paths.AUDIT
tot_items = tot_nocrop = 0
nocrop_keys = []
samples_written = 0
picked_kinds = []
for f in sorted(os.listdir(AUD)):
    if not (f.startswith("audit_") and f.endswith(".html")):
        continue
    html = open(os.path.join(AUD, f)).read()
    m = re.search(r"const ITEMS=(\[.*?\]);\nconst COLORS", html, re.S)
    items = json.loads(m.group(1))
    n0 = [it["key"] for it in items if not it["crops"]]
    tot_items += len(items)
    tot_nocrop += len(n0)
    nocrop_keys += n0
    rel1 = sum(1 for it in items if it["kind"] == "relation" and len(it["crops"]) == 1)
    print(f, len(items), "items;", len(n0), "no-crop;", rel1, "relation-with-1-of-2-crops")
    for it in items:
        if samples_written < 3 and it["crops"] and it["kind"] not in picked_kinds:
            picked_kinds.append(it["kind"])
            uri = it["crops"][0]["img"]
            raw = base64.b64decode(uri.split(",", 1)[1])
            safe = re.sub(r"[^a-zA-Z0-9]", "_", it["key"])[:60]
            p = os.path.join(AUD, "samples", f"sample_{samples_written}_{it['kind']}_{safe}.png")
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
            cv2.imwrite(p, img)
            print("  sample ->", p)
            samples_written += 1
print("TOTAL items", tot_items, "no-crop", tot_nocrop)
print("no-crop keys:", nocrop_keys)
