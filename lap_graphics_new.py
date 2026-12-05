"""
Phase 9 (12/01): sheets of the split graphic for the races marked after Beijing, for reading lap times
(as lap_graphics.py did for Beijing in Phase 8a).

Two graphic styles (checked on sample frames 12/01):
  world cup  (Calgary 2025, Calgary 5000 m, Stavanger): blue name rows with cumulative time and lap time
             appear under "MEN 5000m"/"MEN 10000m"; detected by blue in the name-row area.
  inzell     (Inzell 2026, Tomaszow 2026): cyan time boxes appear in rows under the white race clock;
             detected by cyan in the split-row area.
Every STEP-th frame is checked; consecutive hits are grouped and one crop per group (its middle frame)
goes on the sheet with its frame range. Reads each video once in order (seeking is unreliable).
Output: stroke_rate/lap_sheets/<pair>.jpg (several parts for long races)

Usage:
    python -m lap_graphics_new
    python -m lap_graphics_new --pair obihiro2026_haldthorup      (12/04: one race only)
"""
import os
import cv2
import numpy as np

from mark_phases import OTHER_RACES

OUT_DIR = "stroke_rate/lap_sheets"
STEP = 5
STYLE = {"calgary2025_ghiotto": "world cup", "calgary5000_vanderpoel": "world cup",
         "stavanger10000_vanderpoel": "world cup", "inzell2026_eitrem": "inzell",
         "tomaszow2026_semirunniy": "inzell",
         "obihiro2026_haldthorup": "inzell"}      # 12/04: same cyan split rows as Inzell (checked on sample frames)


def has_split(f, style):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    if style == "world cup":
        roi = hsv[885:995, 440:900]                 # name rows
        m = cv2.inRange(roi, (100, 120, 80), (125, 255, 255))
        white = cv2.inRange(roi, (0, 0, 200), (180, 40, 255))
        return m.mean() / 255 > 0.35 and white.mean() / 255 > 0.05      # blue bar with white names
    roi = hsv[930:975, 195:355]                     # cyan time box of a split row
    return cv2.inRange(roi, (85, 120, 150), (110, 255, 255)).mean() / 255 > 0.4


def main(only=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    for pair, style in STYLE.items():
        if only and pair != only:
            continue
        r = OTHER_RACES[pair]
        a, b = r["window"]
        cap = cv2.VideoCapture(r["video"])
        hits, n = [], -1
        while n < b:
            if (n + 1) < a or (n + 1 - a) % STEP:
                if not cap.grab():
                    break
                n += 1
                continue
            ok, f = cap.read(); n += 1
            if not ok:
                break
            if has_split(f, style):
                hits.append((n, f[760:1000, 0:1100].copy()))
        cap.release()
        groups, cur = [], []
        for h in hits:
            if cur and h[0] - cur[-1][0] > 3 * STEP:
                groups.append(cur); cur = []
            cur.append(h)
        if cur:
            groups.append(cur)
        groups = [g for g in groups if len(g) >= 3]          # on screen at least ~0.5 s
        tiles = []
        for g in groups:
            t = cv2.resize(g[len(g) // 2][1], (825, 180))
            cv2.rectangle(t, (560, 0), (825, 28), (0, 0, 0), -1)
            cv2.putText(t, f"{g[0][0]}-{g[-1][0]}", (566, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            tiles.append(t)
        for p in range(0, len(tiles), 30):
            part = tiles[p:p + 30]
            if len(part) % 2:
                part.append(np.full_like(part[0], 255))
            sheet = np.vstack([np.hstack(part[i:i + 2]) for i in range(0, len(part), 2)])
            cv2.imwrite(os.path.join(OUT_DIR, f"{pair}_{p // 30:02d}.jpg"), sheet)
        print(pair, len(groups), "split graphics", flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[sys.argv.index("--pair") + 1] if "--pair" in sys.argv else None)
