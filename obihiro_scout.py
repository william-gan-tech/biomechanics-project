"""
Phase 9 follow-up (12/03): scouting sheets for the second final check race, Obihiro 2026 World Cup men's 5000 m.

The video (data/obihiro_2026_5000m.mp4, 30 fps) holds all 8 pairs. Each pair's window was read by eye from an
overview of one frame every 15 s (start a little before the gun, end after the finish). Each pair gets a sheet of
48 evenly spaced frames, each labelled with the race time and the leg length of the largest person found (as
broadcast_scout.py; green = at least MIN_LEG_PX in 720p pixels, big enough for the pose model), so the researcher
can see which skater the camera follows and how close.

Pairs with a skater from the development set (Eitrem, Ghiotto, Semirunniy) are marked: a model trained on their
other races may know them, so they are not a fully new skater.

Output: phase9/scout_obihiro_pair<N>.jpg, phase9/scout_obihiro_summary.csv

Usage:
    python -m obihiro_scout
    python -m obihiro_scout --detail 2      (larger frames every 5 s for one pair, for checking by eye)
"""
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from doublepush_measures import MODEL, MIN_LEG_PX
from race_pose import pose_row

VIDEO = "data/obihiro_2026_5000m.mp4"
# pair: (inner/outer names as on the graphic, window start and end in m:ss of the video, development skater)
PAIRS = {1: ("Hanbin Liu (CHN) vs Daniil Aldoshkin (AIN)", "1:45", "8:15", None),
         2: ("Viktor Hald Thorup (DEN) vs Graeme Fish (CAN)", "9:00", "15:45", None),
         3: ("Sigurd Henriksen (NOR) vs Jasper Krommenhoek (NED)", "16:45", "23:15", None),
         4: ("Timothy Loubineaud (FRA) vs Michele Malfatti (ITA)", "24:30", "31:00", None),
         5: ("Marcel Bosker (NED) vs Casey Dawson (USA)", "32:30", "39:00", None),
         6: ("Sander Eitrem (NOR) vs Metodej Jilek (CZE)", "40:00", "46:30", "Eitrem"),
         7: ("Riccardo Lorello (ITA) vs Davide Ghiotto (ITA)", "47:45", "54:15", "Ghiotto"),
         8: ("Vladimir Semirunniy (POL) vs Gabriel Gross (GER)", "55:30", "62:00", "Semirunniy")}
N = 48


def sec(s):
    m, x = s.split(":")
    return int(m) * 60 + int(x)


def main():
    lmk = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.IMAGE, num_poses=3))
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    rows = []
    for p, (names, a, b, dev) in PAIRS.items():
        want = np.linspace(sec(a) * fps, sec(b) * fps, N).astype(int)
        tiles = []
        for n in want:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n))
            ok, f = cap.read()
            if not ok:
                continue
            H, W = f.shape[:2]
            res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
            legs = [pose_row(lm, W, H)["leg_px"] * 720 / H for lm in res.pose_landmarks]   # in 720p pixels
            leg = max(legs) if legs else 0
            rows.append({"pair": p, "skaters": names, "frame": int(n), "leg_px_720p": round(leg)})
            t = cv2.resize(f, (480, 270))
            col = (0, 160, 0) if leg >= MIN_LEG_PX else (0, 0, 200)
            cv2.rectangle(t, (0, 0), (480, 28), col, -1)
            s = int(n / fps)
            cv2.putText(t, f"{s // 60}:{s % 60:02d}  f{n}  leg {leg:.0f}px", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2)
            tiles.append(t)
        while len(tiles) % 6:
            tiles.append(np.full_like(tiles[0], 255))
        head = np.full((60, 480 * 6, 3), 30, np.uint8)
        title = f"Obihiro 2026 5000 m  pair {p}: {names}" + (f"   (development skater: {dev})" if dev else "")
        cv2.putText(head, title, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        grid = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
        cv2.imwrite(f"phase9/scout_obihiro_pair{p}.jpg", np.vstack([head, grid]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("pair", p, "done", flush=True)
    cap.release()
    lmk.close()
    d = pd.DataFrame(rows)
    d.to_csv("phase9/scout_obihiro_summary.csv", index=False)
    s = d.groupby(["pair", "skaters"]).leg_px_720p.agg(median="median",
                                                        close_up_share=lambda x: round((x >= MIN_LEG_PX).mean(), 2))
    pd.set_option("display.width", 200)
    print(s.to_string())


def detail(p, step_s=5, per_sheet=16):
    """Larger frames every step_s seconds of one pair's window, 16 per sheet (4 x 4), for checking by eye which
    skater the camera follows. Output: phase9/scout_obihiro_pair<p>_detail<k>.jpg"""
    names, a, b, _ = PAIRS[p]
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    want = set(int(round(t * fps)) for t in range(sec(a), sec(b) + 1, step_s))
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(want))
    n, tiles = min(want) - 1, []
    while n < max(want):
        ok, f = cap.read(); n += 1
        if not ok:
            break
        if n not in want:
            continue
        t = cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA)
        s = int(n / fps)
        cv2.rectangle(t, (0, 0), (250, 32), (0, 0, 0), -1)
        cv2.putText(t, f"{s // 60}:{s % 60:02d}   f{n}", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(t)
    cap.release()
    for k in range(0, len(tiles), per_sheet):
        ts = tiles[k:k + per_sheet]
        while len(ts) % 4:
            ts.append(np.full_like(ts[0], 255))
        head = np.full((56, 640 * 4, 3), 30, np.uint8)
        cv2.putText(head, f"Obihiro 2026 5000 m  pair {p}: {names}   sheet {k // per_sheet + 1} of "
                          f"{-(-len(tiles) // per_sheet)}   (one frame every {step_s} s)",
                    (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
        grid = np.vstack([np.hstack(ts[i:i + 4]) for i in range(0, len(ts), 4)])
        cv2.imwrite(f"phase9/scout_obihiro_pair{p}_detail{k // per_sheet + 1}.jpg", np.vstack([head, grid]),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("pair", p, len(tiles), "frames on", -(-len(tiles) // per_sheet), "sheets")


if __name__ == "__main__":
    import sys
    if "--detail" in sys.argv:
        detail(int(sys.argv[sys.argv.index("--detail") + 1]))
    else:
        main()
