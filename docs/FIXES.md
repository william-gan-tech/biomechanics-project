# Fixes & Corrections Log

This file consolidates every verified bug, fabrication, or unverifiable
claim found during the 9/12–9/15 documentation and code audit (extended
with Phase 5 fixes on 10/7), along with
what was actually done about each. See individual phase capability docs
(`CAPABILITIES_PHASE1.md`, `CAPABILITIES_PHASE2.md`, `CAPABILITIES_PHASE3.md`)
for full technical detail; this file is the summary index.

Historical snapshots of the codebase at key points are preserved as git
tags rather than duplicated files; see the **Git Tags** section near the
bottom.

---

## Code Bugs (real, fixed)

| Issue | Found | Fix |
|---|---|---|
| `mp.solutions.pose` API removed in installed MediaPipe version, breaking calibration silently | 9/08 | Migrated to `mediapipe.tasks.python.vision.PoseLandmarker` |
| `ROOT_DIR` pointed one directory above actual project root | 9/08 | Fixed path calculation |
| `sys.path` ordering let a stale `src/preprocess_video.py` shadow the correct file | 9/08 | Fixed import order |
| Calibration silently failed (returned hardcoded 0.45) on footage with intro/title cards | 9/08 | Added forward-scan to skip past non-subject frames |
| Ragne Wiklund's calibration silently failed due to one-leg occlusion | 9/11–9/12 | Bone-length calc now picks whichever leg is visible per frame |
| Mia Manganello Kilburg's footage had a mid-clip broadcast cutaway producing implausible landmark values | 9/11–9/12 | Added frame-level plausibility filter, applied to all skaters/conditions |
| Cross-Skater comparison mode used `np.random` fake data | 9/09 | Rebuilt with real DTW-based comparison (`cross_skater_compare.py`) |
| Anomaly threshold slider miscalibrated for the new comparison metric's scale | 9/09 | Added a dedicated, correctly-scaled threshold |
| Mode 2 (3000m fresh/fatigued) used hash-based fake numbers regardless of real data availability | 9/15-adjacent | Rewired to use real data where available (Patrick Meek, Mia), honest simulated fallback otherwise |
| Bone-scaling could silently swap to a different skater mid-video in multi-person footage | 9/15 | Added position-continuity + appearance-histogram identity tracking, EMA smoothing |
| `run_fatigue_separability_ablation.py` import order caused `ModuleNotFoundError` | 9/13 | Reordered imports |
| Original ablation script only saved results at the very end, losing ~3 hours of progress on interruption | 9/11 | Rebuilt to save after every fold, resumable |
| Live Streamlit Cloud deployment pointing at `src/dashboard.py` (archived, no longer exists at that path) | 9/15 | Identified as a genuinely broken deployment (not a "past version"; Streamlit Cloud runs live off current branch content, not snapshots) |
| **Phase 5 (9/23–10/7), full detail in `CAPABILITIES_PHASE5.md` running log** | | |
| `check_same_skater_identity.py` seeked to isolated frames, breaking MediaPipe VIDEO-mode continuity | 9/24 | Sequential-read rewrite |
| Per-video camera-scale calibration used early (often close-up) frames, so distances were off 2-26x | 9/28 | Per-segment rescaling by 90th-percentile torso length |
| Velocity/acceleration per frame across mixed 25/29.97 fps videos | 9/28 | Per-second units |
| `labeled_segments.csv` rows silently merged when the file lacked a trailing newline | 9/28 | `--add` guards against it; `--remove` added |
| **Saved fatigue autoencoder collapsed**: identical output for any input (trained on unstandardized features) | 9/28 | Retrained as v2 with collapse checks; v2 showed no reliable late-race signal either |
| Feature cache keyed by skater only, then skater+video; both caused repeated 2-hour re-extractions | 9/29–9/30 | Cache keyed by video; any cache for the same video reused |
| Feature CSV re-read from disk for every segment (10+ minute runs) | 10/1 | In-memory cache per run |
| Leave-one-out calibration used one t cutoff across phases with different reference sizes | 9/29 | Per-score p-values |
| 5f early/late laps assigned per skater, mixing a skater's 5000m and 10000m laps | 10/2 | Assigned per skater per race |
| `pipeline_engine.py` `ROOT_DIR` one level above the project (the 9/08 `app.py` bug, never fixed here), so the dashboard fatigue chart silently ran an **untrained** model | 10/7 | `ROOT_DIR = BASE_DIR` |
| Dashboard Mode 5 hard-coded displays (form "checks", coaching text, radar values), false dual-camera message, no-op normalization controls, forced 2+ spikes, made-up fallback losses | 10/7 | Mode 5 rebuilt on measured values only; fabricated values removed from `run_full_fatigue_pipeline` |

---

| Phase 9 timing check (`phase_model.boundaries`) always used a 15-frame tolerance: 0.5 s at 30 fps but 0.6 s at 25 fps (Calgary, Inzell, Tomaszow, Stavanger), so timing results for those races from 11/27 to 11/30 were slightly generous | 12/01 | Uses the per-race tolerance (exactly 0.5 s); tests re-scored from saved output (`tm_fold_rescore.py`): five broadcasts 74% (was 75%), each skater left out 75% (was 78%), final check 20 of 26 at 0.5 s next to the official 23 of 30; accuracy unchanged |
| Phase 9 stroke rate parts A and B (`stroke_rate_ab.py`): first run broken, almost no stretch got a rate, because the Phase 9 pose files skip a frame now and then and every skipped frame split a straight piece | 12/01 | Up to 5 missing frames no longer split a piece (the stretch rule's allowance); rules unchanged; rerun; the broken run's partial numbers were seen and are noted in the journal |
| Tomaszow 2026 race clock started at the start mark (frame 250), which sits at the start of the video window; the race clock graphic (2.5 s at frame 240, 2.9 s at 250) puts the start at frame 178, so Semirunniy's and Holbo Dyrset's race clocks were 2.9 s late. Found 12/02 after the lap-position (clock) development test, where Semirunniy's corners lined up with the other skaters' only when shifted by 10% of a lap | 12/02 | Clock 0 set to frame 178 from the graphic (as Inzell); start mark unchanged. Clock test rerun (`phase_clock.py`; first run kept as `phase9/clock_dev_tomaszow250.csv`). Stroke rate part A rerun alongside (`stroke_rate_ab.py --tomaszow-clock`): no change (Semirunniy -9.1%, Holbo Dyrset can't measure); the official run stands |
| Obihiro 2026 5000 m: Hald Thorup's exits 4120 and 4529 were marked when the camera came back to him (from the lap-counter official and from Fish), after he had left the corner off camera. Found 12/04 on a frame sheet of the second final check's missed boundaries | 12/04 | Both flagged (use = no). The saved answers scored again alongside (`final_check2_corrected.py`): 99.9%, timing 6 of 9; the official 99.5%, timing 7 of 11, stands |

## Unverifiable / Fabricated Claims (retracted or downgraded, not deleted from history)

| Claim | Status | Evidence |
|---|---|---|
| "100.00% variance reduction, MSE 267.35–451.29 vs 0.47–0.58" | **RETRACTED** | Source script (`evaluate_generalization.py`) tests 4 arbitrary time-chunks of one video, not distinct subjects; contains a self-recursive `main()` that prevents a clean run |
| "ONNX edge runtime... lower CPU/GPU latency" | **DOWNGRADED to attempted/non-functional** | `onnxruntime` imported but never called; "int8" file (626KB) is larger than original FP32 (133KB) with mixed tensor types |
| "Multi-Angle Camera Stream Fusion... operational" | **DOWNGRADED, then reviewed** | File is `multi_view_fusion.py` (not `fusion_engine.py` as originally logged); contains real, sensible interpolation/merge logic but has one known bug (row-position interpolation instead of true time-based interpolation) and is not integrated into the live pipeline |
| "Asynchronous Multi-Threaded Streaming" | **UNVERIFIED** | No threading code found in `pipeline_engine.py` via keyword search |
| Mode 1–4 dashboard screenshots/metrics (91.4% Cross-Subject Accuracy, hardcoded Core Stability Index, etc.) | **RETRACTED for Modes 2–4, FIXED for Mode 1** | Confirmed hardcoded/seeded-random values in original source code, not computed measurements |
| `requirements.txt` package versions (e.g. `opencv-python==5.0.0.93`) | **REGENERATED, but note below** | This specific version number was later confirmed *real* when checked against the actual live environment; not every implausible-looking number turns out to be fabricated. Regenerated from a real `pip freeze` regardless, since trusting an AI-authored version list is the wrong process even when it happens to be right. |

---

## Repository Hygiene

- Committed ephemeral `temp_*.mp4`, `downloaded_skater.*`, `rendered_skating_output*.mp4` files untracked and gitignored (9/12)
- Nested duplicate `biomechanics-project/` folder (leftover from a clone-inside-a-clone) removed (9/12)
- ~60 exploratory Phase 1–2 scripts and 3 stale duplicate files in `src/` (`dashboard.py`, `pipeline_engine.py`, `try_bone_scaling.py`) archived to `archive/` rather than deleted, preserving history without cluttering the active codebase (9/12). These are outdated *code*, not documentation claims; kept because they were real, functioning (if buggy/outdated) parts of the project at the time
- `ablation_feature_cache/`, `fatigue_separability_results/`, `ablation_results/` added to `.gitignore` as regeneratable experiment cache/output, not source (9/15)
- Recurring git divergence traced to parallel editing: local terminal work + direct edits on GitHub's web UI simultaneously. Resolved by standardizing on local-edit-then-push only (9/15)

---

## `archive/8-30-2026_documentation.md`: Why Archived, and How to Still View It

**[View the original file directly on GitHub →](https://github.com/william-gan-tech/biomechanics-project/blob/main/archive/8-30-2026_documentation.md)**

This file was an earlier, more detailed draft covering the same Mode 1–5
dashboard walkthrough later documented in `DEMONSTRATION.md`. It contains
the same fabricated/placeholder metrics found in `DEMONSTRATION.md`'s
Modes 1–4 (e.g. "91.4% Cross-Subject Accuracy," hardcoded per-skater
constants), confirmed via direct string search on 9/15.

Since `DEMONSTRATION.md` already covers the same material with a
correction banner applied, this file was redundant and **moved to
`archive/` rather than deleted**, so the original pre-audit documentation
remains available as a historical record of what the dashboard's
documentation claimed before the audit. Useful for anyone auditing the
audit itself, but **not to be cited as current or accurate.**

For the code-level equivalent of this same before/after picture, see the
`v1-real-cross-skater-comparison` git tag (below), which marks the last
commit before this class of fabricated metric was corrected in the actual
running dashboard.

---

## Git Tags: Preserved Historical Milestones

Rather than duplicating old code as archived files, key functional
milestones are preserved as permanent, browsable git tags:

| Tag | Marks | Link |
|---|---|---|
| `v1-real-cross-skater-comparison` | Real DTW-based cross-skater comparison replaces `np.random` fake data (9/09) | [View →](https://github.com/william-gan-tech/biomechanics-project/tree/v1-real-cross-skater-comparison) |
| `v2-repo-cleanup-complete` | Repository cleanup: archived legacy scripts, untracked ephemeral files, removed nested duplicate folder (9/12) | [View →](https://github.com/william-gan-tech/biomechanics-project/tree/v2-repo-cleanup-complete) |
| `v3-multiperson-tracking-fix` | Multi-person identity tracking + jitter smoothing fix, tracking diagnostic tool (9/15) | [View →](https://github.com/william-gan-tech/biomechanics-project/tree/v3-multiperson-tracking-fix) |

---

## Documentation-by-Phase Index

A running index of every documentation file, its phase, and its
verification status, so nothing has to be hunted down individually.
Expand this section as new docs and phases are added.

### Phase 1
- `docs/CAPABILITIES_PHASE1.md`. Status: not independently re-verified during the 9/12 audit; not contradicted by anything found

### Phase 2
- `docs/CAPABILITIES_PHASE2.md`. Status: mostly verified; ONNX claim downgraded (see table above)

### Phase 3
- `docs/CAPABILITIES_PHASE3.md`. Status: fully verified, includes retractions and the outlier-sensitivity finding
- `archive/8-30-2026_documentation.md`. Status: **retired, pre-audit, contains fabricated metrics** (see above)
- `docs/DEMONSTRATION.md`. Status: corrected with banner; Modes 2–4 screenshots still need retaking from the fixed dashboard

### Phase 4
- `docs/CAPABILITIES_PHASE4.md`, `docs/PHASE4_SUMMARY.md`. Status: verified; the corner knee-asymmetry finding (14° vs 2°) did not reproduce in Phase 5e (correction notes added 10/7)

### Phase 5
- `docs/CAPABILITIES_PHASE5.md`. Status: verified, kept current through 10/7; full running log of bugs and limitations
- Correction notes added 10/7 to Phase 1/2/3/4 docs, README, MILESTONES and DEMONSTRATION for: the collapsed Phase 1 model, the ONNX export made from it, the Phase 3b posture-level caveat, and the Phase 4 knee finding

---

## Workflow Note (for future reference)

This audit surfaced a recurring cause of confusion: documentation edited
in two places at once (locally + directly on GitHub's web UI) causes git
history to diverge repeatedly. Going forward: **edit files locally
(Notepad), then `git add` / `commit` / `push`; never paste directly into
GitHub's web editor.**