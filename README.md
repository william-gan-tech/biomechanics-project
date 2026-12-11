# 🧊 Deep Learning Biomechanics & Injury Prevention Engine
*Advanced Temporal Trajectory Analysis for Speed Skating Form Breakdown, Fatigue Prediction, and Technique-Phase Biomechanics*

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%2FGPU-red.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-orange.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](docs/LICENSE)

> **Documentation integrity note:** On 9/12, this project underwent a full
> documentation audit after several previously-claimed results (a "100%
> variance reduction," working ONNX edge inference, multi-camera fusion
> status) could not be corroborated against the actual codebase. Those
> claims were retracted or downgraded. Since then, every phase's findings
> (including ambiguous or negative ones) have been independently
> verified before being written up. See `docs/FIXES.md` for the full
> correction record and `docs/PHASE1_SUMMARY.md` through
> `docs/PHASE5_SUMMARY.md` for the honest, evidence-backed result of each
> phase.

---

## 🎯 Formal Research Question

> **To what extent can deep learning models leverage comparative temporal joint-angle trajectories, across full sessions, fatigue states, and distinct technique phases (starts, corners, straightaways), to proactively forecast biomechanical performance degradation and characterize technique differences in elite speed skaters, and to what extent does bone-length scaling improve this analysis across athletes of different builds?**

This umbrella question is answered incrementally, phase by phase; see **Core Project Status** below for what's actually been verified at each stage.

---

## A Little Self Introduction

> As someone deeply immersed in sports, AI, and robotics, I decided to build this model because I am a speed skater myself, having competed internationally and earned national gold medals representing Team USA, while also sharing a background in endurance sports like cross country, track, and running half marathons in San Jose and San Francisco. Between experiencing those sports firsthand and achieving a #11 world ranking in VEX robotics, I've always been fascinated by how technology and athletics intersect. I watched runners and skaters struggle with fatigue, noticing that humans usually only spot form breakdown (like skaters not bending their knees, or runners losing proper posture) after it has already happened and they are already slowing down. That sparked my core question: to what extent can deep learning models leverage temporal joint-angle trajectories to anticipate biomechanical performance degradation prior to measurable athletic deceleration in speed skaters? By combining my athletic background with my love for AI and robotics, I wanted to build something that moves past reactive observation into true predictive intelligence.

---

## 💡 Why This Project Matters

* **Proactive Injury Prevention:** Learns an individual skater's normal movement baseline and flags mechanical drift as it starts to occur.
* **Objective Coaching Intelligence:** Compares developing athletes against elite reference forms using real, computed kinematic data rather than guesswork.
* **Phase-Specific Technique Analysis:** Distinguishes start, corner, and straightaway mechanics, with real, measured findings showing these phases have meaningfully different biomechanical signatures, not just "skating in general."
* **Early-Warning Capability:** Investigates whether temporal trajectory analysis can catch mechanical breakdown before it's visible as physical deceleration.

---

## 🧭 The Project in Nine Parts

The files and the dated journal use "Phase 1" to "Phase 9". For readers outside the project (the research plan, the board, the pitch), each phase is one part, named by the question it asked. The full question is in each `docs/PHASE<N>_SUMMARY.md`.

| Part | Files | Question |
|---|---|---|
| 1 | Phase 1 | Can joint-angle trajectories forecast fatigue before a skater slows down? |
| 2 | Phase 2 | Can that work run automatically on a raw, unedited video? |
| 3 | Phase 3 | Does scaling by bone length let the fatigue model work across different skaters? |
| 4 | Phase 4 | Can start mechanics be told apart from cruising form, and can one skater be followed at a crowded start? |
| 5 | Phase 5 | How does a skater's technique compare with an elite reference, part of the lap by part of the lap? |
| 6 | Phase 6 | Can both skaters of a pair be tracked through a broadcast, and corners and straights found automatically? |
| 7 | Phase 7 | Can pose estimation detect the inline double push and judge how well it is done? |
| 8 | Phase 8 | Can stroke rate and stroke length be measured lap by lap in long-track races? |
| 9 | Phase 9 | Can a model label every frame of an unseen race broadcast as corner or straight, accurately enough to replace hand labelling? |

---

## ⚡ Core Project Status & Architecture

### Phase 1: Completed
Proved deep learning autoencoders and LSTM architectures can distinguish fresh from fatigued movement on a single subject, before observable athletic deceleration.

> **Correction (added 10/7):** On 9/28 the saved Phase 1 model (`skating_degradation_model.pth`) was found to be **collapsed**: it returns the same output for any input, because it was trained on unstandardized features. The model used by the app therefore does not detect fatigue. It was retrained (v2, `skating_fatigue_model_v2.pth`), but v2 showed no reliable late-race signal across 9 skaters. See `docs/CAPABILITIES_PHASE5.md` (5f).

### Phase 2: Mostly Completed
Automated end-to-end video ingestion (`pipeline_engine.py`), a working Streamlit dashboard (`app.py`), and automated baseline calibration are functional and verified.

**ONNX edge acceleration (partially functional, corrected 9/16):**
- **FP32 export: genuinely functional.** Numerically equivalent to PyTorch (max difference 0.000031) and **measured 3.08x faster** (0.918ms vs. 2.824ms mean, batch size 8, CPU) via a real, reproducible benchmark (`benchmark_onnx_speed.py`).
- **INT8 quantization: file-size bug fixed, not usable.** Now genuinely smaller (144KB vs. 495KB, a real 70.9% reduction), but output verification shows a max difference of 55.7 vs. PyTorch, a genuine correctness bug, documented as unresolved rather than claimed as working.
- **Note (added 10/7):** the ONNX export was made from the collapsed Phase 1 model (see Phase 1 correction). The 3.08x speed-up is a real measurement of the export pipeline, but the exported model itself does not detect fatigue.

### Phase 3: Complete
> *To what extent can relative bone-length scaling improve cross-subject generalization in detecting neuromuscular fatigue across diverse athletes?*

Two real experiments (3a: general cross-subject variance; 3b: fatigue-detection separability specifically), reproduced results, proper paired statistical testing (Wilcoxon, all non-significant at n=7, reported honestly), and a genuine outlier-sensitivity finding: **the headline result reverses when one camera-cutaway-affected skater is excluded** (variance increases with scaling at n=7, decreases at n=6 in 3 of 4 comparisons). Full methodology and both versions of the result in `docs/PHASE3_SUMMARY.md`.

> **Caveat (added 10/7):** a 9/29 audit (`audit_phase3_collapse.py`) found the Phase 3b models were **not collapsed**, but none captured stride motion within a window; they model overall posture level. Phase 3b's fresh-vs-fatigued gaps therefore mostly reflect shifts in average posture, not movement quality.

### Phase 4: Complete (9/16–9/18)
> *To what extent can bone-length-scaled trajectories distinguish start-phase acceleration from steady-state cruising, and does multi-person tracking correctly isolate one skater from simultaneous competitors?*

**4a (biomechanical):** Automated start detection failed on real Olympic footage (landmark jitter on chaotic broadcast video); pivoted to manual visual verification and found a genuine, confirmed start sequence. Real within-subject comparison across start/corner/straightaway phases found **torso-lean stability: straightaway (26.2° std) > start (35.9°) >> corner (82.9°)**; corners were 3.2x more variable, matching known cornering biomechanics, plus real knee asymmetry in corners (14° gap) vs. near-symmetry on straightaways (2° gap).

**4b (tracking robustness):** Validated the 9/15 multi-person identity tracking system against genuine Olympic pack-racing footage: 135 real ambiguous multi-person events across the full video, with a 10-sample manual review confirming correct identity resolution every time.

Full methodology, including two caught-and-corrected false positives (broadcast graphic overlays mistaken for real acceleration spikes) and the identity-resolution process, in `docs/PHASE4_SUMMARY.md`.

> **Correction (added 10/7):** the 4a corner knee-asymmetry finding (14° vs 2°) came from one video before identity-verified segments existed. It did **not** reproduce in Phase 5e on identity-verified segments (2 skaters on 9/28; 4 of 11 skaters on 10/7).

### Phase 5: Form Analysis & Coaching Reference System (Complete, 9/23–10/7)
> *To what extent can bone-length-scaled joint-angle trajectories, compared against an explicitly-defined elite reference, characterize technique deviations, and does incorporating fatigue-linked degradation improve the feedback?*

The original plan ("straightaway stroke mechanics", then corner technique as Phase 6) was broadened into a full form-analysis phase covering both. Key results:
- **Elite reference (5a):** 12 corner and 11 straightaway skaters; leave-one-out calibration on target (20.7% / 10.1% vs 20% / 10% expected), after fixing a per-video camera-scale calibration bug (2-26x errors).
- **Sit height (5c), stride rhythm (5d), asymmetry (5e):** built and validated; the preliminary corner-asymmetry finding did not replicate with 11 skaters.
- **Fatigue (5f), 9 skaters across 6 races (two 10000m):** late in the race, trunk-lean left/right asymmetry rose for **8 of 9** skaters (p = 0.002), robust to segment-boundary uncertainty, but **small and unstable once camera shot type is controlled**. A consistent lead that single-camera broadcast footage can't confirm. The autoencoder approach (original and retrained) did not detect late-race change.
- **Form report (5g):** per-skater report from labeled segments. Automatic corner/straight detection was tested (77% vs 66% baseline) and is not yet good enough.

- **Dashboard:** the "Auto-Digest New Video" mode was rebuilt to show only values measured from the uploaded clip (form angles beside the elite reference). Its old fatigue chart turned out to be running an untrained model because of a path bug, and several displays were hard-coded; both are fixed.

Full detail in `docs/CAPABILITIES_PHASE5.md`; narrative conclusion in `docs/PHASE5_SUMMARY.md`.

### Phase 6: Dual-Skater Tracking & Automatic Phase Detection (Complete, 10/8–10/17)
> *To what extent can a dedicated multi-object tracker reliably keep two skaters' identities apart in broadcast footage, recovering the "both skaters in frame" footage Phase 5 had to skip, and can corner/straightaway phases be detected automatically?*

- **Tracking (6a/6b):** YOLO + ByteTrack keeps the right identity on 89.9% of checked frames (target 95% not met); all errors come from overlapping skaters. **"Pure pieces"** (cutting tracks wherever identity could be lost, including camera cuts) gave **100% single-skater pieces** on held-out clips, so it was adopted.
- **Recovered footage (6c):** six races tracked; the recovered pieces were labelled and connected to the 5f fatigue analysis. Front-on views turned out to make skaters look ~30° more upright and straighter-legged, so only side-on footage is used. Late in the race, both-skater footage is mostly front-on, so recovered footage gave only 1-2 late side-on segments per skater and **cannot add skaters to 5f on its own**.
- **Automatic corner/straight detection (6d):** 81.7% (target 85% not met); adding recovered footage didn't help, for the same front-on reason.
- **Single-camera 3D pose estimates (6f):** MediaPipe's estimated 3D landmarks removed 68% of the front-on vs side-on difference in trunk lean (54% for knee angle). Re-measured in 3D, Phase 5's late-race trunk-asymmetry lead shrinks from +3.3° to +0.7° (7 of 9 skaters): it meets the pre-set bar but is judged not practically meaningful.

Controlled fixed-camera footage, multi-camera 3D and inline skating remain future work. Full detail in `docs/CAPABILITIES_PHASE6.md`; summary in `docs/PHASE6_SUMMARY.md`.


### Phase 7: Inline Double Push Detection & Technique Feedback (Complete, 10/18–10/27)
> *To what extent can single-camera pose estimation, extended to the feet, detect the inline double push and describe how well it is executed, clearly enough to help skaters learn and improve their technique?*

- **Foot tracking (7a):** heel and toe points on the correct skate in 98% of full-body frames (target 90% met); feet-only close-ups can't be measured.
- **Ground truth (7b):** the technique defined in measurable terms; normal, double-push and flawed double-push examples labelled from elite technique videos. In the first example the foot clearly crosses under the body during double push and barely does in normal skating.
- **Detection, first test (10/19):** on close front-view footage, every double push separated from every normal stride (a foot under the body in 50-60% vs 10-32% of frames); on small, diagonal race footage the measure breaks down, so footage like that is reported as "can't judge". With the rule set on Joey Mantia and tested on other skaters (10/22), it was correct on 77.8% of windows (target 85% not met); two further attempts (where the recovering foot lands: 72.2%; both measures combined, tested on a new skater: 60.9%) also fell short, so detection is closed: about 3 in 4 correct on skaters it wasn't set on, well above chance but not reliable enough to label footage on its own. A first automatic feedback report (each measure against the elite range, with coaching advice) failed its pre-set test: it missed real flaws and flagged other elite skaters' style differences.
- **Visual comparison tool (7d):** `doublepush_compare.py` shows a skater's measured double push (where the recovering foot lands, how far the foot comes under the body, hip movement) beside an elite example, with plain-language explanations and coaching cues; the skater or coach makes the judgement. Summary in `docs/PHASE7_SUMMARY.md`.
- Side track: controlled ice footage with a real fatigue measure. Full detail in `docs/CAPABILITIES_PHASE7.md`.

### Phase 8: Stroke Rate & Pacing in Long Track Races (Complete, 10/28–11/5)
> *To what extent can single-camera pose estimation count a long track skater's strokes reliably enough to measure stroke rate and stroke length lap by lap, and how do they change across a race and between faster and slower skaters?*

- **Plan (10/28):** count strokes on whole-race broadcasts (Phase 6 pure pieces and corner/straight detection, Phase 7 touchdown signal), take speed from lap times (read from the broadcast race clock), and compare stroke rate and stroke length across laps and between skaters. Stroke-count test clips (21 Beijing 2022 straightaways, 10 held out by skater) marked by hand. Stroke counter (feet furthest apart sideways, `stroke_counter.py`) tested once: 84.2% of set-downs found within 0.1 s on normal-size test clips (target 85% not met, by one set-down); stroke counts matched on 6 of 7 clips; small skaters not countable reliably. Lap times for six skaters read from the broadcast's split graphic (78 laps, all checked). Stroke-rate rules fixed before any race results; all 133 race stretches labelled. Six-skater result (11/1): no general claim (stroke rate fell late for 3 skaters, rose for 2; 4 of 6 needed); Bloemen's fall past the 10% bar; hand checks found the counter double-counting on some stretches and corner-exit crossovers inside stretches labelled straight. A second analysis on straight strokes only (11/3, updated 11/4) left 3 skaters measurable, none past the bar, and did not confirm the earlier falls. Pacing sheets per skater in `reports/pacing/`. Full detail in `docs/CAPABILITIES_PHASE8.md`.
- **Result (11/5):** the counter works on clean straightaway clips but cannot give trustworthy lap-by-lap stroke rates from race broadcasts without hand checking; no general claim about stroke rate across a race; lap times read from the broadcast held up well and show pacing clearly. Pacing sheets in `reports/pacing/`, summary in `docs/PHASE8_SUMMARY.md`.

### Phase 9: Skating Phase Model & Pacing Database (In Progress, 11/9–)
> *To what extent can one model, trained on hand labels gathered across Phases 4-9, label every frame of a long track race broadcast as start, straightaway or corner, and find each stroke set-down, accurately enough on races it has never seen to replace hand labelling? And how do elite long track skaters pace their races across distances, skaters and seasons?*

- **Plan (11/9):** a long-running phase in rounds. Each newly labelled race is first a test the model has never seen, then joins its training data. Lap times for both skaters in each pair are read from race broadcasts into one pacing database. Combines labels and tools from Phases 4-8. Full detail in `docs/CAPABILITIES_PHASE9.md`. Pacing database has all 12 skaters of the Beijing 2022 5000 m (11/12, checked); race phase marking started with `mark_phases.py`; label rules and model targets fixed 11/13 before any model; pair 10 marked for both skaters and old labels audited (11/14); identity confirmed per stretch and the round 1 test race marked (11/15). Round 1 setup fixed before training (11/16). Round 1 (11/17): 98.8% of frames on an unseen skater, but a test mostly of corners; boundaries not testable; round 2 rules fixed. Round 2 test pair marked (11/18). Round 2 (11/19): 89.8% on corner and straight scores averaged (target met), but only 16 straight frames; close-ups on this broadcast are almost all in corners. Round 3 (planned 11/20) tests straights on the Calgary 2025 10,000 m, with a Teachable Machine comparison; the researcher's straight cues, built as pose measures, did not help on Beijing (11/21). Round 3 (11/22): straights 80.7% and corners 97.8% on the unseen Calgary broadcast (target met), corner boundaries 67% (not met); the pose model beat Teachable Machine (83.3%). Round 4 (11/24): on an unseen race (Inzell), pose model 96.0% with straights 92.1% and corners 100%; Teachable Machine 90.8% with straights 94.5%; both over the 85% target. Tested on all three broadcasts each left out (11/28): pose model 95.5%; Teachable Machine helpers judge every frame but lose accuracy on unfamiliar footage. Five broadcasts each left out (11/30): pose model 94.2%. Final check, run once on an untouched race (Stavanger 10,000 m, 12/01): 96.2% (target met), corner timing 77% (target 85% not met). Corner strokes can now be removed automatically, but stroke rate across a race is still not measurable reliably from broadcasts.
---

## 📊 Verified Pipeline & Dashboard Capabilities

* **🎥 Automated Video Ingestion:** Processes raw MP4 files and YouTube URLs end-to-end via `yt_dlp`.
* **🤖 Real Pose Estimation:** MediaPipe Tasks `PoseLandmarker` API (migrated 9/08 off the removed legacy `mp.solutions.pose` API).
* **🦴 Bone-Length Calibration:** Auto-skips intro/title cards, picks whichever leg is visible per frame, and, as of 9/15, maintains correct skater identity via position continuity and appearance-histogram matching when multiple people are in frame. Validated against genuine pack-racing footage 9/18 (135/135 sample-reviewed correct).
* **📐 Real Biomechanical Features:** Knee flexion angles, hip/shoulder position, torso-lean/crouch angle, hip velocity/acceleration (Phase 4 additions).
* **👥 Real Cross-Skater Comparison:** DTW-based comparison with honest tiered fallback (video → CSV → clearly-labeled simulated) instead of faking results when data's unavailable.
* **🏁 Real Fresh-vs-Fatigued Analysis:** Real stride-frequency and variability computation where source data exists, honest simulated fallback otherwise.
* **⚡ ONNX Edge Runtime:** FP32 genuinely functional and 3.08x faster (verified 9/16); INT8 documented as a known, unresolved correctness limitation.
* **🖥️ Interactive Dashboard:** Persistent session state, live thresholds, auto-digest mode, CSV export.
* **📊 Statistical Ablation Framework:** Leave-One-Skater-Out cross-validation, paired significance testing, incremental/resumable experiment runs.

---

## 🚀 Getting Started & Execution

```bash
# Install dependencies (requirements.txt is a real, verified pip freeze as of 9/12)
pip install -r requirements.txt

# Run the Streamlit dashboard
python -m streamlit run app.py

# Phase 3 research scripts
python -m run_bone_scaling_ablation           # 3a: general cross-subject variance
python -m run_fatigue_separability_ablation   # 3b: fatigue-detection separability
python -m analyze_phase3_results              # Combined statistical analysis
python -m outlier_sensitivity_check           # Outlier robustness check

# Phase 4 research scripts
python -m find_candidate_start_moments        # Automated start detection (documented limitations)
python -m browse_frames_manually --video <path> --start <s> --end <s>  # Manual verification fallback
python -m compare_technique_phases            # Start/corner/straightaway comparison
python -m diagnose_tracking_swap              # Multi-person tracking validation

# Phase 6 research scripts
python -m dual_track --batch <clips.csv>        # YOLO + ByteTrack two-skater tracking
python -m detect_cuts --batch <clips.csv>       # Camera-cut detection
python -m make_piece_sheets --video <path> --name <name> --fps <fps>  # Pure pieces + review sheets
python -m piece_pose --video <path> --name <name>  # Pose on each piece's tracker box
python -m recovered_segments                    # Labelled pieces -> 5f segments

# ONNX
python -m export_onnx_model     # Real export + quantization
python -m benchmark_onnx_speed  # Real measured speed comparison
```

Always run with Python's `-m` flag to avoid relative import path issues.

---

## 📈 Project Documentation

All tracking documents live in `docs/`:

* **`JOURNAL.md`**, **`HOURS.md`**: daily engineering log and time tracking, with a 9/12 correction pass on earlier entries
* **`CAPABILITIES_PHASE1.md`** through **`CAPABILITIES_PHASE8.md`**: verified capability logs per phase
* **`PHASE1_SUMMARY.md`** through **`PHASE8_SUMMARY.md`**: honest, narrative research conclusions per phase
* **`MARKING_PLAYER.md`**: the hand-marking player (`mark_setdowns.py`): why it exists, how it works, keys and marking rules
* **`MILESTONES.md`**: high-level milestone summary
* **`FIXES.md`**: consolidated correction/retraction log
* **`DEMONSTRATION.md`**: setup and usage guide, with a correction banner on outdated screenshots

---

## 🛠️ System Architecture

```text
[Raw Video / YouTube URL] → [pipeline_engine.py: yt_dlp + MediaPipe PoseLandmarker
                              + multi-person identity tracking]
                                          │
              [Bone-Length Calibration + Butterworth Filtering
               + Start/Corner/Straightaway Feature Extraction]
                                          │
                    [PyTorch LSTM Autoencoder: Reconstruction Loss]
                                          │
        [Streamlit Dashboard: Metrics, Charts, CSV Export, Cross-Skater Comparison]
```

---

## 🧹 Repository Notes

Some `.onnx` model files reflect an attempted (and now partially real, partially documented-as-broken) quantization; see Phase 2 status above. Ephemeral cache/temp files are gitignored as of 9/12; legacy exploratory scripts are preserved in `archive/` rather than deleted. Git tags mark key historical milestones (`v1-real-cross-skater-comparison`, `v2-repo-cleanup-complete`, `v3-multiperson-tracking-fix`).