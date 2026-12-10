# Repository Structure

## Root: active pipeline code

### Core pipeline
- `app.py`: main Streamlit dashboard (moved here from `src/` on 9/12; this is the live entry point; confirm this matches your Streamlit Cloud "main file path" setting)
- `pipeline_engine.py`: core video ingestion, bone-length calibration, multi-person identity tracking (added 9/15), feature extraction
- `preprocess_video.py`: MediaPipe pose extraction with bone-length normalization
- `cross_skater_compare.py`: real DTW-based cross-skater comparison (Dashboard Mode 1)

### Phase 3 (cross-subject generalization)
- `run_bone_scaling_ablation.py`: Phase 3a: cross-subject general-variance ablation
- `run_fatigue_separability_ablation.py`: Phase 3b: fatigue-separability ablation
- `analyze_phase3_results.py`: combined statistical analysis (paired Wilcoxon tests)
- `outlier_sensitivity_check.py`: outlier robustness check on 3a/3b results

### Phase 4 (start/corner/straightaway analysis)
- `audit_footage_for_starts.py`: checks existing footage for genuine simultaneous multi-person content
- `start_phase_features.py`: torso-lean angle, hip velocity/acceleration feature engineering
- `find_candidate_start_moments.py`: automated acceleration-spike start detection (documented limitations; see `CAPABILITIES_PHASE4.md`)
- `test_start_candidate.py`: general-purpose download + time-windowed candidate search
- `browse_frames_manually.py`: manual frame-by-frame visual verification (fallback when automated detection fails)
- `compare_start_vs_cruise.py`: early start-vs-cruise comparison (superseded by `compare_technique_phases.py`)
- `check_same_skater_identity.py`: appearance-histogram-based identity check
- `check_gap_continuity.py`: spatial-continuity-based identity check (more decisive than appearance alone)
- `compare_technique_phases.py`: real within-subject start/corner/straightaway comparison
- `diagnose_tracking_swap.py`: frame-by-frame multi-person tracking diagnostic (9/15, extended 9/18)

### Phase 5 (form analysis & coaching reference, 9/23–10/7)
- `manage_labeled_segments.py`: labeled-segment log (`labeled_segments.csv`); `--add`, `--remove`, `--list`, `--summary`
- `compare_to_elite_reference.py`: 5a elite-anchor reference (`elite_reference_profile.csv`) and comparison; per-segment rescaling, per-second units, `SEGMENT_TRIM_FRAMES`
- `validate_elite_reference_loo.py`: leave-one-out calibration of the reference
- `diagnose_sit_height_scale.py`: found the per-video camera-scale calibration bug (9/28)
- `stride_rhythm.py`: 5d stride period, rhythm evenness, left/right timing
- `stroke_clips.py`: 8b slowed clips with frame numbers for marking stroke set-downs by hand
- `mark_setdowns.py`: 8b player that records hand-marked set-down frames (see `docs/MARKING_PLAYER.md`)
- `stroke_track.py`: 8c pose tracking on the stroke-count clips
- `stroke_counter.py`: 8c automatic stroke counter and its test against the hand marks
- `lap_graphics.py`: 8a sheets of the broadcast's lap-time graphic, for reading splits
- `race_pose.py`: 8d pose on every frame of whole races (with camera cuts and race-clock check)
- `stroke_stretches.py`: 8d usable race stretches and sheets for labelling them
- `stroke_rate_laps.py`: 8d stroke rate and stroke length lap by lap, early vs late per skater
- `straight_clips.py`: 8d clips for marking where each race stretch is really straight
- `pacing_sheets.py`: 8e pacing sheet per skater (`reports/pacing/`)
- `pacing/lap_times.csv`: Phase 9 pacing database, lap times read from race broadcasts
- `finish_graphics.py`: 9d sheets of the broadcast's finish graphic (finish times)
- `mark_phases.py`: 9a player for marking start, corner entry and exit, and finish across a whole race (`phase9/phase_marks.csv`); `--cut` writes a pair's race to `phase9/clips/` (not in git)
- `phase_check_sheet.py`: 9a sheet of frames with the label the marks give each one, for checking marks by eye
- `skater_pose.py`: 9b pose per named skater (Phase 6 tracks, suit colour for identity; `phase9/pose_<pair>_<skater>.csv`)
- `label_audit.py`: 9a comparison of old Phase 6 corner/straight labels with the frame-precise marks
- `phase_model.py`: 9b skating phase model (corner vs straight per frame), swap test and one-time round tests
- `broadcast_scout.py`: 9 sheets of evenly spaced frames per race with skater size, to find close-ups on straights
- `augment_pose.py`: 9b adds shoulder and knee points to a per-skater pose file (same boxes)
- `export_tm.py`: 9 skater images by label for a Teachable Machine corner/straight model (`phase9/tm_images/`, not in git)
- `label_tm.py`: 9 picture pool and player for choosing and labelling Teachable Machine pictures (`phase9/tm_labels.csv`; pictures not in git); `--late` for late straights, `--upper` for upper-body pictures (`phase9/tm_upper_labels.csv`)
- `review_tm.py`: 9 offline review page of labelled pictures, numbered, with changes applied by number
- `phase_dev.py`: 9 improvement tests on all marked skaters, each left out in turn (settings, feet cutoff, boundaries)
- `tm_folds.py`: 9 folder sets for training Teachable Machine models with one broadcast left out
- `identity_check.py`: 9 tests the Teachable Machine identity models on the broadcast each never saw
- `tm_fold_check.py`, `tm_fold_summary.py`: 9 the whole system tested by leaving each broadcast out (pose model and Teachable Machine helpers)
- `suit_check.py`: 9 tests the suit-colour rule (up to three colours per suit) on every race checked by stretch
- `final_check.py`: 9 the final check on Stavanger 10,000 m, run once (refuses to run again)
- `final_check2.py`, `final_check2_corrected.py`: 9 the second final check on Obihiro 2026 5000 m, run once; and its saved answers scored again with two flagged marks, alongside
- `tm_fold_rescore.py`: 9 re-scores the five-broadcast test with the corrected 0.5 s timing check
- `lap_graphics_new.py`: 9 split-graphic sheets for reading lap times of the races outside Beijing
- `stroke_rate_phase9.py`, `stroke_rate_ab.py`: 9 stroke rate without corner strokes (part C; parts A and B)
- `demo_video.py`: 9 demo video of the phase model on Stavanger next to the hand marks (`reports/demo/`)
- `make_charts.py`: 9 board charts (accuracy across the project, predicted vs found, accuracy vs share labelled) and the pipeline diagram, from committed results only (`reports/charts/`, sources in `chart_numbers.csv`)
- `demo_video_v2.py`: 9 demo video of the second final check on Obihiro (both systems and the ground truth) and, with `--loop`, a 31 s version for the board (`reports/demo/`)
- `obihiro_scout.py`: 9 scouting sheets per pair for the second final check race (Obihiro 2026 5000 m)
- `phase_rhythm.py`, `phase_clock.py`: 9 development tests of the race rhythm and the lap position from the race clock
- `validate_asymmetry_by_phase.py`: 5e corner vs straightaway asymmetry
- `scan_full_race.py`: finds clean single-skater stretches in a full race video
- `make_frame_sheet.py`: frame grids for manual phase/shot calls (single range or `--batch`)
- `make_shot_label_sheets.py`: camera shot-type labelling sheets and `shot_labels.csv`
- `validate_fatigue_form_degradation.py`: 5f early vs late race (form metrics, autoencoder, camera check, baseline control)
- `validate_5f_camera_view.py`: 5f viewpoint checks, within-shot-type and per-skater analysis
- `train_fatigue_model_v2.py`: retrained fatigue autoencoder with collapse checks (`skating_fatigue_model_v2.pth`)
- `audit_phase3_collapse.py`: checks the Phase 3b models for collapse (9/29)
- `form_report.py`: 5g per-skater form report (`reports/`)
- `phase_classifier.py`: 5g automatic corner/straight detection test (10/7; 77%, not adopted)
- Supporting data: `race_scan_*/` (scan results, candidate lists, pair map), `frame_sheets/` (manually reviewed sheets), `stride_rhythm_checks/`

### Phase 6 (dual-skater tracking & automatic phase detection, 10/8–)
- `dual_track.py`: YOLO + ByteTrack two-skater tracking; tracks CSV and review sheet per clip (`--batch`)
- `score_dual_tracking.py`: identity scoring against `dual_tracking/identity_ground_truth.csv` (strict and lenient rules), `--labels`, `--purity` ("pure pieces")
- `relabel_dual.py`: suit-colour appearance relabelling (tested 10/9, not adopted)
- `detect_cuts.py`: camera-cut detection (pixel difference), so no piece crosses a cut
- `find_two_skater_runs.py`: finds both-skaters stretches in the old race scans (superseded by full-race tracking)
- `make_piece_sheets.py`: pure pieces of a tracked race and their review sheets
- `piece_pose.py`: pose measured on a crop around each piece's tracker box (same columns as Phase 5)
- `recovered_segments.py`: labelled pieces to 5f segments with lap numbers (`PHASE5F_RECOVERED=1` in 5f)
- Supporting data: `dual_tracking/` (clip lists, tracks, cuts, pieces, piece labels and pose, ground truth)

### ONNX edge acceleration
- `export_onnx_model.py`: real model export + quantization (9/16)
- `onnx_inference.py`: real `ONNXFatigueDetector` inference wrapper, actually calls `onnxruntime.InferenceSession`
- `benchmark_onnx_speed.py`: real measured PyTorch vs. ONNX speed comparison

### Diagnostics & utilities
- `diagnose_bone_scaling.py`, `diagnose_mia_outlier.py`: earlier calibration diagnostics
- `download_cross_skater_videos.py`, `download_and_check_start_video.py`: batch video downloaders (yt-dlp based)
- `try_bone_scaling.py`, `test_pipeline.py`: standalone quick-test scripts

## Supporting modules (verification status; see `docs/CAPABILITIES_PHASE3.md`)
- `model.py`: `SkatingLSTMAutoencoder` architecture; ✅ real, actively used by all ablation scripts
- `normalize_pose.py`: ✅ real, used
- `multi_view_fusion.py`: real interpolation/merge logic, **not yet integrated** into `pipeline_engine.py`, one known bug (row-position vs. true time-based interpolation)
- `cross_subject_normalization.py`, `dataset.py`, `evaluate_ablation.py`, `evaluate_generalization.py`: legacy Phase 3 exploration; `evaluate_generalization.py` specifically contains a confirmed bug (self-recursive `main()`) and does not test cross-subject generalization as originally claimed; see retraction in `docs/CAPABILITIES_PHASE3.md`

## `docs/`
- `JOURNAL.md`, `HOURS.md`: daily log and time tracking
- `CAPABILITIES_PHASE1.md` through `CAPABILITIES_PHASE9.md`: verified per-phase capability logs
- `PHASE9_CHECKLIST.md`: what to improve or train next in Phase 9 (made 11/26)
- `PHASE9_FINAL_CHECK.md`: the rules for the Phase 9 final check on Stavanger 10,000 m, fixed before marking
- `PHASE9_STROKE_RATE_RULES.md`: the rules for stroke rate without corner strokes (parts A, B and C), fixed before computing
- `PHASE9_SUMMARY.md`: Phase 9 summary and conclusion (first person, with how AI was used)
- `PHASE9_FINAL_CHECK2.md`: the rules for the second final check on Obihiro 2026 5000 m (Hald Thorup), fixed before tracking or marking
- `reports/acsef/research_plan_template.docx`: ACSEF 2027 research plan template (ISEF Form 1A sections and guidance only)
- `ACSEF_2027_TODO.md`: steps to be eligible for ACSEF 2027 (late entry, adult sponsor, ISEF forms, research plan, zFairs)
- `PHASE1_SUMMARY.md` through `PHASE8_SUMMARY.md`: honest narrative research conclusions per phase
- `MILESTONES.md`: high-level milestone summary
- `FIXES.md`: consolidated correction/retraction log
- `DEMONSTRATION.md`: setup and usage guide
- `README.md`: kept in sync with root `README.md`
- `REQUIREMENTS.md`: real, verified `pip freeze` output (regenerated 9/12, grown since)
- this file, `LICENSE`

## `archive/`
- `src_legacy/`: stale duplicate copies of `dashboard.py`, `pipeline_engine.py`, `try_bone_scaling.py` found during the 9/12 cleanup (superseded by root-level versions)
- `phase1_2_scripts/`: ~60 exploratory/debugging scripts from Phase 1–2 development, preserved for history but not part of the active codebase
- `8-30-2026_documentation.md`: retired duplicate of `DEMONSTRATION.md` containing the same fabricated placeholder metrics; kept for record, not active documentation

## Data & output directories
- `data/`, `videos/`: source video files, including Phase 4 downloads (`start_candidate_*.mp4`); most gitignored except intentionally committed samples
- `feature_cache/`, `ablation_feature_cache/`: cached extracted features, keyed by video modification time, regenerated automatically if stale
- `ablation_results/`, `fatigue_separability_results/`: experiment output CSVs and plots (Phase 3a/3b)
- `manual_frame_browse/`, `start_moment_candidates/`: Phase 4 visual-verification frame images
- `phase3_statistical_summary.md`, `phase4a_technique_phase_comparison.csv` (repo root): auto-generated result files

## Known repo hygiene notes
- `skating_model.onnx` (FP32, genuinely functional as of 9/16), `skating_model_int8.onnx` (file-size bug fixed, but a real correctness bug remains, so not usable for inference); see `docs/CAPABILITIES_PHASE2.md`.
- `temp_primary_*.mp4`, `temp_skater_*.mp4`, `downloaded_skater.*`, `rendered_skating_output*.mp4` are gitignored as of 9/12 but may still exist in git history from before that date.
- `data/start_candidate_*.mp4` (Phase 4 downloads): consider gitignoring if not already, same reasoning as other large source videos.