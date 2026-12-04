# Phase 9 Second Final Check: Rules

## Why a second check
The first final check (Stavanger, 12/01) is the official result for the model as
it was: 96.2% of frames correct, timing 77%. After it I tested two follow-up
steps on the development skaters only (12/02): the rhythm of the race (corners
and straights alternate and last a few seconds) and the skater's position in the
lap from the race clock and lap splits. They labelled about 71% of marked race
frames at 99.3%, against about 17% at 93.5% before. Those numbers are optimistic
because the settings were chosen on the same skaters. This check tests them once
on a race I have not used.

## The race
- **Obihiro 2026 World Cup, men's 5000 m, pair 2: Viktor Hald Thorup (Denmark,
  red suit) only.** He is the skater the camera follows; I checked this on
  12/03 from frame sheets of the whole race (one frame every 5 s). Graeme Fish
  (Canada) is not used, as with partners in earlier races.
- New arena, new broadcast, new skater: none of my marked races include Obihiro
  or Hald Thorup.
- I have not used this race for anything: only the scouting sheets were made
  (frames and the size of the largest person), with no tracking, pose, model
  output, marks or settings.
- Video: `data/obihiro_2026_5000m.mp4`, 30 fps, 1080p (ISU broadcast, Day 1,
  2:21:33 to 3:26:01). Pair 2 is at about 9:00 to 15:45 of this video.

## Order of steps
1. I approve these rules and commit them.
2. Tracking and pose are run on pair 2, and the stretch sheets are made, as on
   earlier races. No phase model is run.
3. I mark Hald Thorup (start, entries, exits, straight strokes inside corners,
   finish), only what is seen on camera.
4. I do the stretch check by eye: which stretches are Hald Thorup, and a
   straight or corner call for any stretch the marks do not cover. I do this
   without seeing any model output.
5. Lap times: drafted from the split graphic (cumulative time and lap time),
   which I check lap by lap. Race clock 0 is read from the race clock graphic,
   not from my start mark.
6. I may correct marks, stretches or lap times from frame sheets only **before**
   the run, for the same reasons as on earlier races.
7. I freeze everything below and run the check **once**.

## What I run (frozen)
- **Pose model:** the same model and settings as the first final check (1.0 s
  window, 0.8 s smoothing, frames down to 100 px allowed within 1.5 s of entries
  and exits for confirmed stretches, foot visibility below 0.3 is "can't
  judge"), trained on all ten skaters I have marked: the nine development
  skaters plus van der Poel at Stavanger. Stavanger's official result is
  already fixed, so training on it now does not change it.
- **System 1 (as before):** the pose model alone with "can't judge", exactly as
  the first final check.
- **System 2 (new, main):** System 1's pose answers read through the rhythm step
  and the lap clock, with the settings fixed on 12/02:
  - rhythm strength 0.1, each phase at least 3 s, then a mean extra 4.5 s;
  - lap clock weight 0.02, the chance of a corner at each position in the lap
    (50 bins) learned from the marks of all ten skaters I have marked;
  - a frame is labelled only if the chance is at least 0.95 (fewer labels but
    more accurate); otherwise "unsure";
  - laps without a split at both ends, and lap 1, get no clock evidence.
- I do not retrain, change settings, or choose another combination after seeing
  the results.

## How I score it (same as my development tests)
- **Labels** come from my marks with the label rules (fitting marks only,
  flagged marks left out, spans over 12 s left unlabelled), plus my per-stretch
  calls. Frames within 0.25 s of an entry or exit are not scored.
- **Main score:** the average of the corner score and the straight score.
- **System 1:** main score on the frames it judges (normal size only), timing
  (a change within 0.5 s of my mark), and the share of frames judged, as the
  first final check.
- **System 2:**
  - main score on the frames it labels, over every frame of the race my marks
    label (start to finish), including frames where the skater is off camera;
  - the share of those frames it labels;
  - main score on the frames System 1 judges, which should not be more than
    1 point below System 1;
  - timing is reported only, with no target: on 12/02 it could not be compared
    fairly with System 1 (System 2 labels many more frames), and corner timing
    is left for a later phase.

## Targets
| Measure | Target | Counts only if |
|---|---|---|
| System 2: average of corner and straight on labelled frames (main) | **85%** | at least 100 corner and 100 straight frames labelled |
| System 2: same, on frames System 1 judges | no more than 1 point below System 1 | at least 100 frames each |
| System 2: share of marked race frames labelled | reported, no target (development: about 71%) | |
| System 1: average of corner and straight | **85%** | at least 100 corner and 100 straight frames scored |
| System 1: timing within 0.5 s | **85%** | at least 10 boundaries scorable |
| Corners, straights separately (both systems) | reported | at least 100 frames each |

If a measure falls below its "counts only if" amount, I report it as too little
data rather than as a pass or fail.

## After the run
- The first result is the official one. If I find an error in my marks, stretch
  check or lap times afterwards, I correct it and report the corrected result
  **next to** the official one, never in place of it.
- I report it next to the development results (12/02) and the first final
  check, so it can be compared with what the tests predicted.
