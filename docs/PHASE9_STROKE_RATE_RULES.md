# Phase 9: Stroke Rate Without Corner Strokes (Rules)

These rules are fixed before the Phase 9 model labels any Phase 8 stretch and
before any new stroke rate is computed.

## The question (from Phase 8)
1. Does stroke rate rise, fall or stay level across a race?
2. When lap times slow late in a race, is it mostly a drop in stroke rate or
   in stroke length?
3. Does the faster skater differ in stroke rate, stroke length, or both?

In Phase 8 corner crossovers were mixed into some straightaway stretches, and
I could only remove them by hand on a few stretches. Now the Phase 9 model
decides, frame by frame, which parts are straight.

## Part C first: the Phase 8 race
- **Race and skaters:** Beijing 2022 men's 5000 m, the same six skaters as
  Phase 8 (Kramer, Rijhnen, Roest, Bergsma, Bloemen, van der Poel).
- **Stretches:** every Phase 8 stretch I confirmed as the named skater
  (`stroke_rate/stretch_labels.csv`, skater not "other"), whatever its Phase 8
  phase label (straight, mixed or corner). The model, not the Phase 8 label,
  decides which frames are straight.
- **Pose data:** the Phase 8 race files (`stroke_rate/race_<pair>.csv`), with
  the same frames and the same pose as in Phase 8.

## How the straight parts are found
- **Model:** the Phase 9 pose model with the frozen final-check settings (1.0 s
  window, 0.8 s smoothing). Frames with foot visibility below 0.3 are "can't
  judge" and are not used.
- **No skater is labelled by a model trained on them:** for van der Poel,
  Bloemen and Bergsma (who are in the Phase 9 training data), the model is
  trained on the other development skaters only. Kramer, Rijhnen and Roest
  are labelled by the model trained on all nine development skaters.
- **Straight pieces:** consecutive frames the model calls straight inside a
  stretch. Everything else (corner, can't judge) is left out.

## How stroke rate is measured (same as Phase 8)
- **Set-downs:** the locked 8c counter (`stroke_counter.setdowns`), run on
  each straight piece.
- **Rate:** 60 x frame rate / median gap between set-downs, using only gaps
  inside the same straight piece. A stretch needs at least 3 set-downs in its
  straight pieces to get a rate.
- **Stroke length:** lap speed (400 m / lap time) / (stroke rate / 60), as in
  Phase 8.

## What counts as a result (same rules as Phase 8)
- A skater's early (laps 2-5) vs late (laps 9-12) change in median stroke rate
  counts only if it is above 10%.
- A general claim needs the same direction in at least 4 of the 6 skaters.
- Results are reported for every skater, including "can't measure" where a
  skater has no early or no late rate.

## Checks reported alongside (not used for the result)
- How well the model's straight pieces agree with the frames I marked as
  really straight in Phase 8 (`stroke_rate/straight_marks.csv`).
- Each skater's rates next to the three Phase 8 versions (counter,
  hand-checked, straight-only).

## Known limits (stated before the result)
- The counter itself is unchanged: in Phase 8 it over-counted on some race
  stretches. Removing corners does not fix that.
- The model calls a corner entry about 0.3-0.5 s late on some side views (final
  check), so a few crossovers at the start of a corner can remain in a
  straight piece.

## Parts A and B (rules added 12/01, after part C was run, before A and B)

### Part A: the races I marked outside Beijing
- **Skater-races (6):** Ghiotto (Calgary 2025, 10,000 m), Eitrem (Inzell 2026,
  5000 m), Semirunniy and Holbo Dyrset (Tomaszow 2026, 5000 m), van der Poel
  (Calgary 5000 m and Stavanger 10,000 m). Beijing is covered by part C.
- **Stretches:** every stretch I confirmed as the named skater in the Phase 9
  stretch checks (`phase9/runs_<pair>.csv`, identity ok), with the Phase 9
  pose files (`phase9/pose_<pair>_<skater>.csv`).
- **Lap times:** the split graphics I checked on 12/01
  (`stroke_rate/lap_times_new.csv`). Laps the broadcast did not show have no
  lap time; their place in the race is filled in evenly between the shown
  splits, only to give each stretch its lap number.
- **Race clock:** clock 0 at my start mark. Where there is no start mark, from
  the race clock graphic (Inzell), or the pair partner's start mark (Holbo
  Dyrset, same start as Semirunniy).

### Part B: van der Poel in three races
- **Races:** Beijing 2022 5000 m (from part C), Calgary 5000 m and Stavanger
  10,000 m (from part A), compared with each other.
- **Questions:** Is his early-to-late change the same in all three races? Is
  his straightaway stroke rate different in the 10,000 m than in the 5000 m?

### How straight parts and stroke rate are found (same as part C)
- **Model:** the Phase 9 pose model, final-check settings, can't judge below
  foot visibility 0.3. Each race is labelled by a model that **never saw its
  broadcast**: the model trained without that broadcast from the five-broadcast
  test (Calgary 2025 and Calgary 5000 m without both Calgary races), and for
  Stavanger the final-check model.
- **Straight pieces, counter, rate and stroke length:** exactly as part C
  (locked 8c counter, gaps only inside a straight piece, at least 3 set-downs
  per stretch; stroke length only for laps with a lap time).

### Early and late laps
- **5000 m:** laps 2-5 early, 9-12 late (as Phase 8 and part C).
- **10,000 m:** laps 2-9 early, 17-24 late (the same share of the race,
  leaving out the first and last lap).

### What counts as a result
- **A skater's change** from early to late counts only if it is above 10%.
- **Part A general claim:** the same direction in at least 4 of the 6
  skater-races (as the 4 of 6 rule in Phase 8 and part C).
- **Part B:** a difference between two of van der Poel's races counts only if
  it is above 10%.
- Every skater-race is reported, including "can't measure".

### Reported alongside (not used for the result)
- **Marks version:** the same rates with my marks deciding straight and corner
  instead of the model (possible here because these races are marked), to
  show how much the model's labels change the answer.
- **High-rate check (added after seeing part C):** results also shown leaving
  out stretches above 100 strokes/min, the level at which Phase 8 hand-checked
  the counter. Part C showed every large outlier came from counter
  over-counting.
