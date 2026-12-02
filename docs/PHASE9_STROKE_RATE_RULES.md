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

## Later parts
- **Part A (all marked races) and Part B (van der Poel in Beijing, Calgary
  and Stavanger)** follow after Part C, with their own rules fixed before they
  are run (they need lap times for the new races first).
