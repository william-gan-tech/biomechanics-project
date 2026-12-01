# Phase 9 Final Check: Rules

## The race
- **Stavanger 10,000 m, Nils van der Poel only.** He is the skater the camera
  follows; I decided on 11/29 not to use partners who are rarely close up.
- I have not used this race for anything: no marks, no Teachable Machine
  pictures, no settings chosen on it. It was only tracked, run through pose,
  and given a live check (11/27), none of which use its answers.

## Order of steps
1. I approve these rules and commit them.
2. I mark van der Poel (start, entries, exits, straight strokes inside
   corners, finish), only what is seen on camera.
3. I do the stretch check by eye: which stretches are van der Poel, and a
   straight or corner call for any stretch the marks do not cover. I do this
   without seeing any model output.
4. I may correct marks from frame sheets only **before** the run, for the same
   reasons as on earlier races (a mark made when the camera came back, an exit
   not seen).
5. I freeze the models (below) and run the check **once**.

## What I run (frozen)
- **Main system: the pose model alone, with "can't judge".**
  - Trained on all nine skaters I marked (Beijing, Calgary, Inzell,
    Tomaszow), with the settings I chose on 11/27: 1.0 s window, 0.8 s
    smoothing, frames down to 100 px allowed within 1.5 s of entries and
    exits for confirmed stretches.
  - Frames where the feet are barely visible (foot visibility below 0.3) are
    "can't judge".
- **Reported alongside:** the same pose model, with my full-body Teachable
  Machine model trained on all broadcasts (`phase9/tm_model_full_all`)
  judging the can't-judge frames.
- I do not retrain, change settings, or choose another combination after
  seeing the results.

## How I score it (same as my development tests)
- **Labels** come from my marks with the label rules (fitting marks only,
  flagged marks left out, spans over 12 s left unlabelled), plus my
  per-stretch calls.
- **Frames:** scored outside a 0.25 s margin around each entry and exit;
  frames below the normal size (the 100 px extras) are used for timing but
  not scored as frames.
- **Main score:** the average of the corner score and the straight score.
- **Timing:** a boundary counts as found when the model's change from
  straight to corner (or back) is within 0.5 s of my mark.
- **Frames judged:** the share of usable frames with an answer.

## Targets
| Measure | Target | Counts only if |
|---|---|---|
| Average of corner and straight (main) | **85%** | at least 100 corner and 100 straight frames scored |
| Corners, straights separately | reported, 85% aimed for | at least 100 frames each |
| Timing (boundaries within 0.5 s) | **85%** | at least 10 boundaries scorable |
| Frames judged | reported, no target | |

If a measure falls below its "counts only if" amount, I report it as too
little data rather than as a pass or fail.

## After the run
- The first result is the official one. If I find an error in my marks or
  stretch check afterwards, I correct it and report the corrected result
  **next to** the official one, never in place of it.
- I report the result together with my development results (each broadcast
  left out, five broadcasts), so the final check can be compared with what
  the tests predicted.
