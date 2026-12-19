# Phase 9 Summary & Conclusion

> **Finished 12/02. Phase 9 complete.** Numbers are taken from the analysis
> outputs and `docs/CAPABILITIES_PHASE9.md`. The pacing database (9B) becomes
> its own phase; the Beijing lap times already read for it carry over.
> **Updated 12/04** with the second final check (Obihiro 2026 5000 m), which
> tests the rhythm and lap-clock steps added after the first one.

## The Question
To what extent can one model, trained on my hand labels, label every frame of
a long track race broadcast as straightaway or corner accurately enough, on
races it has never seen, to replace hand labelling? And once it can, does
removing corner strokes answer the Phase 8 stroke rate questions?

Targets, each fixed before the test it was used on:
- At least **85%** of frames correct on an unseen race (the average of the
  corner and straight scores). This applies from round 2 on: the target set on
  11/13 for round 1 was 80% of frames, raised to 85% on 11/17 before round 2.
- At least **85%** of corner entries and exits found within **0.5 s** of my
  mark (timing), set on 11/13.

## What I Actually Did
- **Marked seven races from five broadcasts by hand:** every corner entry and
  exit, the start and the finish. Beijing 2022 5000 m (Swings, van der Poel,
  Bloemen, Bergsma), Calgary 2025 10,000 m (Ghiotto), Inzell 2026 5000 m
  (Eitrem), Tomaszow 2026 5000 m (Semirunniy, Holbo Dyrset), Calgary 5000 m
  (van der Poel) and Stavanger 10,000 m (van der Poel, kept for the final
  check). I used only the skater the camera mostly follows.
- **Checked every stretch by eye** to confirm the tracked person was the right
  skater, and called the phase of stretches the marks could not cover.
- **Built the model in rounds.** Each round tested on a race the model had
  never seen, with the rules fixed and committed first, and was run once.
- **Trained Teachable Machine models** on pictures I labelled: full-body and
  upper-body (corner or straight) and identity (racer or not).
- **Improved the whole model** by leaving each broadcast out in turn, then ran
  one final check on Stavanger, which nothing had been tuned on.
- **Redid the Phase 8 stroke rate questions** with the model removing corner
  strokes, under rules fixed before computing.
- **Made the labels less choppy (12/02-12/04).** The final check showed the
  model answers on only about a fifth of race frames. I added two steps, tested
  first on the development skaters only: the rhythm of the race (corners and
  straights alternate and each lasts a few seconds) and the skater's position
  in the lap from the race clock and lap splits. I then marked a new race,
  Obihiro 2026 World Cup 5000 m (Viktor Hald Thorup), and ran a second final
  check once, with the rules committed before any tracking or marking.

## The Model
- **Input:** the skater's pose (MediaPipe) over a 1.0 s window: where each
  foot is compared with the hips, the gap between the feet, whether the feet
  cross, and how the hips move.
- **Model:** a gradient-boosted tree classifier, then 0.8 s of smoothing.
- **"Can't judge":** frames where the feet are barely visible (visibility
  below 0.3) get no answer instead of a guess.
- **Choice of system (11/28):** the pose model alone. The Teachable Machine
  helpers judge every frame but lost 6-10 points on unfamiliar zoomed-in
  footage, so they are reported alongside, not used.
- **Rhythm and lap clock (12/02):** the pose model's answers are read as one
  sequence over the whole race, in which each corner or straight lasts at
  least 3 s. The skater's position in the lap adds a small push towards corner
  or straight, learned from my marks on other races. A frame gets a label only
  when the chance is at least 95%; otherwise it stays "unsure". This lets the
  model label frames where the skater is off camera, and I chose the 95%
  cutoff to keep fewer labels but more accurate ones.

## The Result

**Rounds (each run once, on a race the model had never seen):**

| Round | Test | Frames correct | Timing |
|---|---|---|---|
| 1 | Bloemen, Beijing | 98.8% (92% of frames were corners) | too little data |
| 2 | Bergsma, Beijing | 89.8% (only 16 straight frames) | too little data |
| 3 | Ghiotto, Calgary | 89.3% (straights 80.7%) | 66.7% |
| 4 | Eitrem, Inzell | 96.0% (straights 92.1%) | too little data |

**Each broadcast left out (five broadcasts, 11/30):** pose model 94.2%
(corners 93.1%, straights 95.3%), 83% of frames judged, timing 74%. With each
skater left out: 95.7%. The weakest case was van der Poel in Calgary 5000 m
(82.3%).

**Final check on Stavanger 10,000 m (12/01, run once):**

| | Pose model (official) | With full-body helper (alongside) |
|---|---|---|
| Corners | 98.2% (2,062 of 2,099) | 99.0% |
| Straights | 94.2% (794 of 843) | 95.1% |
| Average (target 85%) | **96.2%, met** | 97.0% |
| Timing within 0.5 s (target 85%) | **23 of 30 (77%), not met** | 79% |
| Frames judged | 78% | 100% |

The mistakes fell into three kinds: head-on close-ups where the legs are
hidden (straights called corners), corner entries on the side camera called
0.3-0.5 s late (6 of the 7 missed boundaries were entries), and far wide
shots. I checked the one doubtful stretch and it was a real model mistake;
no mark errors were found.

**Second final check on Obihiro 2026 World Cup 5000 m (12/04, run once):**
a new arena, broadcast and skater (Viktor Hald Thorup), with the pose model
trained on all ten skater-races I marked, Stavanger included.

| | Pose model alone (as on Stavanger) | With rhythm and lap clock (main) |
|---|---|---|
| Corners | 96.3% (574 of 596) | 99.2% (2,896 of 2,920) |
| Straights | 100% (81 of 81) | 99.8% (2,179 of 2,184) |
| Average (target 85%) | 98.2%, **too little data** (under 100 straights) | **99.5%, met** |
| Share of the marked race labelled | about 10% (frames where he is big enough) | **64%** (development test: 71%) |
| Timing within 0.5 s | 4 of 5, too little data | 7 of 11 (64%), reported only |

The camera shared its time between the two skaters, so Hald Thorup was big
enough for the pose model on only 7% of race frames (van der Poel at Stavanger:
30%). The pose model alone therefore had too few straights to score. The rhythm
and lap clock labelled about two-thirds of the race, most of it with him off
camera or too small, at 99.5%, close to what the development test predicted
(99.3%). On the frames the pose model judges, the two systems scored the same
(98.2%), but with only 81 straights that comparison also counts as too little
data.

After the run I checked the missed boundaries on a frame sheet. Two exits had
been marked when the camera came back to Hald Thorup, after he had left the
corner off camera. With those two flagged and the same answers scored again
alongside, the main system scores 99.9% and finds 6 of 9 boundaries; the
remaining misses come from how the timing check treats unseen corners and
"unsure" frames next to a boundary. The official 99.5% stands.

**Stroke rate without corner strokes (12/01):**
- **Part C, Beijing 5000 m (the Phase 8 race):** the model's straight frames
  covered 93% of my Phase 8 straight marks, and five skaters could be measured
  instead of three. **No general claim:** Kramer +5.4%, Roest +3.7%, Bergsma
  +6.8%, van der Poel 0.0%, none past the 10% bar. Bloemen's -47.7% rests on
  one early stretch that Phase 8 already showed was a counter over-count.
  Rijhnen can't be measured.
- **Part A, the six races marked outside Beijing:** only 2 of 6 could be
  measured (Ghiotto +11.9% on one early stretch, Semirunniy -9.1%), so no
  general claim.
- **Part B, van der Poel across three races:** can't be answered. There is no
  rate for him in Calgary 5000 m and none early in Stavanger.
- With my marks deciding straight and corner instead of the model, the
  answers are nearly the same, so the limit is the footage and the stroke
  counter, not corner detection.

## Why This Result Is Trustworthy
- **Rules first, one run.** Every round, both final checks and every stroke
  rate part had its rules committed before running, and each was run once.
  `final_check.py` and `final_check2.py` refuse to run a second time.
- **The improvement was tested on a new race.** The rhythm and lap-clock
  settings were chosen on the development skaters, and that 99.3% was
  optimistic until Obihiro, which nothing was tuned on, gave 99.5%.
- **Tested on footage it never saw.** Every score comes from a race, or a
  whole broadcast, left out of training. The final race was kept untouched
  until its rules were committed.
- **Shortfalls are reported as shortfalls.** Timing missed its target; parts
  A and B mostly can't be measured.
- **Corrections sit next to the official result.** The timing check was found
  to allow 0.6 s at 25 fps instead of 0.5 s. At exactly 0.5 s the final check
  scores 20 of 26 (77%); the official 23 of 30 stands. Accuracy did not
  change.
- **Checks added after seeing a result are labelled,** such as the
  "no rates above 100/min" view of stroke rate.
- **Skating knowledge shaped the model.** My corner rule (first to last
  crossover), my cues for telling straights from corners, and my decision to
  use only the skater the camera follows all came from watching the races.

## Honest Limitations
- **Timing is 77%, not 85%.** Broadcast cameras rarely hold a close-up through
  a corner entry, so only 30 boundaries could be scored in the final check. With
  the rhythm step, timing was 64% (7 of 11) on Obihiro; it needs its own way of
  being measured and is left for a later phase.
- **A third of the race is still "unsure."** The rhythm and lap clock raised
  the labelled share from about a fifth to about two-thirds, but they need the
  race clock and lap splits from the broadcast graphic.
- **Finding the right skater still needs my stretch check.** The suit-colour
  rule keeps 96% of right stretches but drops only 68% of wrong ones, and it
  fails when both skaters' suits share colours.
- **Two final races, two skaters.** van der Poel appears in three races, so
  the earlier tests lean on him; Obihiro adds a new skater but only one.
- **The stroke counter is unchanged from Phase 8.** It still over-counts on
  some race stretches and finds few set-downs on 25 fps zoomed footage.
- **Broadcast stretches are short** (median 1.6-2.0 s on the new races, against
  3.3 s on Beijing), which limits stroke rate more than corners do.

## What It Actually Means
A pose model can now tell corners from straights on race broadcasts it has
never seen, at 94-96% of frames, which is far beyond the 77% of Phase 5g and
the 81.7% of Phase 6d. Reading the whole race as a rhythm of corners and
straights, with the skater's place in the lap, lets it label about two-thirds
of a race at over 99%, even where the skater is off camera. That was the
problem behind the Phase 8 stroke rate errors, and it is solved well enough
that corners no longer need trimming by hand. Timing each corner to within
half a second is not there yet.

Removing corners did not, however, make stroke rate across a race
measurable. Once corners were gone, what remained was the counter and the
footage: too few long, clear stretches of one skater, especially early in a
race. Lap times from the broadcast stay the most reliable measure, which is
why pacing becomes the next phase.

## How I Used AI
I used Claude (an AI assistant) throughout this phase.

**What I did:**
- Chose the research questions, the plan and the order of the tests.
- Marked every corner entry and exit, start and finish, and checked every
  stretch for the right skater and for straight or corner.
- Labelled all the Teachable Machine pictures and trained the models.
- Gave the skating knowledge: the corner rule, the cues for straights and
  corners, the suit colours, and which skater to use in each race.

**Where AI helped me:**
- Helped with the code and ran the analyses.
- Ran skater tracking and pose extraction on each race video, and made the
  stretch sheets I checked.
- Ran the suit-colour rule test on every race I had checked by stretch (431 of
  448 correct stretches kept, 13 of 19 wrong ones dropped).
- Made the split-graphic sheets for the five new races and Obihiro, and
  drafted lap times from them, which I checked lap by lap.
- Downloaded and cut the Obihiro race video and made the scouting sheets I used
  to choose the pair and the skater.

## What This Sets Up Next
- **Pacing as its own phase.** The Beijing 2022 5000 m lap times are read
  for all 12 skaters (154 laps), and lap times are checked for the six new
  skater-races. The pacing questions (race shape by distance, whether faster
  skaters pace more evenly, where fades start) need many more races.
- **Model pre-labels, I correct.** The model is accurate enough to propose
  corners and straights on a new race, so I only fix its mistakes, which
  would make adding races much faster.
- **Corner timing,** with a model aimed at the moment of change rather than
  each frame's label.
- **Stroke rate needs better footage,** such as my own fixed-camera video of a
  straightaway, more than a better corner model.
