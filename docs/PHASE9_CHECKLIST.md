# Phase 9 Checklist: What to Improve or Train Next

> Made 11/26, after round 4 and the first upper-body check; updated 11/27.
> Tick items off as they are done; the evidence for each is in
> `docs/CAPABILITIES_PHASE9.md`. Improvement results marked "six-skater test"
> come from leaving each marked skater out in turn: they are optimistic, so a
> fresh race stays the final check.

## Where things stand

### What works
| | Evidence |
|---|---|
| Corners with the feet visible | 97.8-100% on three skaters never seen in training (rounds 3 and 4), on two broadcasts |
| Straights with the feet visible | 92% on a new race (round 4), up from 81% (round 3) |
| Working on new broadcasts | Beijing, Calgary and Inzell (different arenas, cameras and frame rates), all above the 85% target |
| Knowing when it cannot tell | the "can't judge" rule removes the frames where it was guessing (about 15-22% of a race) |
| The researcher's Teachable Machine models | full-body model passed round 4 (90.8%, best on straights at 94.5%); upper-body model 95.8% on Eitrem's can't-judge frames (11/26 check) |

### What needs work, and why
| | Why |
|---|---|
| Corner timing (boundaries) | Never properly tested: 66.7% in round 3 (target 85%), too few to score in rounds 1, 2 and 4. Broadcasts rarely keep a close-up through a corner entry or exit. |
| The can't-judge frames | About 15-22% of a race still has no answer. The Teachable Machine models look promising there but have not had a proper test. |
| Upper-body corners specifically | 92% against 99% for straights in the 11/26 check, so corners are the weaker side of the upper-body model. |
| Finding the right skater | Colour still mixes up officials and team staff, so every race needs the researcher's stretch check (the Teachable Machine identity idea, 9g, is not built yet). |
| Amount of evidence | Each round tests one skater on one race. More races would make the numbers more trustworthy. |

## Approach (decided 11/27)
- Improve the **model as a whole** (corners, straights, timing, identity,
  frames judged), measured over all marked races together, not tuned to one
  skater, race or moment.
- **Main measure:** leave one broadcast out (Beijing, Calgary, Inzell; more as
  races are marked), with leaving one skater out as a second view. A race kept
  completely untouched is the final check.

## Decided
- [x] **Feet cutoff for "can't judge":** 0.3 (six-skater test 11/26).
- [x] **Pose model settings (11/27):** 1.0 s window, 0.8 s smoothing, smaller
      skaters (down to 100 px) allowed near corner entries and exits for
      tracked people already confirmed. Six-skater test: 96.0% average, 79% of
      boundaries within 0.5 s (up from 94.1% and 59%).
- [x] **Upper-body model retrained** (`phase9/tm_model_upper_v2`, 11/26).
- [x] **Identity with Teachable Machine tested** (11/27): 97-98% of non-racers
      caught on Calgary and Inzell, 74% on Beijing (each group unseen).
- [x] **System for the final check (decided 11/28):** the pose model alone,
      with "can't judge" where the feet are barely visible, as the main result;
      pose plus the full-body Teachable Machine helper reported alongside.
      Tested by leaving each broadcast out (`tm_fold_check.py`): pose alone
      95.5% average (84% of frames judged, timing 76%); pose plus full-body
      helper 92.9% (all frames, timing 79%); pose plus upper-body helper 90.8%
      (timing 82%). The helpers held or improved accuracy on Beijing and
      Inzell but lost 6-10 points on Calgary's zoomed-in straights.

## Where the whole model is weakest (all marked races, 11/27)
| What | Now | Aim |
|---|---|---|
| Corner timing (boundaries within 0.5 s) | 79% | 85% |
| Identity: non-racers caught on a broadcast not trained on | 74-98% | 95%+ everywhere |
| Full-body Teachable Machine corners | 87% (round 4) | 95% |
| Frames judged (rest "can't judge") | 88% | as high as possible |
| Identity: real racers kept | 90-95% | 98% |
| Straights overall | 96% | keep, while raising the rest |

## Checklist
**Data (the biggest lever for the whole model)**
- [x] **Tomaszow 2026 marked** (11/28): Semirunniy (894 usable frames) and
      Holbo Dyrset (111), identity checked by stretch, marks corrected on frame
      sheets.
- [x] **Calgary 5000 m (World Cup) marked** (11/29): van der Poel only, the
      skater the camera follows (Zakharov is rarely close up).
- [x] **Calgary 5000 m stretch check** (11/30): 61 of 71 stretches van der
      Poel; exit 4158 flagged.
- [x] **New races added to the tests** (11/30): pose model alone 94.2% with
      each broadcast left out, timing 75%; 95.7% with each skater left out.
- [x] **Stavanger 10,000 m kept untouched** until the rules were committed
      (11/30), then marked and checked.

**Training**
- [x] **Final identity model trained on all three groups** (11/27, 810
      pictures, `phase9/tm_model_id_all`).
- [x] **Identity filter tested** (11/28): catches officials but not the other
      skater, who makes up most wrong stretches, so the stretch check stays.
- [ ] **Stricter pick for rarely-filmed skaters:** colour identity always picks
      someone, even when the named skater is off screen (for Holbo, often
      Semirunniy's red band); require a strong colour match before using a box.
      Suit-colour rule tested 11/30 (`suit_check.py`): 96% of right stretches
      kept, 68% of wrong ones dropped; fails when both suits share colours.
- [x] **Full-body and upper-body pictures balanced across broadcasts** (11/27:
      full-body 1,535, upper-body 1,274); eight models trained (11/28), six each
      without one broadcast and two on all three (`phase9/tm_model_full_all`,
      `phase9/tm_model_upper_all`).
- [x] **Which model judges the "can't judge" frames, and combining (11/28):**
      neither helper is safe on an unfamiliar broadcast yet, so the main system
      leaves them as can't judge. Averaging the pose model and Teachable Machine
      was worse on every broadcast (89.8%); letting the helper answer only when
      70-90% sure changed almost nothing, because it is confident even when wrong.
- [ ] **Helpers on unfamiliar zoomed-in footage:** more upper-body and
      zoomed-in straight pictures from the new broadcasts, so a helper can be
      trusted everywhere.

**Timing**
- [x] **Smoother labels (12/02, development):** rhythm of the race plus
      position in the lap from the race clock: 71% of race frames labelled at
      99.3% (now 17% at 93.5%). Optimistic until the new race.
- [x] **Second final check on Obihiro 2026 5000 m** (run once 12/04): rhythm
      and lap clock 99.5% on 64% of race frames labelled (target 85% met);
      pose model alone 98.2% but too little data (81 straights).
  - [x] Whole race downloaded, scouting sheets, Hald Thorup chosen (12/03)
  - [x] Rules committed before tracking or marking (`docs/PHASE9_FINAL_CHECK2.md`)
  - [x] Pair 2 clip, tracking and per-skater pose (found 28%, big enough 7%)
  - [x] Decided 12/04: Hald Thorup only, as committed
  - [x] Marked (Fish's last 7 marks moved to Fish), stretch check 26 of 26,
        lap times checked, race clock 0 at frame 600, run once
  - [x] Phase 9 summary updated with the result
  - [x] Misses reviewed; two camera-return exits flagged and scored alongside
        (99.9%, timing 6 of 9); official result stands
- [ ] **Corner timing to 85%** (final check 77%, at exactly 0.5 s; left for later 12/02), or report the gap as a limit of broadcast
      footage (most misses come from Calgary's camera cutting at corners).

**Checks and comparisons**
- [ ] **Phase 6 detector comparison** (pending since round 1).
- [ ] **Spot-check a sample of old Phase 5 and 6 labels** (decided 11/14).

**Final check**
- [x] **Final check on Stavanger 10,000 m** (12/01, run once): pose model
      96.2% (target met), timing 77% (not met).

**Showing the work**
- [x] **Demo video v1** (12/02): Stavanger, pose model alone.
- [x] **Demo video v2 and 31 s loop** (12/06): Obihiro, both systems and the
      ground truth, from the saved official output.
- [ ] Videos on the competition laptop, played offline, USB backup.
- [x] Charts and pipeline diagram (12/08, `make_charts.py`, `reports/charts/`):
      accuracy across the project, development predictions against both final
      checks, accuracy against share labelled; every number listed with its
      source in `chart_numbers.csv`.

**Using the model**
- [x] **Stroke rate without corner strokes** (12/01): corners removed
      automatically; part C no general claim; parts A and B mostly can't be
      measured (short broadcast stretches, counter).
- [ ] **Pacing database (9B):** moved to its own phase (decided 12/02).

## Future work (listed 11/28)
Beyond the current checklist. Items marked (main) would help the project most.

**1. More and better data**
- [ ] (main) **More races from more broadcasts:** other arenas, World Cups and
      championships, other distances (1500 m, 10,000 m) and women's races.
- [ ] **The researcher's own footage** from a fixed camera at a rink: no cuts,
      zooms or officials (the long-term study idea from 11/9).
- [ ] **Higher-resolution footage** where available, so smaller skaters can be
      measured.

**2. Faster, better labelling**
- [ ] (main) **Model pre-labels, the researcher corrects:** on a new race the
      model proposes corner and straight, and only its mistakes are fixed.
- [ ] **A "first seconds after an exit are straight" rule,** to recover
      footage of skaters seen mostly on straights.
- [ ] **A second labeller for one race,** to measure agreement between people,
      an honest ceiling for the model.
- [ ] **Spot-check the old Phase 5 and 6 labels** (decided 11/14).

**3. Finding the right skater**
- [ ] **A stricter skater pick:** use a box only when the colour match is
      strong, instead of always picking someone.
- [ ] **A "which of the two skaters" model:** most identity mistakes are the
      other skater, which a racer-or-not model cannot catch. One model per race,
      trained on the first stretches checked by eye (suggested 11/30, since the
      suit-colour rule fails when suits share colours).
- [ ] **Follow a skater through camera cuts,** so a confirmed identity carries
      over.

**4. The model itself**
- [ ] (main) **Corner timing to 85%:** a model aimed at when the change from
      straight to corner happens, not just each frame's label.
- [ ] **The can't-judge frames:** a helper that works on any broadcast's
      zoomed-in shots, from more varied zoomed-in pictures.
- [ ] **Finer labels:** the start, straight strokes inside corners as their own
      class, the finish.
- [ ] **A stronger pose model:** MediaPipe's "full" or "heavy" model instead of
      "lite" (slower, better on small or blurry skaters).
- [ ] **Combining models properly:** a small model that learns when to trust
      pose and when Teachable Machine, instead of averaging.

**5. Testing and reporting**
- [ ] (main) **The final check on Stavanger** (planned), and a second final
      race later.
- [ ] **Error bars:** how much results vary from race to race, not only one
      average.
- [ ] **Results by camera shot type** (wide, close, zoomed, behind), to show
      where it fails.
- [ ] **The Phase 6 detector comparison** (pending since round 1).

**6. Using the model**
- [ ] (main) **Stroke rate without corner strokes:** the Phase 8 question,
      redone with reliable corner and straight labels.
- [ ] **Stroke length per lap** and **time in corners vs straights** per skater.
- [ ] **Fatigue and technique across a race:** the Phase 5 questions revisited.
- [ ] (main) **Pacing database (9B):** many more races, then the pacing
      questions from 11/9 (by distance, who fades, where fades start).
- [ ] **A one-step skater report:** a race video in; corners, straights, stroke
      rate per lap and pacing out.
- [ ] **Inline skating:** combine with the Phase 7 double-push work.

**7. Tools and speed**
- [ ] **Faster processing:** tracking and pose take hours per race (a GPU or
      smaller video files would cut this).
- [ ] **One command per new race:** setup, tracking, pose and sheets together.
- [ ] **The marking player saves only the skater being marked,** so an open
      player cannot undo changes made to other skaters.

**8. Write-up**
- [x] (main) **Phase 9 summary** (12/02, `docs/PHASE9_SUMMARY.md`), as for earlier phases: what was built, what
      the rounds showed, and the honest limits.
