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
- [ ] **Calgary 5000 m (World Cup):** mark van der Poel and Zakharov, then the
      stretch check by eye.
- [ ] **Add the new races to the tests:** rerun the whole-system test with
      five broadcasts instead of three (Tomaszow and Calgary 5000 m join).
- [ ] **Keep Stavanger 10,000 m untouched** for the final check.

**Training**
- [x] **Final identity model trained on all three groups** (11/27, 810
      pictures, `phase9/tm_model_id_all`).
- [x] **Identity filter tested** (11/28): catches officials but not the other
      skater, who makes up most wrong stretches, so the stretch check stays.
- [ ] **Stricter pick for rarely-filmed skaters:** colour identity always picks
      someone, even when the named skater is off screen (for Holbo, often
      Semirunniy's red band); require a strong colour match before using a box.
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
- [ ] **Corner timing to 85%,** or report the gap as a limit of broadcast
      footage (most misses come from Calgary's camera cutting at corners).

**Checks and comparisons**
- [ ] **Phase 6 detector comparison** (pending since round 1).
- [ ] **Spot-check a sample of old Phase 5 and 6 labels** (decided 11/14).

**Final check**
- [ ] **Final check on Stavanger 10,000 m** (van der Poel, and Bergsma if the
      camera allows): mark it, stretch check by eye, rules written first (main
      system: pose model alone with can't judge; pose with the full-body helper
      alongside), run once.

**Using the model**
- [ ] **Stroke rate without corner strokes** (the Phase 8 problem).
- [ ] **Pacing database (9B):** more races.
