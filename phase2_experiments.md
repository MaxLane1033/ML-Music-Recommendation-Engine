# Phase 2: making the recommendations work

Separate record of the second phase. The initial comparison (`approach_testing.pdf`,
pushed in "HUGE fun updates") is unchanged and remains the record of that comparison.
Everything here was done on the local branch `phase2-exploration` (not pushed). All design
choices were made on **development songs only**; the untouched test songs were used once,
for the single confirmatory check in section 6.

## 1. Why the app's recommendations were bad (diagnosis)

Three independent problems, all measured:

**a) The ReccoBeats request itself.** The app sends the vibe's average audio features as
targets with `featureWeight`. That makes ReccoBeats do a catalogue-wide numeric match:
obscure, mostly non-English tracks. Probe on dev fold 0 (10 calls per variant,
`experiments/exploration/probe_retrieval.py`):

| Request style | Median popularity | Max | Tracks with popularity ≥ 60 | English share | Held-out playlist songs returned |
|---|---|---|---|---|---|
| 5 seeds + targets, featureWeight 2 (the app) | 42 | 63 | 3 | 31% | 0 / 25 |
| 5 seeds + targets, featureWeight 5 | 18 | 26 | 0 | 28% | 0 / 25 |
| 5 seeds only (no targets) | 60 | 87 | 444 | 45% | 0 / 25 |
| **1 seed per call, no targets** | 62 | 92 | 519 | 42% | 1 / 25 (10 calls) |
| 1 seed per call, every input song (98 calls) | 60 | - | - | 43% | **8 / 25** |

(featureWeight 0.5 is rejected by the API.) The initial comparison's "0 of 164 held-out
songs retrieved" comes from this.

**b) The English filter.** It rejected **60 of the playlist's 197 songs** (all English: "I
Gotta Feeling", "Mr. Brightside", "TiK ToK", "Payphone", "Super Bass" ...), and 3 of the 8
songs retrieved in (a). Cause: it required the old `langid` model to call the title English,
and langid is close to random on short titles.

**c) Audio features alone can't find the songs in a big, mixed pool.** With the 98-call
retrieval (3,309 English candidates, 5 held-out songs present), audio-only rankers placed the
held-out songs at best 24th (kNN), typically past rank 1,000. The pool spans every era;
tempo/energy/valence can't tell a 2011 dance-pop hit from a 2024 one.

## 2. New English filter

`app/language_filter.is_english` now uses word frequencies (`wordfreq`): the core title's
words are scored for English and 21 other Latin-script languages; English must win, or
the call must be close and fastText lean English / every word be common English. The old
filter is kept as `is_english_v1` (the phase-1 scripts use it, so phase 1 stays reproducible).
Seven variants were tried (`experiments/exploration/language_filter_eval.json`):

| | Current (v1) | New |
|---|---|---|
| Playlist songs (all English) wrongly rejected | 60 / 197 | **9 / 197** |
| Known non-English test titles wrongly accepted | - | 4 / 40 |
| ReccoBeats recommendation candidates accepted | 6,138 of 16,155 (38%) | 8,289 (51%) |
| Non-English among accepted (hand-checked samples of 80) | ~8-10 | ~12-14 |

Honest limitation: **both** filters let through roughly 10-17% foreign-language songs,
almost all with English titles (K-pop, J-pop, Punjabi/Hindi, Dutch/Polish rap). No
title-based filter can catch those; an artist-name language check (fastText calls "Akon"
Tagalog, "Nico & Vinz" German) and MusicBrainz release countries (mostly "worldwide") were
tried and rejected. The new filter's real gain is recovering English songs; leakage is of
the same order. The ranking (release year, vibe features) and your feedback are the
remaining defences.

## 3. Realistic vibes: 3, 5 and 10 seed songs

Phase 1 used ~100 input songs; real vibes have a handful. So vibes were simulated from dev
songs (300 per size, seed 1261): each vibe's pool is exactly what the new app retrieves (one
seed-only call per seed, union, new filter, de-dup, seeds removed). A hit = another dev
playlist song in the vibe's top 5 (`experiments/exploration/small_vibes.py`).

Share of the top 5 that are playlist songs (mean ± standard error), and how often at least
one playlist song is in the top 5:

| Method | 3 seeds | 5 seeds | 10 seeds | ≥1 hit in top 5 (5 seeds) |
|---|---|---|---|---|
| **Learned weights + release year + 0.25 × popularity (chosen)** | **0.097** | **0.133** ± 0.009 | **0.185** | **52%** |
| same, 0.5 × popularity | 0.075 | 0.105 | 0.135 | 41% |
| same, no popularity blend | 0.059 | 0.079 | 0.093 | 34% |
| Centroid + year + 0.5 × popularity (no learned weights) | 0.044 | 0.069 | 0.085 | 29% |
| kNN (k=2) + year + 0.5 × popularity | 0.049 | 0.066 | 0.077 | 30% |
| 1-component Gaussian, audio + year | 0.040 | 0.065 | 0.091 | 28% |
| Centroid, audio only | 0.019 | 0.013 | 0.023 | 6% |
| Current app scoring, audio only | 0.015 | 0.015 | 0.013 | 7% |
| Current app pipeline (popularity gate + shortlist) | 0.008 | 0.009 | 0.013 | 4% |
| **Current app scoring as deployed (era + genre)** | 0.000 | 0.001 | 0.001 | 0% |
| Popularity only | 0.016 | 0.016 | 0.014 | 7% |
| ReccoBeats' own order | 0.006 | 0.002 | 0.001 | 1% |
| Random | 0.007 | 0.008 | 0.007 | 4% |

Other findings from the same runs:
- **Ranking only the 200 most popular candidates costs nothing** (identical scores), so the
  app fetches audio features for at most 200 candidates per round.
- **Popularity blend 0.25 beats 0.5 on both counts**: more playlist hits *and* more on-era
  picks (5 seeds: 71% of top-5 songs from 2008-2016 vs 49% at 0.5; 87% with no blend).
- Learned weights were learned on these same dev songs, so their edge here is optimistic;
  section 6 checks the final design on the untouched test songs.
- Treating an unknown release year as "far from the vibe" vs. imputing the average made
  little difference to the learned ranker.

## 4. Ranking feedback ("Rank Recs")

Simulated 4 rounds of 5 recommendations for 150 five-seed vibes; a simulated user ranks each
round by closeness to the hidden playlist (a proxy, flattering to feature-based feedback;
`experiments/exploration/feedback_sim.py`):

| Feedback rule | Playlist hits over 4 rounds | Closeness to hidden playlist, rounds 2/3/4 |
|---|---|---|
| None | 1.42 | -2.31 / -2.41 / -2.51 |
| **Nudge profile 30% toward #1-2, 15% away from #4-5 (kept)** | **1.45** | **-2.26 / -2.34 / -2.42** |
| #1-2 become extra seeds | 1.33 | -2.28 / -2.41 / -2.44 |
| Push down anything near #4-5 | 1.15 | -4.17 / -3.07 / -2.89 |

- **The penalty idea was harmful.** Songs ranked #4-5 *of five* are usually still decent
  matches, so steering away from them steers away from the vibe.
- **A real bug was found and fixed here.** A profile song with no known release year was
  encoded like a candidate (as 1950) and dragged the vibe's era backwards. It now takes the
  vibe's mean year.
- No rule produced a large gain in this simulation. Real rankings from you are the actual
  test.

## 5. What changed in the app (branch `phase2-exploration`)

- `/generate` (`app/routers/vibes.py`):
  1. **Retrieval:** one seed-only ReccoBeats call per seed, up to 12 per round, rotated
     between rounds. Liked (#1-2) songs join the seeds.
  2. **Cleaning:** drop seeds, past recommendations (same id or same title + artist),
     non-English titles (new filter) and duplicate recordings.
  3. **Enrichment:** keep the 200 most popular. Fetch their audio features and their
     release years (batched MusicBrainz search, 40 per request, cached).
  4. **Ranking:** `app/ranker_v2.py`.
- `app/ranker_v2.py`:
  - learned-weight distance to the vibe profile, with release year;
  - unknown candidate years count as far away;
  - blended with popularity (0.25 by default);
  - profile nudged by rankings;
  - new match % and explanation text.
- **Sliders** now multiply the learned weights (1.0 = as learned). The genre slider is gone,
  since the ranker no longer uses the sparse genre tags. An era slider was added. The
  popularity slider sets the popularity blend: the default position gives 0.25, the far
  right ignores popularity.
- Other changes:
  - `app/musicbrainz_client.get_genre_and_era_batch`;
  - `reccobeats_client.get_seed_recommendations`;
  - ReccoBeats concurrency lowered from 10 to 4 (10 tripped HTTP 429);
  - ReccoBeats and MusicBrainz calls retry up to 3 times on rate limiting, server errors and
    network errors (honouring `Retry-After`, capped at 8 s), and `/generate` logs a warning
    when a round runs degraded (see section 7 for why);
  - `VIBES_DB_PATH` lets tests use a copy of the database;
  - `wordfreq` added to `requirements.txt`.

## 6. Confirmatory check on the untouched test songs

`experiments/exploration/test_check.py`, run once after every design choice above was
fixed (results: `experiments/exploration/test_check_results.json`). Vibes were drawn
only from the 41 test songs, 300 per size. A hit is another test song; development songs
are removed from the pools. The 3,459 ReccoBeats candidates were fetched fresh for the test
seeds: 1,999 were English with audio features.

| Method | 3 seeds | 5 seeds | 10 seeds | ≥1 hit in top 5 (5 seeds) |
|---|---|---|---|---|
| **Final design (learned weights + year + 0.25 × popularity)** | **0.060** ± 0.006 | **0.078** ± 0.007 | **0.121** ± 0.008 | **34%** |
| same, no popularity blend | 0.037 | 0.056 | 0.071 | 26% |
| same, 0.5 × popularity | 0.045 | 0.047 | 0.069 | 22% |
| ReccoBeats' own order | 0.023 | 0.041 | 0.043 | 19% |
| Current app scoring, audio only | 0.013 | 0.016 | 0.012 | 8% |
| Random | 0.004 | 0.004 | 0.003 | 2% |
| Popularity only | 0.003 | 0.001 | 0.000 | 0% |
| **Current app scoring as deployed** | 0.001 | 0.001 | 0.000 | 0% |

How to read this against the development numbers in section 3:
- **The ordering held.** The final design is first at every vibe size. 0.25 beats both 0.5
  and no blend, as on dev.
- **Absolute numbers are lower because there is less to find.** Only 40 other test songs
  can count as hits, versus ~120 on dev, so test pools held about half as many playlist
  songs (5 seeds: 1.07 on average vs 1.92 on dev). As a share of what was findable the two
  agree: at 5 seeds the top 5 caught ~36% of the available playlist songs on test (0.078 × 5
  / 1.07) vs ~35% on dev (0.133 × 5 / 1.92). This is a ratio of averages, a rough
  comparison only.
- **Two baselines behaved differently on test.** ReccoBeats' own order did better (0.041
  vs 0.002 on dev), and popularity alone did worse (0.001 vs 0.016). Neither was a
  candidate for the app, but it shows how much a single 41-song split can move a weak
  method.
- **Nothing was changed after seeing these results.** The gate idea in section 7 was
  evaluated on dev data only and was not adopted.

## 7. Live app check

The new `/generate` ran on a copy of the database (`VIBES_DB_PATH`, port 8001; the real
`vibes.db` was not touched). There were two test vibes. Vibe A had 5 playlist seeds (Call
Me Maybe, Moves Like Jagger, Party Rock Anthem, Dynamite, Teenage Dream) and got 5 rounds
with Rank Recs submitted between them. Vibe B had 3 seeds (Domino, We Found Love, Moves
Like Jagger) and got 2 rounds. The rankings were mine, an informal stand-in for a user.

- **A problem the simulations couldn't show:**
  - The first attempt at round 2 failed outright: every retrieval call came back empty,
    most likely a burst of rate limiting, and the client gave up on the first error.
  - The next round succeeded but was poor (Chappell Roan, SZA, TWICE). Re-running the
    same pipeline minutes later, without saving, gave on-era results. The likeliest cause
    is that release-year lookups or retrieval calls failed during that round, which
    removes the year signal from the ranking. I couldn't confirm the exact failure; the
    old client didn't log it.
  - Fix: retries with backoff in both API clients, plus warnings in the server log when a
    round is degraded. After the fix, 6 more rounds succeeded with no warnings logged.
- **Latency:** 28-43 s per round with fresh candidates (mostly fetching audio features for
  up to 200 candidates at 4 in parallel). The old pipeline was quicker but returned no
  playlist songs.
- **What came back** (recognisably the vibe):
  - Coldplay, Pumped Up Kicks, Avicii (The Nights, Wake Me Up, Hey Brother, Levels),
    Pitbull, Bruno Mars, Rihanna, Britney's Criminal, Katy Perry, Latch.
  - **9 of 35 recommendations are songs from the actual playlist** (Hot N Cold, Right
    Round, Don't Stop The Music, Feel This Moment, SOS, Locked out of Heaven, International
    Love, Latch, Dark Horse; matched on title and artist). Before phase 2 this was 0.
  - The 9 of 35 is anecdotal: two vibes, and seeds and hits both came from the whole
    playlist.
- **Still wrong:**
  - About one song per round was a hugely popular recent hit with a much lower match score
    (Taylor Swift's "Ruin The Friendship", BLACKPINK's "JUMP", both 2025, ~64% vs ~80%).
    The popularity blend lets them through.
  - Some foreign-language songs with English titles still appear (TWICE, BLACKPINK). The
    title filter can't catch those (section 2).
- **Tried and not adopted** (`experiments/exploration/popularity_gate.py`, dev songs only):
  - Idea: give the popularity bonus only to candidates whose vibe match is in the top 30%
    (or above the median).
  - Rule fixed before running: adopt only if dev P@5 doesn't drop and the on-era share
    rises by at least 5 points.
  - Result for the top-30% gate: P@5 rose slightly (5 seeds: 0.133 → 0.138), and on-era
    share rose only 2-4 points (5 seeds: 71% → 75%). That misses the rule, so it was not
    adopted.
- **UI:**
  - The feature-weights panel shows the 12 sliders (genre removed, era added).
  - Explanations name the release year when it differs.
  - Rankings save and feed the next round.
  - The popularity slider's description was reworded to match what it now does (a blend,
    not a cutoff).

## 8. What improved, and what remains uncertain

**Improved (measured):**
1. **Retrieval works.**
   - The app's ReccoBeats request returned 0 held-out playlist songs. One seed-only call
     per seed returns them (8 of 25 held-out songs with all dev seeds).
   - The results are also far more popular and more often English.
2. **The English filter stopped rejecting English songs.** Wrongly rejected playlist songs
   fell from 60 to 9 of 197, with similar foreign-language leakage (section 2).
3. **Ranking:**
   - On realistic vibes, the share of the top 5 that are playlist songs went from ~0.001
     (the deployed scoring) to 0.133 on dev and 0.078 on untouched test songs (5 seeds).
   - That is roughly 20× random, and ~2× ReccoBeats' own order on test.
   - At least one playlist song appears in the top 5 for 34% (test) to 52% (dev) of 5-seed
     vibes, versus 0% before.
4. **Reliability:** rounds now survive rate limiting instead of failing or quietly
   degrading.

**Uncertain:**
1. **"Playlist song" is a proxy.**
   - A recommendation that isn't on this one playlist can still be a great pick.
   - Most of the live recommendations that weren't on the playlist were obviously on-vibe.
   - The metrics therefore understate quality and can't tell good non-playlist picks from
     bad ones. Only real users' rankings measure that.
2. **One playlist, one era.**
   - Every number comes from a single early-2010s pop playlist.
   - The learned weights put most importance on release year, which suits an era-defined
     playlist and may not suit a vibe defined by mood across decades. The era slider is
     the user's escape hatch.
3. **The learned weights were fit on the same dev songs used to choose the design.**
   Section 6 is the honest estimate, and it comes from only 41 songs. The standard errors
   don't capture that one split's luck (see the baseline swings).
4. **The feedback loop is barely tested.**
   - The simulation used a flattering proxy user and found only a small gain (1.45 vs 1.42
     hits over 4 rounds).
   - Whether the 30% / 15% nudge helps real people is unknown. Your own rankings are the
     next real test.
5. **Known misses:**
   - Off-era mega-hits (about 1 in 5 recommendations in the live check, ~12% post-2018
     picks in dev simulation at 5 seeds).
   - Foreign-language songs with English titles.
   - ReccoBeats' own randomness: the same request returns different songs, so two runs of
     a round differ.
6. **Speed:** 30-40 s per round is slow for an interactive app. Feature caching helps on
   later rounds, but new candidates keep coming.
