"""Prose for approach_testing.pdf. Result-dependent sections were written after reading
experiments/results/ and quote numbers from those files; tables are generated from the
files directly by make_report.py."""

SECTIONS = {}

SECTIONS["intro"] = (
    "This report compares the app's current way of ranking candidate songs against five alternative "
    "ranking approaches, using Max's <i>Early 2010's pop</i> Apple Music playlist as the definition of one "
    "vibe. Part of the playlist is used as input (the songs that define the vibe); the rest is held out, and "
    "a method is good if it ranks the held-out playlist songs near the top of a pool of other songs. "
    "ReccoBeats always supplies the candidate songs; this report is about what happens after that: our "
    "own ranking. Retrieval (does ReccoBeats return the right songs at all?) is measured separately so the "
    "two are never confused. All numbers come from experiments/results/; nothing was entered by hand."
)

SECTIONS["current_app"] = (
    "Read from app/recommender.py and app/routers/vibes.py (POST /api/vibes/{id}/generate) as committed at "
    "4b2cb49.<br/>"
    "<b>Playlist profile.</b> <font face='Courier'>build_centroid</font> averages the seed songs into one "
    "profile: each of 9 audio features (acousticness, danceability, energy, instrumentalness, liveness, "
    "loudness, speechiness, tempo, valence) is min-max normalized with fixed documented bounds (tempo "
    "0-250 BPM, loudness -60 to 2 dB, others already 0-1) and averaged; key uses a circular mean on the "
    "12-note wheel; mode becomes the fraction of seeds in major; release year (MusicBrainz) is averaged over "
    "seeds that have one; genre tags (MusicBrainz) are summed into a tag profile. If the user has ranked "
    "earlier rounds, the profile is then nudged 30% toward their #1-2 picks and 15% away from their #4-5 "
    "picks (audio features and mode only).<br/>"
    "<b>Candidates.</b> One ReccoBeats /track/recommendation call with the 5 most recently added seeds and "
    "the profile's audio values as targets (featureWeight 2, size 80). Seeds and previously recommended "
    "songs are removed, then the English-only filter, then audio features are fetched.<br/>"
    "<b>Similarity.</b> Weighted Euclidean distance between a candidate and the single profile: squared "
    "differences of the normalized features, plus circular key distance (0-1), mode difference, release-year "
    "difference and (1 - weighted tag overlap) for genre. Default weights are 1.0 except mode 0.25 and "
    "genre 0.25; per-vibe sliders override them. Era/genre terms are skipped when the data is missing.<br/>"
    "<b>Selection.</b> Keep the more popular half of the candidates (popularity slider, default 50%, at "
    "least 5); rank them by the audio-only distance; fetch release year and genre for the best 15 and "
    "re-rank those with the full distance; return the top 5. So the app has exactly one profile per vibe, "
    "fixed hand-set weights, and a popularity gate in front of the ranking."
)

SECTIONS["setup"] = (
    "<b>Splits</b> (experiments/splits.json, random seed 1261). The 164 dataset songs were shuffled; 25% "
    "(41 songs) became the final <b>test</b> targets and were not used for any decision until the single "
    "final run. The remaining 123 <b>development</b> songs were split into 5 folds: in each dev split, four "
    "folds (about 98 songs) are the inputs and the fifth (about 25 songs) is held out. For the test split "
    "the inputs are all 123 dev songs. With 164 songs, one fixed test split plus 5-fold cross-validation on "
    "the rest is a reasonable compromise: a nested scheme with several test splits would leave too few "
    "songs per test split to say anything.<br/>"
    "<b>Candidate pools</b> (experiments/pools/). For each split, 15 ReccoBeats recommendation calls were "
    "made using <i>only that split's input songs</i>: 5 seeds drawn at random from the inputs per call (so "
    "every input gets a chance to steer retrieval, unlike the app's 'last 5 seeds'), the app's own profile "
    "as target features, featureWeight 2, size 100 (the API maximum). Responses are cached and committed. "
    "The results were cleaned like the app does (English filter, duplicate recordings removed) and, "
    "additionally, every candidate that is any version of any playlist song was removed, so no unlabeled "
    "playlist song can hide among the distractors. 300 distractors were then sampled (seeded) per split.<br/>"
    "<b>Experiment A, fixed pools (ranking quality).</b> Pool = 300 distractors + all of that split's "
    "held-out songs, deliberately inserted. Every method ranks exactly the same pool. Candidate ids and "
    "features are stored separately from the relevance labels, and ids never reveal which is which. "
    "<b>A1 (realistic, pre-specified):</b> the distractors are the ReccoBeats candidates above. <b>A2 (hard "
    "distractors):</b> a dry run showed A1 is nearly saturated (visible on dev data), so a second pool was "
    "added: popular (popularity of at least 40) English catalogue tracks by the artists credited on the "
    "split's <i>input</i> songs, excluding every version of every playlist song, 300 sampled per split. Only "
    "artists of development songs were ever fetched, so test songs never shaped a pool. <b>A1y / A2y:</b> "
    "the same pools restricted to tracks with a known release year. Every playlist song has one but about "
    "41% of A1 distractors do not, which on its own reveals the answer; conclusions about release year come "
    "from these.<br/>"
    "<b>Experiment B, live retrieval (coverage).</b> Did ReccoBeats return the held-out songs at all? "
    "Counted on the raw responses, as the same recording (ISRC/id) or any version (title + artist). The "
    "<b>live pool</b> = the same 300 distractors + only the held-out songs that were actually returned and "
    "pass the English filter; recall there still divides by <i>all</i> held-out songs.<br/>"
    "<b>Metrics</b> (K = 5, 10). Precision@K = held-out songs in the top K / K. Recall@K = held-out songs "
    "in the top K / number of held-out songs. AP (average precision over the whole ranking) is reported too "
    "and was used to choose settings on dev, because it is less noisy than counting hits in a top 10. "
    "Runtime = time to fit any playlist-specific model and score the pool (no API time). Dev numbers are "
    "mean ± standard deviation over the 5 folds; test numbers come with 95% bootstrap intervals (1,000 "
    "resamples of held-out songs and distractors). Random = expected value of a random ordering."
)

SECTIONS["methods"] = (
    "Not every variation below is a separate learned model; most are fixed scoring rules with one "
    "setting chosen on dev data. <b>Fixed rules:</b> the current app's scoring and pipeline (hand-set "
    "weights, nothing fit to data except averaging the seeds), centroid, popularity, random. <b>Tuned on "
    "dev:</b> k for nearest-neighbour and cosine (grid 1, 2, 3, 5, 8, 13); number of k-means clusters "
    "(1-4, allowed only with at least 20 input songs per cluster); GMM components (1-3), covariance "
    "(diagonal or tied) and regularization (0.01 or 0.1). <b>Fit on the input songs (playlist-specific, "
    "unsupervised):</b> k-means centres and GMM parameters. <b>Learned with supervision:</b> the "
    "nonnegative per-feature weights (pairwise logistic ranking loss on dev folds, shrunk toward equal "
    "weights; strength chosen by nested CV). <b>Learned preprocessing:</b> z-scaling and the release-year "
    "imputation value, fit once on the dev distractor pools (no playlist songs, no labels) and reused "
    "unchanged on the test split.<br/>"
    "<b>Shared representation for the new methods:</b> 9 audio features, key as a point on the unit circle "
    "(sin, cos: C and B are neighbours; undetected key = centre), mode, and in the 'audio+era' set the "
    "release year. Key is not z-scored (that would distort the circle) and needs no rescaling: for two songs "
    "in random keys its expected squared difference is 2, the same as a standardized feature. Every method "
    "was run with both feature sets ('audio' and 'audio+era') so the effect of release year is visible.<br/>"
    "<b>1. Nearest-neighbour:</b> average distance from a candidate to its k closest input songs. "
    "<b>2. Cosine:</b> mean of the k highest cosine similarities to individual input songs, on the "
    "standardized features. Because those are centred on the catalogue average, cosine compares the "
    "<i>direction</i> a song deviates from a typical song and ignores how far. <b>3. k-means "
    "sub-profiles:</b> distance to the nearest of n cluster centres fit on the inputs (n = 1 is the "
    "single-centroid baseline). <b>4. Gaussian mixture:</b> log density under a small regularized mixture "
    "fit on the inputs; stability across random seeds is reported. <b>5. Learned weights:</b> "
    "weighted distance to the centroid with the learned weights. The current app is evaluated two ways: "
    "its scoring function alone over the whole pool (apples-to-apples with the other methods), and its full "
    "pipeline including the popularity gate and top-15 shortlist."
)

SECTIONS["reproduce"] = (
    "<font face='Courier' size='8'>source venv/bin/activate; pip install -r experiments/requirements.txt<br/>"
    "python -m experiments.fetch_playlist<br/>python -m experiments.match_reccobeats<br/>"
    "python -m experiments.build_pools<br/>python -m experiments.enrich_musicbrainz<br/>"
    "python -m experiments.run_experiments<br/>python -m experiments.make_report</font><br/>"
    "The last two steps read only committed files (data/, experiments/splits.json, experiments/pools/) and "
    "reproduce every table exactly without network access. Steps 1-4 hit external services and are cached "
    "locally; because ReccoBeats' recommendation endpoint is not deterministic, re-running step 3 without "
    "that cache would draw different pools, which is why the pools themselves are committed. See "
    "experiments/README.md."
)

SECTIONS["data"] = (
    "<b>Playlist retrieval.</b> The public Apple Music page embeds its full track list in server-rendered "
    "data, so no scrolling, pagination or Apple API token was needed. 198 entries were retrieved, matching "
    "both counts the page itself reports (header trackCount = 198; footer '198 songs, 12 hours 36 minutes') "
    "and the summed track durations (12 h 36 m). No entry was disabled. There is no remaining uncertainty "
    "about completeness. One song appears twice with the same Apple id ('Hey Baby (Drop It to the Floor)', "
    "positions 150 and 192), giving 197 unique tracks (data/early_2010s_pop.csv).<br/>"
    "<b>Matching to ReccoBeats</b> (data/reccobeats_matches.csv; every search candidate considered is in "
    "data/raw/matching_candidates.json). A ReccoBeats result counts only if it has the same core title, "
    "shares an artist, has <i>exactly</i> the same title qualifiers (so 'A Cappella', 'Re-Recorded', 'Bunker "
    "Sessions', a differently named remix or a '2021 Master' are different versions), is within 3.5 s of "
    "the Apple duration and has a physically plausible analysis. 187 of 197 tracks are originals; the "
    "playlist also contains 3 alternate mixes, 2 remixes, 2 edits, 1 remaster and 2 other versions, which "
    "were matched to the same version only. 28 tracks could not be used: 21 are not in ReccoBeats under that "
    "title and artist, 6 exist only as other versions, and 1 only with a clearly different length. None of "
    "these was resolved by guessing.<br/>"
    "<b>Ambiguous copies.</b> For 34 tracks ReccoBeats holds 2-3 copies (different ISRCs: e.g. clean vs. "
    "explicit, single vs. album) that pass every check, but whose audio analyses disagree. That is itself a "
    "finding about feature noise: copies of the same song differ by up to 0.06 on a 0-1 feature in 15 cases "
    "and by 0.09-0.92 in the rest, sometimes with a different detected key. Max decided to use the most "
    "popular copy in each case (status ambiguous_popular_copy).<br/>"
    "<b>Duplicate songs.</b> Five more entries are the same song as an earlier one under another Apple id "
    "(two extra 'Glad You Came', 'Chasing the Sun', 'We Found Love', 'Stereo Hearts'; e.g. a 2021 master and "
    "the original). If one copy were an input and another a held-out target the test would be trivially easy, "
    "so each song is represented once. <b>Final dataset: 164 unique songs</b> with audio features "
    "(data/playlist_features.csv)."
)

SECTIONS["data_quality"] = (
    "No audio feature is missing for any song used, no undetected keys (-1) occur among playlist songs, no "
    "0-1 feature is out of range, and after cleaning no distractor shares an ISRC or id with a playlist song. "
    "Copies with physically implausible analyses (loudness below -30 dB or zero tempo, i.e. analyses of "
    "silence) were excluded during matching. Release year comes from MusicBrainz and is missing for a "
    "sizeable share of tracks (counts below); genre tags are sparser still, so the app's genre term is "
    "often inactive. Missing release years are imputed with the median year of the dev background for the "
    "new methods; the app simply skips the term, as it does in production.<br/>"
    "<b>Two systematic differences worth knowing.</b> (1) Popularity: playlist songs are far more popular "
    "than ReccoBeats' recommendation candidates (see the popularity row), which makes the realistic pool "
    "(A1) easy. (2) Tempo: candidates have a much higher median tempo than the playlist even though the "
    "playlist's own average tempo is sent as a target; whether that is musical or an artefact of ReccoBeats' "
    "tempo detection (e.g. double-time readings) cannot be told from this data.<br/>"
    "<b>The app's English filter rejects 60 of the playlist's 197 unique songs (30%)</b>, all of them in "
    "English (e.g. 'I Gotta Feeling', 'Mr. Brightside', 'TiK ToK', 'Payphone', 'Super Bass'). The "
    "experiments do not depend on this for ranking: held-out songs are inserted into the fixed pools "
    "regardless of the filter. But in the live app such songs could never be recommended. It is a real "
    "limitation of the current pipeline, examined further in the follow-up exploration."
)

SECTIONS["coverage"] = (
    "For each split, 15 recommendation calls seeded only with that split's input songs returned about "
    "1,320 tracks (about 1,230 unique), of which roughly 70% were non-English and removed by the app's "
    "filter. <b>Across all six splits, not one of the 164 held-out playlist slots was returned</b>, neither "
    "as the same recording nor as any other version. An independent check that ignored artists and searched "
    "titles as plain substrings found only different songs with similar titles (e.g. 'Daylight' by "
    "Shinedown, 'Outside' by Foo Fighters). So with this retrieval set-up the live pool contains no held-out "
    "songs at all, and coverage, not ranking, is the binding constraint. A follow-up probe on dev data "
    "(part of the separately recorded second phase, not this report) traced most of this to the "
    "target-feature parameters sent with each request. Those same parameters are what the app sends."
)

SECTIONS["findings"] = (
    "<b>1. Retrieval, not ranking, is what limits the app today.</b> Asking ReccoBeats for candidates the way "
    "the app does, <b>0 of 164</b> held-out playlist slots came back in any of the six splits (about 7,400 "
    "tracks returned). About 70% of what came back was not English, and the app's English filter also "
    "rejects 30% of the playlist's own (English) songs. End-to-end, every ranking method therefore scored 0 "
    "on the live pools.<br/>"
    "<b>2. When the good songs are in the pool, our ranking finds them, and every alternative beat the app's "
    "current scoring.</b> On the realistic pool (A1) almost every method fills its top 10 with held-out "
    "songs (test Precision@10 0.9-1.0 vs. 0.12 for random), largely because big early-2010s hits differ "
    "sharply from ReccoBeats' typical candidates (popularity alone also gets 1.0). Deeper in the ranking "
    "(average precision, AP) the methods separate. On dev, comparing a candidate to <i>individual</i> playlist "
    "songs (cosine, k = 13) or using learned feature weights scored 0.85-0.87, versus 0.58-0.69 for the app's "
    "scoring and 0.53-0.58 for a single averaged profile. On the untouched test split, learned weights "
    "(audio + release year) reached AP 0.874 [95% CI 0.77-0.94] against 0.585 [0.45-0.71] for the app as "
    "deployed.<br/>"
    "<b>3. Against hard distractors (other popular songs by the same artists, A2) everything is much "
    "weaker.</b> Best dev AP is about 0.33 (learned weights or a 1-component Gaussian, both with release year) "
    "vs. 0.09 random and 0.15-0.17 for the app; audio features alone reach only 0.17-0.23. On the test "
    "split, ReccoBeats' popularity number on its own was best (AP 0.49): the playlist mostly holds each "
    "artist's biggest hits.<br/>"
    "<b>4. Release year helps once a missing-data trap is removed.</b> Every playlist song has a MusicBrainz "
    "year but only about 59% of ReccoBeats' candidates do, which by itself gives the answer away. Measured "
    "only on tracks with a known year (A1y, A2y), adding year improves almost every method, most in the hard "
    "pool (e.g. learned weights, dev AP 0.22 to 0.33). Learned weights put more weight on year (about 1.8-2.0) "
    "than on any audio feature.<br/>"
    "<b>5. The app's deployed setting (release year + genre on) was its weakest variant in every "
    "experiment.</b> The app skips the era/genre terms when data is missing, which quietly favours poorly "
    "documented candidates; genre tags exist for 82% of playlist songs but far fewer candidates.<br/>"
    "<b>6. More clusters and mixtures paid off only a little.</b> k-means with 2 clusters was chosen on the "
    "realistic pools (A1, A1y) and 1 cluster (i.e. the plain average) on the hard pools; the GMM chose a "
    "single diagonal component almost everywhere (a centroid that uses the playlist's own per-feature "
    "spread). Fits were stable across random seeds.<br/>"
    "<b>7. The actual top-10s on the live test pool are mostly obscure, sometimes non-English songs for "
    "every method</b>, which shows finding 1 directly. Section 5 lists them so you can judge them yourself."
)

_EXP_COMMON = (
    "The setting shown for each method family is the one with the best mean dev AP; the test run used "
    "exactly that setting once. Dev numbers for selected settings are slightly optimistic (they were chosen "
    "on the same folds); the test numbers are the honest estimate, with wide intervals because the test "
    "split has 41 held-out songs. "
)

SECTIONS["A1_results"] = (
    _EXP_COMMON + "<b>Reading A1:</b> Precision@5/10 sit at or near 1.0 for most methods, so top-10 metrics "
    "cannot separate them; recall@10 is capped at 10/25 on dev (0.244 on test). Popularity alone scores "
    "P@10 = 1.0, so the pool is easy for reasons unrelated to musical fit. The informative column is AP. "
    "Rows with release year ('audio+era', and the app's era/genre variants) are confounded on this full pool "
    "by missing years (see A1y)."
)
SECTIONS["A2_results"] = (
    _EXP_COMMON + "<b>Reading A2:</b> distractors here are popular catalogue tracks by the artists of the "
    "input songs (median popularity 51 vs. 44 in A1), so neither popularity nor 'sounds like mainstream "
    "pop' separates them as cleanly. Some of these distractors may fit the vibe as well as the playlist's own "
    "songs, so low scores partly reflect unlabeled good songs, not only ranking errors. Release-year coverage "
    "is good here (95% of distractors), so the 'audio+era' rows are much less confounded than in A1."
)
SECTIONS["A1y_results"] = (
    _EXP_COMMON + "<b>Reading A1y:</b> A1 restricted to tracks with a known release year (about 190-230 "
    "tracks per split; every held-out song kept). Nothing is imputed and the app never skips its era term, so "
    "'audio' vs 'audio+era' is a fair test of whether release year helps. It does for every family: dev AP "
    "+0.02 to +0.04 for most (e.g. cosine 0.908 to 0.927, learned weights 0.846 to 0.885), +0.11 for the "
    "GMM, and only +0.007 for the app's own era term. The ordering of methods is the same as in A1."
)
SECTIONS["A2y_results"] = (
    _EXP_COMMON + "<b>Reading A2y:</b> A2 restricted to tracks with a known release year (about 305-325 per "
    "split). Release year helps clearly here: e.g. learned weights 0.22 to 0.33 dev AP, centroid 0.22 to 0.25, "
    "kNN 0.21 to 0.26. The app's own era term adds almost nothing (0.176 to 0.180) because its weight and "
    "fixed 1900-2030 scaling make one year of difference tiny."
)

SECTIONS["live_results"] = (
    "Because ReccoBeats returned none of the held-out songs, every method (and ReccoBeats' own order, "
    "interleaved across calls) scores 0 on every live pool. This is not evidence that the ranking is bad. "
    "It shows that, with the app's retrieval set-up, the ranking never gets a chance. Precision here only "
    "counts held-out playlist songs, so it says nothing about whether the other recommended songs fit."
)

SECTIONS["diagnostics"] = (
    "<b>Learned weights</b> (nonnegative, learned on dev folds; the regularization strength λ was chosen by "
    "nested CV, and the weakest shrinkage, λ = 0.01, won almost everywhere). The largest weights go to "
    "release year (about 1.8-2.0), then key and mode, then energy, speechiness and valence; loudness, "
    "liveness and instrumentalness end up near 0. Treat "
    "the key weight with caution: key is only roughly detected (copies of the same song disagree on key in "
    "several cases) and its weight may reflect differences between ReccoBeats' catalogue and big hits rather "
    "than a musical preference. <b>GMM:</b> the dev grid chose 1 diagonal component everywhere except the "
    "audio-only feature set in A2/A2y (2 components, regularization 0.1). A 1-component fit is "
    "deterministic, so its stability is trivial; the 2-component fits converged on every one of 5 random "
    "seeds in every split and ranked candidates very similarly (minimum pairwise Spearman 0.965). So the "
    "fits are stable, but with about 100-120 input songs more components brought no measurable benefit."
)

SECTIONS["examples"] = (
    "The top 10 each method picks from the test split's live pool: 300 English ReccoBeats candidates "
    "retrieved from the 123 development songs (no held-out song was among them). Settings are those selected "
    "on A2 dev. Spotify track ids are given so the songs can be looked up. <b>These lists are shown for you "
    "to judge by ear. No claim is made here that any of them fits the vibe.</b> On sight, they are mostly "
    "obscure tracks, several are not in English despite the filter, and many are far from the early 2010s, "
    "which is the retrieval problem in finding 1. Methods using release year pull in more 2008-2017 "
    "tracks (e.g. Logic 'Man Of The Year' 2013, Michael Bublé 'Cold December Night' 2011)."
)
SECTIONS["example_methods"] = [
    "current_app_pipeline", "learned_weights(lam=0.01)[audio+era]", "gmm(n_components=1,cov=diag,reg=0.01)[audio+era]",
    "knn(k=13)[audio+era]", "popularity", "api_order",
]

SECTIONS["contribution"] = (
    "ReccoBeats supplies a pool; we decide which 5 of it the user sees. Given a pool that contains good "
    "songs, our ranking adds a great deal: in A1 the held-out songs fill the top 10 for nearly every method, "
    "where random order would show about 1 in 10. ReccoBeats' own order cannot be scored in the fixed pools "
    "because the inserted songs have no API rank. In the live pools it found none of the held-out songs "
    "either, and its top 10 on the test pool (Section 5) shows no visible relation to the vibe. Within our "
    "ranking, the step that adds the most is moving away from the app's single averaged profile with fixed "
    "hand-set weights: either comparing against individual playlist songs (cosine, kNN) or learning feature "
    "weights, plus using release year once missing data is handled properly. The current limit is upstream: "
    "the app's candidate pools rarely contain on-vibe songs, so improving retrieval (and the English filter) "
    "is what would make the ranking improvements visible to a user."
)

SECTIONS["limitations"] = (
    "<b>Relevance is incomplete.</b> A song counts as 'right' only if it is in the playlist. Unfamiliar "
    "recommendations, or other hits by the same artists, may fit just as well; held-out membership "
    "under-counts good recommendations (especially in A2). <b>One playlist, one listener:</b> none of this "
    "shows the system works for other vibes or people. <b>Small test split</b> (41 songs): test intervals are "
    "wide and some test orderings differ from dev (e.g. popularity in A2). <b>Pool design:</b> A1 is "
    "saturated and confounded by popularity; A2 was added after a dry run showed that saturation (decided "
    "from dev-visible saturation, not from test scores); 300 distractors were sampled per split rather than "
    "ranking everything returned. <b>Feature noise:</b> ReccoBeats' analyses of copies of the same song "
    "disagree by up to 0.9 on a 0-1 feature and sometimes on key, and 34 songs use the most popular copy by "
    "owner decision. Candidates' tempo distribution differs sharply from the playlist's for unknown reasons. "
    "<b>Metadata gaps:</b> MusicBrainz release years and especially genre tags are missing far more often for "
    "candidates than for hits; this is handled with the known-year pools but limits what can be concluded "
    "about genre. <b>App emulation:</b> the 'current app' rows use the app's own scoring code, but not its "
    "feedback nudging (no rankings exist here) or its exact 5-most-recent-seed retrieval. "
    "<b>Non-determinism:</b> ReccoBeats returns different songs for identical requests, so the committed pools "
    "(not a fresh API run) are what reproduces these numbers. Runtimes are from one laptop and exclude API time."
)

# Filled in after the results exist (see bottom of this file).
for key in ("findings", "data", "data_quality", "A1_results", "A2_results", "A1y_results", "A2y_results",
            "coverage", "live_results", "diagnostics", "examples", "contribution", "limitations"):
    SECTIONS.setdefault(key, "(pending)")
SECTIONS.setdefault("example_methods", [])
