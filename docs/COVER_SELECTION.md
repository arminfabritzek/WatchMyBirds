# Cover Selection

How WatchMyBirds chooses the photo that represents a species, a day, an event
or a report entry. This document describes the implemented behaviour; when it
and the code disagree, the code in `utils/cover_selection.py` is authoritative
and this document must be corrected.

## The shared order

Every surface ranks candidate photos with one tuple, defined once in
`utils/cover_selection.py` (`_CRITERIA`). Python callers use
`cover_sort_key(row)`; SQL callers use `cover_order_sql()`. Higher wins, and
the criteria are compared strictly in this order. A later criterion only
matters when all earlier ones are equal.

| # | Column | Value used for ranking | Missing value counts as | Set by |
|---|--------|------------------------|-------------------------|--------|
| 1 | `is_favorite` | 1 if non-zero, else 0 | 0 | The star in the UI (manual only) |
| 2 | `quality_gallery_ok` | 0 only if the value is exactly 0, else 1 | 1 (unscored counts as sharp) | Nightly sharpness job |
| 3 | `ptz_origin` | 1 if `preset` or `manual_drive`, else 0 | 0 | Capture context of a PTZ camera |
| 4 | `is_gallery_eligible` | 1 if non-zero, else 0 | 0 | Nightly aesthetic tagger ("AI pick") |
| 5 | `aesthetic_score` | the number | -1.0 | Nightly aesthetic tagger: the OpenCLIP prompt pair, or the station's [personal scorer](#personal-scorer) once it has passed its test |
| 6 | `score` | the number | 0.0 | Detection/classification at capture |
| 7 | `bbox_quality` | the number | 0.0 | Box-quality signal at capture |
| 8 | `timestamp` | text, so the newest capture wins | empty text | Capture time of the photo |

Consequences of this order:

- A favorite always beats a non-favorite.
- Among several favorites, the star does not distinguish them. The winner is
  decided by criteria 2–8. An AI pick (criterion 4) therefore beats a newer
  favorite that is not an AI pick, regardless of aesthetic score. The species
  page and gallery day covers opt out of this; see [Rotation](#rotation).
- The capture time is only the last tie-breaker. The time a star was set is
  not stored anywhere, so "most recently starred" cannot influence the result.
- Whether the original photo still exists is not part of the order. A
  favorite whose original has expired can stay the cover; its crop is then
  whatever size was stored before the original expired.
- `quality_gallery_ok` only ranks; it never hides a photo from selection.

### How the nightly signals are produced

- **`quality_gallery_ok`** (`web/services/nightly_jobs/sharpness_job.py`):
  crops in the bottom `GALLERY_QUALITY_BOTTOM_PCT` percent (default 15) of
  this station's sharpness scores get 0, all other scored crops get 1. With
  fewer than `GALLERY_QUALITY_MIN_SCORED` (default 200) scored crops, or with
  the percentage set to 0, every scored crop gets 1. Unscored crops stay NULL.
- **`is_gallery_eligible`** (`scripts/aesthetic_tag_nightly.py`): per species
  and day, the top `TOP_N_PER_SPECIES_PER_DAY` (3) confirmed detections by
  `aesthetic_score` are set to 1, provided their prompt-pair value
  (`clip_prompt_score`) is at least `MIN_SCORE_FOR_TAG` (0.10). The floor stays
  on the prompt-pair scale even while the personal scorer ranks the bucket.
  The job never touches `is_favorite` and never resets the flag on later runs,
  except for rows re-scored with `--rescore` and after the ranking scorer
  changes: then every AI pick is cleared and chosen again for every day, since
  picks outrank the score and would otherwise keep the old scale's covers.
- **`aesthetic_score`** (`scripts/aesthetic_tag_nightly.py`): see the next
  section.

### Personal scorer

Each station learns from its own favorites which photos its owner likes
(`core/photo_preference.py`). Nothing is shipped and nothing leaves the
station.

Data, all in `images.db`:

- `photo_embeddings`: one OpenCLIP image embedding (ViT-B-32,
  `laion2b_s34b_b79k`, the tagger's model) per crop, float16, about 1 KiB. It
  is written in the same forward pass that computes the prompt-pair value.
  An empty vector marks a crop that could not be read. Rows follow their
  detection (`ON DELETE CASCADE`; orphans are also pruned nightly).
- `detections.clip_prompt_score`: the prompt-pair probability. Rows scored
  before this column existed keep it in `aesthetic_score` until a scorer
  switch copies it over.
- `detections.aesthetic_scorer`: who produced `aesthetic_score`: `prompt`,
  `personal:<hash of the weights>`, or `pending` for a photo whose score was withdrawn
  until its features exist. NULL counts as `prompt`.
- `photo_preference_state`: the owner's choice (`auto` or `standard`), the
  scorer whose values are stored (`applied`), when it took over
  (`switched_at`), the announcement's examples and dismissal, and the scorer
  the AI picks were chosen with (`picks_scorer`).
- `photo_scorer_models`: every training with its counts, held-out metrics,
  weights, decision and reason; the newest row decides.

**Column decision.** The ranking keeps reading `aesthetic_score`; the personal
scorer writes its value there instead of a new criterion. A new column in the
shared order would also have to enter `current_observations` and the
materialised `browse_v1` table with its cover index, which existing stations
would have to rebuild. The prompt-pair value moves to `clip_prompt_score`,
so falling back is one update, and `aesthetic_scorer` guarantees that one
ranking never compares the two scales: before a switch every scored photo
must have features, and a photo without features loses its score
(`pending`) instead of keeping a value on the other scale.

**Training data.** Positives are favorites (`is_favorite`) of detected birds
of a known species. Comparisons are up to 20 other admitted photos of the
same species and capture day (`current_observations.timestamp`, the local
capture day), drawn in a fixed pseudo-random order. A species-day counts only
with at least one favorite and one comparison. With photo thinning on, the
comparisons are the photos thinning kept.

**Method.** Within each species-day the mean feature vector is subtracted,
which removes species, light and camera position. The favorite-minus-other
mean difference, divided by each feature's variance, gives one direction in
feature space: a closed-form linear discriminant without optimiser or tuning.
Scaled to unit spread within a species-day, it is added to the prompt-pair
direction at half weight (`PROMPT_WEIGHT`), which keeps the scorer close to
today's behaviour while favorites are few. The stored value is
`sigmoid(embedding · weights − center)`; only its order matters.

**Test and threshold.** Capture days are split into five folds; each fold is
scored by a scorer trained on the other four. For every held-out species-day
the share of favorite/other pairs ranked correctly is computed for both
scorers, and the per-group differences are averaged. The personal scorer
takes over when

1. at least 40 favorites, 30 species-days and 10 capture days take part, and
2. the one-sided 95 % lower bound of the mean gain (mean − 1.645 × standard
   error) is above 0.

Once active it stays while the mean gain stays positive, so it does not
switch back and forth on noise. The minimum counts come from subsampling one
test station's favorites: with 20 favorites the learned direction ranked worse
than the prompt pair (mean gain −0.025), around 40 it broke even (+0.006) and
from 80 on it gained reliably (+0.024 at 80, +0.029 at 120). Below 40 the
station therefore does not even test.

Evidence: on one test station, 162 favorites against up to 20 same-species,
same-day photos in 109 species-days, the method ranked a favorite first in
32 % of species-days and among the first three in 60 % (prompt pair: 27 % and
54 %; random: 11 % and 29 %); its correctly ranked pair share rose from 0.685
to 0.724. The method and the prompt weight were chosen on
these same groups, so these numbers are optimistic; each station's own
held-out test decides.

**Schedule.** The full nightly tagger run, never the pre-Telegram bridge,
embeds up to `PREFERENCE_BACKFILL_LIMIT` (2,000) older crops:
favorites and their comparisons first, then already scored photos. The
bound keeps the run short, because photo thinning waits for it. Where the
camera sleeps at night, the `photo_features` job embeds the rest in the
same order for the remaining night pause: it starts after the tagger,
sharpness and thinning jobs, gives way to any tagger run and continues
afterwards, and stops at the end of the night pause or when nothing is left.
So the station's own night and speed decide how fast an archive catches up
(a test station needs about 0.8 s per crop, so a night of 12 hours covers
about 50,000). It only adds features; retraining and switching stay in the
regular run. Stations that capture day and night have no night pause and
catch up by the regular run's 2,000 per night. The tagger run then
retrains when the favorites changed, at most weekly while a personal scorer
is active (each retraining rewrites every scored photo and so refreshes the
browse index), and checks a passed but waiting scorer every night. Finally
it brings every scored photo onto the current scorer's scale. New photos are
scored with the scorer whose values are stored (`applied`), so one run never
mixes scales. Adding features to an already scored photo keeps its stored
prompt-pair value: on a test station 5 % of older crops gave a different
value today (other crop or tagger version), and the standard choice must not
change because features were added.

**Owner choice and announcement.** The switch to a personal scorer is
automatic, but the owner can always go back:

- On the night of a switch the run stores up to three examples: for the
  busiest species, the best confirmed non-favorite by the prompt pair
  (before) and by the new scorer (now). For seven days, until dismissed, the
  homepage and **Favorites** show them to the signed-in owner with **Back to
  standard choice** and **Hide this notice**. **Settings › Detection & AI**
  carries the same button at any time.
- **Back to standard choice** (`POST /photo-choice/standard`) copies every
  `clip_prompt_score` back into `aesthetic_score` in one transaction, so
  covers return at once. When a personal scorer had been applied it also
  clears every AI pick; the next tagger run, the pre-Telegram bridge
  included, chooses them again on the prompt scale. The choice stays
  `standard` until the owner presses **Use my favorites again**
  (`POST /photo-choice/personal`); the station never switches back on its
  own, although it keeps training and testing.
- Covers and AI picks follow a switch at once. Nightly thinning and the
  best-originals protection, which delete photos, keep ranking by the prompt
  pair (`PROMPT_SCALE_SQL`) until a later local day than `switched_at` and at
  least 12 hours after it (`deletion_uses_stored_scores`), so the owner has a
  day to go back before the new taste decides what is deleted. Until then
  they also ignore AI picks, which the switch run has just chosen again with
  the new scorer and which outrank the score.
- AI picks are re-chosen from scratch after any scorer change, so picks that
  older rules once set and never cleared do not come back (on a test
  station 294 picks became 101, the same count the prompt pair gives when
  choosing from scratch).

## Surfaces

Each surface first restricts the candidate set, then applies the shared order.
Only the restriction and the tie-breaker after the shared order differ.

| Surface | Candidates | After the shared order | Code |
|---------|-----------|------------------------|------|
| Species page (`/species`) | Current observations of each species, including Unknown bird. If a date range is set and the species has observations in it, only those; otherwise all of them | Rotates among favorites (`rotate_favorites=True`), then `object_key` ascending | `fetch_species_covers` in `utils/db/detections.py` |
| Station report highlights | Covers from the species query without rotation for the report period, sorted again by the shared order; the first six are shown | — | `core/automatic_station_report.py` |
| Gallery day covers (`/gallery`) | Current observations of each day, excluding Unknown species | Rotates among favorites (`rotate_favorites=True`), then `detection_id` descending, then `object_key` | `fetch_daily_covers` via `fetch_gallery_days` in `utils/db/detections.py` |
| Daily report / Telegram summary | Admitted observations of that day, per species | `object_key` ascending | `utils/daily_report.py` |
| Live page species summary | Today's detections, per species | Random choice only among photos whose entire tuple is equal | `pick_cover_for_group` in `core/gallery_core.py` |
| Today's visitors board | Today's detections | Main photo as in the row above. Up to three extra frames are drawn at random from the next six ranked photos on every page load | `build_species_story_board`, `_choose_story_board_frames` in `core/gallery_core.py` |
| Best of Species board | Admitted observations of species a person starred, then of species a person confirmed or corrected; a station without such species uses the most visited ones. The nightly `fetch_species_board_snapshot` stores up to 20 ranked photo keys per species; each response adds the species' live starred photos and checks the drawn keys with `fetch_observations_by_keys` | Favorite, then person-confirmed (`person_checked_photo_key`), then the shared order and `detection_id` descending. The main photo is a random favorite when the species has one, otherwise a random one of its sharpest person-confirmed photos; up to three extra frames are drawn at random from the next six ranked photos on every response | `render_best_species_board` in `web/view_helpers.py`, `_choose_story_board_frames` in `core/gallery_core.py` |
| Homepage Favorites row | The photos the Favorites page lists, read live (`fetch_starred_observations`) | Six photos, taking the species in turn, one per image | `pick_favorite_strip` in `web/view_helpers.py` |
| Random favorites | Admitted observations that are a favorite or an AI pick, best one per species | `RANDOM()` among exact ties; species order is random | `fetch_random_favorites` in `utils/db/detections.py` |
| Retained best originals | Admitted observations with a known species and an original on disk; one place per photo and species | `object_key` ascending | `best_original_keys` in `core/best_originals.py` |
| Nightly photo thinning | Unprotected camera photos of one species visit with an automatically confirmed species; favorites, answered photos and best originals are kept first; photos open in Review never take part | Crop `sharpness_score` is inserted after `aesthetic_score`; then the remaining shared criteria and the filename | `_rank_key` in `core/photo_thinning.py` |
| Visit clips kept per day | Clips without a star of one local day, each ranked by its best linked photo with a current observation | Shared order; first the best clip of every species, then the rest, up to 20 | `_ranked_unstarred` in `core/visit_clips.py` |
| Review quiz photo (homepage) | Open Review members of one series that are not excluded by the card's history | Own order, not the shared one: above the station's sharpness floor (`quality_gallery_ok`), then detector `score` ≥ `QUIZ_BIRD_MIN_SCORE` (0.4), then crop `sharpness_score`, then `aesthetic_score`, `score`, `bbox_quality`, `detection_id` descending. The score step keeps grass and twigs, which are sharper than any bird, from being asked about | `quiz_rank_key` in `core/review_quiz_core.py` |
| Event cover (Review) | Members of one event; context-only members are skipped when actionable members exist | Capture timestamp, then `detection_id` (both newest first) | `core/events.py` |
| Best object of a new frame | Confirmed objects of the frame just captured | — | `detectors/detection_manager.py` |
| Telegram alert batch | Pending detections per species | — | `detectors/services/notification_service.py` |

Notes on the last two rows: when a frame is captured, only `score` and
`bbox_quality` are known, so the best object of a frame is ranked by those two
criteria. The Telegram batch reads the stored detection row (plus the image's
`ptz_origin`) and ranks with the full order, using whatever nightly signals
already exist; for fresh detections those are still empty.

## Rotation

The species page and gallery day covers rotate among favorites. With
`cover_order_sql(rotate_favorites=True)`, a `RANDOM()` term follows the
favorite criterion, so every page load draws one of the species' or day's
favorites. Photos without a star keep criteria 2–8, so a species or day
without favorites shows the same photo on every load. The Best of Species
board draws its lead at random among a species' favorites, or without
favorites among its sharpest person-confirmed photos, in
`_choose_story_board_frames(rotate_lead=True)`. A species with a single
favorite keeps it as its lead.

All other covers do not rotate. Reports, event covers, the Live page species
summary and notifications always return the same photo for the same data.
Randomness otherwise exists only in the extra frames of the Today's visitors
and Best of Species boards, in the species order of Best of Species and the
random-favorites list, in the homepage Favorites row, and between photos whose
complete ranking tuple is identical.

## Known gaps

- `fetch_species_covers` accepts `min_score` and `favorites_only` but does not
  use them.
- No timestamp is stored when a favorite is set.
- AI picks are never withdrawn automatically, so old AI picks keep their
  advantage over newer photos indefinitely, until the ranking scorer changes.
- Crop upgrades and box corrections re-render a crop without updating its
  `aesthetic_score` or stored features.
- The AI-pick bucket uses the UTC day of `created_at`; the personal scorer
  groups by the local capture day.
