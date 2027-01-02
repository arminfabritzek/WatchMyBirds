# Architecture Documentation

## 1. Overview
WatchMyBirds is an AI-powered bird detection system that provides real-time video analysis and a server-side rendered web interface. It relies on a high-performance Flask + Jinja2 architecture for the core UI and administration. Client-side components are used strictly for specific complex interactions and are not the primary rendering model. The system emphasizes low-latency MJPEG streaming, authority-based metadata, and immutable file management.

## 2. Core Architectural Invariants
*   **Originals are Immutable:** After initial capture/import finalization (including initial EXIF), stored originals must not be overwritten or edited for review corrections. Initial ingestion may encode the incoming image; this is not a promise of byte identity with an uploaded source. Retention and explicit hard deletion are separate removal workflows.
*   **Derivatives and Retention:** Optimized images and thumbnails can be regenerated only while their source remains available. `core/deletion_plan.py` decides which files and rows expire. Bird previews survive with Keep previews; Delete everything expires them later. Answers and admitted bird rows survive file expiry. Nightly photo thinning (rule 8) is the exception: it removes unselected camera photos with their rows, after adding their observations to `observation_rollups`. Do not treat retained derivatives as disposable caches.
*   **Database as Metadata Authority:** The SQLite database is the sole authority for metadata. It contains *NO* absolute filesystem paths, only filenames and relative references resolved dynamically.
*   **PathManager as the storage-path API:** New storage-path construction SHOULD go through `utils.path_manager.PathManager`. This is specified as a SOFT invariant (`S-05` in `INVARIANTS.md`), not as a fact about the current codebase — some legacy call sites still build paths manually. New code must not add to that pile; refactors that remove a manual path are welcome.
*   **`utils.image_ops` as the image-op API:** Shared image transformations (crop, pad) live in `utils.image_ops`. Same status as PathManager: required for new code, partial in legacy (`O-04` in `INVARIANTS.md` retired the "already-enforced" claim).
*   **No Dash Dependency:** The legacy Dash application is deprecated. All new UI features must use Flask/Jinja2.
*   **Deletion Integrity:** Hard deletions MUST attempt removal of files from disk *before* removing database records. If a file is missing from disk, the operation MUST NOT abort; it must proceed to ensure the database record is removed.

## 3. Data & Storage Model
*   **Originals:** `OUTPUT_DIR/originals/YYYY-MM-DD/filename.jpg`
    *   Primary asset. Exists once per capture.
*   **Derivatives:** `OUTPUT_DIR/derivatives/[optimized|thumbs]/YYYY-MM-DD/[filename]`
    *   Generated on demand or at ingest.
    *   Originals and derivatives MUST share the same identifying base filename structure; differentiation is handled via directory location and file extension.
*   **Visit clips:** `OUTPUT_DIR/clips/YYYY-MM-DD/filename.mp4`
    *   Only finished clips that passed the person check. Buffer and staging live in RAM and the system temp folder.
*   **Database (`images.db`):**
    *   `images` table: Stores filename and global metadata.
    *   `detections` table: Stores bounding boxes, scores, and classifications. Links to `images`.
    *   `classifications` table: Stores species predictions.
        Rank 1 is the downstream selected label, which may be geographically
        weighted; its confidence and the four alternatives retain image-model
        probabilities. `detections.raw_species_name` and optional
        `detections.geography_json` preserve the raw top choice, complete raw
        candidate order, geographic ranking and model provenance separately.
        Geographic scoring never consumes or writes human label facts.
    *   `label_subjects` / `human_label_facts`: Explicit human assertions, separate from model outputs.
    *   `guest_quiz_answers`: Quiz answers from logged-out visitors (`answered_by = 'guest'`), notes for the owner only. No admission, retention, thinning, deletion, training or scorer code reads them; discarding keeps the row. Accepting one writes an ordinary owner answer to `human_label_facts` whose `source_ref` ends in `|quiz-guest:<guest_answer_id>`.
    *   `quiz_species_rejections`: Quiz "No" / "Neither": this photo is not these species (`answered_by` owner or guest). Not an answer: the photo stays open in Review, and only the quiz reads the table, to stop asking that visit about a ruled-out species. Undo or discarding sets `withdrawn_at` and keeps the row. `human_label_facts` has no species-specific negative fact (`wrong` counts as an answer and carries no species).
    *   `manual_objects` / `manual_object_revisions`: Manually added birds and their revision history.
    *   `bird_add_requests`: Idempotent add-or-correct receipts; geometric matches require an explicit identity choice before writing.
    *   `station_event_reviews` / `station_event_review_members`: Unused legacy event assessments, retained without readers or writers.
    *   `visit_clips` / `visit_clip_images`: Stored clips and the photos of their visit. The link is by photo, so species corrections do not move it. Rows cascade with the photo; a clip without photos is removed with its file.
    *   `photo_embeddings` / `photo_scorer_models` / `photo_preference_state`: OpenCLIP crop features, the history of the station's personal photo scorer and the owner's choice about it (see `core/photo_preference.py`). The first two are derived data: removing them only makes the next nights embed and retrain again. `photo_preference_state` holds the owner's decision to keep the standard choice.

## 4. Key Modules and Responsibilities
### `utils/path_manager.py`
*   **MUST:** Be the canonical API for new storage-path resolution (`S-05` SOFT in `INVARIANTS.md`).
*   **MUST:** Handle date-based directory structures (`YYYY-MM-DD`).
*   **Responsibility:** Resolve storage paths and ensure directories where the API promises it. Image decoding, transformation, and persistence belong to image utilities and use-case services.
*   **Containment:** Getters such as `get_original_path` construct paths without guaranteeing containment. For untrusted filenames, pass the candidate to `contained_path(candidate, root)`, reject `None`, and use the returned resolved path for IO. Calling a getter alone is not a security boundary.
*   **Contract correction:** The former blanket ban on filesystem I/O did not describe this API: `ensure_date_structure` and several path getters create directories. Directory creation remains part of these methods; this does not authorize arbitrary persistence logic in `PathManager`.
*   **NOTE:** "All storage paths are already exclusively resolved via PathManager" is no longer a factual invariant — see `O-03 OBSOLETE` in `INVARIANTS.md`. Legacy call sites still construct paths manually; do not extend that pattern.

### `utils/image_ops.py`
*   **MUST:** Be the canonical home for shared image transformations (cropping, padding) in new code.
*   **Responsibility:** Keep in-memory transformations functional. Explicit file helpers such as `generate_preview_thumbnail` also read/write images and create their output directory; the module as a whole is not pure.
*   **NOTE:** "All image manipulation already flows through `utils.image_ops`" is no longer a factual invariant — see `O-04 OBSOLETE` in `INVARIANTS.md`. Add new transforms here; don't duplicate inline.

### `core/crop_resolution.py`
Nightly upgrades render small crops to temporary files beside their destination.
Image decoding and encoding hold no database write lock. Before atomic replacement,
the worker rechecks the observation's image, thumbnail reference and effective box
under `BEGIN IMMEDIATE`, skipping deleted observations and newer corrections.
The worker owns these short transactions and requires an idle connection.
Originals and the previous thumbnail survive failed rendering or publication.

### `core/species_board_snapshot.py`
The nightly `species_board` job ranks the archive once per UTC day and stores
species statistics and observation keys, never images, in `species_board.json`
through `PathManager`. Homepage requests never rank the archive; they verify
the drawn keys live. A missing, damaged or outdated snapshot, including one
written for a database file that has since been replaced, counts as absent:
the board shows starred species only and requests a rebuild at most every 15
minutes.

### `detectors/detection_manager.py`
*   **Target:** Orchestrate capture, detection, classification, scoring, persistence, and notifications through specialized services.
*   **Current composition:** The manager constructs `ImageClassifier`, wraps the selected backend in `ClassificationService`, initializes capture and database context, and coordinates the scoring pipeline. Classifier construction is not a forbidden inference path; classification work belongs in the service.
*   **Guarded boundary:** Direct imports of `utils.image_ops`, `utils.telegram_notifier`, and `piexif` are rejected by `test_detection_manager_delegates_image_and_notification_helpers`.
*   **Implementation debt:** The manager still contains direct DB and image-processing work. Do not describe it as an already-thin orchestrator or extend those responsibilities for new features.

Capture attaches a process-local frame ID and decoder receipt timestamps before
enqueueing a frame. Detection consumes each frame at most once and carries its
receipt time into persistence. These timestamps cannot measure camera/network
buffering or establish sensor exposure time. Detection and processing run on
separate threads; PTZ dispatch does not wait for species classification. The
single pending processing slot replaces older waiting jobs with fresher work.
Burst and overlapping-box allowances are recorded only after successful detection
persistence; duplicates, classifier rejects and failed saves do not consume them.

`DetectionResult.person_score` is the one person result of a frame: the highest
score in the model's person column, read before class suppression. `None` means
unchecked (no person class, or a failed inference), never "no person". When it
reaches the model's own person threshold, the detection loop discards the frame
before the processing queue, so nothing of it is classified, stored or sent. A
single hit is enough on purpose: one real person behind a window scored near the
threshold of 0.10 in a single photo (0.07 on the original, 0.11 on its smaller preview)
and below 0.001 in the photos before and after. Waiting for a second hit would miss such
people, and the present threshold can miss them too. PTZ
dispatch still receives the birds. `core/person_filter.py` counts discarded bird
frames per local day in `person_frame_discards`; Settings shows the numbers.

`detectors/pipeline_metrics.py` aggregates local, lock-protected stage timings
without retaining individual samples. The manager logs `[PIPELINE]` summaries
every 15 seconds while detection runs. `od_inference` and `cls_inference` measure
the runtime invocation; `classification` includes the classifier service and
geographic assessment. Queue wait, frame age since decoder receipt, cropping,
image/detection saving, notification sending and processing totals are separate.
Each timing reports its own count, average, minimum and maximum; skipped crops
are not classifier samples. These summaries are not uploaded as telemetry.

### `core/ptz_owner.py`
*   **Purpose:** Decides who may move a camera. Single moves pass through `ptz_core` with `moves=True`; longer jobs (click-to-aim, overview picture, camera map, guided test step) hold a lease.
*   **Order:** Stop always acts at once and ends every job except setup, which halts by itself and can be continued. The release of an arrow is no such Stop and says so (`release`), because during a setup the arrow moved nothing. Setup and a running guided test step are exclusive. The newest user action replaces an older one; both come before following, following before a patrol.
*   **Handover:** A revoked lease can never start another move. The new owner waits only until the running move has stopped. New code that moves a camera must use one of these two ways.

### `core/ptz_map_*.py`
*   **Purpose:** Adapter around the public API of the `image-guided-ptz` package. Only these modules import it, and only once a station has a map; without the package the app runs and the map reports why it is missing.
*   **`ptz_map_core.py`:** worker thread, loaded map, status, take-over of a setup, positions for photos.
*   **`ptz_map_position.py`:** decides known, estimated or unknown from picture changes and two agreeing measurements. Every search starts near the last position, measured or calculated, and covers the whole map only if that finds nothing.
*   **`ptz_map_rig.py`:** hands the package frames of the running stream and a driver that refuses to move, or, for a drive, the leased camera and its snapshots.
*   **`ptz_map_drive.py`:** drives to a spot, a place or home under a lease. The package gets a camera client that refuses every start after the lease is gone.
    *   From a known position it uses the package's fast drive: one chain of short moves, one look at the end, never outside the area the map was made from. The careful drive follows only when the picture does not confirm the end or the spot lies past the map's own views. Close-ups and saving a place always use the careful drive.
    *   If one search of the whole map finds nothing either, the drive ends as `unconfirmed`, and the next one starts from the calculated position unless a move was sent since.
    *   The marker file `driving` exists during a drive. If it is there at the start of the app, Stop is sent before the camera moves to its overview preset.
    *   While the camera turns for a drive or the patrol, `detection_manager` stores no bird photo and starts no clip. Following is not affected.
*   **`ptz_map_places.py`:** places as the page needs them, names the package cannot use as a file name, and when a place is due. Close-ups are limited to ARM and x86_64 (`CLOSE_UP_MACHINES`); on x86_64 they were tried in a simulator only.
*   **`ptz_map_waiting.py`:** Home, chosen by the user: a saved place, called the waiting place in the code, or the wide view (`waiting_place.json`, bound to the map id). The package knows only its own home view, the wide one, and finds its way by it.
    *   Every job that ends at home (`home`, `return`, `follow`, `patrol`) drives on to it under the same lease (`MapDriver._go_on_waiting`), so a Stop ends both parts. If it is not reached, or the zoom there differs by more than about 10 %, the camera drives home once and the next way home tries again. In the dark a return only stays owed (`MapFollow._wait_for_light`): the preset would leave the camera there for good. Night is a dark picture, or one that lost its colour (`PtzMap._is_infrared`) and is not found on the map.
    *   The map is made of wide views and does not locate a close-up reliably. At a zoomed waiting place the picture is therefore first compared with the one kept of the place, with the package's own check and at least 15 matching points.
    *   A valid choice also sends the returns through `MapFollow.go_home` while `follow_with_map` is off.
*   **`ptz_map_preset.py`:** the fast way Home by a camera preset the app stores itself, once a Home is chosen. An accepted command proves nothing, so only the picture decides. `may_save` is the only place that allows to store one, and every doubt means no. Only cameras that list every slot (`all_slots`) take part; the list of others may miss a preset of the user, so they drive by the map, and no preset is ever stored without a token. A listed slot is free if nothing moved at two different views, each time directly between two drives of another preset to a view that lasts (the witness: a used slot or an own one, else the overview or a zone), and nothing moves at Home either; a refusal proves nothing. A start the map does not know, as a close-up, is located after zooming out, only if a search is due. At most four slots are ours. One of a former Home is never stored over while it leads anywhere: that it still shows our view (picture in `home_presets/`) is only seen away from Home, and the user may store there on the way back. Only a deleted one is free again, by the same proof. A miss that the measured gear slack explains gets one more approach from the other side, then the map; it keeps the slot and counts towards the pause. One picture never decides. Numbers above 32 are never asked, for they are functions on many cameras. `home_preset.json` keeps the slot per Home, the used and the non-storing slots and the pause after failures: for each Home, or for all if not even the witness moved. A part of the file with a wrong shape is left out, for the map status reads it as well. Anything that does not end at Home leaves the way to the map.
    *   `MapDriver._go_by_preset` tries it once per job. After a bird and a patrol the package drives home by itself; there its `runner.go_home` and `go_home_from` are wrapped on the instance (`MapDriver._lead_ways_home`). A package without them leads home as before.
    *   The drive counts as a move of the lease until the picture stands still, so whoever takes the camera waits until it is ended.
*   **`ptz_map_patrol.py`:** decides when a patrol round may start; the package keeps the schedule and does the visits. A round holds the weakest lease and ends with it, so nothing is held while waiting; an interrupted visit stays due. While an unfinished map setup can go on only from its start view (`MapBuilder.needs_start_view`), no round starts.
*   **`ptz_map_follow.py`:** decides whether a bird may be followed with the map (setting `follow_with_map`, off by default) and passes its boxes on. `ptz_tracking_core` still picks the bird and follows it itself when this says no.
    *   Following is a job of the driver with the lease of following: it takes the camera from a patrol, whose place stays due, and yields to the user and a setup. It does not start while a setup runs, is paused or still has to find back (`MapBuilder.keeps_view`; a request to the setup that is being carried out counts, a read of its status does not), and then the usual following does not take over either. Everything is asked once more after it has the lease.
    *   Only boxes from pictures received after the camera rested are used.
    *   While a bird is followed, `_without_ignored` leaves only the box nearest to its last one (`MapFollow.nearest`). Only the package knows how far the camera turned since, so it decides (`nearest_box`); an older package without it leaves the choice to the best score. There are no bird identities.
    *   After five minutes it drives home and ignores everything within 5 degrees of that direction for 10 minutes, doubling up to an hour each time the five minutes are used up again. Runs that lose their bird as soon as the camera turns to it share one such budget; a bird that was still seen after the last move, or for a minute, and then left clears its spot.
    *   A spot also starts afresh after an hour without trouble, once a resting camera has seen it empty for a minute, or with another map. Only searched frames count (`handle_no_detection(searched=False)` for frames without motion). While the position is unknown nothing is ignored.
    *   With `follow_with_map` on, every return `ptz_tracking_core` decides on goes through `MapFollow.go_home` to Home on the map: a job of the driver (`return`) with the lease of following, or of the user for **Return Overview**. The watcher starts it once the position is known, and it is left out if the camera is there already. A patrol, the user and a setup come first. If it fails, the overview preset is used once. While a map setup is unfinished that way is only owed (state `idle`), and taken once the setup is finished or discarded.
    *   Its whole time, the way home included, counts as following and not as watched. On the way home no photo is stored.
*   **`ptz_map_setup.py`:** checks and copies setup folders. **`ptz_map_geometry.py`:** frame outline and box directions. The package's zoom depends on the map picture a view was matched with (1.15x for a wide view 24 degrees away); `lens_zoom` takes that out, within 2 % of the true zoom in the simulator, also further out. Only the choice between the fast and the careful drive goes by `drive_zoom`, which leaves the measured, larger zoom when the picture is more than 25 degrees away: a cautious choice, not a measured boundary. A wide view may then take the careful drive, which arrives as well but takes longer. Read measurements through `measure_now`, which returns both.
*   **Storage:** `images.ptz_pan/tilt/zoom`, `ptz_map_id` and `ptz_position_state` hold the view at capture time; `ptz_view_intervals` holds how long each view was watched while detection ran. The map id is a hash of `map.json`; rows of different maps must never be compared. A view is stored in two parts when following begins or ends, and time in the dark is not counted as watched.
*   **`ptz_map_stats.py`:** birds per spot and hour watched, computed on request from those two sources; nothing is stored.
    *   Photos of one species at one spot with less than 3 minutes between them are one visit.
    *   Spots are compared by minutes with a bird per hour watched: every stay is cut into full minutes from its start, and a minute with at least one photo counts once. Arrivals per hour would fall when a spot gets busier and rise when looks get shorter.
    *   Stays under a minute (55 s, because a stop of one minute is stored a little shorter) and the rest at the end of a longer one are left out. In simulations of 0.5 to 40 birds per hour, looks of 1 to 5 minutes read 0.96 to 1.14 times a camera that stays, looks of one minute up to 1.23 times when a bird sits still and is photographed only every 15 to 90 s, and looks of 30 s up to 1.8 times.
    *   Hours of a spot with birds are those in which the birds' own places were in the picture, because a spot at its edge is only partly visible. Following and estimated positions are left out of both birds and hours.
*   **`ptz_map_regions.py`, `ptz_map_alarms.py`:** false-alarm areas.
    *   Suggestions come on request from the owner's current `bird_presence` answers of the last 180 days. Admitted birds without an answer count against them, because owners answer doubtful photos first. The lower bound of the "no bird" share (Wilson, 95 %) must reach 85 %, which takes 22 answers without a bird, or 33 with one bird among them: a wrong suggestion costs birds, a missing one only answers.
    *   A circle has a radius of 3 degrees; 5 or 8 are taken when they hold at least a quarter more false alarms. No suggestion overlaps a found or decided area of similar size, because false alarms scatter beyond the circle. Only decisions are stored (`detection_regions`, one map each).
    *   For every detection of a bird, `DetectionManager` asks `PtzMap.is_false_alarm_area`, which reads memory only and needs a `known` position at capture time. A hit on a photo that would be `confirmed` makes it `uncertain` with the single reason `FALSE_POSITIVE_REGION`, so it waits in Review; photos in doubt anyway keep their own reasons.
    *   The deletion plan keeps such a bird like an admitted one, so that nobody loses birds by not answering. Answers are read once a minute, and a confirmed bird in an active area pauses it.

### `core/ptz_map_build.py`
*   **Purpose:** Makes the map from within the app. One job per camera runs the package's setup command as a child process (`ptz_map_build_child.py`) in parts of 15 minutes, checks light and camera in between, and holds the exclusive setup lease. `ptz_map_build_check.py` finds what a camera lacks; the only move before that is zooming out fully, because the map is made of wide pictures; the first step of the setup runs alone, so a camera that does not turn is reported after about two minutes and a reversed axis is corrected.
*   **State:** `OUTPUT_DIR/ptz_map/<camera key>/building/` holds `job.json`, the unfinished setup, the package's work folder and `setup.log`. Progress is read from the package's `setup_state.json`. The map in use is replaced only by a finished one. A job in state `running` goes on after a restart, before the camera returns to its overview position; one the user had paused or stopped stays paused. Before each part the free space is checked: a full disk pauses the job, and nothing that cannot be written keeps the camera or following. The job finds its camera by the map key, since its number changes with the list of cameras. Measuring only the zoom replaces only the zoom in the setup as it is by then, and is refused if the map is another one. A new map that cannot be opened is taken out again and the old one put back.
*   **Ending the child:** One SIGTERM stops the camera and lets it return to its start view (Pause). A second one ends that too (Stop, end of the app). If the app dies, the child sees its input close and ends itself.
*   **Stop after every child:** However a child ends, the app sends Stop over its own connection and repeats it until it is confirmed, before it looks at light or picture and before it gives the camera away. The file `setup_moving` beside `building/` exists from before the first move until then, so the next start of the app sends the Stop that is still owed.
*   **Login:** Only in the child's environment, never in its arguments, files or output. The child gets no other variables of the app than those listed in `CHILD_ENVIRONMENT`.
*   **Improvement:** `ptz_map_learning.py` passes the package's learning switch, list and undo to the page `/camera-map/learning`. A package without them, such as 0.3.0, has no such page.
*   **Moves of others:** `note_move` marks an unfinished setup as moved, and it then no longer retraces its own way. `ptz_core` reports arrows, presets and following; a drive on the map has its own connection and reports itself before its first move. If the disk is full, the note is repeated until it is written.
*   **End of the app:** `DetectionManager.stop` ends following, then the map. `PtzMap.stop` first refuses new drives, also from a pass of the watcher that is still under way, and only then ends the setup and gives the camera free.
*   **Photos:** Bird photos wait while the camera turns, read from the package's journal of moves. Positions and viewing times of a setup are not stored.

### `core/ptz_preset_brake.py`

*   **Purpose:** Some cameras accept Stop during a preset drive and ignore it. While such a drive may be going on, a Stop sends Stop, a 50 ms zoom-out pulse and Stop again, also if the pulse is refused. The mark ends once the picture shows Home or has stood still for 4 s (some cameras pause between turning and zooming), after a brake, or after 15 s if nobody looks. For a preset chosen by hand the watcher of the map looks (`PtzMap._watch_preset_drive`); then the arrows brake too. Without a map only a Stop that is meant does: the arrows and their release are sent as they are.

### `core/ptz_stop_keeper.py`
*   **Purpose:** Some cameras keep turning when the connection breaks. A pan, tilt or zoom move whose Stop was not confirmed (arrows, following, Aim, guided test, camera map) is therefore not over: `ptz_core.stop_until_confirmed` repeats Stop in the background, about once per second plus the connection timeout, until any Stop gets through. It is checked under the command lock, so it never cuts a later move. A camera that answers with a refusal is asked from 30 s up to 10 min apart. Until the Stop is confirmed no other job gets a camera whose map drive was cut off.

### Visit clips
*   **`camera/clip_recorder.py`:** One ffmpeg copies the go2rtc relay without decoding and without sound into fragments that start at a key frame. The last seconds stay in RAM (at most 64 MB). It reads only the relay, never the camera, and is separate from capture, so its failure cannot stop detection.
*   **`detectors/clip_coordinator.py`:** The only part the detection loop calls. It decides when a visit starts, cuts the clip into a staging folder in the system temp folder and publishes it after the person check. Calls do not block and catch every error.
*   **Person check:** Uses the same `DetectionResult.person_score` and threshold as the photo filter. A live frame with a person discards the clip at once. Then two pictures per second of the whole clip run through the detector in the idle time between two detections. An error, a changed model or a restart means unchecked, and unchecked means deleted. Nothing unchecked reaches `OUTPUT_DIR` or the database.
*   **`core/visit_clips.py`:** Tables, links, limits and deletion; files go before rows. Every path that deletes photos calls `remove_unlinked_clips`, and the nightly `visit_clips` job reconciles files and rows. When space runs short, visit pictures of the camera map go first, then clips, then photos.
*   **`web/services/clip_service.py`:** Finds the clips of a page with one query, deletes a clip, reports the status. `/uploads/clips/` requires a login, unlike photos.

### `utils/cover_selection.py`
*   **MUST:** Be the single photo-quality order for every cover, gallery, report and notification pick. Surfaces may restrict candidates and add a tie-breaker, never reorder criteria. The exceptions are `rotate_favorites`, where the species page and gallery day covers draw a random favorite on each load, and the homepage Best of Species board: it draws its lead at random among favorites, or else among the sharpest person-confirmed photos, and ranks person-confirmed photos right after favorites, because it shows only species a person checked and an automatic photo of such a species can still be a misidentification. Every other surface keeps the order deterministic.
*   **NOTE:** The order, its inputs and every surface are documented in [COVER_SELECTION.md](COVER_SELECTION.md); update it with any change to `_CRITERIA` or a cover query.

### `core/photo_preference.py`
*   **Responsibility:** The personal photo scorer. It learns, with numpy only, one direction in OpenCLIP feature space from the station's favorites against other photos of the same species and capture day, tests it on held-out capture days against the prompt pair, records every decision in `photo_scorer_models`, and rewrites `detections.aesthetic_score` when the active scorer changes.
*   **Boundary:** CLIP stays in `scripts/aesthetic_tag_nightly.py`, which embeds crops in the same forward pass as the prompt-pair score and passes vectors and the prompt direction in. The module imports no model, web or Flask code; the scheduler needs no new H-01 exception.
*   **Night continuation:** The nightly job `photo_features` (`web/services/nightly_jobs/photo_features_job.py`) embeds the remaining older crops while the night pause lasts, through `run_feature_continuation` in `web/services/aesthetic_tag_scheduler.py`, so it uses the scheduler's existing H-01 exception. It holds neither the tagger's run lock nor the compute lease, starts after the tagger, sharpness and thinning jobs, and gives way to any tagger run; the hub fires it again within the night (`repeats_within_night`). It only stores features.
*   **Column decision:** `aesthetic_score` remains the one ranking column of the shared cover order. The prompt-pair value lives in `clip_prompt_score`, and `aesthetic_scorer` names the scorer behind each value, so a ranking never mixes the two scales. Adding a criterion instead would have changed `current_observations` and the materialised `browse_v1` index. Method, threshold and evidence: [COVER_SELECTION.md](COVER_SELECTION.md#personal-scorer).
*   **Owner choice:** The owner can return to the prompt pair at any time and stays there until they turn the personal scorer back on; `web/services/photo_choice_service.py` is the web entry, and the routes live in `web/blueprints/gallery.py`. Deleting jobs (`core/photo_thinning.py`, `core/best_originals.py`) ask `deletion_uses_stored_scores()` and, until a later local day and at least 12 hours after a switch, rank by the prompt pair and ignore AI picks.
*   **Cost:** A scorer switch or retraining updates every scored detection and therefore marks those images for the next browse-index refresh. An active scorer is retrained at most weekly.

### `utils/file_gc.py`
*   **MUST:** Handle safe deletion of files and database records.
*   **MUST:** Operate exclusively on ABSOLUTE paths resolved via `PathManager`.
*   **MUST:** Ensure referential integrity (don't delete shared files if used elsewhere).

### `core/recovery_core.py`
*   **MUST:** Be the single recovery engine for the CLI and guided Pi runner.
*   **MUST:** Validate and stage complete output state before atomic publication.
*   **MUST:** Flush staged files, directories, journal updates, and rename parents before advancing recovery phases.
*   **MUST:** Retain a complete destination checkpoint and reconcile interrupted swaps before the app starts.
*   **MUST NOT:** Manage services or accept web-framework objects.

### `scripts/recovery_runner.py`
*   **MUST:** Accept only a discovered snapshot identifier and the fixed Pi destination.
*   **MUST:** Serialize maintenance, stop database users, restart the app, and verify health.
*   **MUST:** Keep independent token-authenticated progress, retry, and rollback available while Flask is stopped.
*   **MUST:** Refuse rollback if `app.service` cannot be stopped.
*   **MUST NOT:** Restore application binaries or accept arbitrary commands, paths, ports, or unit names.

### `web/web_interface.py`
*   **MUST:** Serve the web UI via Flask routes.
*   **Target:** Resolve stored media through `PathManager` or its service wrappers. Existing route-level IO is legacy debt under S-04/S-05, not proof of completed migration.
*   **MUST NOT:** Contain legacy Dash callbacks or layout logic.

## 5. Change Rules
*   **Storage Path Changes:** If the filesystem structure changes, `PathManager` MUST be updated. Call sites that go through it inherit the change; call sites that still build paths manually must be migrated as part of the same change.
*   **New Routes:** All new web routes MUST be implemented in Flask (`server.route` or a blueprint).
*   **Path Construction in new code:** Do not use `os.path.join` to build storage paths in new code. Use `path_manager`. (Legacy manual-path call sites exist; do not extend them.)
*   **Cross-Cutting Impact:** Any change affecting storage layout, deletion logic, or image processing MUST trigger a simultaneous review of `PathManager`, `detection_manager`, `file_gc`, and `web_interface` to ensure consistency.
*   **Authority hierarchy:** When this document and `INVARIANTS.md` disagree, `INVARIANTS.md` wins. It is schema-versioned (see its title for the current version) and tracks what is actually enforced; this document is the narrative companion.

## 6. Non-Goals
*   **Client-Side Rendering (CSR):** The core gallery is Server-Side Rendered (SSR). We do not aim to move the app to a SPA framework.
*   **Cloud Storage:** The system is designed for local filesystem storage (NAS/Disk). Cloud sync is an external concern.
*   **Dash UI:** Dash-based UI components are intentionally deprecated. Flask/Jinja2 is the only supported UI layer.

---

## 7. Service Layer Architecture

The preferred dependency direction is routes → web services → core →
infrastructure. H-01–H-05 in `INVARIANTS.md` define the blocking boundaries;
S-01–S-05 define the preferred patterns for new work.

| Layer | Responsibility and dependency policy |
|-------|--------------------------------------|
| `web/blueprints/`, `web/web_interface.py` | HTTP, authentication, response mapping and bootstrap. New use cases call services; existing direct SQL/IO is monitored debt. |
| `web/services/` | Web use cases, adapters and background jobs; H-01 permits core/infrastructure imports plus explicitly listed file-scoped exceptions. |
| `core/` | Business rules, DB and infrastructure coordination; no web-framework imports (H-02). Core is not a pure no-IO domain layer. |
| `detectors/services/` | Detection pipeline services; no web imports (H-03), only documented internal edges (H-04). |

The former strict `web → services ONLY` / `services → core ONLY` table and
completed migration checklist overstated the implemented boundaries. They
must not be used as evidence that legacy route logic has been removed.

### Representative flows

- Live page updates: `web.blueprints.live_stream.detections_sse` takes a place
  from the app's own `web.services.live_connection_service.LiveConnections`
  and streams from `utils.live_event_bus`. Each visible page holds one
  server thread, so `main.server_options` adds the live and video limits to the
  threads for ordinary requests. `/video_feed`, the fallback video, takes its
  place the same way from the app's `video_feeds`.
- Gallery data: `web.services.gallery_service.get_detections_for_date` →
  `core.gallery_core.get_detections_for_date` → SQLite queries.
- Favorites: `web.blueprints.gallery.favorites_route` →
  `web.services.gallery_service.get_favorites_page` →
  `core.gallery_core.get_favorites_page` → SQLite queries. The page has no
  write or download route of its own.
- Removing stars from a selection: `web.blueprints.moderation.bulk_unfavorite`
  → `web.services.detections_service.remove_favorites` →
  `core.detections_core.remove_favorites` → one SQLite update. Detections
  without a star are skipped, so a stale page cannot fail the request.
- Trash: `web.blueprints.trash.move_to_trash` calls
  `detections_service.move_to_trash` → `core.detections_core.move_to_trash`.
  This changes detection/classification status; it does not move image files
  or assert a training label. It stamps `detections.trashed_at` in the same transaction.
- Hard deletion: core/service wrappers → `utils.file_gc`. Referenced files
  are attempted first, then DB rows; missing files do not stop DB cleanup.
- Corrections: `web.blueprints.human_labels` → `human_label_service` →
  core human-label/manual-object logic. Model proposals, manual objects,
  and image-wide facts remain distinct evidence.

### Validation and limits

Run `python -m pytest tests/test_import_boundaries.py -m arch_hard` for
blocking import/module checks, and
`python -m pytest -s tests/test_architecture_soft_monitoring.py` for current
route-pattern counts. These are non-blocking snapshots, not comparisons with
a baseline; optional report output only appends counts. The monitor never
fails on a metric value. Other tests in
`test_import_boundaries.py` cover template inheritance and specific manager
imports; none establish full UI, persistence, or architectural correctness.

### Persistence gap

Live capture uses microsecond filenames, but its writer does not enforce
exclusive creation. Collision-safe publication remains an implementation gap,
not permission to overwrite an existing original.

## 8. UI Architecture Contract

`docs/UI_STANDARD.md` owns the current component and interaction contract.
Reuse the shared viewer, action vocabulary, toolboxes and bird editor rather
than copying their semantics into individual pages.

Canonical implementations:

- `templates/components/modal_image_viewer.html`: `render_image_viewer`.
- `templates/partials/tile_toolbox.html`: grid/image action toolbox.
- `templates/components/bird_editor_toolbar.html`: shared modal editor rail.
- `templates/components/detection_modal.html`: detection detail shell.
- `templates/components/review_grid_card.html`: current Review card composition.
- `assets/design-system.css`: shared styling and tokens, including component
  families beyond `wm-*` (for example `review-grid-*`).

Update `UI_STANDARD.md` alongside a shared pattern change. Its documented
surface-specific compositions and exceptions are part of the contract;
`wm-tile` is not a universal description of every present-day card. Historical
migration checkmarks and substring searches for class names are not UI
acceptance tests. Validate affected flows in a browser as well as with their
relevant template/JS tests.

## Training export

`core/canonical_dataset.py` derives the sole training bundle from current human
facts and active manual objects. Stable `detection:<id>` and `manual:<id>` keys
identify birds once per training view. Species crops are independent of unresolved
neighbors; COCO contains only frames whose objects are all resolved, including
manually drawn boxes. A manually drawn box is resolved only after the person's
explicit box check (`manual_objects.bbox_verdict`); its species answer counts
at once, like a detector box's. Historical facts and manual revisions remain
audit evidence.
Manual records never acquire synthetic model predictions. Bundle/rule version 3
uses sample IDs `<labeling_installation_id>:<24-hex local sample hash>` for both
object and image samples. Object absence suppresses an older species answer in
the training object; raw historical facts remain audit evidence. Unknown manual
species can supply a box but cannot supply a species label. Missing originals
exclude training use.

`core/training_export.py` records each export's immutable bundle metadata, creation
time and exact answer revisions in `labeling_exports` / `labeling_export_members`.
The incompatible legacy `training_exports` table stays untouched and unused;
its rows never count as current exports or receipts. Backups preserve it as data,
while merge imports export evidence only from the new tables.
The builder can select detection, manual-object or image-statement keys; selected
photos include all their objects and statements. Current asserted revisions with
an original wait until included in an export. Changed answers wait again.
`core/training_retention.py` protects waiting photos and photos in any unconfirmed
export, including unchanged context siblings. Historical facts and legacy flags
alone grant no training protection. Favorites remain a separate retention rule.
With `KEEP_ANSWERED_PHOTOS_FOR_TRAINING` off, the planner asks for no training
sources and an answered photo starts its period at capture.
`core/best_originals.py` ranks the originals each species keeps (rule 7) once
per cleanup run and again after database changes, also under the write lock
before a deletion, while ranking stays within its time budget in
`core/retention_core.py`. Past that budget the run keeps its ranking. If any
human answer or manual revision is newer than that ranking, deletion waits
until a fresh ranking is available, protecting untouched photos promoted by
another photo's correction as well. The planner treats ranked originals like
favorites.
An idempotent receipt stores `received_at` for that export only; it is the reference
time for deletion deadlines. `core/retention_core.py` executes due planner actions,
first filtering bounded photo batches for due work or media errors. Retained
photos share the batch inventory without acquiring write locks. Each deletion
candidate gets a fresh plan under `BEGIN IMMEDIATE` before files and then rows.
Setting changes serialize with that transaction. Export records have no foreign
keys to images, detections or label subjects and survive their deletion. The
unused legacy `training_exports` table is never explicitly written or altered;
its existing detection cascade can remove rows when a detection is fully deleted.

`core/photo_thinning.py` thins camera photos once a capture day is complete. It
has its own switch and activation stamp (`THINNING_ENABLED`,
`THINNING_ENABLED_AT`), independent of automatic deletion; captures before the
stamp, and images from other source types, never take part. The nightly
`photo_thinning` job does not wait for the night pause, so it also runs at
stations that capture day and night. It starts only when tonight's `sharpness`
and `aesthetic_tagger` jobs are idle after their daily fire or will not run (no
night pause while `DAY_AND_NIGHT_CAPTURE` is on), and no tagger run holds its
lock. On the night a personal photo scorer took over, the ranking uses the
prompt-pair value instead (`core/photo_preference.py`). A day
is decided once, in one transaction: species visits follow the event profiles
of `core/event_intelligence.py` and are split at the day boundary; places are
shared round by round across visits, evenly over the day when a round has more
visits than places; the result is recorded in `thinning_days`,
`thinning_visits` and `thinning_candidates`, and the day is never regrouped,
even after the limits change. Favorites, answered or manual photos, trash and
the best originals count toward both limits and stay. Removal plans each listed
photo afresh under `BEGIN IMMEDIATE` with the shared planner and a `thinned`
set: unprotected admitted birds and open cases get rule 8, due now. A photo
with any other decision leaves the list and stays. Files go first; then the
photo's observations are added to `observation_rollups`, keyed by labeling
installation ID, species, capture hour, classifier model (a missing model kept
apart from an empty ID) and the admitted and unknown-bird flags; then the rows
go, all in that transaction. Statistics read
`counted_observations_sql(conn)` in `utils/db/observations.py`: live rows with
weight 1 plus the rollup, which never holds a live row. Rollup rows are never
active, answered or missing an original. A database merge keeps, per key, the
larger of both counts, so repeating a merge never counts twice. Known gap:
merging a backup taken before a thinning run brings the thinned photos back as
live rows next to their rollup, so those observations count twice. SQLite reuses
the freed pages; the database file stops growing but shrinks only after
`VACUUM`.

`core/training_export_jobs.py` prepares exports outside HTTP requests. One worker
per output directory holds a process lock; a partial unique index permits one
active job. The worker copies SQLite under a read transaction, then catalogs
waiting photos in batches of 200. Snapshot-copy progress uses a separate small
file to avoid source WAL growth and backup restarts from progress writes.
All parts share that durable snapshot, including after cancellation or restart.
Each independent version-3 ZIP includes its job ID and part number in `snapshot`.

Parts hold at most 1,000 photos, target 1 GiB of media, and cap metadata at
20,000 source records and 32 MiB of encoded bundle metadata. A single photo may
exceed the media target, but never the 2 GiB staging budget. Media is copied in
64 KiB chunks by `core/canonical_archive.py`. Memory scales with one part's
metadata, not the station's history or total media. The Settings/Training preview
reads at most 200 photos; export history pages read 20 records without loading
their bundle JSON. Explicit selection requests still include sibling context.

Artifacts live under checked `PathManager` paths in `output/training_exports`.
Preparation reserves room for the DB snapshot and pauses before exhausting ZIP
staging (2 GiB) or the configured free-space reserve (256 MiB by default). A complete ZIP is atomically
published before its export evidence and cursor are committed together. Originals
already missing during selection are counted and skipped, without storing empty
export bundles. A selected original that disappears during preparation can appear
as an exclusion and acquires no export members. An original removed while its
part is being written makes the worker build that part again without it.
Rebuilding an export whose originals are gone ends as `expired`. Failed partial
files and unpublished ZIPs are removed. Queued/running jobs resume on startup;
cancelled/paused/failed jobs can resume the same snapshot explicitly. Concurrent
answer edits remain waiting if they differ from the exported revisions.

Downloads serve completed files with Content-Length, ETag and Range support,
without rebuilding after a disconnect. File leases block removal during active
downloads. Explicit receipt applies to one part; only received parts offer manual
local ZIP removal. Startup and new preparation remove artifacts older than seven
days and expire abandoned snapshots, preserving answers and receipt evidence.
Removed ZIPs can be rebuilt from their recorded context while originals exist;
that does not change export membership or receipt time. Legacy downloads keep
their recorded context but reject metadata larger than 32 MiB before decoding it.
Restoring database evidence without its local ZIPs marks those files unavailable;
their saved context can still prepare another download. An unfinished job whose
snapshot is absent fails without rebuilding a different snapshot under the same
job ID.
Snapshots, partial files and prepared ZIPs count as temporary exports in storage
accounting. Snapshot disk use is additional to the ZIP budget.

Explicit answer selections resolve their photos before checking waiting revisions;
snapshot queries filter photos in SQL with bounded parameter batches, preserving
complete sibling context and deterministic ordering across those batches.
Missing originals make a repeat download fail explicitly. SQLite backup includes
both tables; USB merge maps membership IDs and media locations while preserving
the original snapshot and sample IDs.

## Storage diagnostics

`core/retention_preview.py` owns one deletion-preview worker per Flask application.
Settings requests return progress promptly while the worker calculates a stable
database snapshot; subsequent reads reuse the completed result and calculation
time. Explicit refresh or changed saved photo rules trigger recalculation. Rule
changes during a run discard its obsolete result and coalesce into one new run.
Captures alone do not restart a running preview. This worker never executes deletion.

`core/storage_scan.py` owns one manually started scan per Flask application and
persists the latest report plus at most 32 measurements via PathManager. Status
requests read that bounded state; they never enumerate media or rebuild analytics.
`core/storage_accounting.py` streams known application storage roots and reports
logical file sizes separately from allocated blocks and filesystem capacity.
Missing optional scopes, access failures and live changes remain visible. Inactive
Linux automounts are detected from the kernel mount table and left unmounted.

SQLite diagnostics use a read-only transaction. Connection-local TEMP views limit
the canonical exporter to batches of 200 complete images; they never
modify source tables. Indexed selection predicates also bound history reads when
the exporter sorts metadata. The deletion-preview phase reports image progress
before protection accounting starts. Protection attribution reuses the existing
training predicate and retention decision, with overlapping reasons and a
distinct protected union.
Readiness does not release training protection. The filesystem scan is not atomic;
concurrent files/DB changes make reclaim estimates provisional. Training export receipts are recorded separately from temporary-file diagnostics.

`core/storage_pressure.py` gates image persistence using a two-second filesystem
cache and subtracts a conservative per-frame budget between checks. Recovery runs
outside capture through that same planner and executor: open/model non-bird files
and rows first, then unprotected answered/admitted originals, then bird previews
only with Delete everything. Every pass rechecks all objects and current settings
under the write lock. Favorites, photos held for training and the best originals stay protected; normal
trash deadlines still apply. Low space can shorten the normal Review grace period.
The photo switch gates early deletion too. While off, or when reclamation cannot
restore the reserve and frame headroom, new image/detection persistence pauses.
Live frames and inference continue, but these unsaved frames produce no ticker,
Telegram detection alert, MQTT event or history row. Already queued alerts and
reports about stored observations can still send. Saving resumes automatically
after free space recovers. Authenticated pages show the cached saving/cleanup status.

Classifier rejects persist neither photos nor notes. The unused `reject_audit`
table remains for schema compatibility; a transactional one-time migration clears
its former rows. `core/technical_storage.py` bounds runtime/weather samples and
disposable files independently of the photo switch. Application and aesthetic logs
rotate; vital-sign CSV files rotate separately. Human answers, export records and
admitted observations have no technical-data expiry.
