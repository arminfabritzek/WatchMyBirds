# Configuration Reference

This document describes all configuration options for WatchMyBirds.

---

## Configuration Model

WatchMyBirds uses a **two-layer configuration model**:

### Boot / Infrastructure Settings
- Loaded once at startup from environment variables (`.env` or Docker)
- Shown as **read-only** in the Settings UI
- Changes require a service restart

### Runtime Settings
- Stored in `OUTPUT_DIR/settings.yaml`
- Editable via the Settings UI and persisted without editing `.env`.
- Runtime editability controls persistence; when a value takes effect depends
  on its consumer and must be checked per setting. For example,
  `STREAM_WIDTH_OUTPUT_RESIZE` is captured by
  `web/blueprints/stream.py` at import and requires a restart.
- `config.RUNTIME_KEYS` controls generic editability. Telemetry uses a
  dedicated settings endpoint and explicit YAML loading. The generic
  `restart_required` flag currently derives from `BOOT_KEYS` and does not
  describe every restart-dependent consumer.

### Merge Order
```
defaults → environment variables → supported settings.yaml overrides
```

Runtime edits update `settings.yaml` only — the `.env` file is never mutated.
The loader accepts runtime keys and dedicated telemetry overrides, rather
than applying arbitrary YAML keys. Legacy key migrations and type coercion
run as part of loading; inspect `config._load_config` when changing precedence.

---

## Environment Variables

Set these in your `.env` file, `docker-compose.yml`, or system environment.

### Core Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `DEBUG_MODE` | `False` | Enable verbose logging and debug behavior |
| `OUTPUT_DIR` | `/output` | Base directory for images and `images.db` |
| `MODEL_BASE_PATH` | `/models` | Base directory for AI model files |

For developers only: `PTZ_TEST_BIRD_ENABLED` (default `False`, environment only, on no
page) lets a logged-in user send simulated bird boxes to the camera control, to test a
real camera without a bird. They never reach photos, database, clips or statistics. Leave
it off on a normal station.

### Camera Source Resolution

| Variable | Default | Description |
|----------|---------|-------------|
| `CAMERA_URL` | `""` | User-facing camera source URL (usually RTSP) |
| `STREAM_SOURCE_MODE` | `auto` | Source policy: `auto`, `relay`, or `direct` |
| `GO2RTC_STREAM_NAME` | `camera` | Relay stream name used for `rtsp://<host>:8554/<name>` |
| `GO2RTC_API_BASE` | `http://127.0.0.1:1984` | Go2RTC health probe endpoint |
| `GO2RTC_CONFIG_PATH` | `./go2rtc.yaml` | Writable go2rtc config file path synchronized by the app |
| `STREAM_FPS_CAPTURE` | `5.0` | Capture FPS throttle (reduces CPU load) |
| `STREAM_FPS` | `5.0` | UI MJPEG feed throttle; legacy zero values normalize to 5 FPS |
| `STREAM_WIDTH_OUTPUT_RESIZE` | `640` | Width for live stream preview in the UI |

Resolver behavior:
- `auto`: use relay when go2rtc probe succeeds; otherwise use `CAMERA_URL` directly
- `relay`: always use go2rtc relay URL
- `direct`: always use `CAMERA_URL`

Deployment-specific `GO2RTC_CONFIG_PATH` values:
- Docker Compose: `/output/go2rtc.yaml`
- RPi appliance (`app.service`): `/opt/app/data/output/go2rtc.yaml`

### Detection & Classification

| Variable | Default | Description |
|----------|---------|-------------|
| `CLASSIFIER_BACKEND` | `inat_tflite` | Species-classifier backend: `wmb_onnx` or `inat_tflite`. Runtime-editable in Settings; the next classification uses the selected backend. |
| `DETECTION_INTERVAL_SECONDS` | `2.0` | Target detection cycle period, including inference (seconds); slow inference and other cycle work can extend it. |
| `SAVE_THRESHOLD` | `0.65` | Minimum confidence to save an image. Only used when `SAVE_THRESHOLD_MODE=manual`. |
| `SAVE_THRESHOLD_MODE` | `auto` | `auto` (save = model's detection floor + 0.10) or `manual` (honour `SAVE_THRESHOLD` verbatim) |

> ℹ️ **Detection floor is model-owned (0.2.0+).** The legacy
> `CONFIDENCE_THRESHOLD_DETECTION` config key was removed. The active
> detection-confidence floor comes from each model release's
> `model_metadata.json` (Tiny: 0.15, S: 0.30). To tune it, switch to a
> different calibrated variant in the AI panel.

> ℹ️ **Save threshold modes.** In `auto` mode the save gate is
> automatically `conf_default + 0.10` — typically a good operating
> point that scales with the active model. Switch to `manual` if you
> want a tighter or looser persistence policy; a warning appears in
> the UI when the manual value sits below the detection floor (in
> which case the gate has no effect).

### Classifier Backends

- `inat_tflite` is the default. It is Google Coral's quantized iNaturalist
  Birds MobileNet-v2. It has 965 outputs: 964 bird taxa plus `background`.
  The pinned 3.5 MB model and label file are downloaded on first use into
  `MODEL_BASE_PATH/classifier/inat_bird_mobilenet_v2/`, verified with SHA-256,
  and then run locally via LiteRT on CPU. No network connection is used for
  inference.
- `wmb_onnx` is the original WatchMyBirds classifier. It retains the
  calibrated temperature and species/genus/reject decision layer shipped with
  each WMB model variant.

The object detector and its thresholds are unaffected by classifier-backend
changes.

### Location & Daylight

| Variable | Default | Description |
|----------|---------|-------------|
| `LOCATION_DATA` | `52.516, 13.377` | GPS lat/lon for EXIF metadata and geographic species weighting (`"lat, lon"`); set the actual camera location explicitly |
| `SPECIES_GEOGRAPHY_ENABLED` | `True` | Weight species candidates by local seasonal occurrence; requires an explicitly saved location or complete photo EXIF |
| `DAY_AND_NIGHT_CAPTURE` | `True` | `True` runs detection around the clock. `False` pauses detection at night, from 30 minutes after nautical dusk until 45 minutes before nautical dawn; the pause needs coordinates in `LOCATION_DATA` and stays off without them. Shown in Settings as **Night Mode Capture** |
| `DAY_AND_NIGHT_CAPTURE_LOCATION` | `Berlin` | Legacy city name; the night pause does not read it and uses `LOCATION_DATA` instead |

Geographic weighting uses the same policy for every installation and classifier
backend. Set your actual coordinates in Settings or through `LOCATION_DATA` in
the environment/settings.yaml. The built-in Berlin fallback alone does not
activate weighting. `DAY_AND_NIGHT_CAPTURE_LOCATION` does not set coordinates.
Disable weighting with `SPECIES_GEOGRAPHY_ENABLED=False` in the environment or
settings.yaml; the settings API also accepts this runtime key.

For a species-level image prediction, existing candidates are ranked by
`image_score * sqrt(max(0.001, seasonal_occurrence))`. BirdNET's occurrence score
depends on latitude, longitude and the capture date (48 seasonal bins per year).
The finite floor retains rare species. Scientific names are matched using exact
names and a bundled GBIF synonym reference. Case, spaces and underscores do not
change identity. Only unique, documented species-level matches are used; names
are never guessed from a shared epithet or common name. If any bird candidate
cannot be resolved (including ambiguous splits, unsupported subspecies and
hybrids), the entire original candidate order and scores remain unchanged.
Background/non-bird classes do not require a geographic species match.
No species is added, and no personal correction history,
habitat rule or blacklist is used. Genus, review-only and rejected classifier
decisions retain their existing behavior.

The selected species becomes the downstream prediction. Its confidence remains
that species's original image probability; the geographic ranking score is not
a calibrated confidence. A changed selection can therefore fall below existing
confidence thresholds and require review. Original image candidates, scores and
their order are retained in `detections.geography_json` with model provenance,
the synonym-reference hash, name matches and whether weighting was applied;
`raw_species_name` retains the original top choice. Human answers remain
authoritative. Existing detections are not rewritten automatically.

Live capture uses the capture time and configured camera location.
Existing detections retain their stored predictions and geographic evidence.

The first eligible prediction downloads the fixed BirdNET Geomodel v3.0.4 FP16
model and labels (about 8.6 MB total) into
`MODEL_BASE_PATH/species_geography/`. Downloads are atomic and SHA256-checked.
Inference runs locally on one CPU thread with cached occurrence scores; no GPU,
extra Python package or new nightly job is needed. Failed downloads, invalid
context or model errors retain the image prediction and retry later. Coordinates
and images are never sent to the model host; the public download uses GitHub.
The bundled synonym reference also works offline, without a runtime taxonomy
service. It covers documented synonyms rather than every possible scientific
name; unresolved candidates use the unchanged-image fallback described above.
The model is licensed under Apache-2.0; see the
[BirdNET Geomodel repository](https://github.com/birdnet-team/geomodel) and its
[model license](https://github.com/birdnet-team/geomodel/blob/main/LICENSE-MODELS.md).

### Notifications

| Variable | Default | Description |
|----------|---------|-------------|
| `TELEGRAM_ENABLED` | `False` | Enable Telegram notifications |
| `TELEGRAM_COOLDOWN` | `5` | Cooldown (seconds) between alerts |
| `TELEGRAM_BOT_TOKEN` | — | Bot token (environment default or persisted runtime setting; treat settings.yaml as sensitive) |
| `TELEGRAM_CHAT_ID` | — | Chat ID for notifications |

### MQTT detection events

MQTT is off by default and independent of Telegram. Configure it in
**Settings → Notifications**. These are runtime settings in
`OUTPUT_DIR/settings.yaml`; environment variables with the same names can
provide boot defaults. The Settings UI never echoes the saved MQTT password.

| Key | Default | Description |
|-----|---------|-------------|
| `MQTT_ENABLED` | `False` | Publish alert-eligible, classified bird detections |
| `MQTT_HOST` | empty | Broker hostname or IP, as seen by WatchMyBirds |
| `MQTT_PORT` | `1883` | Broker TCP port (often `8883` with TLS) |
| `MQTT_USERNAME` | empty | Optional broker username |
| `MQTT_PASSWORD` | empty | Optional broker password; blank UI field keeps saved value, checkbox clears it |
| `MQTT_TLS` | `False` | TLS with system certificate validation |
| `MQTT_TOPIC_PREFIX` | `watchmybirds` | Topic path prefix; no MQTT wildcards |
| `MQTT_IMAGE_BASE_URL` | empty | HTTP(S) base URL that Node-RED can reach, e.g. `http://192.168.1.20:8050` |

Enabling MQTT requires a broker host and image base URL. If WatchMyBirds is
behind a reverse proxy with a path prefix, include that path in the base URL.
The image route itself is public; grant network access only to clients that
should fetch bird images. Check an actual event URL from the consumer's
network. `localhost` or a Docker-only hostname usually points to the wrong
machine there.

Each successfully saved, catalog-known bird detection publishes one JSON
event on `<MQTT_TOPIC_PREFIX>/detection` only if it passes the same visibility
policy as the Gallery (including the normal gallery score threshold).
Review-only detections, such as `species_review` or `uncertain`, do not publish.
Example (illustrative):

```json
{
  "event": "bird_detection",
  "event_type": "bird_detection",
  "detection_id": 1234,
  "species": "Great Tit",
  "scientific_name": "Parus major",
  "confidence": 0.94,
  "timestamp": "2026-09-19T09:42:03+00:00",
  "image_url": "http://192.168.1.20:8050/uploads/derivatives/thumbs/2026-09-19/20260919_114203_000000_crop_0.webp"
}
```

`confidence` is the combined detection/classification score stored with the
detection. `timestamp` is capture time converted to UTC. `detection_id`
identifies the local database row; consumers can pair it with a unique topic
prefix per station to discard possible QoS 1 duplicates. A `station` field is
included only when `STATION_NAME` is configured. No image bytes are sent over
MQTT. The URL points to a regenerable bird crop.

Events use QoS 1 and are not retained. They are best-effort: broker outages,
a full queue, or process shutdown can lose an event; QoS 1 may duplicate one.
The app does not replay historical detections. Broker networking runs off the
detection thread with reconnect delays. V1 has no Last Will/online-status
topic or Home Assistant discovery. Home Assistant can use an MQTT trigger or
a manually configured MQTT Event entity (`event_type`); Node-RED can subscribe
to the topic directly.

Subscribe from the consumer machine with Mosquitto clients:

```sh
mosquitto_sub -h BROKER_HOST -p 1883 -t 'watchmybirds/detection' -v
```

Supply `-u USER -P PASSWORD` and TLS options if required. After an eligible
bird detection, open the received `image_url` from the Node-RED host (for
example, `curl -I URL`). HTTP 200 confirms that the consumer can fetch it.

The MQTT transport accepts generic topic/payload messages; only the outbound
bird producer is wired in V1. Future MQTT sensor input can add a subscriber
and domain mapping without changing Telegram or the detection event format.
Sensor storage, Home Assistant discovery, PTZ control, and internal messaging
are outside this release.

### Security

| Variable | Default | Description |
|----------|---------|-------------|
| `EDIT_PASSWORD` | `watchmybirds` | Password for protected UI actions; Raspberry Pi appliances force an initial replacement during setup |
| `FLASK_SECRET_KEY` | (auto-generated) | Session signing key |

> Raspberry Pi appliance images keep public pages open, but protected pages stay locked until an admin password is chosen during setup.

### Homepage quiz

Runtime settings under **Settings → General**, stored in `settings.yaml`; there
are no environment variables for them. Changes apply on the next page load.

| Key | Default | Description |
|-----|---------|-------------|
| `REVIEW_QUIZ_LOGGED_IN` | `true` | Shows the Review quiz on the homepage when logged in. Off hides the card and its routes answer 404. |
| `REVIEW_QUIZ_LOGGED_OUT` | `false` | Shows the quiz to visitors who are not logged in. They see open Review photos, which the gallery does not show them, cropped from the original, and a visitor's session may load only the photos it was asked about. Their answers are stored apart from yours, marked as visitor answers, and change nothing until you answer the photo in Review; **Review → Visitor answers** shows each next to its photo to accept as your own answer, one at a time, or to discard. Ignored while a Raspberry Pi still waits for its first password. |

### Performance

| Variable | Default | Description |
|----------|---------|-------------|
| `CPU_LIMIT` | `0` | CPU affinity cap (`0` disables affinity; `1+` pins to first N available CPUs) |
| `OD_NUM_THREADS` | `2` | ONNX detector inference threads; `0` selects the runtime default. Requires restart. |
| `CLS_NUM_THREADS` | `1` | Species-classifier inference threads for either backend; `0` selects the runtime default. Requires restart. |

The thread budgets are independent of each other and `CPU_LIMIT`. The default
CPU pipeline uses two OD threads, one CLS thread and a two-second target
cycle, with capture and preview at 5 FPS. This is a starting point for shared
NAS/Docker hosts and Raspberry Pi installations. `CPU_LIMIT=0` leaves CPU
placement to the operating system and Docker. A positive value restricts the CPUs available
to the entire application, including both models; it is not a CPU usage quota.
Positive ONNX thread limits set intra-op parallelism and keep inter-op
parallelism at one. Thread budgets do not change persistence limits.

Existing environment variables and saved runtime settings continue to override
defaults. A saved two-second interval therefore stays at two seconds after an
upgrade. A slower CPU may take longer than the target interval; the detection
loop uses fresh frames rather than queuing every captured frame. Docker CPU
quotas/cpusets remain the host administrator's controls for limiting total CPU
use; thread budgets alone do not reserve cores or guarantee a usage ceiling.

For a Raspberry Pi 5 dedicated to tracking, an optional faster profile is
`OD_NUM_THREADS=4`, `CLS_NUM_THREADS=2` and `DETECTION_INTERVAL_SECONDS=1.0`.
Measure video decoding, saving and classification load on the actual station
before choosing it for shared hardware.

### Photo deletion

| Key | Default | Description |
|-----|---------|-------------|
| `AUTOMATIC_DELETION_ENABLED` | On for new databases; off for existing databases | One runtime switch for all photo deadlines, including expired trash and manual cleanup requests. Nightly photo thinning has its own switch, `THINNING_ENABLED`. |
| `OLD_BIRD_PHOTOS` | `keep_previews` | Keep bird previews and thumbnails, or `delete_all` to expire them too. |
| `ORIGINAL_PHOTO_DAYS` | `30` | Days a bird original is kept, 7–3650; a stored value above the range is held at 3650. Previews with `delete_all` expire after 180 days or this number, whichever is larger. |
| `KEEP_ANSWERED_PHOTOS_FOR_TRAINING` | On for existing databases; off for new databases | On holds answered photos until their export is confirmed. Off lets them expire like other bird photos; answers and rows stay, previews follow `OLD_BIRD_PHOTOS`. A database merge from a backup turns it on again so restored answers are not deleted. Only a clear on or off is accepted; an unclear stored value keeps photos. |
| `MIN_FREE_SPACE_GB` | `0.25` | Free space to keep, 0.25–1000 GiB. Below it, unprotected photos are removed early and saving pauses if that is not enough. Settings accepts increases only when current free space covers the new reserve plus capture headroom; keeping or lowering a stored value is always accepted. A value written by hand into settings.yaml is not checked. Export preparation respects the same reserve. |
| `THINNING_ENABLED` | On for new databases; off for existing databases | Nightly thinning of camera photos, separate from `AUTOMATIC_DELETION_ENABLED`. Every off-to-on change stamps `THINNING_ENABLED_AT`; only photos captured after the latest stamp are thinned. Without a stamp nothing is thinned, so setting it on in settings.yaml or the environment alone has no effect. |
| `THINNING_PER_VISIT` | `10` | Photos one species visit keeps, 1–1000. A stored value above the range is held at 1000. A visit uses the species event profile in `core/event_intelligence.py` (it ends after a 10–30 minute pause or 20–60 minutes, depending on the species), the same grouping as gallery events. |
| `THINNING_PER_DAY` | `100` | Photos one species keeps per capture day, 1–100000; Settings requires at least `THINNING_PER_VISIT`. A species keeps at most `THINNING_PER_VISIT` × its visits that day, so this cap only matters on days with many visits. A stored value above the range is held at 100000. |
| `BEST_ORIGINALS_PER_SPECIES` | `50` | Photos per species that keep their original and previews regardless of age, 0–1000; `0` turns the rule off. A stored value above the range is held at 1000. |

Photo thinning decides each complete capture day once, after that night's
sharpness and aesthetic-tagger jobs and the tagger's own daily run at
`AESTHETIC_TAG_TIME`. Jobs that cannot run that night, such as the
night-paused scoring jobs while `DAY_AND_NIGHT_CAPTURE` is on, are not awaited;
photos are then ranked with the scores they already have. A visit is one species with no pause
longer than its event profile (10 to 30 minutes) and no longer than its maximum
duration; visits end at midnight. Each visit keeps up to `THINNING_PER_VISIT`
photos and each species up to `THINNING_PER_DAY` photos that day. Places go
round by round: every visit gets its best photo before any visit gets a second
one; if a round has more visits than places left, visits are picked evenly over
the day. Photos are ranked like species covers with crop sharpness after the
aesthetic score; photos without an aesthetic score still compete by sharpness.
Favorites, answered or manually drawn photos, trash and the best originals of
each species count toward both limits and are never thinned. Only birds whose
species the station confirmed automatically take part: a photo with an
uncertain or unknown bird stays until it is answered in Review. The remaining
photos are deleted with their files and records; their observations are kept
as hourly counts, so the station report, species counts and hourly activity
are unchanged. Changing the limits affects days decided afterwards only.
Turning thinning off stops removal at once. Photos already listed then stay:
switching on again stamps anew, and earlier captures are never thinned.

The database's existence is checked before schema initialization. Startup saves
these defaults once; old retention keys in YAML are ignored.
`KEEP_ANSWERED_PHOTOS_FOR_TRAINING` is saved the same way, once, unless
settings.yaml already holds a value. A new database also saves
`THINNING_ENABLED` on with `THINNING_ENABLED_AT` set to that moment, once,
unless settings.yaml already holds the switch; an existing database keeps it as
it is, so an update never starts deleting photos its owner did not choose to
lose. On every off-to-on
transition, the app writes `AUTOMATIC_DELETION_ENABLED_AT` alongside the switch.
This timestamp is internal, not an editable runtime key. Saving an already-on
switch preserves its date. Open cases and model non-birds expire no earlier than
14 days after the latest activation, even when their capture is much older.

`core/deletion_plan.py` supplies both the preview and the deletion job. Its ordered
rules cover trash, favorites, pending training, the best originals of each
species, answers, admitted birds and other
photos. Trash expires 30 days after moving it; favorites, pending training and
the best originals stay. Answer rows and admitted bird rows stay after their files expire.
A bird that waits in Review only because of a false-alarm area on the camera map
is treated like an admitted bird, at every pressure stage. The
constants in `DeletionSettings` are 30 days for bird originals, 180 days for bird
previews with `delete_all`, 14 days for other photos, and a 256 MiB reserve;
the settings above replace the original period and the reserve. With training
retention on, an answered photo starts its period at the export receipt; with it
off, at capture, like an admitted bird. The best originals are ranked per
cleanup run, pressure stage or storage measurement with the species-cover order
(`utils/cover_selection.py`), one place per photo, among birds with a species
whose original file is on disk. Cleanup refreshes the ranking after database
changes and checks it under the write lock before deleting each candidate.
Refreshes use the previous pass duration to estimate a budget of a fifth of
the elapsed run time, with a minimum allowance of 2 seconds. A pass previously
taking over 2 seconds is not repeated under the write lock; changing the number
of originals to keep forces a fresh ranking. When a refresh is deferred, any
new human answer or manual revision pauses deletion until a fresh ranking is
available. This also protects untouched photos promoted by another photo's
correction. A later run ranks afresh and resumes cleanup. Other changes during
such a run, for example a trashed top photo, take effect with the next ranking.
These are age ceilings, not guaranteed availability: low free space triggers
earlier removal through the same planner, in the order open/model non-bird files
and rows, answered/admitted originals, then previews only with `delete_all`.
Favorites, pending training files and the best originals stay protected. The
normal activation grace
can be shortened by low free space. Off prevents every deadline-based photo
deletion; nightly photo thinning follows its own switch.

Reserve increases leave four frame budgets free above the new reserve.
Validation uses at least a 4096 × 2160 RGB frame, and larger current camera
resolutions or observed capture budgets when available. If free space cannot
be measured, increases are rejected. Subsequent captures and other disk writes
can still consume this headroom.

Saving requires the reserve plus twice the estimated frame budget (three times
raw frame bytes plus 1 MiB). Free space is checked at most once per two seconds,
and each admitted frame subtracts its budget from the cache. Recovery runs outside
capture, targets four frame budgets above the reserve, and retries at most once a
minute. Saving waits for an active recovery pass to finish, so incomplete new photos
cannot be mistaken for objectless photos by early deletion. Insufficient space
pauses new photo and detection persistence; live view and inference continue. Unsaved frames produce
no ticker, Telegram detection alert or MQTT event. Pending alerts and reports about
existing observations can still send. Saving resumes when space is available.
Authenticated pages show the saving stop and early-cleanup status without scanning.

The age choices were sized from measured snapshot media for a nominal 16 GiB card
at 130 captures/day (about 12 GiB for 30 days of originals and 180 days of previews),
then exercised under pressure on a bounded 512 MiB APFS image. Keep previews can
eventually exhaust a card; saving then pauses without deleting retained bird
previews. Very busy stations retain observation rows permanently; database growth
still needs capacity planning. These local measurements do not establish physical
SD-card throughput or endurance.
The default of 50 best originals per species is an assumption, not a
measurement: at a feeder about ten species reach the limit while rare visitors
stay far below it, roughly 600 originals or 1 GiB at 1.5 MB each. Forty species
at the limit would be 2,000 originals, about 3 GiB.
The reserve covers 17.6 MB of technical samples at their row caps, 51 MiB of
diagnostic file caps, two measured 32.6 MiB frame budgets and a normal 4 MiB WAL
allowance. Adding 50% margin and rounding to the next power of two gives 256 MiB.

Technical storage limits apply even with automatic photo deletion off:

- Runtime samples: 90 days and at most 129,600 rows; weather: 90 days and 4,320 rows.
  Enforced at startup and by each writer. Freed SQLite pages are reused; no VACUUM.
- App and aesthetic logs: 5 MiB per file, three rotated backups each.
  Vital-sign CSV: 5 MiB plus one backup; FD dumps: 1 MiB.
- Disposable restore uploads, temporary database snapshots, report images and
  atomic-write remnants: 48 hours; stale log and visual-PTZ debug files: 14 days;
  visit pictures and drive logs of the camera map: 14 days.
  The effort monitor checks files at startup/first sample and hourly thereafter.
  Media, retained backup snapshots, recovery checkpoints and settings are excluded.

The daily job uses bounded photo batches and rechecks a photo under a write
transaction before removing files, then rows. It requires the completed human
answer migration. Missing retained previews are regenerated before an original
is removed. Settings and Storage usage show upcoming counts and bytes for the
next 14 days and the last cleanup result. Storage measurements are dated
snapshots and should be refreshed after settings or data change.

### Visit clips

| Key | Default | Description |
|-----|---------|-------------|
| `VISIT_CLIPS_ENABLED` | `False` | Save a short video without sound when a bird arrives. Off on new and on existing stations. Runtime setting: **Settings → Storage Retention → Visit clips**. |

While the switch is off, no recorder process, thread or buffer exists.

Requirements; without them nothing is recorded and Settings names the reason:

- The station reads its camera through go2rtc. A second connection to the camera
  is never opened.
- The detection model has a `person` class.
- The camera sends a key frame at least every 20 seconds, as H.264 or H.265.

The limits are constants, not settings (`core/visit_clips.py`,
`detectors/clip_coordinator.py`):

| Limit | Value | Reason |
|-------|-------|--------|
| Length | 5 s before to 10 s after the first detection, plus the lead to the previous key frame | Shows the arrival |
| New clip for a bird that stays | after 5 minutes | Otherwise a busy feeder gets one clip a day |
| Clips per day | 20, the best clip of each species first | Keeps the day varied and the total bounded |
| Age | 30 days | About 5 GB at 4 Mbit/s |
| Clips of the current day | 100 until the nightly choice | Bounds a very busy day |
| Free space | photo reserve (`MIN_FREE_SPACE_GB`) + 1 GB | Clips never take space photos need; they are deleted before any photo, also while `AUTOMATIC_DELETION_ENABLED` is off |

Clips linked to a photo with a star stay and do not count toward the 20. Clips
are not part of the USB backup.

---

## Important Notes

Image import is no longer available. Existing imported photos remain in the
archive. Legacy `INGEST_DIR` values, `/ingest` Docker mounts, and removed Inbox
settings are ignored; existing Docker configurations need no changes.

### Threshold Interaction

```
┌─────────────────────────────┐
│  Raw Frame                  │
└─────────────┬───────────────┘
              ▼
┌─────────────────────────────┐
│  Detector                   │
│  (model-owned floor from    │
│   model_metadata.json:      │
│   Tiny 0.15 · S 0.30)       │
└─────────────┬───────────────┘
              ▼
┌─────────────────────────────┐
│  Save Decision              │
│  (SAVE_THRESHOLD decides    │
│   if image is persisted;    │
│   auto mode = floor + 0.10) │
└─────────────────────────────┘
```

---

## Camera map

How to make and use the map: [camera map guide](CAMERA_MAP.md). The settings are
[how birds are followed](#follow-birds-with-the-camera-map) and, on the map itself,
[Home](#home); the camera page (`/camera-map`) appears when a map was made, for logged-in users only.
If the `image-guided-ptz` package is missing, WatchMyBirds runs without the map.

Everything lies in `OUTPUT_DIR/ptz_map/<camera key>/`. The key is a random
`ptz_map_key` in `cameras.yaml`, so deleting another camera does not mix maps up.

| Path | Content | In a backup |
|------|---------|-------------|
| `setup/` | The map in use with its places | Yes, unless switched off |
| `setup/visits/` | Pictures of visits to places. Deleted after 14 days; when space runs short they go before any clip or bird photo | No |
| `setup_replaced_<time>/` | The map used before; only the latest one is kept | No |
| `building/` | An unfinished setup and its log, up to 500 MB. If the storage runs full, the setup pauses and keeps what it measured | No |
| `patrol.json` | Whether the patrol is on, so that a restored station does not start to move its camera | No |
| `waiting_place.json` | The chosen Home, for the same reason. It belongs to one map; with another one nothing is chosen | No |
| `home_presets/` | Pictures of the views stored in those presets, to recognize them | No |
| `home_preset.json` | Which camera preset leads to Home, and which ones are in use or do not work. Without it they are tested again | No |

Hours of places are in the time zone of the station.

**Use a map made elsewhere** with the `image-guided-ptz` package:

1. Copy the setup folder (it holds `map/`, `views/`, `calibration.yaml` and
   `home.json`; `places.json`, `places/` and `rig.json` are optional) to
   `OUTPUT_DIR/ptz_map/inbox/<any name>/`.
2. In daylight, with the camera zoomed out, open **Settings → Camera** and
   choose **Use this map**. The current view must be found on the map;
   otherwise nothing is changed.

After a restore on a station whose camera has another key, the map is offered
there as well.

### Home

**Home** on the map card: the wide view of the map, a saved place, or **Use the current
view**, which saves that view as the place "Waiting place" and replaces an older one of
that name. Choosing moves nothing. From then on every way home ends there: after a
bird, a patrol round, the arrows, at the start of the app, and with both home buttons,
on the map and beside the arrows. This also holds while **Follow with the camera map**
is off; the overview preset is then used only if the way by the map fails. As long as
nothing is chosen, the button beside the arrows drives to the overview preset and
**Home** on the map to the wide view.

**The camera's own preset is the fast way home.** WatchMyBirds stores it by itself:

- **Only on cameras that list all their preset slots**, used or not (every number up to 32,
  or up to the highest one the camera declares). All others drive by the map: their list
  may miss a preset of yours, and we have no such camera to test on. A slower way home is
  harmless, a lost preset is not.
- On a way home that begins away from Home, at a view the map recognizes, one number is
  looked at, from the highest downwards. From a close-up the camera zooms out first.
  Numbers above 32 are never asked: on many cameras they are functions such as patrol,
  scan, menu or restart. That a preset moves nothing is no proof that it is free: some
  cameras ignore or refuse every preset for a while. So it is asked at two views, and
  before and after each the camera must drive to another preset and stay there, for
  example to your overview preset. Then it is asked once more at Home. A way home with
  such a search takes about two minutes, sometimes a little more, and the camera moves to
  and fro. That happens again if a number is in use or does not store, or if the proof
  breaks off.
- **Your presets are not overwritten, within these limits** that no app can see through:
  a camera that ignores exactly one of your presets while all others work, one that
  changes between obeying and ignoring exactly in time with the questions, a picture that
  hangs for seconds at every one of them, and a preset you store under that very number
  in the moment between the last question at Home and the storing.
- **Whenever anything is in doubt, nothing is stored** and the camera drives by the map.
  That is also so for good on a camera without a preset that is known to work: store one
  yourself and choose it as the overview preset.
- The preset is named "WatchMyBirds Home" if the camera keeps names. Another Home gets
  another preset, up to four in all; a former Home you choose again still has its own.
  A new Home beyond that, or when no number is free, drives by the map, and the map card
  says so. The old presets are not stored over, for one may be yours by now. The card names
  only those that still showed the stored view when the camera last went there. Look at
  one in the camera before you delete it. A deleted number is used again after the same
  proof: each way home first looks at another old preset, and after all of them the pause
  below begins. So it is usually found within four ways home, or, during a pause, within
  four after its end. That can take about a day. Do not delete all four unless an overview
  preset is set: a number is only used after another preset has moved the camera. With
  none left, Home stays on the map.
- After every drive the picture must show Home. Larger errors are corrected with short
  moves. If the camera refuses, does not move or ends elsewhere, it drives by the map. A
  preset that worked and now shows another view is yours by now, and so may one be that
  does not end at Home three times: it is left alone, and another one is used.
- Gear slack can make the camera end beside Home, mostly in a close-up and from one side
  only. If the error is no larger than the slack measured for the map, the camera turns a
  little beyond Home and drives to the preset once more. If that does not help either, it
  drives by the map. The preset is kept, but three such misses begin the pause below, even
  with good drives from the other side in between.
- After three failures in a row, or eight tested presets without success, the camera
  uses only the map for an hour, then twice as long each time, until it is about a day. Each
  Home finds this out for itself, so another one with a good preset keeps using it. Only if
  the camera does not even move to a preset that should move it, the pause holds for all
  Homes. If it refuses the tested number itself, no other preset is asked, so that failure
  counts for the one Home.
- Without a camera map, a Stop within 15 seconds after a preset chosen by hand changes the
  zoom a little: some cameras end a preset drive only that way.

If the place is not found, the camera goes back to the wide view and tries again on the
next way home. If the place is deleted or must not be visited, nothing is chosen any
more. After a patrol round that ended in the dark the camera stays at the wide view.
In the dark no view is found and no preset is used: a return that is due then, for example after the last
bird of the evening or a restart at night, waits for light, and the overview preset
is not used. This also holds for **Return Overview**. A Stop or a move of yours ends
the waiting; so does switching Auto PTZ off or deleting the
place, and the camera then stays where it is. Only the return after a start of the
app is taken with Auto PTZ off as well. If the way fails although there is light, the
overview preset is used, usually at once; a return that has waited for light is tried
once more first, about 10 minutes later.

A bright picture without any colour also counts as night, if the saved picture of the
place has clear colour and the present one is not found on the map: the camera sees
by infrared light. If it is found, the camera goes to its place as by day, but after
two failed tries it rests until the morning. This ends after 24 hours at the latest,
in case the camera was set to black and white. It does not work for a black-and-white
camera, a place with hardly any colour, or an infrared picture with a tint; there the
overview preset may still be used at night.

With a zoomed Home, switch on **Follow with the camera map**. The usual
following sizes its moves for the widest view: from a close-up they are too long, and
the bird leaves the picture.

### Follow birds with the camera map

**Follow with the camera map** in the Auto PTZ settings of the camera
(`follow_with_map` in the camera's `ptz` section of `cameras.yaml`, default
`false`) lets the package follow birds. It is experimental. It needs a map in use and package 0.3.0;
otherwise, and while it is too dark, birds are followed the usual way. Zoom
target, both deadbands and the lost timeout apply to it; a lost timeout below
8.2 seconds counts as 8.2, because the camera delivers no usable picture while it
moves and would otherwise give the bird up during its own moves. Cooldown, zoom
speed and the near-focus zoom budget do not. A station that needs the near-focus
budget should leave the switch off.

With a package newer than 0.4.0 the camera is left alone while the bird is roughly in the
middle: within a fifth of the picture's width and height from the centre. The deadband
then only says how near to the centre a correction goes once one is needed; a deadband
above 0.2 widens the zone as well. The camera zooms in as soon as the whole bird stays in
the picture, also when it is not centred yet. If the bird is not seen for a while after
that, the camera zooms out once and looks again before it goes home. A computer that
analyses only one picture every two seconds does this about once per bird without need.

With several birds in the picture the camera stays with the box nearest to the last one,
not with the best score. It cannot tell birds apart: if the followed one leaves and
another sits near, it goes on with that one.

**While the switch is on, the camera returns to Home on the map (without a choice: the
wide view), not to the overview preset**: from there a bird is followed at once. This holds for every return:
after a bird, after Stop, the arrows, a guided test or a preset chosen by hand (also
the overview preset itself), with **Return Overview**, and at the start of the app. A
camera that is at home already does not move. If its position is not known yet, it
waits up to 30 seconds for that. The overview preset is used once if there is no map,
if the package cannot follow, or if the way home fails, for example in the dark.
Without a preset the camera then stays where it is. Choosing another overview preset
in the settings, the overview picture and the guided test still drive to the preset.

After five minutes with the same bird the camera goes home and ignores that spot
for ten minutes: nobody can tell a branch taken for a bird from a bird that stays.
**Everything within about 5 degrees of it is ignored, other birds included**, and
so is a real bird that sits there longer. Birds elsewhere are followed, and the
patrol goes on. The pause doubles each time the five minutes are used up again, up to
an hour. It ends early once the resting camera, at home or at a place of the patrol,
has seen the spot empty for a minute. After an hour without trouble the spot starts
with ten minutes again.

Something that looks like a bird only from afar vanishes as soon as the camera turns
or zooms in. Such runs add up, with the way home, to one budget of five minutes per
spot; very short visits do as well, and so does a real bird that the detector no
longer finds once the camera has zoomed in. A bird that stayed in view and then left
costs nothing. Visits long enough for the camera to settle, with clear gaps between
them, are therefore mostly followed; at a feeder with many short visits, or with birds
that follow each other within seconds, the camera skips part of them. A false alarm
that is found only now and then (in a third of the pictures or less, or for a few
minutes with gaps) still looks like birds that come and go and keeps the camera busy;
raise the detection threshold in that case.

All this holds only with the switch on. The usual way follows a branch without end.

Compared with the usual way, the camera moves much less and rarely loses a bird that
stays. It starts a few seconds later, misses most short visits, and loses a bird that
flies on: it then goes home and starts anew from there. Finding the position in a
picture can take a small computer seconds.

While a map setup runs, no bird is followed. While one is unfinished, birds are not
followed either as long as this switch is on, neither with the map nor the usual way:
the camera should stay where the setup goes on. This also holds for a station that has
no map yet. Finish or discard the setup; if the camera was away from home, it goes
back there then.

---

## Tested Cameras

| Hardware | Protocol | Notes |
|----------|----------|-------|
| Low-cost PTZ camera | RTSP | Tested with various brands |
| Raspberry Pi Camera | HTTP | Via MotionEye OS |
| USB Webcam | Direct | Device index (0, 1, ...) |

---

## Example .env File

```bash
# Core
OUTPUT_DIR=/data/watchmybirds/output
MODEL_BASE_PATH=/data/watchmybirds/models

# Camera
CAMERA_URL=rtsp://viewer:example-password@198.51.100.10:554/stream1
STREAM_SOURCE_MODE=auto
GO2RTC_API_BASE=http://go2rtc:1984
GO2RTC_CONFIG_PATH=/output/go2rtc.yaml
STREAM_FPS_CAPTURE=5.0

# Detection
# Species classifier: wmb_onnx or inat_tflite
CLASSIFIER_BACKEND=inat_tflite

# Detection floor is model-owned — nothing to set here. To tune it,
# switch model variants in the AI panel at /settings.
SAVE_THRESHOLD_MODE=auto   # or "manual"
SAVE_THRESHOLD=0.65        # only applied when SAVE_THRESHOLD_MODE=manual
DETECTION_INTERVAL_SECONDS=2.0
OD_NUM_THREADS=2
CLS_NUM_THREADS=1
CPU_LIMIT=0

# Security
EDIT_PASSWORD=your-secure-password

# Notifications (optional)
TELEGRAM_ENABLED=False
TELEGRAM_BOT_TOKEN=123456:ABC-DEF...
TELEGRAM_CHAT_ID=987654321
```

Set `TELEGRAM_ENABLED=True` only after `TELEGRAM_BOT_TOKEN` and
`TELEGRAM_CHAT_ID` are configured.

---

## Backup & Migration

The Backup feature creates streaming `.tar.gz` archives for data migration.

### Backup Contents

| Component | Default | Description |
|-----------|---------|-------------|
| Database (`images.db`) | ✅ Included | All detections, classifications, metadata |
| Originals | ✅ Included | Original JPEG images with EXIF |
| Derivatives | ❌ Excluded | Thumbnails and optimized versions (can be regenerated) |
| Settings | ✅ Included | `settings.yaml` configuration |
| Camera map | ✅ Included | Setup folders of the camera map with its places, shown only when one exists; without visit pictures and work files. WatchMyBirds 0.5.20 and older reject an archive that contains one, so switch "Camera Map" off if you may go back to such a version. The folder of a deleted camera is not included |

### Backup Policy

- **Detection must be stopped** before creating a backup
- Archives are streamed directly (no local storage on the appliance)
- Filename format: `watchmybirds_backup_YYYYMMDD_HHMMSS.tar.gz`

### Guided USB Recovery (Raspberry Pi)

Raspberry Pi images install `wmb-recovery.service`, which serves a temporary
token-protected progress and failure page on TCP port `8051` while the main app
on port `8050` is stopped. The web app can only submit a discovered snapshot
identifier; the root runner fixes the destination to `/opt/app/data/output` and
revalidates containment, completeness, checksums, schema, media, and space.
`app.service` runs the journal reconciliation gate as a synchronous
`ExecStartPre`, serialized with publication and rollback. The independent
runner reports reconciliation failures through its status page, so the app
cannot open an unresolved database while recovery diagnostics remain reachable.
The app sandbox can write only the runner's fixed incoming-request directory,
not job status or runner code.

Recovery restores runtime settings from the snapshot except destination-owned
access and identity values: `EDIT_PASSWORD`, camera/go2rtc connection keys,
Telegram credentials, and `telemetry_installation_id`. Operating-system network
configuration and application binaries are outside `OUTPUT_DIR` and are never
restored. If a destination-owned value does not exist locally, the corresponding
source value is omitted rather than imported. `cameras.yaml` and `go2rtc.yaml`
are likewise preserved from the destination or left unset on a fresh device.

---

## See Also

- [Architecture](ARCHITECTURE.md) — System design overview
- [Invariants](INVARIANTS.md) — Core rules
- [Security Policy](../SECURITY.md) — Hardening measures

## Telemetry consent

`telemetry_enabled` remains false by default. `telemetry_consent_version` is 0
(no recorded choice), 1 (basic reports), or 2 (usage/diagnostics explicitly accepted).
Only literal true plus integer version 2 enables diagnostic instrumentation.
`telemetry_consent_at` records the latest choice locally. Old enabled settings without
a consent version continue basic reports only. Settings and initial password setup
explain both choices; declining never restricts functionality.
`telemetry_endpoint` accepts HTTPS or HTTP loopback for local testing; redirects are
refused. `telemetry_metrics.json` holds a bounded retry queue beside settings.yaml.
See [Privacy](PRIVACY.md) for fields, cadence, expiry and backup considerations.
