# Changelog

## Unreleased

## 0.5.21 - 2027-01-02

New for cameras that turn (PTZ): a [camera map](https://github.com/arminfabritzek/WatchMyBirds/blob/main/docs/CAMERA_MAP.md).
It is experimental and not tested on a Raspberry Pi.

### Added

- **Camera map.** Tap a wide picture and the camera turns there.
- **Places and patrol.** Save places, open them from Live, or let the camera visit
  them by itself. You choose its Home.
- **Birds on the map.** See where birds are most often, and mark spots with many
  false alarms.
- **Follow birds with the map (off).** Steadier, but misses short visits.
- **Visit clips (off).** Short videos of arriving birds. Not in the USB backup.

### Changed

- **Photos with a person are no longer saved**, if your detection model recognizes
  people.
- **Backups include the camera map.** WatchMyBirds 0.5.20 and older refuse such a
  backup: switch off "Camera Map" if you may go back.
- **Your newest camera action wins**, and a lost **Stop** is repeated.
- **Larger live picture.**

### Fixed

- **Less memory and disk space** used after busy hours.
- **Less private data in new log files.**
- **Changing the video source** no longer stops detection in rare cases.

## 0.5.20 - 2026-12-28

### Fixed

- **Large photo no longer stays tiny.** Since 0.5.18, a photo that was still
  loading when its large view opened could stay about 40 x 20 pixels small,
  mostly on slow connections. The view now keeps a stable area with a spinner
  and shows the photo at full size, also after the window changes its size.
- **Thumbnails no longer wait for other open pages.** Every open page keeps a
  live connection for the status bar. A few open tabs, or a few pages opened in
  quick succession, used up all connections, and thumbnails then waited 20
  seconds or more, or never appeared. Live connections now have their own
  capacity, end when a page is closed, and pause in background tabs.
- **Failed photos are tried again.** A photo that fails to load is requested
  up to three more times. If that fails too, a clear placeholder appears
  instead of a broken image or an endless spinner. It fits the light and the
  dark design, and screen readers say that the photo of this bird is missing.
- **Fallback video comes back.** When the live view falls back to simple video,
  two pages can show it at once. While the camera delivered no picture, a closed
  page kept its place for up to 30 minutes, so other pages got no video. A place
  is now free again about a second after its page closes.
- **No birds in full image works again after a loading error in Safari.** When
  the full photo failed to load once, asking again for the same photo did nothing.

### Security

- Updated libraries for network access (urllib3) and for reading settings files
  (PyYAML) close several known security gaps.

## 0.5.19 - 2026-12-23

### Changed

- **Hand-drawn boxes start unchecked.** A box you draw with **Add missing
  bird** is often quick, just to record the bird, so it no longer counts as a
  checked box. The bird and its species count at once; the box trains the
  detector only after you check it (its check button, **Box fits** or **Box is
  wrong**) or adjust and save it. Boxes drawn before this update start
  unchecked too, and their photos stay out of box training until you check
  them.

### Fixed

- **Camera stream no longer stops every five minutes.** With an RTSP camera,
  FFmpeg stopped delivering pictures about five minutes after each start,
  because nobody read its messages. The station then missed about 35 seconds
  until it reconnected, roughly an eighth of the time. Its messages are now
  always read, and up to five per minute appear in the log.
- **Camera login stays out of the log.** Changing the stream routing mode or
  the camera could write the camera address with its password into the log.
  Addresses that can hold a login are now hidden. Older log files are not
  changed.
- **Hand-added birds count as visits.** A bird you add with **Add missing
  bird** now shows in Today's Visitors, the day counts and the gallery visits.
- **Overlapping boxes.** On a photo with several birds, every box keeps its
  label and check button clickable, a small box inside a larger one can be
  selected, and in Focus view the check button stays inside the visible image.
- **Changing the video source ends the old stream.** When you changed the
  camera or the stream routing mode, the previous FFmpeg process kept running
  until the next restart. It held about 120 MB of memory and a connection to
  the camera. It now ends within a few seconds.

## 0.5.18 - 2026-12-16

### Added

- **Undo in Review.** After an answer or Move to Trash in Review, from an
  event card, a photo or its detail view, a message offers **Undo** for 10
  seconds, and **Undo last action** stays in the Review bar for 30 minutes,
  for up to five actions. Undo brings back exactly what was there
  before, also an earlier answer, and keeps the history. If a photo was
  answered again in the meantime, nothing changes and you correct it under
  **Done**.
- **Quick check on the homepage.** The homepage asks
  about one open Review visit at a time: "Which bird is this?" with two
  likely local species, or "Is this a Ringeltaube?". Your photo and the example
  pictures are shown at the same size, cut from the full picture rather than
  the small preview, and a tap enlarges them. The visit's sharpest photo of a
  bird is asked about, visits with a clearly seen, sharp bird come first, and only species that BirdNET
  expects at your station's location or that you have identified several
  times come up, wherever on earth the station stands. Example pictures come
  from checked photos, your own favorites or the genus illustration, otherwise
  the names stand alone. After your
  answer you can apply it to the other photos of the same visit, shown as
  large tiles that each enlarge. A photo starts selected only when it clearly
  shows the answered species: photos the model sees as another species are
  marked "Model: other species", and for species your station often mixes up,
  such as Great and Blue Tit, you pick each photo yourself. Large visits show
  the first 24 with a note on how many more are included. For about 800
  species worldwide the examples are photos from Wikimedia Commons, shown with
  photographer and licence: 54 garden birds of Central Europe, Norway and North
  America and the red squirrel checked by eye for the telling feature, the rest
  checked with the station's own bird classifier. Other species show your
  starred photo or the genus illustration as before.
  In "Which bird is this?" your photo stands between the two species, each
  shown as a framed card with its answer button.
  Questions vary between species, **Not sure**
  skips a photo, and **Undo** works here too: after the rest of a visit, the
  message counts the asked photo as well and one Undo takes back all. **No** (or **Neither**) is a
  complete answer in one click: the photo stays open in Review, and the quiz
  no longer asks that visit about the species you ruled out, on any device.
  Other answers wait behind a small "Know what it is? Other answer…" link. Two settings under General
  decide who sees the quiz: **Quiz When Logged In** (on) and **Quiz When Logged
  Out** (off). Visitors who are not logged in see the open Review photos the
  gallery hides from them and may answer them one by one. Their answers are
  stored apart from yours and marked as visitor answers: they never put a photo
  in the gallery, keep, thin or delete it, or go into a training export. A photo
  changes only when you answer it yourself. **Review → Visitor answers** shows
  each answer next to its photo: **Accept** saves it as your own answer, one
  photo at a time, and **Undo** takes it back like any answer. The record keeps
  that a visitor suggested it. You can also discard some or all of them.

- **Your favorites teach the station.** Each night the station learns from
  your starred photos which pictures you like, comparing every favorite with
  other photos of the same species from the same day. Once you have starred
  at least 40 birds and a test on days it has not learned from shows that it
  finds your kind of photo better than the built-in choice, it picks covers,
  AI picks and the photos that thinning keeps that way. Until then nothing
  changes. Everything is learned and stays on the station. The
  **Favorites** page shows how far it has got. After the update the
  station prepares older photos while the camera sleeps at night, as many as
  its own night and speed allow; stations that record day and night prepare
  2,000 per night.
- **You decide whether your taste picks.** When the station switches to
  your taste, the homepage and **Favorites** show for a week which photo
  it picked before and which it picks now, for up to three species. **Back
  to standard choice** there or in **Settings › Detection & AI** brings the
  previous covers back at once and chooses the AI picks again, and the
  station stays with the standard choice until you turn your taste back on.
  Every change of choice picks AI picks afresh for all days, so older picks
  that earlier versions never cleared disappear. Nightly thinning follows a new taste only from the
  next night, so you have a day to go back before it decides which photos
  are removed.

- **Photo thinning** keeps busy feeders from filling the station. Each night,
  completed days keep the best camera photos of every visit (10) and of every
  species and day (100); the rest are deleted with their records. Places are
  shared over the whole day, so an early-morning crowd cannot use them up.
  Statistics keep counting every observation. It has its own switch in
  **Settings → Storage Retention**. New stations start with it on; existing
  stations start off, and it only applies to photos taken after it is switched
  on. Photos still open in Review are never thinned.

- The **Gallery** shows one month at a time. A timeline lists every year and
  month with photos, **Jump to…** and **Go to date** open any day directly, and
  older or newer months load as you scroll. On phones the month heading opens
  the timeline. Old `?page=` gallery links redirect to the matching month.
- Phones and tablets get a bottom navigation bar, and you can swipe between
  photos in the photo viewer.

### Changed

- The **Species**, **Gallery**, **Review** and species pages load much faster
  on large archives. The first start after the update builds a browsing index
  once; on a large station this takes a while, briefly blocks writes and makes
  the database roughly a quarter larger.
- New look: copper navigation, forest-green action buttons in light and dark
  mode, and visible hints on cards and photos you can tap.
- The **Auto Cam** button in the status bar is a switch, so you can see at a
  glance whether it is off, on, or returning the camera home (with a
  countdown). Its label is also readable in dark mode now.
- Runtime dependencies are updated: ONNX Runtime, which runs bird detection,
  the open_clip library behind aesthetic tagging, and response compression.
  The bundled ONNX models give identical outputs before and after the update.
- Development tools and CI actions receive maintenance updates.

### Fixed

- Messages in dark mode are readable again, and on phones they appear at
  the bottom above the navigation bar.
- Photos no longer go missing when the station's image folder is reached
  through a symbolic link.
- The nightly photo rating covers every photo of the day again: since the
  night-pause job hub it rated only 8 photos per species and the full run
  did not start.

## 0.5.17 - 2026-12-09

### Changed

- Releases are no longer tested on Raspberry Pi hardware. They are tested in
  Docker, including arm64. If you run WatchMyBirds on a Pi, please report
  whether an update works in [#192](https://github.com/arminfabritzek/WatchMyBirds/issues/192).

## 0.5.16 - 2026-11-29

### Changed

- Runtime dependencies are updated: numpy, the LiteRT runtime that runs the
  species classifier, and the certificate bundle. A before/after check on
  stored photos gave identical detection and species results.
- Development tools and CI actions receive maintenance updates.

### Fixed

- Docker image builds prefer ready-built packages, so a dependency release
  whose packages are still uploading no longer breaks the build.
- Re-running a failed release finishes the same version and keeps its release
  notes instead of starting a new version number.

## 0.5.15 - 2026-11-29

### Added

- The homepage shows a **Favorites** row of starred photos above
  **Best of Species**.

### Changed

- **Best of Species** puts species and photos that a person starred or
  confirmed first and changes the leading species between visits. Without stars
  or confirmations, the most visited species lead.
- **Best of Species** and the status bar no longer search the whole archive
  when a page opens, so the homepage stays fast on large stations. A job under
  **Settings → Nightly Jobs → Best of Species** prepares the board once per
  night. A new star counts at once; a first confirmation and new visit counts
  show after the next night. The status bar recounts today's figures in the
  background at most every five minutes.

### Fixed

- **Today's Visitors** tiles open their photo again after the homepage
  refreshes in the background.
- Photo buttons fit into narrow tiles on phones, the photo action menu stays
  readable in dark mode, homepage section links are easier to tap, and screen
  readers can jump between the sections of the Live page by heading.

## 0.5.13 - 2026-11-15

### Added

- **Favorites** in the main menu shows every starred photo in one place, newest
  first. Visitors can filter by species and sort by date or species name. Signed
  in, **Batch Edit** selects photos for one ZIP download, and the star on each
  photo adds or removes it.
- **Batch Edit** on the Favorites page can remove the star from all selected
  photos at once. It asks first, because photos without a star are no longer
  protected from automatic deletion.
- **Batch Edit** has **Select all on this page** on the Favorites, Species and
  day gallery pages.

### Fixed

- Selecting a photo in **Batch Edit** no longer also opens the viewer on top of
  the selection (Favorites, Species and day gallery).
- The **Batch Edit** bar no longer hides the last row of photos. On phones it
  is laid out in two columns and its buttons are easier to hit.
- Signed in, the main menu no longer runs off the screen on medium-wide windows;
  between 1101 and 1320 pixels it is shown more compactly.

### Changed

- Opening a page shows progress at once, names the page after a second when the
  status bar is visible, and adds a notice on long waits. Repeated clicks on the
  same link are ignored while it opens.
- Names that lead to another page carry a small arrow, and tiles, buttons and
  navigation respond visibly when pressed, on touch screens as well.

### Security

- Deleting a USB backup refuses a name that stands for the folder holding all
  backups. Before, a hand-built request from a signed-in user could remove
  every backup at once.

## 0.5.12 - 2026-11-12

### Added

- Storage Retention has four new settings. **Keep original photos (days)** sets
  how long bird originals stay (default 30). **Keep answered photos for
  training** can be turned off, so answered photos expire like other bird photos
  without an export; answers and bird records stay. Existing stations
  keep it on, new stations start with it off. **Keep free (GB)** sets the free
  space below which the oldest unprotected photos are removed early; it can only
  be raised when enough space remains for the reserve and capture headroom.
  **Best originals per species** keeps the best photos of every species regardless
  of age (default 50), so rare visitors keep their originals.

### Changed

- Restoring a backup enables training-photo protection and reports the setting
  change.

### Fixed

- Storage cleanup avoids repeated expensive species rankings during concurrent
  writes and defers deletion after changed answers until the ranking is refreshed.
- Training export preparation retries when cleanup removes a selected original;
  ZIP rebuilds report when their source photos are no longer stored.

## 0.5.11 - 2026-10-30

### Changed

- Detection and species classification use separate CPU thread budgets,
  configurable at startup, with conservative defaults for shared hardware.
- Pipeline logs report stage timings, frame age, queue delays and save counts.
- The README brings setup, review, privacy and model limitations together with
  a data-flow diagram and clearer navigation.
- Bird crops are stored at 512 px instead of 256 px, so species, gallery and
  review tiles stay sharp on large and high-density screens. Small birds are
  enlarged smoothly instead of pixelated.
- A nightly job re-renders older crops at the new size while their original
  photo is still stored; crops whose original has expired keep their size.
  Failed replacement writes preserve the existing preview.
- Review crop tiles can be enlarged to 520 px with the tile-size control.
- The species page and gallery day covers randomly choose a favorite on each
  reload when a species or day has several; reports stay unchanged.

### Fixed

- Nightly crop upgrades preserve newer box corrections and skip observations
  deleted during rendering. Only final publication holds a database write lock.
- Training exports skip unavailable originals before preparing parts, preventing
  repeated exports from accumulating duplicate metadata-only bundles.
- Detection processes each decoded frame at most once, skips stale frames and
  carries decoder receipt time through to saved observations.
- Duplicate detections, classifier rejects and failed saves no longer consume
  burst capacity; unsaved detections do not trigger live events or alerts.
- Storage Retention skips retained photos in bounded batches, avoiding repeated
  crop-directory scans and unnecessary write locks.
- Storage measurements bound training-history reads to each photo batch and
  report progress while preparing the deletion preview.
- Settings prepares deletion previews in the background with progress updates,
  avoiding long HTTP requests. Completed previews show their calculation time;
  saved rule changes or explicit refresh recalculate them.
- Selected training exports load only their photo context instead of the entire
  station's answer history, preserving siblings and revision-specific receipts.
- Full training exports prepare bounded ZIP parts in the background from one
  saved snapshot, with progress, cancellation, restart recovery and repeatable
  downloads. Disk-space checks pause preparation; received ZIPs can be removed
  locally to continue, and expired artifacts are cleaned up without losing receipts.

## 0.5.10 - 2026-10-25

- Station reports summarize observations and species, keep results stable while
  reading, and show when corrected answers require a refresh of report totals.
- Optional Review separates Open and Done answers by day, including answered
  objects whose original photos are no longer available.
- Review offers numbered pages and direct page jumps, preserves date filters,
  and keeps pagination keys separate from bird-answer shortcuts.
- Review adds object-scoped Trash and explicit crop-only no-bird labels.
  Completed actions and navigation clear selections; Shift-click ranges stay
  within their event.
- Human answers use one API and one fact history. Withdrawing an answer removes
  everything written by that action; stored automatic decisions stay separate.
- Updates preserve older answers, keep withdrawn answers withdrawn, and return
  conflicting bird answers to Review. No-bird answers appear under Done instead
  of Trash. Deliberate trash actions record their date.
- Automatic deletion starts off on existing installations, with a Settings
  notice. Deletion waits for the answer migration to finish.
- Full-image no-bird answers and manually added birds now exclude each other.
- Blurry but confidently identified birds now count as observations.
- Image import, Companion, Deep Scan, and star ratings are removed; favorites stay.
- Telegram detection alerts exclude non-birds, including squirrels and cats.
- Training exports stream directly, support repeat downloads, and keep photos
  protected until you confirm **Export received**.
- Storage previews explain ordered photo deletion, protection and deadlines;
  automatic cleanup preserves favorites, pending training and retained answers.
- Low free space triggers earlier eligible photo cleanup. If space remains
  insufficient, photo saving pauses while live view and inference continue,
  then resumes when space is available.
- Storage estimates lasting growth from recent captures and warns when estimated
  capacity falls below three months.
- Gallery, species pages, reports and Telegram share the same photo ranking.
- Frame-processing and notification errors no longer stop subsequent detection
  frames, and app updates refresh browser assets automatically.
- Applying unrelated settings keeps the current video capture running.
- Homepage photo selection avoids repeated database queries for sibling birds.
- Archive queries limit loaded photo records; homepage archive highlights load
  separately from live content and offer Retry if loading fails.
- Optional telemetry retains 90 days of installation reports in the cloud,
  independently of the maintainer's computer. Additional usage and diagnostic
  summaries require separate consent, retry failed deliveries, and show delivery
  status in Settings. Source installations report Git version information.
- The interface loads its scripts and styles locally and uses system fonts,
  so local pages and controls work without internet access or cached CDN files.
- Image processing and telemetry development tools use patched dependencies;
  security checks include the npm development dependency tree. Telemetry ingestion
  enforces payload limits, validation and rate limits.
- Security guidance clarifies initial password requirements and persistent
  session-key storage.
- Runtime and inference dependencies are updated, including HTTP, certificate
  and compression security fixes. Aesthetic tagging uses pinned CPU builds and
  blocking dependency audits; ONNX Runtime's upstream telemetry is disabled
  before initialization.

### Fixed

- Live view preserves fullscreen during visibility changes. PTZ status polling
  pauses in hidden tabs and limits fast updates to active Auto Cam overlays.


## 0.5.9 - 2026-10-13

### Added

- Species classification can use the configured location and capture season
  to weight image candidates locally, preserving original predictions and
  human corrections without installation-specific species rules.
- Optional local UI development uses verified copies of appliance bird data,
  keeping edits local while camera controls and background jobs remain disabled.
- An offline training-export checker validates canonical bundles and creates
  private visual reports with independent box and species overlays.
- Review supports day navigation and adding missing birds to stored images,
  with overlap checks that preserve existing bird identities and history.

- Storage usage reports measured files, database reuse and overlapping
  original-protection reasons through an authenticated background scan.

### Changed

- Gallery, Review and Training Export share canonical bird identities, including
  manually added birds. Box training requires completely assessed positive frames.
  The legacy User-Groundtruth pages and download endpoints are removed.
- Homepage species cards show up to four distinct source photos in equal rows;
  Best of Species expands additional species through Show more.

- Gallery day lists and species details use paginated database queries,
  keeping older dates accessible while limiting loaded records.

### Fixed

- Read caches remain bounded as images arrive and combine concurrent
  rebuilds; saved human corrections invalidate cached analytics.
- Geographic species ranking resolves documented scientific-name synonyms
  locally and preserves the original image ranking when bird candidates cannot
  all be mapped, preventing unmatched names from gaining a ranking advantage.
- Nightly quality scoring and automatic gallery selection exclude images or
  boxes currently confirmed by a reviewer to contain no bird.
- Deep analysis preserves all five classifier candidates without duplicating
  the first, together with the original species and decision level.
- Species and box assessments remain independent when editing birds, survive
  reopening, and can be withdrawn without changing the other assessment.
- Bird labels and box badges show their own saved assessment status; galleries
  show separate counts for assessed species and boxes.
- The bird editor automatically refreshes its browser cache version after app
  updates, preventing stale editing controls without manual version changes.
- Species review now distinguishes a confirmed model proposal from a corrected
  species, including in earlier labels shown in the gallery.
- Homepage image modals refresh saved human answers independently of cached
  photo selections; species confirmation and withdrawal follow the label state.
- Restoring dismissed birds preserves their corrections and history, and human
  evidence remains protected during retention cleanup.
- Telemetry tooling uses updated dependencies to address known vulnerabilities.
- PTZ preset diagnostics retain structured fault codes and the preceding
  motion command.
- Live-view Overview controls now report failed preset requests, prompt for
  login when the session expires, and clear the return countdown only after
  the server accepts the request.

### Documentation

- Configuration guidance clarifies which settings require a restart, how
  Companion defaults are applied, and where Telegram credentials are stored.

## 0.5.8 - 2026-09-23

### Added

- Optional MQTT events let Node-RED and other subscribers receive gallery-visible
  bird detections with an image URL; broker settings are available in Settings.
- Detail views now let reviewers correct offered birds, withdraw a species
  confirmation, and record a box verdict without answering unrelated questions.
- Training Export now offers a box-verdict walkthrough and explains when missing
  originals exclude labeled birds from training-ready counts.

### Fixed

- Species answers now establish bird presence for training eligibility. A
  backfill command repairs earlier answers while leaving contradictions for
  human review.

## 0.5.7 - 2026-09-17

### Added

- Raspberry Pi users can now preview and restore USB snapshots through Settings,
  with authenticated confirmation, independent progress during app restart,
  complete checkpoints, health checks, retry, and rollback after failed startup.
  Recovery requests work within the hardened app sandbox; journaled swaps are
  durably ordered, rollback refuses a running app, and source-device credentials
  and camera files are never imported.
- Storage Retention can now run automatically once per day through a separate
  opt-in, processes large image collections in bounded batches, coordinates
  concurrent protection changes, and preserves clear results across restarts.
- Nightly jobs retain their latest run status across app restarts. Settings
  shows start and finish times, results, and errors, including interrupted runs
  and runs that finish after a stop request.

### Changed

- The navigation labels the model-training dataset download as Training Export.
- The live status bar starts collapsed for new browser visitors while preserving
  each browser's saved visibility preference.
- Settings groups backup and migration controls under Data & Backups.
- The aesthetic tagger's stop feedback now clarifies that its current run
  finishes before the stop request takes effect.

### Fixed

- Live streams show connection feedback, start without an artificial delay,
  and retain the correct aspect ratio and reconnect behavior.
- Raspberry Pi image builds preserve installed data assets and gate builds on
  tests; release tags and Docker image metadata identify the source being built.
  Docker images include the offline snapshot recovery command.
- Runtime and image-processing dependencies receive maintenance updates.

- USB backups exclude local development-tool state, retain copy diagnostics,
  and show current stages and final outcomes in Settings. Recovery ignores
  regenerable model caches in older snapshots, including their internal symlinks.

- Large canonical training exports write archives to disk and clean up completed
  or interrupted downloads. Browser backups use native download streaming.
- Backup merge preserves image associations on filename conflicts and reports
  database failures. Database replacement requires offline recovery.
- USB snapshots validate expected originals before completion. Recovery validates
  snapshot metadata and checksums, stages data before replacement, and retains
  the previous output directory as a recovery checkpoint.

### Documentation

- Clarified optional telemetry notices to describe installation history,
  its use for activity and version trends, and actual retention behavior.
  Corrected anonymity and deletion claims in Privacy, Settings, and setup.
- README badges show the combined release and Docker build status, latest
  stable version, and a direct link to the Raspberry Pi release downloads.

## 0.5.6 - 2026-09-10

### Fixed

- Camera capture now keeps retrying after repeated RTSP connection failures,
  respecting recovery cooldowns instead of leaving bird detection without frames.
- Direct stream mode now opens the MJPEG live view without probing go2rtc;
  expected go2rtc connection failures no longer log a full traceback.
- Release builds now prepare changelog entries before building the Raspberry Pi
  image. When curated notes are missing, entries are generated from commits since
  the last release and reused for both release notes and the archived changelog.

### Documentation

- Added Blue Iris NVR to the community-tested camera list.

## 0.5.5 - 2026-09-03

### Changed

- The live status rail can now be hidden per browser, and its retired
  preset-overlay editing controls no longer crowd the header.

### Fixed

- Dense navigation, review controls, filter bars, Settings fields, and image
  actions now adapt across laptop and phone layouts, with touch-friendly
  targets that stay inside the viewport.
- GitHub releases now publish the curated `Unreleased` notes and archive them
  under the released version automatically, so release pages no longer omit
  the actual changes.

## 0.5.4 - 2026-09-01

### Added

- Compatible PTZ cameras can now centre a point clicked in the live view and
  visually verify each bounded movement, while follow mode steers pan and tilt
  together to keep moving birds in frame.
- Field benchmark tools can now export confirmed station evidence and compare
  detector variants or wildlife models across false-positive and provisional
  recall trade-offs.
- Compatible PTZ cameras now expose autofocus and manual focus controls in the
  live stream, while unsupported controls stay hidden.
- Analytics now includes an evidence-backed station report that records
  measured station effort and admits only explicitly supported observations.
- Gallery and review surfaces now share full-image no-bird confirmation,
  per-box species decisions, and canonical review progress.
- A selectable iNaturalist Birds classifier now identifies 964 bird taxa
  locally and is the default, while the original WatchMyBirds ONNX classifier
  remains available in Settings.
- Species display names can now be switched to English in Settings,
  alongside German and Norwegian.
- Selected images can be downloaded together as a ZIP from the species view,
  including favourites collected across different days.
- Direct bounding-box correction lets reviewers drag an offered box while
  preserving canonical human facts, detection presence, and refreshed crops
  for downstream training.
- Canonical training bundles replace the legacy export pool with
  schema-versioned OD, classifier, and negative views, explicit inclusion
  reasons, and an optional FiftyOne inspection workflow.

### Fixed

- Login links and protected-route redirects now preserve destination query
  parameters, so filtered or paginated views reopen after authentication.
- Bulk trash from species and subgallery views now returns to the parent index
  instead of reloading a stale page.
- RTSP startup and recovery now revalidate the camera's current resolution
  before reading raw FFmpeg frames, preventing stale cached dimensions from
  combining parts of consecutive frames after a camera resolution change.
- Trash and rejected crops no longer create whole-image bird-absent labels;
  "No birds in full image" always previews the full frame and requires fresh
  confirmation.
- PTZ discovery rewrites camera-advertised ONVIF addresses to the configured
  host when firmware reports an unreachable internal address.
- The "Stop" control on the nightly aesthetic (CLIP) tagger no longer
  implies an instant halt. The worker finishes the current image before
  stopping; the status text and button tooltip now say so.

### Changed

- The README and security guidance now state the project's agent-led
  development and automated-assurance limits, including that the appliance
  has not been independently audited for direct exposure to untrusted networks.
- The optional training-data sharing invitation now lives on the Export page;
  favouriting a bird is never interrupted by it.
- The Canonical Dataset page now leads with the open review queue and keeps
  inclusion and exclusion manifests collapsed until they are needed.
- PTZ follow mode now performs a short, bounded search along the bird's recent
  trajectory when detections briefly disappear, then stops safely if the target
  is not reacquired.
- Gallery thumbnails and detail modals now offer direct `Crop | Full` and
  `Focus | Full` view controls, with compact modal navigation and secondary
  detection actions collected in overflow menus.
- Dependency and CI maintenance: numpy, torch, torchvision, safetensors,
  llama-cpp-python, and several Docker/CI actions bumped to current
  versions.
- Corrected the aesthetic-tagger documentation: the tagger ships enabled
  by default, and the separate `requirements-aesthetic.txt` exists for
  CPU-index isolation, not because the feature is optional.

## 0.5.0 - 2026-06-23

### Added

- **Original-file retention lifecycle (default OFF).** An optional
  policy that deletes full-resolution originals past a configurable age
  while keeping their database rows, derivatives, favourites, and
  statistics. Three postures — `off`, `conservative`, and `reclaim` —
  let an operator choose how aggressively disk is freed; `conservative`
  reproduces prior behaviour, `reclaim` stops treating "unreviewed" as a
  reason to keep an original. Export-relevant training data, favourites,
  unreviewed images (under `conservative`), and images whose display
  derivatives don't yet exist are always protected. Originals are only
  ever whole-file deleted, never modified. A retired original serves a
  persistent "Original retired" state in the gallery — including inside
  the detail modals — with a preview download in place of the dead
  full-resolution button.
- **Favorites-only gallery filter.** A "Favorites only" toggle on the
  shared filter bar narrows `/species`, the species overview, and the
  per-day gallery to favourited detections. Mixed events never leak
  non-favourite members into a card, filmstrip, or modal, and the choice
  persists per browser.
- **Reversible "Move Review Queue to Trash" bulk action.** For operators
  who don't work the Review desk, a preview-first action empties the
  entire review queue into Trash using the existing reversible
  primitives — no files are deleted, and items restore from Trash.

### Fixed

- Clean up stale `ffmpeg` child processes before a stream restart, so a
  restart no longer leaves orphaned encoders behind.
- Preserve the "retired original" state correctly inside gallery modals.

### Security

- The detector-precision endpoint no longer surfaces raw exception text
  in its 400 response; error messages are routed through an allow-list
  so unrelated internals cannot leak to the client.

## 0.4.3 - 2026-06-13

### Added

- **Telemetry — consent + aggregation + instant toggle.** Three
  improvements on top of the initial heartbeat:
  - **First-Run consent checkbox** in `setup_password.html` so new
    operators see the opt-in question once at install time, not buried
    in Settings. Default unchecked. Submitting the password without
    ticking the box leaves telemetry off, exactly as before — proactive
    transparency, not nudge-toward-yes.
  - **24-hour individual-heartbeat retention.** A second Worker cron at
    04:30 UTC aggregates yesterday's heartbeats into a `daily_aggregates`
    table by (date, cohort, app_version, detector_variant) and deletes
    the raw rows. The aggregate has no `installation_id` — the
    per-install timeline is gone after 24h. Privacy claim upgraded from
    "90-day TTL on raw rows" to "24h on raw rows + cohort counts kept."
  - **Instant toggle-on response.** A `threading.Event` in
    `telemetry_service` lets the toggle endpoint poke the scheduler
    out of its 5-minute sleep, so the first heartbeat after toggle-on
    fires within ~10ms instead of waiting up to one full tick.
  - 9 new tests (3 for Event wake-up, 2 for first-run consent, 4
    pre-existing for `_detect_detector_variant`).

- **Anonymous opt-in usage heartbeat (default OFF).** A new
  Settings → Privacy section lets operators optionally send one
  anonymous JSON payload per UTC day so we can count active
  installations. Default is off and there is no banner, popup, or
  weekly nag — the toggle is the only enable surface.
  - Payload: 8 small fields (random installation ID, app version,
    OS family, arch, CPU count, rounded RAM in GB, Python version,
    detector variant). No IP, no country, no locale, no hostname,
    no MAC, no kernel/Pi-model strings, no exact RAM bytes, no image
    or detection data.
  - Storage: Cloudflare D1 with `jurisdiction=eu` (Free-tier-native
    EU data residency, distinct from the Enterprise-only Data
    Localization Suite). 90-day retention enforced by a daily cron
    `DELETE` inside the same Worker.
  - Worker source is in this repo at `infra/telemetry-worker/`,
    deployed to a Cloudflare Workers endpoint (the operator-facing
    URL ships in `config.py` and `docs/PRIVACY.md`). The Worker
    rejects requests without the `WatchMyBirds-Heartbeat/<version>`
    User-Agent (404, no recon hint), validates the payload shape
    strictly, and drops all CF-injected metadata before writing.
  - Operator controls: toggle off (pings stop, ID preserved),
    rotate ID (next ping counted as a fresh install), endpoint
    override in `settings.yaml` (point at any URL or `/dev/null`),
    firewall-blockable hostname (separate from any other WMB
    endpoint).
  - Full data policy: `docs/PRIVACY.md` (or `/privacy` in the
    running app, no login required). Footer of every page links to
    the policy. README has a Privacy H2 above the fold.
  - 26 unit tests cover the strict default-OFF guarantee, the
    8-field payload shape, the no-PII allowlist, UUID lifecycle
    (lazy-gen, persistence, rotate), and atomic last-sent file
    semantics.
  - First-Run consent screen and aggregated public DAU dashboard
    are deliberately out of scope here; they ship in a follow-up
    after this introduction release has run for a real interval.

- **USB stick backup (write-only v1).** Daily automatic snapshots of the
  SQLite database, captured imagery, and installed app code to an optional
  USB stick (label `WMB-BACKUP`, ext4). Protects against SD-card death,
  the single most common hardware failure on a long-running Raspberry Pi.
  - Online SQLite snapshot via the `.backup` pragma — no app stop needed.
  - rsync `--link-dest` deduplication: each daily snapshot uses ~5% of
    live data, not 100%, by hardlinking unchanged files between snapshots.
  - `COMPLETED` marker for crash-consistent recovery; orphaned in-progress
    snapshots are pruned on the next run.
  - Kind-aware retention: scheduled keeps 7 daily / 4 weekly / 6 monthly;
    manual keeps the latest 3. Corrupt snapshots are never auto-deleted.
  - Settings → Tools & System gains a "USB Backup" card with stick state,
    free-space bar, recent snapshots list, and a "Backup now" button.
  - Five new endpoints under `/api/v1/system/backup/*` (status, list,
    trigger, delete, verify).
  - Restore is **not** part of this release — recovery in v1 is a manual
    procedure on a separate Linux machine, documented in
    `docs/USB_BACKUP.md`. UI restore + OTA pre-update snapshot hook ship
    in v2.

## 0.2.0 - 2026-04-20

Headline release focused on a new detector stack, a guided review workflow,
and a richer model management story. This version introduces breaking
configuration changes (see below) and raises the quality of the built-in
species catalog.

### Highlights

- **New YOLOX-based detector.** Swap the legacy FasterRCNN locator for a
  YOLOX raw-output backend with automatic format sniffing. Thresholds now
  live with the model (`model_metadata.json`) so each variant ships with
  its own confidence floor.
- **Model variants & live precision switch.** Manage multiple detector
  variants (Tiny / S / fp32 / int8_qdq) from the settings UI. Switch
  precision at runtime without restarting the service.
- **Non-bird species as first-class citizens.** Squirrel, cat,
  marten/mustelid, and hedgehog detections flow through a dedicated
  scoring track, get their own review artwork, and show up on every
  surface (gallery, stream, analytics) as their own species.
- **BirdEvent review workflow.** Group related detections into events so
  reviewers confirm or relabel a whole sighting in one step. The Review
  desk gained direct panel lookup and lazy species-picker loading for
  faster triage on large backlogs.
- **Telegram overhaul.** New `TELEGRAM_MODE` enum (`off` / `live` /
  `daily` / `interval`), optional `DEVICE_NAME` prefix, and a manual
  send button for the daily report.
- **Live stream reliability.** Two-phase go2rtc probe keeps reverse-proxy
  setups stable; bbox overlays now persist across navigation and zoom.
- **Save-threshold mode.** Auto / Manual toggle — Auto derives the save
  threshold from the model's detection floor plus a locked offset.
- **Ops polish.** Tighter log format, quieter go2rtc retries, newest-
  first log view, and a detector-variant benchmark tool.

### Breaking changes

- `CONFIDENCE_THRESHOLD_DETECTION` is retired. Detection confidence is
  now model-owned; set per-variant overrides in the Settings UI if
  needed.
- New setting `SAVE_THRESHOLD_MODE` defaults to `auto`. Existing
  `SAVE_THRESHOLD` values are honoured only when the mode is `manual`.
- The legacy FasterRCNN post-NMS format is no longer loadable. Startup
  auto-cleanup removes legacy artefacts before the detector initialises
  so the Hugging Face autofetch pulls the current YOLOX release.

### Security & supply chain

- All GitHub Actions pinned to immutable SHA hashes (with trailing
  version comment) to guard against action-repo compromise.
- Docker base image pinned to its multi-arch index digest so amd64 and
  arm64 builds stay reproducible.
- `numpy` pinned to an exact version alongside the rest of the
  requirements.
- Added Dependabot (pip / github-actions / docker) and a CodeQL workflow
  covering Python, JavaScript/TypeScript, and Actions.
- First-boot flow requires an admin password on the Raspberry Pi
  appliance; login rate-limits at 5 attempts per 5 minutes per IP.
- CSRF token check on all state-changing requests; session cookies use
  `HttpOnly` and `SameSite=Lax`.

### Community

- Added issue forms (bug report, feature request) and a pull-request
  template with a security and secrets checklist.
- Adopted the Contributor Covenant 2.1 as the project Code of Conduct.
- Security vulnerabilities are routed through GitHub Security Advisories
  (see `SECURITY.md`).

## 0.1.1 - 2026-04-04

This patch release consolidates the April 4, 2026 improvements into a single
versioned release so GitHub releases and Docker tags can point at the same
stable build.

### Highlights

- Upgrade Raspberry Pi build and runtime paths to Python 3.12.
- Harden the Raspberry Pi setup flow by requiring an admin password and
  tightening the first-boot experience.
- Improve the review workflow with refined quick species selection states and a
  larger review species artwork set.
- Refresh setup and deployment documentation for the Python 3.12 baseline.
- Improve the live stream overlay so the clock stays responsive and shows only
  temperature plus humidity.

### Included 2026-04-04 commits

- `855a1c1` `build(rpi): migrate build and runtime to python 3.12`
- `20b9c91` `security(rpi): require admin password and harden setup flow`
- `49d773d` `docs: refresh python 3.12 and setup guidance`
- `67665c5` `feat(review): refine quick species selection states`
- `9dab33d` `assets: expand review species artwork`
- `e9d3191` `Make stream clock overlay responsive and show temp + humidity only`
