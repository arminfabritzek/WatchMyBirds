#!/usr/bin/env bash
# ----------------------------------------------------------------------
# WatchMyBirds USB Backup
#
# Snapshots the SQLite database, captured imagery (originals + derivatives),
# and the installed app code to a USB stick mounted at /mnt/wmb-backup.
#
# Runs as the unprivileged 'watchmybirds' user. NO root, NO polkit, NO sudo.
#
# Three load-bearing mechanics:
#   1. SQLite is captured via the online .backup pragma -- WAL-aware,
#      respects writers, no need to stop the app.
#   2. Imagery is rsync'd with --link-dest pointing at the previous
#      successful snapshot, so unchanged frames are HARDLINKED instead
#      of recopied. ext4 is mandatory for this; the mount unit enforces it.
#   3. A COMPLETED marker is written ONLY at the very end. Any directory
#      under snapshots/ without that marker is treated as orphan from a
#      crashed run and is purged on the next invocation.
#
# Exit codes:
#    0 -- snapshot completed and verified
#    2 -- usage error (bad CLI args)
#   10 -- mount missing (stick not present)
#   11 -- wrong filesystem on stick (auto-detected, currently means non-ext4)
#   12 -- not enough free space on stick
#   13 -- DB backup failed
#   14 -- frames rsync failed
#   15 -- app rsync failed
#   16 -- DB integrity check failed (snapshot kept, marked CORRUPT)
#   17 -- SHA verification failed (snapshot kept, marked CORRUPT)
#   18 -- another backup is already running
# ----------------------------------------------------------------------

set -u
export LC_ALL=C
# We deliberately do NOT 'set -e' globally -- we want to handle failures
# explicitly so we can mark snapshots CORRUPT instead of leaving orphans.
set -o pipefail

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
readonly MOUNT_POINT="/mnt/wmb-backup"
readonly BACKUP_DEVICE="/dev/disk/by-label/WMB-BACKUP"
readonly SNAPSHOTS_DIR="${MOUNT_POINT}/snapshots"
readonly LATEST_LINK="${MOUNT_POINT}/latest"
readonly LOG_FILE="${MOUNT_POINT}/BACKUP_LOG.txt"

readonly APP_DIR="/opt/app"
readonly DATA_DIR="${APP_DIR}/data"
readonly OUTPUT_DIR="${DATA_DIR}/output"
readonly DB_PATH="${OUTPUT_DIR}/images.db"

# Minimum free space on the stick before starting (bytes). 2 GiB.
readonly MIN_FREE_BYTES=$((2 * 1024 * 1024 * 1024))

# Orphan threshold: dirs without COMPLETED older than this are purged.
readonly ORPHAN_AGE_MIN=60

# ----------------------------------------------------------------------
# CLI parsing
# ----------------------------------------------------------------------
usage() {
    cat <<EOF >&2
Usage: $(basename "$0") --kind <scheduled|manual>

  --kind scheduled   Daily automatic snapshot via systemd timer.
                     Retention: 7 daily, 4 weekly, 6 monthly.
  --kind manual      Operator-triggered snapshot (UI button or CLI).
                     Retention: 3 most recent manual snapshots.

A '--kind pre-ota' will be added in the follow-up plan that enables
OTA. v1 is intentionally write-only (no restore command here either).
EOF
    exit 2
}

KIND=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --kind)
            KIND="${2:-}"
            shift 2 || usage
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage
            ;;
    esac
done

case "$KIND" in
    scheduled|manual) ;;
    *) usage ;;
esac

# ----------------------------------------------------------------------
# Logging helpers
# ----------------------------------------------------------------------
TS_START="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
STAMP="$(date +%Y%m%d_%H%M%S)"
SNAPSHOT_NAME="${STAMP}_${KIND}"
SNAPSHOT_DIR="${SNAPSHOTS_DIR}/${SNAPSHOT_NAME}"
STAGE="preflight"

# Log to both stderr (journal capture) and BACKUP_LOG.txt on the stick.
log() {
    local msg
    msg="[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
    echo "${msg}" >&2
    # Best-effort -- if the stick disappears mid-run, journal still has it.
    if [[ -d "${MOUNT_POINT}" ]]; then
        echo "${msg}" >> "${LOG_FILE}" 2>/dev/null || true
    fi
}

die() {
    local code="$1"; shift
    log "FATAL($code): $*"
    exit "$code"
}

# Written on every exit path (success, die(), or an uncaught signal like
# SIGTERM from systemd's TimeoutStartSec) so the app can report the last
# run's outcome even when it failed before any snapshot dir existed.
write_last_run_status() {
    local exit_code="$1"
    local status="${2:-ok}"
    [[ "${exit_code}" != "0" ]] && status="failed"
    [[ "${exit_code}" == "18" ]] && return 0
    local finished="null"
    [[ "${status}" != "running" ]] && finished="\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\""
    [[ "${FSTYPE:-}" == "ext4" ]] || return 0
    [[ -d "${MOUNT_POINT}" && -w "${MOUNT_POINT}" ]] || return 0
    cat > "${MOUNT_POINT}/LAST_RUN_STATUS.json.$$.tmp" 2>/dev/null <<EOF || return 0
{
  "kind": "${KIND:-unknown}",
  "snapshot_name": "${SNAPSHOT_NAME:-}",
  "status": "${status}",
  "exit_code": ${exit_code},
  "pid": $$,
  "stage": "${STAGE}",
  "started_at": "${TS_START:-}",
  "finished_at": ${finished}
}
EOF
    mv -f "${MOUNT_POINT}/LAST_RUN_STATUS.json.$$.tmp" "${MOUNT_POINT}/LAST_RUN_STATUS.json" 2>/dev/null || true
}
set_stage() {
    STAGE="$1"
    write_last_run_status 0 running
}

# Retain command diagnostics even for scheduled runs and detached launches.
copy_files() {
    rsync "$@" 2>&1 | tee -a "${LOG_FILE}" >&2
}

trap 'write_last_run_status "$?"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP

# ----------------------------------------------------------------------
# Step 1: Mount + filesystem checks
# ----------------------------------------------------------------------
if ! mountpoint -q "${MOUNT_POINT}"; then
    # Touching the path will trigger the systemd .automount unit. If that
    # also fails we know the stick is genuinely absent.
    ls "${MOUNT_POINT}" >/dev/null 2>&1 || true
    if ! mountpoint -q "${MOUNT_POINT}"; then
        if [[ -e "${BACKUP_DEVICE}" ]]; then
            LABEL_FSTYPE="$(blkid -o value -s TYPE "${BACKUP_DEVICE}" 2>/dev/null || true)"
            if [[ -n "${LABEL_FSTYPE}" && "${LABEL_FSTYPE}" != "ext4" ]]; then
                die 11 "USB backup volume has filesystem '${LABEL_FSTYPE}', expected ext4. Reformat per docs/USB_BACKUP.md."
            fi
        fi
        die 10 "USB backup volume not mounted at ${MOUNT_POINT} -- stick missing or wrong label."
    fi
fi

# Stacked mounts: when systemd's .automount has fired AND the real
# filesystem is also mounted, findmnt prints multiple lines (autofs +
# the real FS). Walk lines individually, skip 'autofs', accept the
# first real FS. Mirrors core/usb_backup_core.py::_findmnt_fstype.
FSTYPE=""
while IFS= read -r line; do
    line="${line## }"
    line="${line%% }"
    [[ -z "${line}" || "${line}" == "autofs" ]] && continue
    FSTYPE="${line}"
    break
done < <(findmnt -n -o FSTYPE "${MOUNT_POINT}" 2>/dev/null || true)

if [[ "${FSTYPE}" != "ext4" ]]; then
    die 11 "USB backup volume has filesystem '${FSTYPE:-unknown}', expected ext4. Reformat per docs/USB_BACKUP.md."
fi

# The mount unit should hand the mounted root to watchmybirds via
# X-mount.owner/group/mode. Keep this as a defensive runtime check for
# manual mounts or older util-linux versions that ignore those options.
if [[ "$(stat -c '%U' "${MOUNT_POINT}")" != "watchmybirds" ]]; then
    log "Fixing ownership of ${MOUNT_POINT} (was $(stat -c '%U:%G' "${MOUNT_POINT}"))"
    # We can't chown as watchmybirds -- needs to happen once via harden.sh
    # or root manually. Surface the issue but continue if writable.
    if [[ ! -w "${MOUNT_POINT}" ]]; then
        die 11 "Mount point not writable for $(id -un); run as root once: chown -R watchmybirds:watchmybirds ${MOUNT_POINT}"
    fi
fi

mkdir -p "${SNAPSHOTS_DIR}" || die 11 "Cannot create ${SNAPSHOTS_DIR}"

# Shared appliance-maintenance lock: recovery, formatting, and snapshot
# publication must never overlap. The recovery runner holds the same lock
# while app.service is stopped and data directories are swapped.
exec 8<>"/run/lock/watchmybirds/maintenance.lock" || die 11 "Cannot create maintenance lock"
if ! flock -n 8; then
    die 18 "Another backup, format, or recovery operation is running."
fi

# Serialize scheduled and manual runs. The lock lives on the mounted stick,
# so it is shared across the systemd service and the web-triggered process
# even when either service uses PrivateTmp.
exec 9>"${MOUNT_POINT}/.wmb-backup.lock" || die 11 "Cannot create backup lock file"
if ! flock -n 9; then
    die 18 "Another USB backup is already running."
fi

# ----------------------------------------------------------------------
# Step 2: Orphan cleanup
# ----------------------------------------------------------------------
# Any snapshot directory without COMPLETED that's older than ORPHAN_AGE_MIN
# minutes is from a crashed previous run -- purge it before we start, so
# space estimates in the next step are accurate.
set_stage preparing
shopt -s nullglob
for dir in "${SNAPSHOTS_DIR}"/*/; do
    [[ -d "${dir}" ]] || continue
    if [[ ! -f "${dir}COMPLETED" ]] && [[ ! -f "${dir}CORRUPT" ]]; then
        # find -mmin checks modification time of the directory.
        if [[ -n "$(find "${dir}" -maxdepth 0 -mmin +${ORPHAN_AGE_MIN} 2>/dev/null)" ]]; then
            log "Purging orphan snapshot: ${dir##*/snapshots/}"
            rm -rf "${dir}"
        fi
    fi
done
shopt -u nullglob

# ----------------------------------------------------------------------
# Step 3: Resolve previous successful snapshot for --link-dest
# ----------------------------------------------------------------------
PREV_SNAPSHOT=""
if [[ -L "${LATEST_LINK}" ]]; then
    cand="$(readlink -f "${LATEST_LINK}" 2>/dev/null || true)"
    if [[ -n "${cand}" && -f "${cand}/COMPLETED" ]]; then
        PREV_SNAPSHOT="${cand}"
    fi
fi
# Fallback: scan for newest COMPLETED snapshot if symlink is stale.
if [[ -z "${PREV_SNAPSHOT}" ]]; then
    while IFS= read -r dir; do
        if [[ -f "${dir}/COMPLETED" ]]; then
            PREV_SNAPSHOT="${dir}"
            break
        fi
    done < <(find "${SNAPSHOTS_DIR}" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort -r)
fi

if [[ -n "${PREV_SNAPSHOT}" ]]; then
    log "Using --link-dest base: ${PREV_SNAPSHOT##*/}"
else
    log "No previous snapshot found -- this run will be a full copy."
fi

# ----------------------------------------------------------------------
# Step 4: Disk space guard
# ----------------------------------------------------------------------
# Dry-run rsync against link-dest estimates real bytes needed this run,
# on top of the MIN_FREE_BYTES floor -- catches "needs 5 GiB, 2.5 GiB free."
FREE_BYTES="$(df -PB1 "${MOUNT_POINT}" | awk 'NR==2 {print $4}')"
if [[ -z "${FREE_BYTES}" || "${FREE_BYTES}" -lt "${MIN_FREE_BYTES}" ]]; then
    die 12 "Free space on stick (${FREE_BYTES:-0} B) below threshold (${MIN_FREE_BYTES} B). Prune snapshots or use a larger stick."
fi

ESTIMATE_LINKDEST=()
if [[ -n "${PREV_SNAPSHOT}" && -d "${PREV_SNAPSHOT}/data/output" ]]; then
    ESTIMATE_LINKDEST=(--link-dest="${PREV_SNAPSHOT}/data/output")
fi
mkdir -p "${SNAPSHOT_DIR}/data/output" || die 11 "Cannot create estimate directory"
ESTIMATED_NEW_BYTES=0
if [[ -d "${OUTPUT_DIR}" ]]; then
    if ! ESTIMATE_STATS="$(rsync -a --dry-run --stats \
        --exclude='images.db' --exclude='images.db-wal' --exclude='images.db-shm' \
        --exclude='/huggingface/' --exclude='/clips/' --exclude='backup/' --exclude='restore_tmp/' --exclude='backup_before_restore/' \
        --exclude='.restart_required' \
        ${ESTIMATE_LINKDEST[@]+"${ESTIMATE_LINKDEST[@]}"} \
        "${OUTPUT_DIR}/" "${SNAPSHOT_DIR}/data/output/" 2>&1)"; then
        die 12 "Cannot estimate backup space: ${ESTIMATE_STATS}"
    fi
    ESTIMATED_NEW_BYTES="$(awk -F': ' '/^Total transferred file size:/ {gsub(",", "", $2); split($2, fields, " "); print fields[1]}' <<< "${ESTIMATE_STATS}")"
    [[ "${ESTIMATED_NEW_BYTES}" =~ ^[0-9]+$ ]] || die 12 "Invalid rsync size estimate"

fi
DB_SIZE_BYTES=0
[[ -f "${DB_PATH}" ]] && DB_SIZE_BYTES="$(stat -c '%s' "${DB_PATH}" 2>/dev/null || echo 0)"
REQUIRED_BYTES=$(( ESTIMATED_NEW_BYTES + DB_SIZE_BYTES + MIN_FREE_BYTES ))
if [[ "${FREE_BYTES}" -lt "${REQUIRED_BYTES}" ]]; then
    die 12 "Free space on stick (${FREE_BYTES} B) is below this run's estimated requirement (~${REQUIRED_BYTES} B: ${ESTIMATED_NEW_BYTES} B new/changed media + ${DB_SIZE_BYTES} B DB + ${MIN_FREE_BYTES} B floor). Prune snapshots or use a larger stick."
fi
log "Space check OK: ${FREE_BYTES} B free, ~${REQUIRED_BYTES} B estimated required."

# ----------------------------------------------------------------------
# Step 5: Create snapshot skeleton
# ----------------------------------------------------------------------
log "Starting ${KIND} snapshot: ${SNAPSHOT_NAME}"
mkdir -p "${SNAPSHOT_DIR}/data" "${SNAPSHOT_DIR}/app" || die 11 "Cannot create snapshot tree at ${SNAPSHOT_DIR}"
echo "${KIND}" > "${SNAPSHOT_DIR}/kind"

mark_corrupt() {
    local reason="$1"
    log "Marking snapshot CORRUPT: ${reason}"
    {
        echo "reason: ${reason}"
        echo "ts: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    } > "${SNAPSHOT_DIR}/CORRUPT" 2>/dev/null || true
}

# ----------------------------------------------------------------------
# Step 6: Imagery + per-output state (rsync with --link-dest dedup)
# ----------------------------------------------------------------------
# Copy first to reduce the final catch-up pass. Concurrent writes can
# still race either pass; snapshot validation below must succeed before
# publication.
set_stage copying_images
log "Syncing imagery + output state via rsync..."
RSYNC_LINKDEST=()
if [[ -n "${PREV_SNAPSHOT}" && -d "${PREV_SNAPSHOT}/data/output" ]]; then
    RSYNC_LINKDEST=(--link-dest="${PREV_SNAPSHOT}/data/output")
fi

mkdir -p "${SNAPSHOT_DIR}/data/output"
# Excludes:
#   - images.db / -wal / -shm: captured via sqlite .backup (consistent)
#   - backup/: live app's transient backup staging dir
#   - restore_tmp/: live app's restore staging
#   - clips/: short-lived videos; old snapshots would keep deleted ones
#   - .restart_required: marker file, not data
if ! copy_files -a --delete \
        --exclude='images.db' --exclude='images.db-wal' --exclude='images.db-shm' \
        --exclude='/huggingface/' \
        --exclude='/clips/' \
        --exclude='backup/' \
        --exclude='restore_tmp/' \
        --exclude='backup_before_restore/' \
        --exclude='.restart_required' \
        ${RSYNC_LINKDEST[@]+"${RSYNC_LINKDEST[@]}"} \
        "${OUTPUT_DIR}/" \
        "${SNAPSHOT_DIR}/data/output/"; then
    die 14 "rsync of imagery (${OUTPUT_DIR}) failed"
fi

# ----------------------------------------------------------------------
# Step 7: SQLite database (online .backup, WAL-safe)
# ----------------------------------------------------------------------
DB_DST="${SNAPSHOT_DIR}/data/images.db"
DB_BYTES=0
if [[ -f "${DB_PATH}" ]]; then
    set_stage copying_database
    log "Snapshotting SQLite database via .backup..."
    if sqlite3 "${DB_PATH}" ".backup '${DB_DST}'"; then
        DB_BYTES="$(stat -c '%s' "${DB_DST}" 2>/dev/null || echo 0)"
    else
        mark_corrupt "sqlite3 .backup failed"
        die 13 "sqlite3 .backup failed for ${DB_PATH}"
    fi

    # Integrity check on the COPY (don't lock the live DB further).
    log "Running integrity_check on snapshot DB..."
    INTEGRITY="$(sqlite3 "${DB_DST}" 'pragma integrity_check;' 2>&1)"
    if [[ "${INTEGRITY}" != "ok" ]]; then
        mark_corrupt "integrity_check: ${INTEGRITY}"
        die 16 "DB integrity check failed: ${INTEGRITY}"
    fi

    # SHA-256 -- written next to the DB so manual recovery can verify.
    (cd "${SNAPSHOT_DIR}/data" && sha256sum images.db > images.db.sha256) \
        || die 13 "sha256sum failed on snapshot DB"
else
    die 13 "Database missing: ${DB_PATH}"
fi

set_stage checking_images
# Catch captures created during the first copy before validating against
# the fixed database snapshot. A deletion race fails verification safely.
if ! copy_files -a \
        --exclude='images.db' --exclude='images.db-wal' --exclude='images.db-shm' \
        --exclude='/huggingface/' --exclude='/clips/' --exclude='backup/' --exclude='restore_tmp/' --exclude='backup_before_restore/' \
        --exclude='.restart_required' \
        "${OUTPUT_DIR}/" "${SNAPSHOT_DIR}/data/output/"; then
    die 14 "Final output copy failed"
fi

# ----------------------------------------------------------------------
# Step 8: App code (rsync, link-dest dedup)
# ----------------------------------------------------------------------
set_stage copying_app
log "Syncing app code..."
APP_LINKDEST=()
if [[ -n "${PREV_SNAPSHOT}" && -d "${PREV_SNAPSHOT}/app" ]]; then
    APP_LINKDEST=(--link-dest="${PREV_SNAPSHOT}/app")
fi

# Exclude data/ (already captured via output snapshot) and .venv (rebuilt
# on every release; copying it bloats the stick by ~500 MB per snapshot).
# Also exclude every flavour of dev/CI tool cache: these get created
# during image build (or by sync_preview pulling a working tree) with
# permissions that the watchmybirds user cannot read, which kills rsync.
if ! copy_files -a --delete \
        --exclude='data/' \
        --exclude='.venv/' \
        --exclude='__pycache__/' \
        --exclude='*.pyc' \
        --exclude='.git/' \
        --exclude='/.serena/' \
        --exclude='node_modules/' \
        --exclude='.ruff_cache/' \
        --exclude='.pytest_cache/' \
        --exclude='.mypy_cache/' \
        --exclude='.tox/' \
        --exclude='.coverage' \
        --exclude='htmlcov/' \
        ${APP_LINKDEST[@]+"${APP_LINKDEST[@]}"} \
        "${APP_DIR}/" \
        "${SNAPSHOT_DIR}/app/"; then
    die 15 "rsync of app code (${APP_DIR}) failed"
fi

# ----------------------------------------------------------------------
# Step 9: Manifest
# ----------------------------------------------------------------------
APP_VERSION_FILE="${APP_DIR}/APP_VERSION"
APP_VERSION="unknown"
if [[ -f "${APP_VERSION_FILE}" ]]; then
    APP_VERSION="$(tr -d '[:space:]' < "${APP_VERSION_FILE}")"
fi

json_escape() {
    local s="${1:-}"
    s="${s//\\/\\\\}"
    s="${s//\"/\\\"}"
    s="${s//$'\n'/\\n}"
    s="${s//$'\r'/\\r}"
    s="${s//$'\t'/\\t}"
    printf '%s' "${s}"
}

HOSTNAME_JSON="$(json_escape "$(hostname)")"
USER_JSON="$(json_escape "$(id -un)")"
APP_VERSION_JSON="$(json_escape "${APP_VERSION}")"
PREV_SNAPSHOT_JSON="$(json_escape "${PREV_SNAPSHOT##*/snapshots/}")"

OUTPUT_BYTES="$(du -sb "${SNAPSHOT_DIR}/data/output" 2>/dev/null | awk '{print $1}')"
APP_BYTES="$(du -sb "${SNAPSHOT_DIR}/app" 2>/dev/null | awk '{print $1}')"
TOTAL_BYTES="$(du -sb "${SNAPSHOT_DIR}" 2>/dev/null | awk '{print $1}')"
TS_END="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

cat > "${SNAPSHOT_DIR}/manifest.json" <<EOF
{
  "schema_version": 1,
  "snapshot_name": "${SNAPSHOT_NAME}",
  "kind": "${KIND}",
  "started_at": "${TS_START}",
  "completed_at": "${TS_END}",
  "app_version": "${APP_VERSION_JSON}",
  "host": "${HOSTNAME_JSON}",
  "user": "${USER_JSON}",
  "previous_snapshot": "${PREV_SNAPSHOT_JSON}",
  "sizes": {
    "db_bytes": ${DB_BYTES},
    "output_bytes": ${OUTPUT_BYTES:-0},
    "app_bytes": ${APP_BYTES:-0},
    "total_bytes": ${TOTAL_BYTES:-0}
  }
}
EOF

# ----------------------------------------------------------------------
# Step 10: COMPLETED marker (atomic-ish: this is the LAST file written)
# ----------------------------------------------------------------------
set_stage verifying
if ! "${APP_DIR}/.venv/bin/python" "${APP_DIR}/scripts/verify_backup_snapshot.py" \
        "${SNAPSHOT_DIR}" --before-completion; then
    mark_corrupt "Snapshot verification failed"
    die 17 "Snapshot verification failed"
fi
sync -f "${SNAPSHOT_DIR}" || die 17 "Snapshot flush failed"
echo "${TS_END}" > "${SNAPSHOT_DIR}/COMPLETED" || die 17 "Cannot write completion marker"
if ! sync -f "${SNAPSHOT_DIR}"; then
    rm -f "${SNAPSHOT_DIR}/COMPLETED"
    mark_corrupt "Completion flush failed"
    die 17 "Completion flush failed"
fi

# Update 'latest' symlink to point at this snapshot.
ln -sfn "${SNAPSHOT_DIR}" "${LATEST_LINK}.tmp" || die 17 "Cannot prepare latest snapshot link"
mv -Tf "${LATEST_LINK}.tmp" "${LATEST_LINK}" || die 17 "Cannot publish latest snapshot link"

log "Snapshot ${SNAPSHOT_NAME} completed (${TOTAL_BYTES:-0} B total)."

# ----------------------------------------------------------------------
# Step 11: Retention
# ----------------------------------------------------------------------
# We compute retention IN-PROCESS rather than relying on systemd or cron
# helpers, because we want kind-aware policies:
#   scheduled -> 7 daily, 4 weekly (Mondays), 6 monthly (1st of month)
#   manual    -> last 3
# CORRUPT snapshots are NEVER auto-deleted -- the operator decides.

prune_manual() {
    local keep=3
    local count=0
    while IFS= read -r dir; do
        if [[ "$(cat "${dir}/kind" 2>/dev/null)" == "manual" ]] \
            && [[ -f "${dir}/COMPLETED" ]]; then
            count=$((count + 1))
            if (( count > keep )); then
                log "Retention(manual): pruning ${dir##*/snapshots/}"
                rm -rf "${dir}"
            fi
        fi
    done < <(find "${SNAPSHOTS_DIR}" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort -r)
}

prune_scheduled() {
    # Strategy: build a "keep set" of stamps, then delete everything
    # scheduled+COMPLETED that's not in it.
    declare -A KEEP
    local count_daily=0
    local count_weekly=0
    local count_monthly=0
    local last_week=""
    local last_month=""

    while IFS= read -r dir; do
        local name="${dir##*/}"
        [[ "${name}" =~ ^([0-9]{8})_([0-9]{6})_scheduled$ ]] || continue
        local datepart="${BASH_REMATCH[1]}"
        [[ -f "${dir}/COMPLETED" ]] || continue

        # 7 most recent daily
        if (( count_daily < 7 )); then
            KEEP["${name}"]=1
            count_daily=$((count_daily + 1))
        fi

        # 4 most recent weekly (one per ISO week, newest in that week wins)
        local iso_week
        iso_week="$(date -d "${datepart:0:4}-${datepart:4:2}-${datepart:6:2}" +%G-W%V 2>/dev/null || echo "")"
        if [[ -n "${iso_week}" && "${iso_week}" != "${last_week}" && "${count_weekly}" -lt 4 ]]; then
            KEEP["${name}"]=1
            last_week="${iso_week}"
            count_weekly=$((count_weekly + 1))
        fi

        # 6 most recent monthly
        local ym="${datepart:0:6}"
        if [[ "${ym}" != "${last_month}" && "${count_monthly}" -lt 6 ]]; then
            KEEP["${name}"]=1
            last_month="${ym}"
            count_monthly=$((count_monthly + 1))
        fi
    done < <(find "${SNAPSHOTS_DIR}" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort -r)

    # Delete everything not in KEEP.
    while IFS= read -r dir; do
        local name="${dir##*/}"
        [[ "${name}" =~ ^[0-9]{8}_[0-9]{6}_scheduled$ ]] || continue
        [[ -f "${dir}/COMPLETED" ]] || continue
        if [[ -z "${KEEP[${name}]:-}" ]]; then
            log "Retention(scheduled): pruning ${name}"
            rm -rf "${dir}"
        fi
    done < <(find "${SNAPSHOTS_DIR}" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort -r)
}

set_stage finishing
prune_manual
prune_scheduled

# Truncate BACKUP_LOG.txt to last ~30 days. Awk keeps lines whose embedded
# ISO timestamp is within the window.
if [[ -f "${LOG_FILE}" ]]; then
    cutoff="$(date -u -d '30 days ago' +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || true)"
    if [[ -n "${cutoff}" ]]; then
        tmp="$(mktemp "${LOG_FILE}.XXXXXX" 2>/dev/null || true)"
        if [[ -n "${tmp}" ]]; then
            awk -v c="${cutoff}" '
                match($0, /\[[0-9-]+T[0-9:]+Z\]/) {
                    ts = substr($0, RSTART+1, RLENGTH-2);
                    if (ts >= c) print;
                    next;
                }
                { print }
            ' "${LOG_FILE}" > "${tmp}" && mv -f "${tmp}" "${LOG_FILE}"
        fi
    fi
fi

# Best-effort: flush dirty buffers so a yanked stick keeps what we wrote.
sync

log "Done."
exit 0
