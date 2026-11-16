#!/usr/bin/env bash
# =============================================================================
# Keep trying the official DIARETDB1 v2.1 sources until one delivers, then prepare the dataset.
#
#   nohup bash slurm/fetch_diaretdb1.sh > "$LB_ROOT/fetch_diaretdb1.log" 2>&1 &
#   MAX_HOURS=48 INTERVAL_MIN=30 bash slurm/fetch_diaretdb1.sh
#
# Sources, tried in turn every INTERVAL_MIN minutes for up to MAX_HOURS:
#   1. LUT project server (two paths)                 often returns 503 / times out
#   2. Academic Torrents HTTP web seed (Google Drive)  "quota exceeded" until the quota resets
#   3. BitTorrent via aria2c                           needs reachable peers
# Whatever the source, the archive is accepted only if it matches the SHA-1 piece hashes of the
# official .torrent (scripts/verify_torrent_payload.py), so it is bit-identical to the release.
# Then: extract, rasterise the XML annotations (scripts/rasterize_diaretdb1.py) and check that the
# rebuilt manifest equals the committed data/manifests/diaretdb1.csv.
# =============================================================================
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$LB_REPO"

MAX_HOURS="${MAX_HOURS:-30}"
INTERVAL_MIN="${INTERVAL_MIN:-30}"
DIR="$LB_DATA/DiaRetDB1"
INFOHASH=817b91fd639263f6f644de4ccc9575c20b005c6c
TORRENT="$DIR/$INFOHASH.torrent"
ARCHIVE="$DIR/ddb1_v02_01.tar.gz"
STAGING="$DIR/.incoming"
GDRIVE_ID=1QqH6R9h0Hir4pL99l-q3gyujLQsJg-ti   # target of academictorrents.com/autowebseed.php for this file

log() { echo "[$(date '+%F %T')] $*"; }
mkdir -p "$DIR" "$STAGING"
[[ -s "$TORRENT" ]] || wget -q -O "$TORRENT" "https://academictorrents.com/download/$INFOHASH.torrent" \
  || { log "cannot fetch the .torrent (needed to verify the archive)"; exit 1; }

accept() {  # accept FILE: move FILE to $ARCHIVE if it matches the torrent's piece hashes
  if python scripts/verify_torrent_payload.py "$TORRENT" "$1"; then mv -f "$1" "$ARCHIVE"; return 0; fi
  rm -f "$1"; return 1
}

try_sources() {
  local url out="$STAGING/ddb1_v02_01.tar.gz"
  for url in http://www.it.lut.fi/project/imageret/diaretdb1_v2_1/data/ddb1_v02_01.tar.gz \
             http://www.it.lut.fi/project/imageret/diaretdb1_v2_1/files/ddb1_v02_01.tar.gz; do
    log "trying $url"
    wget -q --tries=2 --timeout=60 -O "$out" "$url" && accept "$out" && return 0
    rm -f "$out"
  done
  log "trying the Google Drive web seed"
  gdown --retries 2 --timeout 120 -q "$GDRIVE_ID" -O "$out" && accept "$out" && return 0
  rm -f "$out"
  log "trying BitTorrent (gives up after 15 min without progress)"
  rm -f "$STAGING"/*.aria2
  aria2c --dir="$STAGING" --seed-time=0 --file-allocation=none --bt-stop-timeout=900 --quiet=true \
         --continue=true "$TORRENT" && accept "$out" && return 0
  return 1
}

if [[ -s "$ARCHIVE" ]] && python scripts/verify_torrent_payload.py "$TORRENT" "$ARCHIVE"; then
  log "archive already present and verified"
else
  rm -f "$ARCHIVE" "$ARCHIVE.aria2"   # leftovers of a failed attempt (e.g. a 0-byte file)
  deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))
  until try_sources; do
    if (( $(date +%s) >= deadline )); then log "giving up after $MAX_HOURS h"; exit 1; fi
    log "no source delivered; next attempt in $INTERVAL_MIN min"
    sleep $(( INTERVAL_MIN * 60 ))
  done
fi
rm -rf "$STAGING"

log "extracting"
tar -xzf "$ARCHIVE" -C "$DIR" || { log "tar failed"; exit 1; }
python scripts/rasterize_diaretdb1.py --dataset-dir "$DIR" || exit 1
tmp="$(mktemp -d)"
python scripts/build_manifests.py --data-root "$LB_DATA" --out-dir "$tmp" --datasets diaretdb1 || exit 1
if cmp -s "$tmp/diaretdb1.csv" data/manifests/diaretdb1.csv; then
  date -Iseconds > "$DIR/.download_complete"
  log "DIARETDB1 ready: manifest identical to the committed one"
  log "evaluate finished runs on it with: python scripts/evaluate_runs.py \$LB_OUT --dataset diaretdb1 --splits test"
else
  log "ERROR: rebuilt DIARETDB1 manifest differs from data/manifests/diaretdb1.csv:"
  diff "$tmp/diaretdb1.csv" data/manifests/diaretdb1.csv | head -20
  exit 1
fi
