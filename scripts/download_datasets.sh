#!/usr/bin/env bash
# =============================================================================
# download_datasets.sh
#
# Downloads the fundus lesion-segmentation datasets that can be fetched without
# a registration form into DATA_ROOT, one sub-folder per dataset. Folder names
# match what lesionbench.data.sources expects (see README.md, Data).
#
#   Scripted : IDRiD (~1 GB), DDR (~13 GB), DIARETDB1 (~145 MB)
#   Manual   : FGADR, e-ophtha, MAPLES-DR (+ MESSIDOR images)
#              -> instructions are written to DATA_ROOT/MANUAL_ACCESS.md
#
# Usage:
#   scripts/download_datasets.sh [DATA_ROOT] [DATASET ...]
#
#   DATA_ROOT   default: ./data/raw
#   DATASET     any of: idrid ddr diaretdb1   (default: all)
#
# Examples:
#   scripts/download_datasets.sh
#   scripts/download_datasets.sh /mnt/data/retina idrid diaretdb1
#   NO_EXTRACT=1 scripts/download_datasets.sh      # keep archives, do not extract
#
# Requirements: wget or curl, unzip, tar
#   aria2c   torrents (IDRiD, DIARETDB1 fallback)   apt install aria2
#   gdown    Google Drive (DDR)                     pip install gdown
#   7z       DDR multi-volume archives              apt install p7zip-full
#   optional fallbacks: kaggle (IDRiD), huggingface-cli (DDR, unofficial mirror)
#
# Datasets are processed independently: one failure does not stop the others.
# A dataset folder containing .download_complete is skipped on re-runs.
# =============================================================================

set -uo pipefail

ALL_DATASETS=(idrid ddr diaretdb1)

DATA_ROOT="${1:-./data/raw}"
(( $# > 0 )) && shift
if (( $# > 0 )); then SELECTED=("$@"); else SELECTED=("${ALL_DATASETS[@]}"); fi
NO_EXTRACT="${NO_EXTRACT:-0}"

mkdir -p "$DATA_ROOT"
DATA_ROOT="$(cd "$DATA_ROOT" && pwd)"
LOG="$DATA_ROOT/download.log"
declare -A STATUS

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
info() { printf '\033[1;34m[INFO]\033[0m %s\n' "$*" | tee -a "$LOG"; }
ok()   { printf '\033[1;32m[ OK ]\033[0m %s\n' "$*" | tee -a "$LOG"; }
warn() { printf '\033[1;33m[WARN]\033[0m %s\n' "$*" | tee -a "$LOG"; }
fail() { printf '\033[1;31m[FAIL]\033[0m %s\n' "$*" | tee -a "$LOG"; }

have() { command -v "$1" >/dev/null 2>&1; }

is_done()   { [[ -f "$1/.download_complete" ]]; }
mark_done() { date -Iseconds > "$1/.download_complete"; }

# fetch URL OUT_FILE: download with resume and retries.
fetch() {
  local url="$1" out="$2"
  if have wget; then
    wget -c --tries=3 --timeout=60 -O "$out" "$url"
  elif have curl; then
    curl -fL --retry 3 -C - -o "$out" "$url"
  else
    fail "Neither wget nor curl is installed"; return 1
  fi
}

# fetch_torrent INFOHASH OUT_DIR: fetch an Academic Torrents payload with aria2c.
fetch_torrent() {
  local infohash="$1" outdir="$2"
  have aria2c || { warn "aria2c not installed, cannot fetch torrent $infohash"; return 1; }
  local torrent="$outdir/$infohash.torrent"
  fetch "https://academictorrents.com/download/${infohash}.torrent" "$torrent" || return 1
  # --bt-stop-timeout: give up after 15 min without progress (e.g. no reachable peers behind a
  # firewall) instead of waiting forever. Pieces are hash-checked, so a broken web seed cannot
  # corrupt the payload.
  aria2c --dir="$outdir" --seed-time=0 --file-allocation=none --bt-stop-timeout=900 \
         --max-connection-per-server=8 --continue=true "$torrent"
}

# extract_all DIR: extract every zip/tar archive in DIR and its direct sub-folders.
extract_all() {
  local dir="$1" archive
  [[ "$NO_EXTRACT" == "1" ]] && return 0
  shopt -s nullglob nocaseglob
  for archive in "$dir"/*.zip "$dir"/*/*.zip; do
    info "Extracting $(basename "$archive")"
    unzip -q -n "$archive" -d "$(dirname "$archive")" || warn "unzip failed: $archive"
  done
  for archive in "$dir"/*.tar.gz "$dir"/*.tgz "$dir"/*.tar "$dir"/*/*.tar.gz; do
    info "Extracting $(basename "$archive")"
    tar -xf "$archive" -C "$(dirname "$archive")" || warn "tar failed: $archive"
  done
  shopt -u nullglob nocaseglob
}

# join_split_archives DIR: concatenate name.zip.001, .002, ... into name.zip.
join_split_archives() {
  local dir="$1" first base
  shopt -s nullglob
  for first in "$dir"/*.zip.001 "$dir"/*/*.zip.001; do
    base="${first%.001}"
    [[ -f "$base" ]] && continue
    info "Joining split archive -> $(basename "$base")"
    cat "$base".[0-9][0-9][0-9] > "$base"
  done
  shopt -u nullglob
}

# ----------------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------------

# IDRiD (CC BY 4.0). The official copy on IEEE DataPort needs a login; the same
# archives are mirrored on Academic Torrents.
download_idrid() {
  local dir="$DATA_ROOT/IDRiD"; mkdir -p "$dir"
  is_done "$dir" && { ok "IDRiD already downloaded"; return 0; }
  info "IDRiD: downloading via Academic Torrents (~1 GB)"
  if fetch_torrent "3bb974ffdad31f9df9d26a63ed2aea2f1d789405" "$dir"; then
    :
  elif have kaggle && [[ -f "$HOME/.kaggle/kaggle.json" ]]; then
    info "IDRiD: torrent failed, falling back to the Kaggle mirror"
    kaggle datasets download -d aaryapatel98/indian-diabetic-retinopathy-image-dataset -p "$dir" || return 1
  else
    fail "IDRiD: install aria2c or the Kaggle CLI, or download manually from"
    fail "       https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid"
    return 1
  fi
  extract_all "$dir" && mark_done "$dir"
}

# DDR: official Google Drive folder from github.com/nkicsl/DDR-dataset. It holds
# a split archive; gdown fetches all parts.
download_ddr() {
  local dir="$DATA_ROOT/DDR"; mkdir -p "$dir"
  is_done "$dir" && { ok "DDR already downloaded"; return 0; }
  info "DDR: downloading the official Google Drive folder (~13 GB)"
  # gdown 5 needs --remaining-ok for folders with >50 files; gdown 6 dropped the flag (and the limit)
  # but adds per-file retries. Parts land directly in $dir (DDR-dataset.zip.001 ...).
  local gdown_opts=(--folder --continue)
  if have gdown; then
    if gdown --help 2>&1 | grep -q -- '--remaining-ok'; then gdown_opts+=(--remaining-ok); fi
    if gdown --help 2>&1 | grep -q -- '--retries'; then gdown_opts+=(--retries 5 --timeout 300); fi
  fi
  if have gdown && gdown "${gdown_opts[@]}" \
        "https://drive.google.com/drive/folders/1z6tSFmxW_aNayUqVxx6h6bY4kwGzUTEC" -O "$dir/"; then
    # gdown >= 6 saves the files under a sub-folder named after the Drive folder (DDR/DDR_dataset/).
    # Move the parts up, so the archive extracts to DDR/DDR-dataset/: the layout the manifest paths use.
    local part
    shopt -s nullglob
    for part in "$dir"/*/DDR-dataset.zip.[0-9][0-9][0-9]; do mv -n "$part" "$dir/"; done
    shopt -u nullglob
    join_split_archives "$dir"
    if [[ "$NO_EXTRACT" != "1" ]] && find "$dir" -name '*.z01' | grep -q .; then
      have 7z || { fail "DDR: multi-volume archive needs 7z (apt install p7zip-full)"; return 1; }
      find "$dir" -name '*.zip' -print0 | while IFS= read -r -d '' archive; do
        7z x -y -o"$(dirname "$archive")" "$archive"
      done
    else
      extract_all "$dir"
    fi
  elif [[ "${DDR_ALLOW_MIRROR:-0}" == "1" ]] && have hf; then
    warn "DDR: Google Drive failed (quota?). Using the UNOFFICIAL mirror ctmedtech/DDR-dataset."
    warn "     Verify it: build_manifests.py output must equal the committed data/manifests/ddr.csv."
    ddr_from_hf_mirror "$dir" || return 1
  else
    fail "DDR: Google Drive download failed or gdown is missing (pip install gdown). Options:"
    fail "     retry later (Drive quotas reset within ~24 h), download manually from"
    fail "     https://drive.google.com/drive/folders/1z6tSFmxW_aNayUqVxx6h6bY4kwGzUTEC"
    fail "     https://pan.baidu.com/s/1560JK2pzxTN9Ny1TcmNasQ  (password: ue0t)"
    fail "     or set DDR_ALLOW_MIRROR=1 to use the unofficial Hugging Face mirror (needs the 'hf' CLI)."
    return 1
  fi
  mark_done "$dir"
}

# ddr_from_hf_mirror DIR: fetch the lesion-segmentation subset of the unofficial mirror and move it into
# the official layout (DDR-dataset/lesion_segmentation/{train,valid,test}/{image,label/<lesion>}), so the
# DDR adapter and the committed manifest paths work unchanged. Mirror layout:
#   lesion_segmentation/images/{train,val,test}/<id>.jpg
#   lesion_segmentation/annotations/{train,val,tet}/{EX,HE,MA,SE}/<id>.tif     ("tet" sic)
ddr_from_hf_mirror() {
  local dir="$1" staging="$1/hf_mirror" target="$1/DDR-dataset/lesion_segmentation"
  hf download ctmedtech/DDR-dataset --repo-type dataset --include "lesion_segmentation/*" \
     --local-dir "$staging" || return 1
  local src_split dst_split ann_split lesion
  for src_split in train val test; do
    case "$src_split" in
      train) dst_split=train; ann_split=train ;;
      val)   dst_split=valid; ann_split=val ;;
      test)  dst_split=test;  ann_split=tet ;;
    esac
    [[ -d "$staging/lesion_segmentation/annotations/$ann_split" ]] || ann_split="$src_split"
    mkdir -p "$target/$dst_split/image"
    find "$staging/lesion_segmentation/images/$src_split" -maxdepth 1 -type f -exec mv -t "$target/$dst_split/image" {} +
    for lesion in EX HE MA SE; do
      mkdir -p "$target/$dst_split/label/$lesion"
      find "$staging/lesion_segmentation/annotations/$ann_split/$lesion" -maxdepth 1 -type f \
           -exec mv -t "$target/$dst_split/label/$lesion" {} +
    done
  done
  # A second 'lesion_segmentation' folder would confuse the adapter, so the staging copy must go, but
  # only once every data file has been moved (hf's own metadata lives in $staging/.cache).
  if find "$staging/lesion_segmentation" -type f 2>/dev/null | grep -q .; then
    fail "DDR: files left in $staging/lesion_segmentation after moving; not deleting it"; return 1
  fi
  rm -rf "$staging"
  info "DDR: mirror moved into $target"
}

# DIARETDB1 v2.1: direct link from LUT, Academic Torrents as fallback.
download_diaretdb1() {
  local dir="$DATA_ROOT/DiaRetDB1"; mkdir -p "$dir"
  local archive="$dir/ddb1_v02_01.tar.gz"
  is_done "$dir" && { ok "DIARETDB1 already downloaded"; return 0; }
  info "DIARETDB1 v2.1: downloading (~145 MB)"
  if fetch "http://www.it.lut.fi/project/imageret/diaretdb1_v2_1/data/ddb1_v02_01.tar.gz" "$archive" \
       && tar -tzf "$archive" >/dev/null 2>&1; then
    :
  else
    rm -f "$archive"
    info "DIARETDB1: direct link failed, trying Academic Torrents"
    fetch_torrent "817b91fd639263f6f644de4ccc9575c20b005c6c" "$dir" || {
      fail "DIARETDB1: download manually from http://www.it.lut.fi/project/imageret/diaretdb1_v2_1/"
      return 1
    }
  fi
  extract_all "$dir" && mark_done "$dir" || return 1
  info "DIARETDB1: next, rasterise the XML annotations:"
  info "           python scripts/rasterize_diaretdb1.py --dataset-dir $dir"
}

# ----------------------------------------------------------------------------
# Datasets that need a form or licence
# ----------------------------------------------------------------------------
write_manual_access_notes() {
  cat > "$DATA_ROOT/MANUAL_ACCESS.md" <<'EOF'
# Datasets that need manual access

These need a form, email or licence, so they cannot be scripted. Extract each into
the folder named below (inside this directory), then run scripts/build_manifests.py.
The expected layout of each dataset is in the repository's README.md (Data).

| Folder | Dataset | Lesions | How to get it |
|---|---|---|---|
| `FGADR/` | FGADR Seg-set (1,842 images) | MA, HE, EX, SE, IRMA, NV | Sign the research-use agreement and email it: https://csyizhou.github.io/FGADR/ |
| `e-ophtha/` | e-ophtha EX + MA | EX, MA | Registration form: https://www.adcis.net/en/third-party/e-ophtha/ |
| `MAPLES-DR/` | MAPLES-DR (198 images) | MA, HE, EX, CWS, NV | Annotations: https://doi.org/10.6084/m9.figshare.24328660 ; images need MESSIDOR (https://www.adcis.net/en/third-party/messidor/). Combine and export with `pip install maples-dr` |
| `IDRiD/` | IDRiD official copy | MA, HE, EX, SE | Free IEEE login, if the torrent fails: https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid |
EOF
  info "Wrote $DATA_ROOT/MANUAL_ACCESS.md (datasets needing forms or licences)"
}

# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
check_tools() {
  local tool
  for tool in unzip tar; do have "$tool" || warn "Missing tool: $tool"; done
  have wget || have curl || warn "Missing tool: wget or curl"
  have aria2c || warn "aria2c not found: IDRiD/DIARETDB1 torrents unavailable (apt install aria2)"
  have gdown  || warn "gdown not found: DDR unavailable (pip install gdown)"
}

main() {
  echo "=== Run started $(date -Iseconds) ===" >> "$LOG"
  info "Data root: $DATA_ROOT"
  info "Datasets:  ${SELECTED[*]}"
  check_tools

  local dataset
  for dataset in "${SELECTED[@]}"; do
    if [[ " ${ALL_DATASETS[*]} " != *" $dataset "* ]]; then
      warn "Unknown dataset '$dataset' (valid: ${ALL_DATASETS[*]})"; STATUS[$dataset]="unknown"; continue
    fi
    echo; info "──────── $dataset ────────"
    if "download_$dataset"; then STATUS[$dataset]="ok"; else STATUS[$dataset]="FAILED"; fi
  done

  write_manual_access_notes

  echo; info "──────── Summary ────────"
  for dataset in "${SELECTED[@]}"; do
    if [[ "${STATUS[$dataset]}" == "ok" ]]; then ok "$dataset"; else fail "$dataset (${STATUS[$dataset]}), see $LOG"; fi
  done
  info "Disk usage:"; du -sh "$DATA_ROOT"/*/ 2>/dev/null | tee -a "$LOG"
}

main
