#!/usr/bin/env bash
set -euo pipefail

# Sync local /mnt/share/timelyRT-reprod to remote K500SM host-mounted workspace
REMOTE_HOST="${TIMELY_REMOTE_HOST:-node11-cf}"
REMOTE_DIR="${TIMELY_REMOTE_DIR:-/data/timelyrt_reprod}"
LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[sync_to_dcu] Syncing ${LOCAL_DIR} -> ${REMOTE_HOST}:${REMOTE_DIR}"
ssh "${REMOTE_HOST}" "mkdir -p ${REMOTE_DIR}"

# Use tar over ssh (works cleanly even if rsync is absent on remote)
tar -C "${LOCAL_DIR}" \
    --exclude='.git' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='build' \
    --exclude='generated' \
    --exclude='logs/raw' \
    --exclude='logs/results' \
    --exclude='*.o' \
    --exclude='*.so' \
    --exclude='*.hsaco' \
    -czf - . | ssh "${REMOTE_HOST}" "tar -C ${REMOTE_DIR} -xzf -"

echo "[sync_to_dcu] Done."
