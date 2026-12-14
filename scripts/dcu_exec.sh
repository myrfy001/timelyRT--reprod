#!/usr/bin/env bash
set -euo pipefail

# Execute a command inside the host-mounted TimelyRT DTK container on K500SM
REMOTE_HOST="${TIMELY_REMOTE_HOST:-node11-cf}"
CONTAINER="${TIMELY_CONTAINER:-timelyrt_k500sm}"
WORKDIR="${TIMELY_CONTAINER_WORKDIR:-/workspace/timelyrt_reprod}"

if [ $# -eq 0 ]; then
    echo "Usage: $0 <command>" >&2
    exit 1
fi

CMD="$*"
ssh "${REMOTE_HOST}" "docker exec -w ${WORKDIR} -e PYTHONPATH=${WORKDIR}/src ${CONTAINER} bash -lc $(printf '%q' "${CMD}")"
