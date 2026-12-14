#!/usr/bin/env bash
set -euo pipefail

# Launch dedicated TimelyRT DTK 26.04 container on K500SM mounting host code & /data/models
REMOTE_HOST="${TIMELY_REMOTE_HOST:-node11-cf}"
CONTAINER="${TIMELY_CONTAINER:-timelyrt_k500sm}"
IMAGE="${TIMELY_IMAGE:?Please set TIMELY_IMAGE to your Hygon DTK 26.04 container image}"
REMOTE_DIR="${TIMELY_REMOTE_DIR:-/data/timelyrt_reprod}"

ssh "${REMOTE_HOST}" bash -s <<EOF
set -euo pipefail
mkdir -p ${REMOTE_DIR}
if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
    if [ "\$(docker inspect -f '{{.State.Running}}' ${CONTAINER})" != "true" ]; then
        docker start ${CONTAINER}
    fi
    echo "[setup_dcu_env] Container ${CONTAINER} already running."
else
    docker run -d \
        --name "${CONTAINER}" \
        --network host \
        --ipc host \
        --shm-size 64g \
        --cap-add=SYS_PTRACE \
        --security-opt seccomp=unconfined \
        --device=/dev/kfd \
        --device=/dev/mkfd \
        --device=/dev/dri \
        -v "${REMOTE_DIR}:/workspace/timelyrt_reprod" \
        -v "/data/models:/models" \
        -v "/opt/hyhal:/opt/hyhal:ro" \
        "${IMAGE}" \
        bash -c "sleep infinity"
    echo "[setup_dcu_env] Started container ${CONTAINER} from ${IMAGE}."
fi
docker exec "${CONTAINER}" bash -lc "which hipcc g++ rustc python3; python3 -c 'import torch, triton; print(\"DCUs:\", torch.cuda.device_count(), torch.cuda.get_device_name(0), \"torch:\", torch.__version__, \"triton:\", triton.__version__)'"
EOF
