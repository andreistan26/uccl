#!/bin/bash
set -euo pipefail

# Usage:
#   Manual per-node mode (like tests/run_nccl_test.sh):
#     ./run_proxy_test.sh <rank:0|1>
#   MPI/Slurm mode:
#     mpirun -np 2 -N 1 ./run_proxy_test.sh

if [[ -z "${UCCL_HOME:-}" ]]; then
  echo "UCCL_HOME env var is not set"
  exit 1
fi

source "$UCCL_HOME/scripts/shared.sh"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEMPLATE_FILE="${SCRIPT_DIR}/topology.template"
BINARY="${SCRIPT_DIR}/proxy_connect_multi_sender"

CTRL_NIC="${UCCL_TEST_OOB_IFACE:-bond0.33}"
TOPO_PORT="${UCCL_TEST_TOPO_PORT:-10000}"
OOB_PORT="${UCCL_TEST_OOB_PORT:-19000}"
READY_PORT="${UCCL_TEST_READY_PORT:-19001}"
TIMEOUT_SEC="${UCCL_TEST_TIMEOUT_SEC:-180}"
STATE_TAG="${UCCL_TEST_TAG:-manual}"
STATE_DIR="${SCRIPT_DIR}/.state/${STATE_TAG}"
MSG_BYTES="${UCCL_TEST_MSG_BYTES:-4194304}"
NUM_SENDS="${UCCL_TEST_NUM_SENDS:-16}"
SENDER_GPU0="${UCCL_TEST_SENDER_GPU0:-1}"
SENDER_GPU1="${UCCL_TEST_SENDER_GPU1:-2}"
RECEIVER_GPU="${UCCL_TEST_RECEIVER_GPU:-0}"
STRICT_PROXY_MARKERS="${UCCL_TEST_STRICT_PROXY_MARKERS:-1}"
DRY_RUN="${UCCL_TEST_DRY_RUN:-0}"

mkdir -p "$STATE_DIR"

wait_for_file() {
  local path="$1"
  local waited=0
  while [[ ! -s "$path" ]]; do
    sleep 1
    waited=$((waited + 1))
    if (( waited >= TIMEOUT_SEC )); then
      echo "Timed out waiting for $path"
      exit 1
    fi
  done
}

local_ip_for_iface() {
  local iface="$1"
  ip -o -4 addr show dev "$iface" 2>/dev/null | awk '{split($4,a,"/"); print a[1]; exit}'
}

detect_rank() {
  if [[ -n "${OMPI_COMM_WORLD_RANK:-}" ]]; then
    echo "$OMPI_COMM_WORLD_RANK"
    return
  fi
  if [[ -n "${PMI_RANK:-}" ]]; then
    echo "$PMI_RANK"
    return
  fi
  if [[ -n "${SLURM_PROCID:-}" ]]; then
    echo "$SLURM_PROCID"
    return
  fi
  if [[ $# -ge 1 ]]; then
    echo "$1"
    return
  fi
  echo ""
}

detect_world_size() {
  if [[ -n "${OMPI_COMM_WORLD_SIZE:-}" ]]; then
    echo "$OMPI_COMM_WORLD_SIZE"
    return
  fi
  if [[ -n "${PMI_SIZE:-}" ]]; then
    echo "$PMI_SIZE"
    return
  fi
  if [[ -n "${SLURM_NTASKS:-}" ]]; then
    echo "$SLURM_NTASKS"
    return
  fi
  echo ""
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage:"
  echo "  $0 <rank:0|1>            # manual per-node mode"
  echo "  mpirun -np 2 -N 1 $0     # MPI/Slurm mode"
  exit 0
fi

RANK_SOURCE="env"
if [[ $# -ge 1 ]]; then
  RANK="$1"
  RANK_SOURCE="arg"
else
  RANK="$(detect_rank)"
fi
WORLD_SIZE="$(detect_world_size)"

if [[ -z "$RANK" ]]; then
  echo "Could not detect rank from OMPI/PMI/SLURM env vars."
  echo "Run this script under mpirun/srun, or pass rank as positional arg (0 or 1)."
  exit 1
fi

if [[ "$RANK" != "0" && "$RANK" != "1" ]]; then
  echo "This test requires exactly 2 ranks; got rank=$RANK"
  exit 1
fi

if [[ "$RANK_SOURCE" == "env" && -n "$WORLD_SIZE" && "$WORLD_SIZE" != "2" ]]; then
  echo "This test expects world size 2; got $WORLD_SIZE"
  exit 1
fi

if [[ ! -f "$TEMPLATE_FILE" ]]; then
  echo "Missing topology template: $TEMPLATE_FILE"
  exit 1
fi

if [[ ! -x "$BINARY" ]]; then
  echo "Missing binary: $BINARY"
  echo "Build first: (cd ${SCRIPT_DIR} && make)"
  exit 1
fi

LOCAL_IP="$(local_ip_for_iface "$CTRL_NIC")"
if [[ -z "$LOCAL_IP" ]]; then
  LOCAL_IP="$(hostname -I | awk '{print $1}')"
fi
if [[ -z "$LOCAL_IP" ]]; then
  echo "Could not determine local IPv4 address"
  exit 1
fi

NODE_FILE="${STATE_DIR}/node_${RANK}.ip"
MASTER_FILE="${STATE_DIR}/master_addr.txt"
TOPO_FILE="${STATE_DIR}/topology.json"
LOG_FILE="${STATE_DIR}/rank_${RANK}.log"

echo "$LOCAL_IP" > "$NODE_FILE"

if [[ "$RANK" == "0" ]]; then
  echo "$LOCAL_IP" > "$MASTER_FILE"
  wait_for_file "${STATE_DIR}/node_0.ip"
  wait_for_file "${STATE_DIR}/node_1.ip"
  NODE0_IP="$(cat "${STATE_DIR}/node_0.ip")"
  NODE1_IP="$(cat "${STATE_DIR}/node_1.ip")"
  sed \
    -e "s/__NODE0_IP__/${NODE0_IP}/g" \
    -e "s/__NODE1_IP__/${NODE1_IP}/g" \
    -e "s/__TOPO_PORT__/${TOPO_PORT}/g" \
    "$TEMPLATE_FILE" > "$TOPO_FILE"
fi

wait_for_file "$MASTER_FILE"
wait_for_file "$TOPO_FILE"

MASTER_IP="$(cat "$MASTER_FILE")"

echo "rank=$RANK local_ip=$LOCAL_IP master_ip=$MASTER_IP"
echo "topology_file=$TOPO_FILE"

if [[ "$DRY_RUN" == "1" ]]; then
  echo "UCCL_TEST_DRY_RUN=1, skipping proxy_connect_multi_sender"
  echo "---- rendered topology ----"
  cat "$TOPO_FILE"
  echo "---------------------------"
  exit 0
fi

export UCCL_TOPO_FILE="$TOPO_FILE"
export NCCL_SOCKET_IFNAME="$CTRL_NIC"
if [[ -n "${UCCL_TEST_HCA_NAMES:-}" ]]; then
  export NCCL_IB_HCA="$UCCL_TEST_HCA_NAMES"
fi
export GLOG_v="${GLOG_v:-3}"
export GLOG_logtostderr="${GLOG_logtostderr:-1}"
export UCCL_PIN_TO_NUMA="${UCCL_PIN_TO_NUMA:-0}"
export UCCL_NUM_ENGINES="${UCCL_NUM_ENGINES:-1}"

EXPECTED_TOTAL=$((NUM_SENDS * 2))

echo "running rank=$RANK sender_gpus=${SENDER_GPU0},${SENDER_GPU1} receiver_gpu=$RECEIVER_GPU bytes=$MSG_BYTES num_sends=$NUM_SENDS"

"$BINARY" \
  --rank="$RANK" \
  --rank0_ip="$MASTER_IP" \
  --oob_port="$OOB_PORT" \
  --ready_port="$READY_PORT" \
  --message_bytes="$MSG_BYTES" \
  --num_sends="$NUM_SENDS" \
  --sender_gpu0="$SENDER_GPU0" \
  --sender_gpu1="$SENDER_GPU1" \
  --receiver_gpu="$RECEIVER_GPU" \
  2>&1 | tee "$LOG_FILE"

if [[ "$RANK" == "0" ]]; then
  grep -q "PROXY_FLOW_ACTIVE=1 sender_gpu=${SENDER_GPU0}" "$LOG_FILE" || {
    echo "Missing PROXY_FLOW_ACTIVE marker for sender_gpu=${SENDER_GPU0}"
    exit 1
  }
  grep -q "PROXY_FLOW_ACTIVE=1 sender_gpu=${SENDER_GPU1}" "$LOG_FILE" || {
    echo "Missing PROXY_FLOW_ACTIVE marker for sender_gpu=${SENDER_GPU1}"
    exit 1
  }
  grep -q "DMABUF_REGISTRATION=1 role=sender sender_gpu=${SENDER_GPU0}" "$LOG_FILE" || {
    echo "Missing sender DMA-BUF registration marker for sender_gpu=${SENDER_GPU0}"
    exit 1
  }
  grep -q "DMABUF_REGISTRATION=1 role=sender sender_gpu=${SENDER_GPU1}" "$LOG_FILE" || {
    echo "Missing sender DMA-BUF registration marker for sender_gpu=${SENDER_GPU1}"
    exit 1
  }

  SEND_COUNT="$(grep -c "SEND_COMPLETED=1" "$LOG_FILE" || true)"
  if [[ "$SEND_COUNT" != "$EXPECTED_TOTAL" ]]; then
    echo "Expected ${EXPECTED_TOTAL} SEND_COMPLETED markers, got ${SEND_COUNT}"
    exit 1
  fi

  grep -q "ALL_SENDS_COMPLETED=1" "$LOG_FILE" || {
    echo "Missing ALL_SENDS_COMPLETED marker in rank0 log"
    exit 1
  }

  if [[ "$STRICT_PROXY_MARKERS" == "1" ]]; then
    CHOOSE_COUNT="$(grep -c "Choosing proxy peer" "$LOG_FILE" || true)"
    if (( CHOOSE_COUNT < 2 )); then
      echo "Strict check failed: expected >=2 'Choosing proxy peer' markers, got ${CHOOSE_COUNT}"
      exit 1
    fi

    UNIQUE_PROXY_COUNT="$(grep "Choosing proxy peer" "$LOG_FILE" | sed -E 's/.*peer_id=([0-9]+).*/\1/' | sort -u | wc -l | tr -d ' ')"
    if [[ "$UNIQUE_PROXY_COUNT" != "1" ]]; then
      echo "Strict check failed: senders did not choose the same proxy (unique proxy ids=${UNIQUE_PROXY_COUNT})"
      exit 1
    fi
  fi
else
  RECV_DMABUF_COUNT="$(grep -c "DMABUF_REGISTRATION=1 role=receiver" "$LOG_FILE" || true)"
  if [[ "$RECV_DMABUF_COUNT" != "2" ]]; then
    echo "Expected 2 receiver DMA-BUF registration markers, got ${RECV_DMABUF_COUNT}"
    exit 1
  fi

  grep -q "DATA_VERIFIED=1 sender_gpu=${SENDER_GPU0}" "$LOG_FILE" || {
    echo "Missing DATA_VERIFIED marker for sender_gpu=${SENDER_GPU0}"
    exit 1
  }
  grep -q "DATA_VERIFIED=1 sender_gpu=${SENDER_GPU1}" "$LOG_FILE" || {
    echo "Missing DATA_VERIFIED marker for sender_gpu=${SENDER_GPU1}"
    exit 1
  }

  VERIFY_COUNT="$(grep -c "DATA_VERIFIED=1" "$LOG_FILE" || true)"
  if [[ "$VERIFY_COUNT" != "$EXPECTED_TOTAL" ]]; then
    echo "Expected ${EXPECTED_TOTAL} DATA_VERIFIED markers, got ${VERIFY_COUNT}"
    exit 1
  fi

  grep -q "ALL_RECEIVES_VERIFIED=1" "$LOG_FILE" || {
    echo "Missing ALL_RECEIVES_VERIFIED marker in rank1 log"
    exit 1
  }
fi

echo "rank=$RANK test checks passed"
