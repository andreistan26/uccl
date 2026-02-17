#!/bin/bash
set -euo pipefail

# Usage: ./run_nccl_test.sh <rank:0|1> [uccl|nccl]

if [[ -z "${UCCL_HOME:-}" ]]; then
  echo "UCCL_HOME env var is not set"
  exit 1
fi

ulimit -l unlimited
ulimit -s unlimited

source "$UCCL_HOME/scripts/shared.sh"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <rank:0|1> [uccl|nccl]"
  exit 1
fi

RANK="$1"
TEST="${2:-uccl}"

if [[ "$RANK" != "0" && "$RANK" != "1" ]]; then
  echo "Rank must be 0 or 1"
  exit 1
fi

NUM_PROCS=2
NUM_GPUS_PER_PROC=3

CTRL_NIC="${UCCL_TEST_OOB_IFACE:-bond0.33}"
TOPO_PORT="${UCCL_TEST_TOPO_PORT:-10000}"
MASTER_PORT="${UCCL_TEST_MASTER_PORT:-8282}"
STATE_TAG="${UCCL_TEST_TAG:-manual}"
STATE_DIR="${UCCL_HOME}/collective/rdma/tests/.state/${STATE_TAG}"
TIMEOUT_SEC="${UCCL_TEST_TIMEOUT_SEC:-180}"
DRY_RUN="${UCCL_TEST_DRY_RUN:-0}"
ALLOW_PXB="${UCCL_TEST_ALLOW_PXB:-1}"
DISABLE_HCA_LOOKUP="${UCCL_TEST_DISABLE_HCA_LOOKUP:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEMPLATE_FILE="${SCRIPT_DIR}/topology.template"
TOPO_FILE="${STATE_DIR}/topology.json"
MASTER_FILE="${STATE_DIR}/master_addr.txt"
NODE_FILE="${STATE_DIR}/node_${RANK}.ip"

NCCL_PATH="${UCCL_HOME}/thirdparty/nccl/build/lib"

NUM_CHANNELS=2
P2P_NET_CHUNKSIZE=524288
BUFFSIZE=8388608
CHANNELS_NET_PEER=2
ALGO="${UCCL_TEST_NCCL_ALGO:-}"
NUM_QPS_PER_CONNECTION=2
SPLIT_DATA_ON_QPS=1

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

local_ip() {
  ip -o -4 addr show dev "$1" 2>/dev/null | awk '{split($4,a,"/"); print a[1]; exit}'
}

LOCAL_IP="$(local_ip "$CTRL_NIC")"
if [[ -z "$LOCAL_IP" ]]; then
  echo "Could not get IPv4 on ${CTRL_NIC}"
  exit 1
fi
if [[ ! -f "$TEMPLATE_FILE" ]]; then
  echo "Missing template file: $TEMPLATE_FILE"
  exit 1
fi

mkdir -p "$STATE_DIR"
echo "$LOCAL_IP" > "$NODE_FILE"

if [[ "$RANK" == "0" ]]; then
  echo "${LOCAL_IP}:${MASTER_PORT}" > "$MASTER_FILE"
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
MASTER_ADDR="$(cat "$MASTER_FILE")"

# Build active HCA map: mlxX -> mlxX:port
if [[ "$DISABLE_HCA_LOOKUP" == "1" ]]; then
  HCA_NAMES="${UCCL_TEST_HCA_NAMES:-${NCCL_IB_HCA:-}}"
elif [[ -n "${UCCL_TEST_HCA_NAMES:-}" ]]; then
  HCA_NAMES="$UCCL_TEST_HCA_NAMES"
else
  declare -A ACTIVE_HCA_PORT
  shopt -s nullglob
  for state_file in /sys/class/infiniband/*/ports/*/state; do
    [[ -f "$state_file" ]] || continue
    state_val="$(tr -d '\n' < "$state_file" 2>/dev/null || true)"
    if [[ "$state_val" == *"ACTIVE"* || "$state_val" == 4:* ]]; then
      hca="$(basename "$(dirname "$(dirname "$(dirname "$state_file")")")")"
      port="$(basename "$(dirname "$state_file")")"
      if [[ -n "$hca" && "$hca" != "ports" && -z "${ACTIVE_HCA_PORT[$hca]+x}" ]]; then
        ACTIVE_HCA_PORT["$hca"]="${hca}:${port}"
      fi
    fi
  done
  shopt -u nullglob

  if (( ${#ACTIVE_HCA_PORT[@]} == 0 )); then
    echo "No Active IB interfaces found"
    echo "Debug states:"
    for s in /sys/class/infiniband/*/ports/*/state; do
      [[ -f "$s" ]] || continue
      echo "  $s => $(cat "$s" 2>/dev/null || true)"
    done
    exit 1
  fi

  mapfile -t ACTIVE_HCAS < <(printf "%s\n" "${!ACTIVE_HCA_PORT[@]}" | sort)
  ACTIVE_HCAS_CSV="$(IFS=,; echo "${ACTIVE_HCAS[*]}")"

  MAP_ERR_FILE="${STATE_DIR}/gpu_nic_map.err"
  : > "$MAP_ERR_FILE"
  if ! mapfile -t GPU_HCA_BASE < <(
    nvidia-smi topo -m | awk -v ngpu="$NUM_GPUS_PER_PROC" -v active_csv="$ACTIVE_HCAS_CSV" -v allow_pxb="$ALLOW_PXB" '
      BEGIN {
        split(active_csv, a, ",");
        for (i in a) if (a[i] != "") active[a[i]] = 1;
      }
      # Example: "NIC0: mlx5_0"
      $1 ~ /^NIC[0-9]+:$/ {
        nic_alias = substr($1, 1, length($1) - 1);
        for (i = 2; i <= NF; i++) {
          if ($i ~ /^(mlx|ib)[0-9_]+$/) {
            nic_to_hca[nic_alias] = $i;
            break;
          }
        }
        next;
      }
      !header && $1 == "GPU0" {
        ncols = 0;
        for (i = 2; i <= NF; i++) {
          c = $i;
          if (c ~ /^(mlx|ib)[0-9_]+$/ || c ~ /^NIC[0-9]+$/) {
            ncols++;
            nic_col_name[ncols] = c;
            nic_col_idx[ncols] = i;
          }
        }
        if (ncols > 0) header = 1;
        next;
      }
      header && $1 ~ /^GPU[0-9]+$/ {
        g = substr($1, 4) + 0;
        if (g >= ngpu) next;
        seen_gpu[g] = 1;
        for (n = 1; n <= ncols; n++) {
          idx = nic_col_idx[n];
          col = nic_col_name[n];
          if (idx <= NF) link[g, col] = $idx;
        }
      }
      END {
        if (!header) {
          print "Could not parse NIC columns from nvidia-smi topo -m" > "/dev/stderr";
          exit 3;
        }
        for (g = 0; g < ngpu; g++) {
          if (!(g in seen_gpu)) {
            printf("Missing topology row for GPU%d\n", g) > "/dev/stderr";
            exit 4;
          }
          chosen = "";
          phb_choice = "";
          pxb_choice = "";
          for (n = 1; n <= ncols; n++) {
            col = nic_col_name[n];
            hca = col;
            if (col in nic_to_hca) hca = nic_to_hca[col];
            if (!(hca in active)) continue;
            lnk = link[g, col];
            if (lnk == "PIX" && !(hca in used)) {
              chosen = hca;
              break;
            }
            if (lnk == "PHB" && phb_choice == "" && !(hca in used)) {
              phb_choice = hca;
            }
            if (allow_pxb == 1 && lnk == "PXB" && pxb_choice == "" && !(hca in used)) {
              pxb_choice = hca;
            }
          }
          if (chosen == "") chosen = phb_choice;
          if (chosen == "" && allow_pxb == 1) chosen = pxb_choice;
          if (chosen == "") {
            if (allow_pxb == 1) {
              printf("GPU%d has no Active NIC with PIX/PHB/PXB\n", g) > "/dev/stderr";
            } else {
              printf("GPU%d has no Active NIC with PIX/PHB\n", g) > "/dev/stderr";
            }
            exit 2;
          }
          used[chosen] = 1;
          print g " " chosen;
        }
      }
    ' 2>"$MAP_ERR_FILE"
  ); then
    echo "Failed to map GPUs to Active NICs via nvidia-smi topo -m"
    if [[ -s "$MAP_ERR_FILE" ]]; then
      echo "Reason:"
      cat "$MAP_ERR_FILE"
    fi
    echo "---- nvidia-smi topo -m ----"
    nvidia-smi topo -m || true
    echo "----------------------------"
    exit 1
  fi

  if (( ${#GPU_HCA_BASE[@]} != NUM_GPUS_PER_PROC )); then
    echo "Expected ${NUM_GPUS_PER_PROC} GPU->NIC mappings, got ${#GPU_HCA_BASE[@]}"
    exit 1
  fi

  declare -a HCA_BY_GPU
  for line in "${GPU_HCA_BASE[@]}"; do
    g="${line%% *}"
    hca_base="${line#* }"
    HCA_BY_GPU[$g]="${ACTIVE_HCA_PORT[$hca_base]}"
  done

  HCA_NAMES=""
  for ((g = 0; g < NUM_GPUS_PER_PROC; g++)); do
    if [[ -z "${HCA_BY_GPU[$g]:-}" ]]; then
      echo "Missing NIC mapping for GPU${g}"
      exit 1
    fi
    if [[ -n "$HCA_NAMES" ]]; then
      HCA_NAMES+=","
    fi
    HCA_NAMES+="${HCA_BY_GPU[$g]}"
  done
fi

if [[ "$TEST" == "nccl" ]]; then
  PLUGIN_PATH=""
elif [[ "$TEST" == "uccl" ]]; then
  PLUGIN_PATH="uccl"
  export LD_LIBRARY_PATH="${UCCL_HOME}/collective/rdma:${LD_LIBRARY_PATH:-}"
else
  echo "Unsupported test type: $TEST"
  exit 1
fi

echo "Rank=$RANK local_ip=$LOCAL_IP master=$MASTER_ADDR"
echo "NCCL_IB_HCA=$HCA_NAMES"
echo "UCCL_TOPO_FILE=$TOPO_FILE"

if [[ "$DRY_RUN" == "1" ]]; then
  echo "UCCL_TEST_DRY_RUN=1, skipping nccl_reduce_multi launch"
  echo "---- Rendered topology ----"
  cat "$TOPO_FILE"
  echo "---------------------------"
  exit 0
fi

export UCCL_TOPO_FILE="$TOPO_FILE"
export NCCL_IB_DISABLE=0
export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME="$CTRL_NIC"
export NCCL_IB_HCA="$HCA_NAMES"
export NCCL_IB_QPS_PER_CONNECTION="$NUM_QPS_PER_CONNECTION"
export NCCL_IB_SPLIT_DATA_ON_QPS="$SPLIT_DATA_ON_QPS"
export NCCL_IB_PCI_RELAXED_ORDERING=1
export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0
export NCCL_IB_GID_INDEX=3
if [[ -n "$ALGO" ]]; then
  export NCCL_ALGO="$ALGO"
else
  unset NCCL_ALGO
fi
export NCCL_MAX_NCHANNELS="$NUM_CHANNELS"
export NCCL_MIN_NCHANNELS="$NUM_CHANNELS"
export NCCL_IGNORE_CPU_AFFINITY=1
export NCCL_SOCKET_NTHREADS=2
export NCCL_NCHANNELS_PER_NET_PEER="$CHANNELS_NET_PEER"
export NCCL_P2P_NET_CHUNKSIZE="$P2P_NET_CHUNKSIZE"
export NCCL_BUFFSIZE="$BUFFSIZE"
export NCCL_DMABUF_ENABLE=1
export LD_LIBRARY_PATH="$NCCL_PATH:${LD_LIBRARY_PATH:-}"
export NCCL_IB_MERGE_NICS=0
export NCCL_NVLS_ENABLE=0
export NCCL_CROSS_NIC=2
export NCCL_PXN_DISABLE=1
if [[ -n "$PLUGIN_PATH" ]]; then
  export NCCL_NET_PLUGIN="$PLUGIN_PATH"
else
  unset NCCL_NET_PLUGIN
fi
export UCCL_PIN_TO_NUMA=0
export UCCL_NUM_ENGINES=1

NCCL_DEBUG=INFO GLOG_v=4 "${SCRIPT_DIR}/nccl_reduce_multi" \
  -m "$MASTER_ADDR" \
  -n "$NUM_GPUS_PER_PROC" \
  -N "$NUM_PROCS" \
  -r "$RANK"
