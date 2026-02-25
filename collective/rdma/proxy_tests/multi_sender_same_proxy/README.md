# Proxy Multi-Sender Same-Proxy Test

This test extends `proxy_tests/simple` to validate:
- two senders on rank 0 (`gpu1`, `gpu2` by default, both on rail 1),
- both sender flows choosing the same local proxy (`gpu0` on rail 0),
- forwarding to one remote receiver (`gpu0` on rank 1),
- multiple send iterations per sender (`num_sends`, parameterized).

Scenario:
- 2 nodes, 3 GPUs per node.
- Rail mapping on each node:
  - `gpu0 -> rail 0`
  - `gpu1,gpu2 -> rail 1`
- Data path under test:
  - rank0 sender `gpu1` calls `uccl_connect_proxy(..., remote gpu0)`
  - rank0 sender `gpu2` calls `uccl_connect_proxy(..., remote gpu0)`
  - both choose local proxy `gpu0` (strict log check in runner)
  - rank1 receiver `gpu0` accepts two flows and verifies all payloads.

## Files

- `proxy_connect_multi_sender.cc`: test binary.
- `run_proxy_test.sh`: per-rank runner for `mpirun`/`srun` environments.
- `topology.template`: 3-GPU rail layout template rendered at runtime.
- `Makefile`: builds `proxy_connect_multi_sender`.

## Build

```bash
export UCCL_HOME=/path/to/uccl
cd $UCCL_HOME/collective/rdma
make -j
cd proxy_tests/multi_sender_same_proxy
make -j
```

## Run without MPI (manual rank mode)

```bash
# node A (rank 0)
cd $UCCL_HOME/collective/rdma/proxy_tests/multi_sender_same_proxy
UCCL_TEST_TAG=proxy_multi_manual ./run_proxy_test.sh 0

# node B (rank 1)
cd $UCCL_HOME/collective/rdma/proxy_tests/multi_sender_same_proxy
UCCL_TEST_TAG=proxy_multi_manual ./run_proxy_test.sh 1
```

## Run with mpirun

```bash
cd $UCCL_HOME/collective/rdma/proxy_tests/multi_sender_same_proxy
mpirun -np 2 -N 1 ./run_proxy_test.sh
```

## Useful env vars

- `UCCL_TEST_OOB_IFACE` (default: `bond0.33`)
- `UCCL_TEST_TOPO_PORT` (default: `10000`)
- `UCCL_TEST_OOB_PORT` (default: `19000`)
- `UCCL_TEST_READY_PORT` (default: `19001`)
- `UCCL_TEST_MSG_BYTES` (default: `4194304`)
- `UCCL_TEST_NUM_SENDS` (default: `16`)
- `UCCL_TEST_SENDER_GPU0` (default: `1`)
- `UCCL_TEST_SENDER_GPU1` (default: `2`)
- `UCCL_TEST_RECEIVER_GPU` (default: `0`)
- `UCCL_TEST_HCA_NAMES` (optional override for `NCCL_IB_HCA`)
- `UCCL_TEST_STRICT_PROXY_MARKERS` (default: `1`)
- `UCCL_TEST_DRY_RUN` (default: `0`)

## Pass criteria

- rank0 log contains:
  - `PROXY_FLOW_ACTIVE=1 sender_gpu=...` for both senders,
  - sender DMA-BUF registration markers for both,
  - `SEND_COMPLETED=1` count equals `2 * num_sends`,
  - `ALL_SENDS_COMPLETED=1`,
  - (strict mode) `Choosing proxy peer` indicates a single unique proxy peer id.
- rank1 log contains:
  - two receiver DMA-BUF registration markers,
  - `DATA_VERIFIED=1` for both sender gpus,
  - `DATA_VERIFIED=1` count equals `2 * num_sends`,
  - `ALL_RECEIVES_VERIFIED=1`.
