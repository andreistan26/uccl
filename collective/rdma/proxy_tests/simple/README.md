# Proxy Simple Test (Direct Transport)

This test validates proxy forwarding without NCCL/plugin bootstrap.
It uses DMA-BUF registration (`uccl_regmr_dmabuf`) for both sender and receiver buffers.

Scenario:
- 2 nodes, 2 GPUs per node.
- Rank/node mapping:
  - rank 0: `A1=gpu0`, `A2=gpu1`
  - rank 1: `B1=gpu0`, `B2=gpu1`
- Rail mapping in topology:
  - `A1,B1 -> rail 0`
  - `A2,B2 -> rail 1`
- Data path under test:
  - sender on `A1` calls `uccl_connect_proxy` to `B2`
  - `B2` calls `uccl_accept_proxy` and validates payload correctness

## Files

- `proxy_connect_simple.cc`: direct transport test binary.
- `run_proxy_test.sh`: per-rank runner for `mpirun`/`srun` environments.
- `topology.template`: topology JSON template rendered at runtime.
- `Makefile`: builds `proxy_connect_simple`.

## Build

```bash
export UCCL_HOME=/path/to/uccl
cd $UCCL_HOME/collective/rdma
make -j              # builds librdma.a (required)
cd proxy_tests/simple
make -j
```

## Run without MPI (manual rank mode, like `tests/`)

Run one process on each node, same `UCCL_HOME` + shared state dir/tag:

```bash
# node A
cd $UCCL_HOME/collective/rdma/proxy_tests/simple
UCCL_TEST_TAG=proxy_manual ./run_proxy_test.sh 0

# node B
cd $UCCL_HOME/collective/rdma/proxy_tests/simple
UCCL_TEST_TAG=proxy_manual ./run_proxy_test.sh 1
```

## Run with mpirun (inside Slurm allocation)

The script auto-detects rank from `OMPI_COMM_WORLD_RANK`, `PMI_RANK`, or `SLURM_PROCID` when rank is not passed as an argument.

```bash
cd $UCCL_HOME/collective/rdma/proxy_tests/simple
mpirun -np 2 -N 1 ./run_proxy_test.sh
```

## Useful env vars

- `UCCL_TEST_OOB_IFACE` (default: `bond0.33`)
- `UCCL_TEST_TOPO_PORT` (default: `10000`)
- `UCCL_TEST_OOB_PORT` (default: `19000`)
- `UCCL_TEST_READY_PORT` (default: `19001`)
- `UCCL_TEST_MSG_BYTES` (default: `4194304`)
- `UCCL_TEST_SENDER_GPU` (default: `0`)
- `UCCL_TEST_RECEIVER_GPU` (default: `1`)
- `UCCL_TEST_HCA_NAMES` (optional override for `NCCL_IB_HCA`)
- `UCCL_TEST_STRICT_PROXY_MARKERS` (default: `1`)
- `UCCL_TEST_DRY_RUN` (default: `0`)

## Pass criteria

- rank0 log contains:
  - `DMABUF_REGISTRATION=1 role=sender`
  - `PROXY_FLOW_ACTIVE=1`
  - `SEND_COMPLETED=1`
  - and (strict mode) proxy logs: `Redirecting connection`, `Choosing proxy peer`
- rank1 log contains:
  - `DMABUF_REGISTRATION=1 role=receiver`
  - `DATA_VERIFIED=1`
