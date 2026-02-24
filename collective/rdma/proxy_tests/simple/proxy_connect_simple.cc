#include "transport.h"

#ifndef __HIP_PLATFORM_AMD__
#include <cuda_runtime.h>
#else
#include "hip/hip_runtime.h"
#endif

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

using namespace uccl;

#define CUDACHECK(cmd)                                                          \
  do {                                                                          \
    cudaError_t e = (cmd);                                                      \
    if (e != cudaSuccess) {                                                     \
      LOG(FATAL) << "CUDA failure " << __FILE__ << ":" << __LINE__ << " '"   \
                 << cudaGetErrorString(e) << "'";                              \
    }                                                                           \
  } while (0)

DEFINE_int32(rank, -1, "Global rank. Must be 0 or 1.");
DEFINE_string(rank0_ip, "", "IPv4 address of rank 0 node for OOB exchange.");
DEFINE_uint32(oob_port, 19000, "TCP port for initial OOB exchange.");
DEFINE_uint32(ready_port, 19001, "TCP port for sender/receiver ready barrier.");
DEFINE_uint64(message_bytes, 4ULL << 20, "Message size in bytes.");
DEFINE_int32(sender_gpu, 0, "Sender GPU index on rank 0 (A1). ");
DEFINE_int32(receiver_gpu, 1, "Receiver GPU index on rank 1 (B2). ");
DEFINE_uint32(retry_sleep_us, 200, "Sleep between send retries when queue is full.");

struct OobInfo {
  uint32_t ip_u32;
  uint16_t p2p_port;
  int32_t rdma_dev;
  uint16_t topo_peer_id;
};
static_assert(std::is_trivially_copyable<OobInfo>::value,
              "OobInfo must be trivially copyable");

static void fill_pattern(std::vector<uint8_t>* out) {
  for (size_t i = 0; i < out->size(); ++i) {
    (*out)[i] = static_cast<uint8_t>((i * 131 + 7) % 251);
  }
}

static bool verify_pattern(const std::vector<uint8_t>& got,
                           const std::vector<uint8_t>& expected,
                           size_t* bad_idx,
                           uint8_t* got_val,
                           uint8_t* exp_val) {
  if (got.size() != expected.size()) return false;
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i] != expected[i]) {
      if (bad_idx) *bad_idx = i;
      if (got_val) *got_val = got[i];
      if (exp_val) *exp_val = expected[i];
      return false;
    }
  }
  return true;
}

static void exchange_oob(int rank,
                         const std::string& rank0_ip,
                         uint16_t port,
                         OobInfo* local,
                         OobInfo* remote) {
  if (rank == 0) {
    listen_accept_exchange(port, local, sizeof(*local), remote, sizeof(*remote));
  } else {
    CHECK(!rank0_ip.empty()) << "rank0_ip must be set for rank 1";
    connect_exchange(port, rank0_ip, local, sizeof(*local), remote,
                     sizeof(*remote));
  }
}

static void sync_once(int rank, const std::string& rank0_ip, uint16_t port) {
  uint64_t local = 0xA11CE000ULL + static_cast<uint64_t>(rank);
  uint64_t remote = 0;
  if (rank == 0) {
    listen_accept_exchange(port, &local, sizeof(local), &remote, sizeof(remote));
  } else {
    connect_exchange(port, rank0_ip, &local, sizeof(local), &remote,
                     sizeof(remote));
  }
}

static OobInfo build_local_info(RDMAEndpoint* ep, int local_gpu) {
  OobInfo info = {};
  int dev = ep->get_best_dev_idx(local_gpu);
  info.ip_u32 = str_to_ip(ep->get_p2p_listen_ip(dev).c_str());
  info.p2p_port = ep->get_p2p_listen_port(dev);
  info.rdma_dev = dev;
  info.topo_peer_id = ep->get_local_topology_peer_id(local_gpu);
  return info;
}

static void initialize_endpoint_devs(RDMAEndpoint* ep, int sender_gpu,
                                     int receiver_gpu) {
  std::set<int> devs;
  devs.insert(ep->get_best_dev_idx(sender_gpu));
  devs.insert(ep->get_best_dev_idx(receiver_gpu));

  for (int dev : devs) {
    ep->initialize_engine_by_dev(dev, true /* enable p2p listen */);
  }
}

static int get_dmabuf_fd(void* ptr, size_t len) {
  int fd = -1;
#ifndef __HIP_PLATFORM_AMD__
  GPU_RT_CHECK(gpuMemGetHandleForAddressRange(
      &fd, ptr, len, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
#else
  (void)ptr;
  (void)len;
  LOG(FATAL) << "DMA-BUF test path is only implemented for CUDA in this test";
#endif
  CHECK_GE(fd, 0) << "Failed to get DMA-BUF FD";
  return fd;
}

int main(int argc, char** argv) {
  google::InitGoogleLogging(argv[0]);
  google::InstallFailureSignalHandler();
  gflags::ParseCommandLineFlags(&argc, &argv, true);

  CHECK(FLAGS_rank == 0 || FLAGS_rank == 1)
      << "--rank must be 0 or 1 (got " << FLAGS_rank << ")";
  CHECK_GT(FLAGS_message_bytes, 0u) << "--message_bytes must be > 0";
  CHECK_GE(FLAGS_sender_gpu, 0) << "--sender_gpu must be >= 0";
  CHECK_GE(FLAGS_receiver_gpu, 0) << "--receiver_gpu must be >= 0";

  int rank = FLAGS_rank;

  RDMAEndpoint ep(ucclParamNUM_ENGINES());
  initialize_endpoint_devs(&ep, FLAGS_sender_gpu, FLAGS_receiver_gpu);

  int local_gpu = (rank == 0) ? FLAGS_sender_gpu : FLAGS_receiver_gpu;
  OobInfo local_info = build_local_info(&ep, local_gpu);
  OobInfo remote_info = {};

  exchange_oob(rank, FLAGS_rank0_ip, static_cast<uint16_t>(FLAGS_oob_port),
               &local_info, &remote_info);

  LOG(INFO) << "rank=" << rank << " local_gpu=" << local_gpu
            << " local_dev=" << local_info.rdma_dev
            << " local_ip=" << ip_to_str(local_info.ip_u32)
            << " local_p2p_port=" << local_info.p2p_port
            << " local_peer_id=" << local_info.topo_peer_id;

  LOG(INFO) << "rank=" << rank << " remote_dev=" << remote_info.rdma_dev
            << " remote_ip=" << ip_to_str(remote_info.ip_u32)
            << " remote_p2p_port=" << remote_info.p2p_port
            << " remote_peer_id=" << remote_info.topo_peer_id;

  const size_t msg_bytes = static_cast<size_t>(FLAGS_message_bytes);

  if (rank == 1) {
    int recv_gpu = FLAGS_receiver_gpu;
    int recv_dev = ep.get_best_dev_idx(recv_gpu);

    std::string remote_ip;
    int remote_dev = -1;
    int remote_gpuidx = -1;
    ConnID recv_conn = ep.uccl_accept_proxy(recv_dev, recv_gpu, remote_ip,
                                            &remote_dev, &remote_gpuidx);
    CHECK(recv_conn.context != nullptr)
        << "Receiver expected a direct UcclFlow context from uccl_accept_proxy";

    auto* recv_flow = reinterpret_cast<UcclFlow*>(recv_conn.context);

    CUDACHECK(cudaSetDevice(recv_gpu));
    void* d_recv = nullptr;
    CUDACHECK(cudaMalloc(&d_recv, msg_bytes));

    int recv_dmabuf_fd = get_dmabuf_fd(d_recv, msg_bytes);
    Mhandle* recv_mh = nullptr;
    CHECK(ep.uccl_regmr_dmabuf(recv_flow, d_recv, msg_bytes, 0, 0,
                               recv_dmabuf_fd, &recv_mh) == 0)
        << "uccl_regmr_dmabuf failed on receiver";
    close(recv_dmabuf_fd);
    std::cout << "DMABUF_REGISTRATION=1 role=receiver" << std::endl;

    int len = static_cast<int>(msg_bytes);
    void* recv_ptr = d_recv;
    ucclRequest recv_req = {};
    CHECK(ep.uccl_recv_async(recv_flow, &recv_mh, &recv_ptr, &len, 1, &recv_req) ==
          0)
        << "uccl_recv_async failed";

    // Receiver has posted recv and is now ready for sender transmit.
    sync_once(rank, FLAGS_rank0_ip, static_cast<uint16_t>(FLAGS_ready_port));

    ep.uccl_poll_ureq(&recv_req);

    std::vector<uint8_t> got(msg_bytes);
    std::vector<uint8_t> expected(msg_bytes);
    fill_pattern(&expected);

    CUDACHECK(cudaMemcpy(got.data(), d_recv, msg_bytes, cudaMemcpyDeviceToHost));

    size_t bad_idx = 0;
    uint8_t got_val = 0;
    uint8_t exp_val = 0;
    bool ok = verify_pattern(got, expected, &bad_idx, &got_val, &exp_val);
    CHECK(ok) << "Receiver data mismatch at byte " << bad_idx
              << " got=" << static_cast<int>(got_val)
              << " expected=" << static_cast<int>(exp_val);

    std::cout << "DATA_VERIFIED=1 bytes=" << msg_bytes << std::endl;

    ep.uccl_deregmr(recv_mh);
    CUDACHECK(cudaFree(d_recv));

    return 0;
  }

  int send_gpu = FLAGS_sender_gpu;
  int send_dev = ep.get_best_dev_idx(send_gpu);

  const std::string remote_ip = ip_to_str(remote_info.ip_u32);
  ConnID send_conn = ep.uccl_connect_proxy(
      send_dev, send_gpu, remote_info.rdma_dev, FLAGS_receiver_gpu, remote_ip,
      remote_info.p2p_port, remote_info.topo_peer_id);

  const bool proxy_flow_active =
      (send_conn.proxy_flow != nullptr) && (send_conn.context == nullptr);
  CHECK(proxy_flow_active)
      << "Sender expected proxy flow. Got context=" << send_conn.context
      << " proxy_flow=" << send_conn.proxy_flow;

  std::cout << "PROXY_FLOW_ACTIVE=1" << std::endl;

  // Wait for receiver to post recv.
  sync_once(rank, FLAGS_rank0_ip, static_cast<uint16_t>(FLAGS_ready_port));

  CUDACHECK(cudaSetDevice(send_gpu));
  void* d_send = nullptr;
  CUDACHECK(cudaMalloc(&d_send, msg_bytes));

  std::vector<uint8_t> payload(msg_bytes);
  fill_pattern(&payload);
  CUDACHECK(
      cudaMemcpy(d_send, payload.data(), msg_bytes, cudaMemcpyHostToDevice));

  int send_dmabuf_fd = get_dmabuf_fd(d_send, msg_bytes);
  Mhandle* send_mh = nullptr;
  CHECK(ep.uccl_regmr_dmabuf(send_dev, d_send, msg_bytes, 0, 0, send_dmabuf_fd,
                             &send_mh) == 0)
      << "uccl_regmr_dmabuf failed on sender";
  close(send_dmabuf_fd);
  std::cout << "DMABUF_REGISTRATION=1 role=sender" << std::endl;

  ucclRequest send_req = {};
  while (ep.uccl_send_async(send_conn.proxy_flow, send_mh, d_send, msg_bytes,
                            &send_req) != 0) {
    std::this_thread::sleep_for(
        std::chrono::microseconds(static_cast<int>(FLAGS_retry_sleep_us)));
  }

  ep.uccl_poll_ureq(&send_req);
  std::cout << "SEND_COMPLETED=1 bytes=" << msg_bytes << std::endl;

  ep.uccl_deregmr(send_mh);
  CUDACHECK(cudaFree(d_send));
  return 0;
}
