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
#include <unordered_map>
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
DEFINE_uint32(ready_port, 19001,
              "TCP port for sender/receiver per-round barrier.");
DEFINE_uint64(message_bytes, 4ULL << 20, "Message size in bytes.");
DEFINE_uint32(num_sends, 16, "Number of sends per sender flow.");
DEFINE_int32(sender_gpu0, 1, "Sender GPU index #0 on rank 0 (rail 1).");
DEFINE_int32(sender_gpu1, 2, "Sender GPU index #1 on rank 0 (rail 1).");
DEFINE_int32(receiver_gpu, 0, "Receiver GPU index on rank 1 (rail 0).");
DEFINE_uint32(retry_sleep_us, 200,
              "Sleep between send retries when queue is full.");

struct OobInfo {
  uint32_t ip_u32;
  uint16_t p2p_port;
  int32_t rdma_dev;
  uint16_t topo_peer_id;
};
static_assert(std::is_trivially_copyable<OobInfo>::value,
              "OobInfo must be trivially copyable");

struct SenderCtx {
  int sender_gpu = -1;
  int send_dev = -1;
  ConnID conn = {};
  void* d_send = nullptr;
  Mhandle* send_mh = nullptr;
  std::vector<uint8_t> payload;
};

struct RecvCtx {
  int remote_proxy_gpu = -1;
  UcclFlow* flow = nullptr;
  std::vector<void*> d_recv_slots;
  std::vector<Mhandle*> recv_mh_slots;
  std::vector<std::vector<uint8_t>> got_slots;
};

static constexpr size_t kPayloadHeaderBytes = sizeof(uint32_t) * 2;

static std::vector<int> get_sender_gpus() {
  CHECK_GE(FLAGS_sender_gpu0, 0) << "--sender_gpu0 must be >= 0";
  CHECK_GE(FLAGS_sender_gpu1, 0) << "--sender_gpu1 must be >= 0";
  CHECK_NE(FLAGS_sender_gpu0, FLAGS_sender_gpu1)
      << "--sender_gpu0 and --sender_gpu1 must be different";
  return {FLAGS_sender_gpu0, FLAGS_sender_gpu1};
}

static void fill_pattern(std::vector<uint8_t>* out, int sender_gpu,
                         uint32_t iter) {
  const uint32_t salt = static_cast<uint32_t>((sender_gpu + 1) * 37 + iter * 53);
  for (size_t i = 0; i < out->size(); ++i) {
    (*out)[i] = static_cast<uint8_t>((i * 131 + salt + 7) % 251);
  }
}

static void build_payload(std::vector<uint8_t>* out, int sender_gpu,
                          uint32_t iter) {
  fill_pattern(out, sender_gpu, iter);
  uint32_t sender_u32 = static_cast<uint32_t>(sender_gpu);
  std::memcpy(out->data(), &sender_u32, sizeof(sender_u32));
  std::memcpy(out->data() + sizeof(sender_u32), &iter, sizeof(iter));
}

static bool parse_payload_header(const std::vector<uint8_t>& in,
                                 int* sender_gpu,
                                 uint32_t* iter) {
  if (in.size() < kPayloadHeaderBytes) return false;
  uint32_t sender_u32 = 0;
  uint32_t iter_u32 = 0;
  std::memcpy(&sender_u32, in.data(), sizeof(sender_u32));
  std::memcpy(&iter_u32, in.data() + sizeof(sender_u32), sizeof(iter_u32));
  if (sender_gpu) *sender_gpu = static_cast<int>(sender_u32);
  if (iter) *iter = iter_u32;
  return true;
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

static void initialize_endpoint_devs(RDMAEndpoint* ep,
                                     const std::vector<int>& gpus) {
  std::set<int> devs;
  for (int gpu : gpus) {
    devs.insert(ep->get_best_dev_idx(gpu));
  }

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
  CHECK_GE(FLAGS_message_bytes, kPayloadHeaderBytes)
      << "--message_bytes must be >= " << kPayloadHeaderBytes;
  CHECK_GT(FLAGS_num_sends, 0u) << "--num_sends must be > 0";
  CHECK_GE(FLAGS_receiver_gpu, 0) << "--receiver_gpu must be >= 0";

  const std::vector<int> sender_gpus = get_sender_gpus();
  const int rank = FLAGS_rank;
  const size_t msg_bytes = static_cast<size_t>(FLAGS_message_bytes);
  const uint32_t max_batch =
      std::min<uint32_t>(FLAGS_num_sends, static_cast<uint32_t>(kProxyBufferCount));

  RDMAEndpoint ep(ucclParamNUM_ENGINES());
  if (rank == 0) {
    initialize_endpoint_devs(&ep, sender_gpus);
  } else {
    initialize_endpoint_devs(&ep, {FLAGS_receiver_gpu});
  }

  int local_gpu = (rank == 0) ? sender_gpus[0] : FLAGS_receiver_gpu;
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

  if (rank == 1) {
    const int recv_gpu = FLAGS_receiver_gpu;
    const int recv_dev = ep.get_best_dev_idx(recv_gpu);

    std::vector<RecvCtx> recv_ctxs;
    recv_ctxs.reserve(sender_gpus.size());
    std::unordered_map<int, std::vector<uint8_t>> expected_by_sender;

    CUDACHECK(cudaSetDevice(recv_gpu));

    for (size_t i = 0; i < sender_gpus.size(); ++i) {
      std::string remote_ip;
      int remote_dev = -1;
      int remote_gpuidx = -1;
      ConnID recv_conn = ep.uccl_accept_proxy(recv_dev, recv_gpu, remote_ip,
                                              &remote_dev, &remote_gpuidx);
      CHECK(recv_conn.context != nullptr)
          << "Receiver expected direct UcclFlow context from uccl_accept_proxy";

      RecvCtx ctx;
      ctx.remote_proxy_gpu = remote_gpuidx;
      ctx.flow = reinterpret_cast<UcclFlow*>(recv_conn.context);

      ctx.d_recv_slots.resize(max_batch, nullptr);
      ctx.recv_mh_slots.resize(max_batch, nullptr);
      ctx.got_slots.resize(max_batch, std::vector<uint8_t>(msg_bytes));

      for (uint32_t slot = 0; slot < max_batch; ++slot) {
        CUDACHECK(cudaMalloc(&ctx.d_recv_slots[slot], msg_bytes));
        int recv_dmabuf_fd = get_dmabuf_fd(ctx.d_recv_slots[slot], msg_bytes);
        CHECK(ep.uccl_regmr_dmabuf(ctx.flow, ctx.d_recv_slots[slot], msg_bytes, 0, 0,
                                   recv_dmabuf_fd, &ctx.recv_mh_slots[slot]) == 0)
            << "uccl_regmr_dmabuf failed on receiver for proxy_gpu="
            << remote_gpuidx << " slot=" << slot;
        close(recv_dmabuf_fd);
      }

      std::cout << "DMABUF_REGISTRATION=1 role=receiver proxy_gpu="
                << remote_gpuidx << " slots=" << max_batch << std::endl;

      recv_ctxs.push_back(ctx);
    }

    std::set<int> expected_sender_set(sender_gpus.begin(), sender_gpus.end());
    for (int sender_gpu : sender_gpus) {
      std::vector<uint8_t> expected(msg_bytes);
      build_payload(&expected, sender_gpu, 0 /* static payload */);
      expected_by_sender.emplace(sender_gpu, std::move(expected));
    }

    for (uint32_t batch_start = 0; batch_start < FLAGS_num_sends;
         batch_start += max_batch) {
      const uint32_t batch_n =
          std::min<uint32_t>(max_batch, FLAGS_num_sends - batch_start);

      std::vector<std::vector<ucclRequest>> recv_reqs(
          recv_ctxs.size(), std::vector<ucclRequest>(batch_n));

      for (size_t i = 0; i < recv_ctxs.size(); ++i) {
        for (uint32_t j = 0; j < batch_n; ++j) {
          int len = static_cast<int>(msg_bytes);
          void* recv_ptr = recv_ctxs[i].d_recv_slots[j];
          CHECK(ep.uccl_recv_async(recv_ctxs[i].flow, &recv_ctxs[i].recv_mh_slots[j],
                                   &recv_ptr, &len, 1,
                                   &recv_reqs[i][j]) == 0)
              << "uccl_recv_async failed for proxy_gpu="
              << recv_ctxs[i].remote_proxy_gpu
              << " batch_start=" << batch_start << " slot=" << j;
        }
      }

      // All recvs for this batch are posted.
      sync_once(rank, FLAGS_rank0_ip, static_cast<uint16_t>(FLAGS_ready_port));

      std::unordered_map<int, uint32_t> sender_msg_count;
      for (int sender_gpu : sender_gpus) sender_msg_count[sender_gpu] = 0;

      for (size_t i = 0; i < recv_ctxs.size(); ++i) {
        auto& ctx = recv_ctxs[i];
        for (uint32_t j = 0; j < batch_n; ++j) {
          ep.uccl_poll_ureq(&recv_reqs[i][j]);

          CUDACHECK(cudaMemcpy(ctx.got_slots[j].data(), ctx.d_recv_slots[j], msg_bytes,
                               cudaMemcpyDeviceToHost));

          int decoded_sender_gpu = -1;
          uint32_t decoded_iter = 0;
          CHECK(parse_payload_header(ctx.got_slots[j], &decoded_sender_gpu,
                                     &decoded_iter))
              << "Failed to parse payload header";
          CHECK(expected_sender_set.count(decoded_sender_gpu) == 1)
              << "Received payload from unexpected sender_gpu="
              << decoded_sender_gpu;
          CHECK(decoded_iter == 0)
              << "Expected static payload iter=0, got iter=" << decoded_iter
              << " sender_gpu=" << decoded_sender_gpu;

          auto expected_it = expected_by_sender.find(decoded_sender_gpu);
          CHECK(expected_it != expected_by_sender.end())
              << "Missing expected payload for sender_gpu=" << decoded_sender_gpu;

          size_t bad_idx = 0;
          uint8_t got_val = 0;
          uint8_t exp_val = 0;
          bool ok = verify_pattern(ctx.got_slots[j], expected_it->second, &bad_idx,
                                   &got_val, &exp_val);
          CHECK(ok) << "Receiver mismatch sender_gpu=" << decoded_sender_gpu
                    << " global_send_idx=" << (batch_start + j)
                    << " at byte " << bad_idx
                    << " got=" << static_cast<int>(got_val)
                    << " expected=" << static_cast<int>(exp_val);

          sender_msg_count[decoded_sender_gpu]++;

          std::cout << "DATA_VERIFIED=1 sender_gpu=" << decoded_sender_gpu
                    << " proxy_gpu=" << ctx.remote_proxy_gpu
                    << " global_send_idx=" << (batch_start + j)
                    << " bytes=" << msg_bytes << std::endl;
        }
      }

      for (int sender_gpu : sender_gpus) {
        CHECK(sender_msg_count[sender_gpu] == batch_n)
            << "Expected " << batch_n << " messages from sender_gpu="
            << sender_gpu << " in batch_start=" << batch_start
            << ", got " << sender_msg_count[sender_gpu];
      }
    }

    std::cout << "ALL_RECEIVES_VERIFIED=1 sender_count=" << recv_ctxs.size()
              << " sends_per_sender=" << FLAGS_num_sends << std::endl;

    for (auto& ctx : recv_ctxs) {
      for (uint32_t slot = 0; slot < max_batch; ++slot) {
        ep.uccl_deregmr(ctx.recv_mh_slots[slot]);
        CUDACHECK(cudaFree(ctx.d_recv_slots[slot]));
      }
    }

    return 0;
  }

  const std::string remote_ip = ip_to_str(remote_info.ip_u32);

  std::vector<SenderCtx> sender_ctxs;
  sender_ctxs.reserve(sender_gpus.size());

  for (int sender_gpu : sender_gpus) {
    SenderCtx ctx;
    ctx.sender_gpu = sender_gpu;
    ctx.send_dev = ep.get_best_dev_idx(sender_gpu);

    ctx.conn = ep.uccl_connect_proxy(
        ctx.send_dev, sender_gpu, remote_info.rdma_dev, FLAGS_receiver_gpu,
        remote_ip, remote_info.p2p_port, remote_info.topo_peer_id);

    const bool proxy_flow_active =
        (ctx.conn.proxy_flow != nullptr) && (ctx.conn.context == nullptr);
    CHECK(proxy_flow_active)
        << "Sender expected proxy flow. sender_gpu=" << sender_gpu
        << " context=" << ctx.conn.context
        << " proxy_flow=" << ctx.conn.proxy_flow;

    std::cout << "PROXY_FLOW_ACTIVE=1 sender_gpu=" << sender_gpu << std::endl;

    CUDACHECK(cudaSetDevice(sender_gpu));
    CUDACHECK(cudaMalloc(&ctx.d_send, msg_bytes));

    ctx.payload.resize(msg_bytes);
    build_payload(&ctx.payload, sender_gpu, 0 /* static payload */);
    CUDACHECK(
        cudaMemcpy(ctx.d_send, ctx.payload.data(), msg_bytes, cudaMemcpyHostToDevice));

    int send_dmabuf_fd = get_dmabuf_fd(ctx.d_send, msg_bytes);
    CHECK(ep.uccl_regmr_dmabuf(ctx.send_dev, ctx.d_send, msg_bytes, 0, 0,
                               send_dmabuf_fd, &ctx.send_mh) == 0)
        << "uccl_regmr_dmabuf failed on sender_gpu=" << sender_gpu;
    close(send_dmabuf_fd);

    std::cout << "DMABUF_REGISTRATION=1 role=sender sender_gpu=" << sender_gpu
              << std::endl;

    sender_ctxs.push_back(ctx);
  }

  for (uint32_t batch_start = 0; batch_start < FLAGS_num_sends;
       batch_start += max_batch) {
    const uint32_t batch_n =
        std::min<uint32_t>(max_batch, FLAGS_num_sends - batch_start);

    // Receiver posts one recv per sender flow for this batch.
    sync_once(rank, FLAGS_rank0_ip, static_cast<uint16_t>(FLAGS_ready_port));

    // Post all sends in this batch first, then poll completions.
    std::vector<std::vector<ucclRequest>> send_reqs(
        sender_ctxs.size(), std::vector<ucclRequest>(batch_n));
    for (size_t i = 0; i < sender_ctxs.size(); ++i) {
      auto& ctx = sender_ctxs[i];
      CUDACHECK(cudaSetDevice(ctx.sender_gpu));
      for (uint32_t j = 0; j < batch_n; ++j) {
        while (ep.uccl_send_async(ctx.conn.proxy_flow, ctx.send_mh, ctx.d_send,
                                  msg_bytes, &send_reqs[i][j]) != 0) {
          std::this_thread::sleep_for(
              std::chrono::microseconds(static_cast<int>(FLAGS_retry_sleep_us)));
        }
      }
    }

    for (size_t i = 0; i < sender_ctxs.size(); ++i) {
      auto& ctx = sender_ctxs[i];
      CUDACHECK(cudaSetDevice(ctx.sender_gpu));
      for (uint32_t j = 0; j < batch_n; ++j) {
        ep.uccl_poll_ureq(&send_reqs[i][j]);
        std::cout << "SEND_COMPLETED=1 sender_gpu=" << ctx.sender_gpu
                  << " global_send_idx=" << (batch_start + j)
                  << " bytes=" << msg_bytes << std::endl;
      }
    }
  }

  std::cout << "ALL_SENDS_COMPLETED=1 sender_count=" << sender_ctxs.size()
            << " sends_per_sender=" << FLAGS_num_sends << std::endl;

  for (auto& ctx : sender_ctxs) {
    ep.uccl_deregmr(ctx.send_mh);
    CUDACHECK(cudaFree(ctx.d_send));
  }

  return 0;
}
