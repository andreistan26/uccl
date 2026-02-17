/*
 *   on all nodes: ./nccl_reduce_multi -n <ngpus> -m <ip_master:port_master>
 *   -n  number of GPUs per node 
 *   -m  master address as ip:port
 *   -r  node rank
 *   -N  total number of nodes
 *   -s  size of allreduce buffer in number of floats
 */

#include <arpa/inet.h>
#include <cuda_runtime.h>
#include <getopt.h>
#include <nccl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <math.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CUDACHECK(cmd)                                                  \
    do {                                                                \
        cudaError_t e = cmd;                                            \
        if (e != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s:%d '%s'\n", __FILE__,        \
                    __LINE__, cudaGetErrorString(e));                    \
            exit(EXIT_FAILURE);                                         \
        }                                                               \
    } while (0)

#define NCCLCHECK(cmd)                                                  \
    do {                                                                \
        ncclResult_t r = cmd;                                           \
        if (r != ncclSuccess) {                                         \
            fprintf(stderr, "NCCL error %s:%d '%s'\n", __FILE__,        \
                    __LINE__, ncclGetErrorString(r));                    \
            exit(EXIT_FAILURE);                                         \
        }                                                               \
    } while (0)

static int parse_address(const char *addr_str, struct sockaddr_in *addr) {
    char ip[256];
    int port;
    if (sscanf(addr_str, "%255[^:]:%d", ip, &port) != 2) {
        fprintf(stderr, "Invalid address format: %s (expected ip:port)\n",
                addr_str);
        return -1;
    }
    memset(addr, 0, sizeof(*addr));
    addr->sin_family = AF_INET;
    addr->sin_port = htons(port);
    if (inet_pton(AF_INET, ip, &addr->sin_addr) != 1) {
        fprintf(stderr, "Invalid IP address: %s\n", ip);
        return -1;
    }
    return 0;
}

static void master_broadcast_id(const struct sockaddr_in *addr,
                                int num_nodes,
                                const ncclUniqueId *id) {
    int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) { perror("socket"); exit(1); }

    int opt = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    if (bind(listen_fd, (struct sockaddr *)addr, sizeof(*addr)) < 0) {
        perror("bind");
        exit(1);
    }
    if (listen(listen_fd, num_nodes) < 0) {
        perror("listen");
        exit(1);
    }

    printf("[master] Listening on port %d, waiting for %d peer(s)...\n",
           ntohs(addr->sin_port), num_nodes - 1);

    for (int i = 0; i < num_nodes - 1; i++) {
        int conn_fd = accept(listen_fd, nullptr, nullptr);
        if (conn_fd < 0) { perror("accept"); exit(1); }
        ssize_t sent = send(conn_fd, id, sizeof(*id), 0);
        if (sent != sizeof(*id)) {
            fprintf(stderr, "Failed to send ncclUniqueId\n");
            exit(1);
        }
        close(conn_fd);
        printf("[master] Sent ncclUniqueId to peer %d\n", i + 1);
    }
    close(listen_fd);
}

static void worker_receive_id(const struct sockaddr_in *addr,
                              ncclUniqueId *id) {
    int sock_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (sock_fd < 0) { perror("socket"); exit(1); }

    printf("[worker] Connecting to master...\n");
    while (connect(sock_fd, (const struct sockaddr *)addr, sizeof(*addr)) < 0) {
        usleep(100000);
    }

    ssize_t received = recv(sock_fd, id, sizeof(*id), MSG_WAITALL);
    if (received != sizeof(*id)) {
        fprintf(stderr, "Failed to receive ncclUniqueId\n");
        exit(1);
    }
    close(sock_fd);
    printf("[worker] Received ncclUniqueId from master\n");
}

struct ThreadArgs {
    int gpu_id;
    int global_rank;
    int total_ranks;
    size_t num_floats;
    ncclUniqueId id;
};

static void gpu_thread(ThreadArgs args) {
    CUDACHECK(cudaSetDevice(args.gpu_id));

    ncclComm_t comm;
    NCCLCHECK(ncclCommInitRank(&comm, args.total_ranks, args.id,
                               args.global_rank));

    float *d_send, *d_recv;
    CUDACHECK(cudaMalloc(&d_send, args.num_floats * sizeof(float)));
    CUDACHECK(cudaMalloc(&d_recv, args.num_floats * sizeof(float)));

    float fill_val = (float)(args.global_rank + 1);
    std::vector<float> h_send(args.num_floats, fill_val);
    CUDACHECK(cudaMemcpy(d_send, h_send.data(),
                         args.num_floats * sizeof(float),
                         cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CUDACHECK(cudaStreamCreate(&stream));

    constexpr int NUM_ITERS = 1;
    cudaEvent_t start, stop;
    CUDACHECK(cudaEventCreate(&start));
    CUDACHECK(cudaEventCreate(&stop));

    CUDACHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < NUM_ITERS; i++) {
        NCCLCHECK(ncclAllReduce(d_send, d_recv, args.num_floats, ncclFloat,
                                ncclSum, comm, stream));
    }
    CUDACHECK(cudaEventRecord(stop, stream));
    CUDACHECK(cudaStreamSynchronize(stream));

    float elapsed_ms = 0;
    CUDACHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    std::vector<float> h_recv(args.num_floats);
    CUDACHECK(cudaMemcpy(h_recv.data(), d_recv,
                         args.num_floats * sizeof(float),
                         cudaMemcpyDeviceToHost));

    float expected = (float)(args.total_ranks * (args.total_ranks + 1)) / 2.0f;
    bool ok = true;
    for (size_t i = 0; i < args.num_floats && i < 10; i++) {
        if (fabsf(h_recv[i] - expected) > 1e-3f) {
            fprintf(stderr,
                    "[rank %d] Verification FAILED at index %zu: got %f, "
                    "expected %f\n",
                    args.global_rank, i, h_recv[i], expected);
            ok = false;
            break;
        }
    }

    size_t data_bytes = args.num_floats * sizeof(float);
    float avg_ms = elapsed_ms / NUM_ITERS;
    float bw_gbps = ((double)data_bytes / 1e9) / (avg_ms / 1e3);

    printf("[rank %d / gpu %d] %s | avg %f ms | %f GB/s  (%f MB, %d iters)\n",
           args.global_rank, args.gpu_id, ok ? "PASSED" : "FAILED",
           avg_ms, bw_gbps,
           (double)data_bytes / (1024.0 * 1024.0), NUM_ITERS);

    CUDACHECK(cudaEventDestroy(start));
    CUDACHECK(cudaEventDestroy(stop));
    CUDACHECK(cudaStreamDestroy(stream));
    CUDACHECK(cudaFree(d_send));
    CUDACHECK(cudaFree(d_recv));
    NCCLCHECK(ncclCommDestroy(comm));
}

void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s -m <ip:port> [-n <gpus_per_node>] [-r <node_rank>] "
            "[-N <num_nodes>] [-s <num_floats>]\n",
            prog);
}

int main(int argc, char *argv[]) {
    int gpus_per_node = 1;
    int node_rank = 0;
    int num_nodes = 2;
    size_t num_floats = 1 << 20;
    const char *master_addr = nullptr;

    int opt;
    while ((opt = getopt(argc, argv, "n:m:r:N:s:h")) != -1) {
        switch (opt) {
            case 'n': gpus_per_node = atoi(optarg); break;
            case 'm': master_addr = optarg; break;
            case 'r': node_rank = atoi(optarg); break;
            case 'N': num_nodes = atoi(optarg); break;
            case 's': num_floats = (size_t)atol(optarg); break;
            case 'h':
            default:
                usage(argv[0]);
                return 1;
        }
    }

    if (!master_addr) {
        usage(argv[0]);
        return 1;
    }

    int total_ranks = num_nodes * gpus_per_node;
    printf("Node rank: %d, GPUs per node: %d, Total ranks: %d, Buffer: %zu floats (%f MB)\n",
           node_rank, gpus_per_node, total_ranks,
           num_floats, (double)(num_floats * sizeof(float)) / (1024.0 * 1024.0));

    struct sockaddr_in addr;
    if (parse_address(master_addr, &addr) < 0) return 1;

    ncclUniqueId id;
    if (node_rank == 0) {
        NCCLCHECK(ncclGetUniqueId(&id));
        if (num_nodes > 1) {
            master_broadcast_id(&addr, num_nodes, &id);
        }
    } else {
        worker_receive_id(&addr, &id);
    }

    std::vector<std::thread> threads;
    for (int i = 0; i < gpus_per_node; i++) {
        ThreadArgs targs;
        targs.gpu_id = i;
        targs.global_rank = node_rank * gpus_per_node + i;
        targs.total_ranks = total_ranks;
        targs.num_floats = num_floats;
        targs.id = id;
        threads.emplace_back(gpu_thread, targs);
    }

    for (auto &t : threads) {
        t.join();
    }

    printf("Node %d: All done.\n", node_rank);
    return 0;
}
