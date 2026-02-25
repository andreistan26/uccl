#include "transport.h"
#include <cuda/atomic>
#include <cassert>

namespace uccl {

static constexpr uint32_t kStartExpBackoff = 8u;
static constexpr int kCompletionPollerId = 31;

__global__ void proxy_polling_kernel(
		CmdQueue<SPSCDir::D2H> *pending_tx_work,
		CompletionQueue<SPSCDir::H2D> *completion_work,
		CmdQueue<SPSCDir::D2D> **sender_requests,
		CompletionQueue<SPSCDir::D2D> **completions,
		cuda::atomic<bool> &shutdown
	) {
  if (blockIdx.x != 0 || threadIdx.x >= 32) return;

  uint32_t lane = threadIdx.x;
	ProxyWorkDesc item;
	uint32_t sleep_time = kStartExpBackoff;
	__shared__ cuda::atomic<bool, cuda::thread_scope_block> lock;

	// poll completion queue
	if (lane == kCompletionPollerId) {
		lock.store(false);

		CompletionItem comp_item;
		while (!shutdown.load(cuda::memory_order_acquire)) {
			if (completion_work->pop(comp_item)) {
				printf("Proxy kernel got completion item\n");
				assert(completions[comp_item.sender_local_id] != nullptr);
				assert(completions[comp_item.sender_local_id]->push(comp_item));
			} else {
				sleep_time = sleep_time >= 1000u ? sleep_time : sleep_time * 2;
			}
			__nanosleep(sleep_time);
		}
	}

  while (!shutdown.load(cuda::memory_order_acquire)) {
    for (uint32_t sender_idx = lane; sender_idx < kMaxScaleUpSize &&
				sender_idx != kCompletionPollerId; sender_idx += 31u) {
			// if the sender isn't registered yet
			auto* sender_queue = sender_requests[sender_idx];
			if (sender_queue == nullptr || !sender_queue->pop(item)) {
				// TODO(andrei): consume completion_work and route completion signal
				sleep_time *= 2;
			} else {
				printf("Proxy kernel got cmd item\n");
				bool expected = false;
				while (!lock.compare_exchange_strong(expected, true))
					expected = false;
				assert(pending_tx_work->push(item));
				lock.store(false, cuda::memory_order_release);

				sleep_time = kStartExpBackoff;
				continue;
			}
			if (sleep_time > 1000u) sleep_time = 1000u;
			__nanosleep(sleep_time);
    }
  }
}

__global__ void sender_kernel(
		CmdQueue<SPSCDir::H2D> *command_queue,
		CmdQueue<SPSCDir::D2D> **sender_requests,
		CompletionQueue<SPSCDir::D2D> **completions,
		cuda::atomic<ProxyBufferState> **buffer_states,
		cuda::atomic<bool> &shutdown
	) {
  if (blockIdx.x != 0 || threadIdx.x >= 32) return;

	CompletionItem comp_item;
	uint32_t sleep_time = kStartExpBackoff;
	int lane = threadIdx.x;

	if (lane == kCompletionPollerId) {
		ProxyWorkDesc item;
		while (!shutdown.load(cuda::memory_order_acquire)) {
			if (!command_queue->pop(item)) {
				__nanosleep(sleep_time);
				sleep_time = sleep_time >= 1000u ? sleep_time : sleep_time * 2;
				continue;
			}
			if (sender_requests[item.proxy_local_id] != nullptr) {
				printf("Sender kernel forwarded cmd item\n");
				assert(sender_requests[item.proxy_local_id]->push(item));
			}
			// TODO(andrei): read completions[item.sender_local_id] and signal sender CPU
			sleep_time = kStartExpBackoff;
		}
	}
	while (!shutdown.load(cuda::memory_order_acquire)) {
    for (uint32_t proxy_idx = lane; proxy_idx < kMaxScaleUpSize &&
				proxy_idx != kCompletionPollerId; proxy_idx += 31u) {
			auto* sender_cq = completions[proxy_idx];
			if (sender_cq == nullptr || !sender_cq->pop(comp_item)) {
				// TODO(andrei): consume completion_work and route completion signal
				sleep_time *= 2;
			} else {
				printf("Sender kernel got completion item signaling ACKED\n");
				buffer_states[proxy_idx][comp_item.buffer_idx].store(ProxyBufferState::ACKED, cuda::memory_order_release);
				sleep_time = kStartExpBackoff;
				continue;
			}
			if (sleep_time > 1000u) sleep_time = 1000u;
			__nanosleep(sleep_time);
    }
	}
}

void ProxyState::start_kernel() {
  if (kernel_stream_ != nullptr) return;
  GPU_RT_CHECK(gpuSetDevice(gpu_idx_));
  kernel_shutdown_->store(false, cuda::memory_order_release);
	GPU_RT_CHECK(gpuStreamCreateWithFlags(&kernel_stream_, gpuStreamNonBlocking));
  proxy_polling_kernel<<<1, 32, 0, kernel_stream_>>>(
      pending_tx_works_, completion_fifo_, sender_requests_, completions,
      *kernel_shutdown_);
  GPU_RT_CHECK_ERRORS("proxy_polling_kernel launch");
}

void ProxyState::stop_kernel() {
  if (kernel_stream_ == nullptr) return;
  kernel_shutdown_->store(true, cuda::memory_order_release);
  GPU_RT_CHECK(gpuStreamSynchronize(kernel_stream_));
  GPU_RT_CHECK(gpuStreamDestroy(kernel_stream_));
  kernel_stream_ = nullptr;
}

void SenderState::start_kernel() {
  if (kernel_stream != nullptr) return;
	int current_gpu;
  GPU_RT_CHECK(gpuGetDevice(&current_gpu));
  GPU_RT_CHECK(gpuSetDevice(gpu_idx_));
  kernel_shutdown->store(false, cuda::memory_order_release);
	GPU_RT_CHECK(gpuStreamCreateWithFlags(&kernel_stream, gpuStreamNonBlocking));
  sender_kernel<<<1, 32, 0, kernel_stream>>>(
      kernel_fifo, sender_requests, completions, buffer_states, *kernel_shutdown);
	GPU_RT_CHECK_ERRORS("sender_kernel launch");
	GPU_RT_CHECK(gpuSetDevice(current_gpu));
}

void SenderState::stop_kernel() {
  if (kernel_stream == nullptr) return;
  kernel_shutdown->store(true, cuda::memory_order_release);
  GPU_RT_CHECK(gpuStreamSynchronize(kernel_stream));
  GPU_RT_CHECK(gpuStreamDestroy(kernel_stream));
  kernel_stream = nullptr;
}

}  // namespace uccl
