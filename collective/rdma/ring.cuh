#pragma once
#include <cstdint>
#include <cuda/atomic>
#include <cuda_runtime.h>

enum SPSCDir {
	H2D, D2H, D2D
};

template <typename T, SPSCDir Dir, size_t Count>
class SPSCRing {
private:
	static_assert((Count & (Count - 1)) == 0);
	T data_[Count];
	cuda::atomic<uint32_t, cuda::thread_scope_system> head_;
	cuda::atomic<uint32_t, cuda::thread_scope_system> tail_;
public:
	__device__ __host__ __forceinline__ void reset() {
		head_.store(0, cuda::memory_order_release);
		tail_.store(0, cuda::memory_order_release);
	}
	__device__ __host__ __forceinline__ bool pop(T &item) {
		const uint32_t tail = tail_.load(cuda::memory_order_relaxed);
		const uint32_t head = head_.load(cuda::memory_order_acquire);
		if (head == tail) return false;
		item = data_[tail & (Count - 1)];
		if constexpr (Dir == SPSCDir::D2D || Dir == SPSCDir::H2D) {
#if defined(__CUDA_ARCH__)
			__threadfence_system();
#else
			cuda::atomic_thread_fence(cuda::memory_order_acquire);
#endif
		} else if constexpr (Dir == SPSCDir::D2H) {
			cuda::atomic_thread_fence(cuda::memory_order_acquire);
		}
		tail_.store(tail + 1, cuda::memory_order_release);
		return true;
	}

	__device__ __host__ __forceinline__ bool push(const T &item) {
		const uint32_t head = head_.load(cuda::memory_order_relaxed);
		const uint32_t tail = tail_.load(cuda::memory_order_acquire);
		if (head - tail == Count) return false;
		data_[head & (Count - 1)] = item;
		if constexpr (Dir == SPSCDir::D2D || Dir == SPSCDir::D2H) {
#if defined(__CUDA_ARCH__)
			__threadfence_system();
#else
			cuda::atomic_thread_fence(cuda::memory_order_release);
#endif
		} else if constexpr (Dir == SPSCDir::H2D) {
			cuda::atomic_thread_fence(cuda::memory_order_release);
		}
		head_.store(head + 1, cuda::memory_order_release);
		return true;
	}
};
