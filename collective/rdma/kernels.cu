#include "transport.h"
#include "cuda/atomic"
#include "cuda_runtime.h"

/* launched by sender */
void launch_endpoint_kernel();

/* launched by receiver */
void launch_proxy_forwarding_kernel();
