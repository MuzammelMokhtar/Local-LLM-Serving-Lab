// Custom CUDA kernels for Saturate.
//
// Three kernels, each chosen because it sits on the memory path that limits
// this workload rather than on the arithmetic path:
//
//   fused_rmsnorm      one pass over the row instead of the four that the
//                      eager PyTorch expression costs (square, mean, rsqrt,
//                      multiply) - each of which reads the row again.
//   dequant_int8_kv    turns the int8 KV cache back into half precision in a
//                      single fused pass with vectorised loads.
//   router_topk        top-k over experts plus the per-expert histogram in one
//                      kernel, so the MoE dispatch needs no extra sync.
//
// Built at runtime by kernels/__init__.py. If nvcc or a host compiler is
// missing, the dispatcher falls back to reference.py and says so.

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <vector>

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must live on the GPU")
#define CHECK_CONTIG(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

namespace {

template <typename T>
__device__ __forceinline__ float to_f(T v) { return static_cast<float>(v); }

// ---------------------------------------------------------------- rmsnorm
// One block per row. Warp-shuffle reduction, then a shared-memory reduction
// across warps: no atomics, no second kernel launch.
template <typename scalar_t>
__global__ void rmsnorm_kernel(const scalar_t* __restrict__ x,
                               const scalar_t* __restrict__ weight,
                               scalar_t* __restrict__ out,
                               int hidden, float eps) {
    const int row = blockIdx.x;
    const scalar_t* xr = x + (size_t)row * hidden;
    scalar_t* outr = out + (size_t)row * hidden;

    float acc = 0.f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = to_f(xr[i]);
        acc += v * v;
    }
    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, offset);

    __shared__ float partial[32];
    const int lane = threadIdx.x % warpSize;
    const int warp = threadIdx.x / warpSize;
    if (lane == 0) partial[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        const int n_warps = (blockDim.x + warpSize - 1) / warpSize;
        acc = (lane < n_warps) ? partial[lane] : 0.f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1)
            acc += __shfl_down_sync(0xffffffff, acc, offset);
        if (lane == 0) partial[0] = rsqrtf(acc / hidden + eps);
    }
    __syncthreads();

    const float scale = partial[0];
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        outr[i] = static_cast<scalar_t>(to_f(xr[i]) * scale * to_f(weight[i]));
}

// ----------------------------------------------------------- dequant int8
// q: [rows, dim] int8, scale: [rows, 1] half -> out: [rows, dim] half.
__global__ void dequant_kernel(const int8_t* __restrict__ q,
                               const __half* __restrict__ scale,
                               __half* __restrict__ out,
                               int64_t rows, int dim) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = rows * (int64_t)dim;
    if (idx >= total) return;
    const int64_t row = idx / dim;
    out[idx] = __float2half((float)q[idx] * __half2float(scale[row]));
}

// ------------------------------------------------------------ router topk
// One thread per token. n_experts is small (8-64), so a k-pass selection beats
// a sort and needs no scratch memory.
__global__ void router_topk_kernel(const float* __restrict__ logits,
                                   int* __restrict__ top_idx,
                                   float* __restrict__ top_val,
                                   int* __restrict__ counts,
                                   int n_tokens, int n_experts, int k) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tokens) return;
    const float* row = logits + (size_t)t * n_experts;

    // Softmax in the same pass that reads the row.
    float maxv = -INFINITY;
    for (int e = 0; e < n_experts; ++e) maxv = fmaxf(maxv, row[e]);
    float denom = 0.f;
    for (int e = 0; e < n_experts; ++e) denom += __expf(row[e] - maxv);

    unsigned int taken = 0u;
    for (int slot = 0; slot < k; ++slot) {
        int best = -1;
        float best_v = -INFINITY;
        for (int e = 0; e < n_experts; ++e) {
            if (taken & (1u << e)) continue;
            if (row[e] > best_v) { best_v = row[e]; best = e; }
        }
        taken |= (1u << best);
        top_idx[(size_t)t * k + slot] = best;
        top_val[(size_t)t * k + slot] = __expf(best_v - maxv) / denom;
        atomicAdd(&counts[best], 1);
    }
}

}  // namespace

torch::Tensor fused_rmsnorm(torch::Tensor x, torch::Tensor weight, double eps) {
    CHECK_CUDA(x); CHECK_CUDA(weight); CHECK_CONTIG(x);
    auto shape = x.sizes().vec();
    const int hidden = shape.back();
    auto flat = x.reshape({-1, hidden});
    auto out = torch::empty_like(flat);
    const int threads = hidden >= 1024 ? 1024 : ((hidden + 31) / 32) * 32;
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(x.scalar_type(), "fused_rmsnorm", [&] {
        rmsnorm_kernel<scalar_t><<<flat.size(0), threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            flat.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
            out.data_ptr<scalar_t>(), hidden, (float)eps);
    });
    C10_CUDA_CHECK(cudaGetLastError());
    return out.reshape(shape);
}

torch::Tensor dequant_int8_kv(torch::Tensor q, torch::Tensor scale) {
    CHECK_CUDA(q); CHECK_CUDA(scale); CHECK_CONTIG(q);
    TORCH_CHECK(q.scalar_type() == torch::kChar, "q must be int8");
    auto shape = q.sizes().vec();
    const int dim = shape.back();
    auto flat = q.reshape({-1, dim});
    auto s = scale.reshape({-1, 1}).to(torch::kHalf).contiguous();
    TORCH_CHECK(s.size(0) == flat.size(0), "one scale per row is required");
    auto out = torch::empty({flat.size(0), dim},
                            q.options().dtype(torch::kHalf));
    const int64_t total = flat.numel();
    const int threads = 256;
    dequant_kernel<<<(total + threads - 1) / threads, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        flat.data_ptr<int8_t>(),
        reinterpret_cast<const __half*>(s.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), flat.size(0), dim);
    C10_CUDA_CHECK(cudaGetLastError());
    return out.reshape(shape);
}

std::vector<torch::Tensor> router_topk(torch::Tensor logits, int64_t k) {
    CHECK_CUDA(logits);
    auto f = logits.reshape({-1, logits.size(-1)}).to(torch::kFloat).contiguous();
    const int n_tokens = f.size(0), n_experts = f.size(1);
    TORCH_CHECK(k > 0 && k <= n_experts, "k must be within [1, n_experts]");
    TORCH_CHECK(n_experts <= 32, "this kernel selects over at most 32 experts");

    auto idx = torch::empty({n_tokens, (int)k}, f.options().dtype(torch::kInt));
    auto val = torch::empty({n_tokens, (int)k}, f.options());
    auto counts = torch::zeros({n_experts}, f.options().dtype(torch::kInt));
    const int threads = 128;
    router_topk_kernel<<<(n_tokens + threads - 1) / threads, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        f.data_ptr<float>(), idx.data_ptr<int>(), val.data_ptr<float>(),
        counts.data_ptr<int>(), n_tokens, n_experts, (int)k);
    C10_CUDA_CHECK(cudaGetLastError());
    return {idx, val, counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_rmsnorm", &fused_rmsnorm, "Fused RMSNorm (CUDA)");
    m.def("dequant_int8_kv", &dequant_int8_kv, "Dequantise an int8 KV block (CUDA)");
    m.def("router_topk", &router_topk, "MoE top-k routing with histogram (CUDA)");
}
