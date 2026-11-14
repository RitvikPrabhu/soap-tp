// Bounded FP32 panel QR; explicit stream, no solver interposition or allocation.
#include <hip/hip_runtime.h>
#include <atomic>
#include <cmath>

namespace {
constexpr int threads = 256;
std::atomic<unsigned long long> calls{0}, compact_t_calls{0};

__global__ void compact_t(const float* inner, const float* tau, float* t, int b)
{
    extern __shared__ float table[];
    int lane = threadIdx.x;
    for (int i = lane; i < b*b; i += blockDim.x) table[i] = 0.0f;
    __syncthreads();
    for (int j = 0; j < b; ++j) {
        for (int i = lane; i < j; i += blockDim.x) {
            float sum = 0.0f;
            for (int k = 0; k < j; ++k) sum += table[i*b+k]*inner[k*b+j];
            table[i*b+j] = -tau[j]*sum;
        }
        if (lane == 0) table[j*b+j] = tau[j];
        __syncthreads();
    }
    for (int i = lane; i < b*b; i += blockDim.x) t[i] = table[i];
}

__global__ void reflector(float* a, float* tau, int m, int lda, int j)
{
    __shared__ float work[threads], scale, tail_max, beta, denominator, coefficient;
    int t = threadIdx.x;
    float maximum = 0.0f;
    for (int row = j+1+t; row < m; row += threads)
        maximum = fmaxf(maximum, fabsf(a[row+j*lda]));
    work[t] = maximum;
    __syncthreads();
    for (int offset = threads/2; offset; offset /= 2) {
        if (t < offset) work[t] = fmaxf(work[t], work[t+offset]);
        __syncthreads();
    }
    if (t == 0) {
        tail_max = work[0];
        scale = fmaxf(tail_max, fabsf(a[j+j*lda]));
    }
    __syncthreads();
    if (tail_max == 0.0f) {
        if (t == 0) tau[j] = 0.0f;
        for (int row = j+1+t; row < m; row += threads) a[row+j*lda] = 0.0f;
        return;
    }
    float sum = 0.0f;
    for (int row = j+1+t; row < m; row += threads) {
        float x = a[row+j*lda]/scale;
        sum += x*x;
    }
    work[t] = sum;
    __syncthreads();
    for (int offset = threads/2; offset; offset /= 2) {
        if (t < offset) work[t] += work[t+offset];
        __syncthreads();
    }
    if (t == 0) {
        float alpha = a[j+j*lda]/scale;
        beta = -copysignf(sqrtf(alpha*alpha+work[0]), alpha);
        coefficient = 1.0f-alpha/beta;
        denominator = alpha-beta;
        tau[j] = coefficient;
        a[j+j*lda] = beta*scale;
    }
    __syncthreads();
    for (int row = j+1+t; row < m; row += threads)
        a[row+j*lda] = (a[row+j*lda]/scale)/denominator;
}

__global__ void apply(float* a, const float* tau, int m, int lda, int j)
{
    __shared__ float work[threads];
    int t = threadIdx.x, col = j+1+blockIdx.x;
    if (tau[j] == 0.0f) return;
    float dot = 0.0f;
    for (int row = j+t; row < m; row += threads)
        dot += (row == j ? 1.0f : a[row+j*lda])*a[row+col*lda];
    work[t] = dot;
    __syncthreads();
    for (int offset = threads/2; offset; offset /= 2) {
        if (t < offset) work[t] += work[t+offset];
        __syncthreads();
    }
    float factor = tau[j]*work[0];
    for (int row = j+t; row < m; row += threads)
        a[row+col*lda] -= (row == j ? 1.0f : a[row+j*lda])*factor;
}
}

extern "C" unsigned long long soap_blocked_panel_qr_calls() { return calls.load(); }
extern "C" unsigned long long soap_blocked_compact_t_calls() { return compact_t_calls.load(); }

extern "C" int soap_blocked_compact_t(const float* inner, const float* tau, float* t,
                                      int b, hipStream_t stream)
{
    if (!inner || !tau || !t || b < 1 || b > 64) return int(hipErrorInvalidValue);
    compact_t<<<1, 64, b*b*sizeof(float), stream>>>(inner, tau, t, b);
    int status = int(hipGetLastError());
    if (!status) ++compact_t_calls;
    return status;
}

extern "C" int soap_blocked_panel_qr(float* a, float* tau, int m, int b,
                                    int lda, hipStream_t stream)
{
    if (!a || !tau || m < 1 || b < 1 || b > m || lda < m)
        return int(hipErrorInvalidValue);
    ++calls;
    for (int j = 0; j < b; ++j) {
        reflector<<<1, threads, 0, stream>>>(a, tau, m, lda, j);
        if (j+1 < b) apply<<<b-j-1, threads, 0, stream>>>(a, tau, m, lda, j);
    }
    return int(hipGetLastError());
}
