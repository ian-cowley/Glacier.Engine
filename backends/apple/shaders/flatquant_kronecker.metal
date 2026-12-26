// Apple Silicon Metal 4 Compute Kernel: FlatQuant Kronecker Online Activation Rotation (Wave32)
// Matches frozen v1 contract (orthogonal-kronecker-pl-pr) & shaders/flatquant_kronecker.comp:
//   Given activation row x[b] of length D = kron_m * kron_n (D <= 8192),
//   reshape row-major to X[kron_m, kron_n]:
//     mode == 0 (forward): Y = P_L * X * P_R^T   (flattened row-major; matches (P_L (x) P_R) vec_row(X))
//     mode == 1 (inverse): Y = P_L^T * X * P_R   (exact inverse when P_L, P_R are orthogonal)
//   Y may alias X for zero-extra-buffer in-place rotation (Stage 1 reads all X into threadgroup sTmp
//   before threadgroup_barrier, and Stage 2 writes Y strictly after barrier).
//
// Threadgroup memory audit:
//   sTmp[8192] float = 32,768 bytes (exact 32 KiB Apple Silicon cap).
// Dispatch: threadgroups = (batch, 1, 1), threadsPerThreadgroup = (128, 1, 1).

#include <metal_stdlib>
using namespace metal;

struct FlatQuantKroneckerParams {
    uint batch;
    uint kron_m;
    uint kron_n;
    uint mode; // 0 = forward (P_L X P_R^T), 1 = inverse (P_L^T X P_R)
};

constant uint kFlatQuantTgBytes = 8192u * sizeof(float);
static_assert(kFlatQuantTgBytes == 32768u && kFlatQuantTgBytes <= 32768u,
              "flatquant_kronecker exceeds 32 KiB Apple Silicon threadgroup cap");

kernel void flatquant_kronecker(
    constant FlatQuantKroneckerParams& pc [[buffer(0)]],
    const device float*                X  [[buffer(1)]], // [batch, kron_m * kron_n]
    const device float*                PL [[buffer(2)]], // [kron_m, kron_m] row-major
    const device float*                PR [[buffer(3)]], // [kron_n, kron_n] row-major
    device float*                      Y  [[buffer(4)]], // [batch, kron_m * kron_n] (may alias X)
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint  lid                             [[thread_index_in_threadgroup]])
{
    threadgroup float sTmp[8192];

    uint b = tgid.x;
    uint m = pc.kron_m;
    uint n = pc.kron_n;
    if (b >= pc.batch || m == 0u || n == 0u || ulong(m) * ulong(n) > 8192ul) return;
    uint dim = m * n;

    ulong base = ulong(b) * ulong(dim);

    // Stage 1: T[i, k] = sum_{j=0..n-1} X[i, j] * (mode==0 ? P_R[k, j] : P_R[j, k])
    for (uint idx = lid; idx < dim; idx += 128u) {
        uint i = idx / n;
        uint k = idx - i * n;
        ulong x_row = base + ulong(i) * ulong(n);
        float acc = 0.0f;
        if (pc.mode == 0u) {
            uint pr_row = k * n;
            for (uint j = 0u; j < n; ++j) {
                acc = fma(X[x_row + j], PR[pr_row + j], acc);
            }
        } else {
            for (uint j = 0u; j < n; ++j) {
                acc = fma(X[x_row + j], PR[j * n + k], acc);
            }
        }
        sTmp[idx] = acc;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: Y[r, k] = sum_{i=0..m-1} (mode==0 ? P_L[r, i] : P_L[i, r]) * T[i, k]
    for (uint idx = lid; idx < dim; idx += 128u) {
        uint r = idx / n;
        uint k = idx - r * n;
        float acc = 0.0f;
        if (pc.mode == 0u) {
            uint pl_row = r * m;
            for (uint i = 0u; i < m; ++i) {
                acc = fma(PL[pl_row + i], sTmp[i * n + k], acc);
            }
        } else {
            for (uint i = 0u; i < m; ++i) {
                acc = fma(PL[i * m + r], sTmp[i * n + k], acc);
            }
        }
        Y[base + idx] = acc;
    }
}
