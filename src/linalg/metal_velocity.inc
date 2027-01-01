// VelaCFD - GPU-native finite-volume CFD
// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
R"msl(
// mode 0: right-preconditioned BiCGStab, 1: two-sided BiCG, 2: coloured GS.
// Each odd stage reduces the partial sums of the preceding vector stage.
kernel void velocity(device const int* offsets [[buffer(0)]],
                     device const int* cols [[buffer(1)]],
                     device const float* values [[buffer(2)]],
                     device const float* diag [[buffer(3)]],
                     device const float* rhs [[buffer(4)]],
                     device float* x [[buffer(5)]],
                     device State& state [[buffer(6)]],
                     constant int4& args [[buffer(7)]],
                     device float* r [[buffer(8)]],
                     device float* p [[buffer(9)]],
                     device float* ap [[buffer(10)]],
                     device float2* partial [[buffer(11)]],
                     device float* aux [[buffer(12)]],
                     device float* shadow [[buffer(13)]],
                     device float* q [[buffer(14)]],
                     device const float* transpose [[buffer(15)]],
                     device const int* color [[buffer(16)]],
                     device const float* z [[buffer(17)]],
                     device const float* zt [[buffer(18)]],
                     uint t [[thread_index_in_threadgroup]],
                     uint i [[thread_position_in_grid]],
                     uint g [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint simdGroup [[simdgroup_index_in_threadgroup]],
                     uint width [[threads_per_simdgroup]]) {
    threadgroup float2 tmp[256];
    threadgroup int done;
    if (t == 0) done = state.steps;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (done) return;
    const uint n = args.x;
    const int stage = args.y;
    const bool bicg = (args.w & 7) == 1;
    const bool ilu = args.w >= 8;
    float2 v = 0;
    if (stage == 11) {
        if (i < n && color[i] == args.w) {
            float value = rhs[i];
            for (int j = offsets[i]; j < offsets[i+1]; ++j) value -= values[j]*x[column(cols, i, j)];
            x[i] = value/diag[i];
        }
        return;
    }
    if (stage % 2) {
        for (uint j = t; j < (n+255)/256; j += 256) v += partial[j];
        float2 sum = groupSum(v, tmp, lane, simdGroup, width);
        if (t != 0) return;
        if (!all(isfinite(sum))) {
            state.steps = -1;
        } else if (stage == 1) {
            state.initial = sum.x;
            state.rho = sum.y;
            if (!(sum.x > 0)) state.steps = -1;
        } else if (stage == 3) {
            if (sum.x == 0) state.steps = -1;
            else state.alpha = state.rho/sum.x;
        } else if (stage == 7) {
            if (sum.x == 0 || sum.y == 0) state.steps = -1;
            else state.omega = sum.x/sum.y;
        // Restart BiCG from the true FP64 residual before long FP32
        // recurrences lose biorthogonality. The host checks convergence.
        } else if (sum.x <= state.initial*state.target || (bicg && args.z == bicgRestart)) {
            state.steps = args.z;
        } else if (stage == 9 || (bicg && stage == 5)) {
            if (state.rho == 0 || sum.y == 0) state.steps = -1;
            else {
                state.beta = sum.y/state.rho;
                if (!bicg) state.beta *= state.alpha/state.omega;
                state.rho = sum.y;
            }
        }
        return;
    }
    if (i < n) {
        if (stage == 0) {
            x[i] = 0;
            r[i] = rhs[i];
            p[i] = bicg ? (ilu ? z[i] : rhs[i]/diag[i]) : rhs[i];
            if (bicg) {
                shadow[i] = rhs[i];
                q[i] = ilu ? zt[i] : p[i];
            }
            v = float2(rhs[i]*rhs[i], rhs[i]*p[i]);
        } else if (stage == 2 && bicg) {
            float y = diag[i]*p[i], z = diag[i]*q[i];
            for (int j = offsets[i]; j < offsets[i+1]; ++j) {
                y += values[j]*p[column(cols, i, j)];
                z += transpose[j]*q[column(cols, i, j)];
            }
            ap[i] = y;
            aux[i] = z;
            v.x = q[i]*y;
        } else if (stage == 2 || stage == 6) {
            device const float* d = stage == 2 ? p : r;
            float y = ilu ? diag[i]*z[i] : d[i];
            for (int j = offsets[i]; j < offsets[i+1]; ++j) {
                int col = column(cols, i, j);
                y += values[j]*(ilu ? z[col] : d[col]/diag[col]);
            }
            if (stage == 2) {
                ap[i] = y;
                v.x = rhs[i]*y;
            } else {
                aux[i] = y;
                v = float2(y*r[i], y*y);
            }
        } else if (stage == 4) {
            x[i] += state.alpha*(bicg ? p[i] : (ilu ? z[i] : p[i]/diag[i]));
            r[i] -= state.alpha*ap[i];
            v.x = r[i]*r[i];
            if (bicg) {
                shadow[i] -= state.alpha*aux[i];
                v.y = shadow[i]*(r[i]/diag[i]);
            }
        } else if (stage == 8) {
            x[i] += state.omega*(ilu ? z[i] : r[i]/diag[i]);
            r[i] -= state.omega*aux[i];
            v = float2(r[i]*r[i], rhs[i]*r[i]);
        } else if (stage == 10) {
            if (bicg) {
                p[i] = (ilu ? z[i] : r[i]/diag[i]) + state.beta*p[i];
                q[i] = (ilu ? zt[i] : shadow[i]/diag[i]) + state.beta*q[i];
            } else {
                p[i] = r[i] + state.beta*(p[i] - state.omega*ap[i]);
            }
        } else if (stage == 14) {
            v = float2(r[i]*r[i], shadow[i]*z[i]);
        } else if (stage == 12) {
            float residual = rhs[i] - diag[i]*x[i];
            for (int j = offsets[i]; j < offsets[i+1]; ++j) residual -= values[j]*x[column(cols, i, j)];
            v.x = residual*residual;
        }
    }
    if (stage == 10 || (stage == 4 && bicg && ilu)) return;
    float2 sum = groupSum(v, tmp, lane, simdGroup, width);
    if (t == 0) partial[g] = sum;
}
)msl"
