R"msl(
// One dispatch per colour enforces all lower/upper dependencies. The
// coefficient of the reversed face is supplied for nonsymmetric DILU.
kernel void incomplete(device const State& state [[buffer(6)]],
                       device const int* offsets [[buffer(0)]],
                       device const int* cols [[buffer(1)]],
                       device const float* values [[buffer(2)]],
                       device const float* diag [[buffer(3)]],
                       device const float* transposed [[buffer(15)]],
                       device const int* color [[buffer(16)]],
                       device float* inverse [[buffer(19)]],
                       constant int4& args [[buffer(20)]],
                       device const float* b [[buffer(21)]],
                       device float* x [[buffer(22)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= uint(args.x) || state.steps || color[i] != args.y) return;
    const int stage = args.z;
    device const float* a = args.w ? transposed : values;
    float s = 0;
    for (int j = offsets[i]; j < offsets[i+1]; ++j) {
        int col = cols[j];
        if (stage == 0) {
            if (color[col] < args.y) s += values[j]*transposed[j]*inverse[col];
        } else if (stage == 1 ? color[col] < args.y : color[col] > args.y) {
            s += a[j]*x[col];
        }
    }
    if (stage == 0) {
        float pivot = diag[i] - s;
        inverse[i] = pivot > 0 && isfinite(pivot) ? 1.0f/pivot : NAN;
    } else if (stage == 1) {
        x[i] = (b[i]-s)*inverse[i];
    } else {
        x[i] -= s*inverse[i];
    }
}

struct CycleParams {
    float omega;
    int delta[4];
};

inline float subtractNeighbours(float s, int row, device const int* offsets,
                                device const int* cols, device const float* values,
                                device const float* x, constant CycleParams& params) {
    int first = offsets[row];
    if (first < 0) {
        for (int k = 0; k < 4; ++k)
            s -= values[(~first)+k]*x[row+params.delta[k]];
    } else {
        int end = offsets[row+1];
        if (end < 0) end = ~end;
        for (int j = first; j < end; ++j) s -= values[j]*x[cols[j]];
    }
    return s;
}

// Symmetric V-cycle. Coefficients, RHS and solution belong to the current
// level. Transfer maps belong to the coarse member of each pair.
kernel void multigrid(device const State& state [[buffer(6)]],
                      constant CycleParams& params [[buffer(18)]],
                      threadgroup float* work [[threadgroup(0)]],
                      device const int* order [[buffer(19)]],
                      constant int4& args [[buffer(20)]],
                      device const float* b [[buffer(21)]],
                      device float* x [[buffer(22)]],
                      device const int* offsets [[buffer(23)]],
                      device const int* cols [[buffer(24)]],
                      device const float* values [[buffer(25)]],
                      device const float* diag [[buffer(26)]],
                      device const int* color [[buffer(27)]],
                      device const int* map [[buffer(28)]],
                      device const int* fineCells [[buffer(29)]],
                      device float* other [[buffer(30)]],
                      uint i [[thread_position_in_grid]]) {
    if (state.steps) return;
    const float omega = params.omega;
    // A complete small level fits in one group. Keep every lane active
    // through the barriers, including the tail of a non-multiple of 256.
    if (args.w) {
        const bool reverse = args.y == 6;
        for (uint row = i; row < uint(args.x); row += 256) {
            float v = args.y == 5 ? 0 : x[row];
            if (reverse) v += other[map[row]];
            work[row] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int sweep = 0; sweep < args.w; ++sweep) {
            for (int k = 0; k < args.z; ++k) {
                const int c = reverse ? args.z-1-k : k;
                for (uint pos = order[c]+i; pos < uint(order[c+1]); pos += 256) {
                    const int row = order[pos];
                    float s = b[row];
                    for (int j = offsets[row]; j < offsets[row+1]; ++j)
                        s -= values[j]*work[cols[j]];
                    work[row] = omega == 1 ? s/diag[row] : work[row] + omega*(s/diag[row]-work[row]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint row = i; row < uint(args.x); row += 256) x[row] = work[row];
        return;
    }
    if (i >= uint(args.x)) return;
    switch (args.y) {
    case 8:
        x[i] = color[i] == 0 ? omega*(b[i]/diag[i]) : 0;
        break;
    case 0:
        x[i] = 0;
        break;
    case 9:
    case 1: {
        if (args.y == 1 && color[i] != args.z) return;
        const int row = args.y == 9 ? order[args.z+i] : int(i);
        float s = subtractNeighbours(b[row], row, offsets, cols, values, x, params);
        x[row] = omega == 1 ? s/diag[row] : x[row] + omega*(s/diag[row]-x[row]);
        break;
    }
    case 2: {
        // Sum fine residuals directly into the coarse right-hand side.
        float sum = 0;
        for (int k = map[i]; k < map[i+1]; ++k) {
            int c = fineCells[k];
            float r = b[c]-diag[c]*x[c];
            sum += subtractNeighbours(r, c, offsets, cols, values, x, params);
        }
        other[i] = sum;
        break;
    }
    case 3: {
        // The dense inverse is prepared with the Galerkin matrices.
        float sum = 0;
        for (uint j = 0; j < uint(args.x); ++j) sum += values[i*args.x+j]*b[j];
        x[i] = sum;
        break;
    }
    case 4:
        x[i] += other[map[i]];
        break;
    }
}
)msl"
