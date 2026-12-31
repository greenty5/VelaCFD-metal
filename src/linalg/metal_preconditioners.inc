// VelaCFD - GPU-native finite-volume CFD
// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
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
        int col = column(cols, i, j);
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
    int delta[4];
    float coarse;  // scale of the coarse-grid correction
};

// s minus the off-diagonal products of a row with x(column).
template <class X>
inline float subtractNeighbours(float s, int row, device const int* offsets, device const int* cols,
                                device const float* values, constant CycleParams& params, X x) {
    const int first = offsets[row];
    if (first < 0) {
        for (int k = 0; k < 4; ++k) s -= values[(~first)+k]*x(row+params.delta[k]);
    } else {
        int end = offsets[row+1];
        if (end < 0) end = ~end;
        for (int j = first; j < end; ++j) s -= values[j]*x(column(cols, row, j));
    }
    return s;
}

// Symmetric V-cycle with Chebyshev smoothing. A step computes
// next = x + c.x*(x - previous) + c.y*(b-Ax)/diag, where next holds the
// previous iterate on entry, and c = poly[0] in the first step and poly[1] in
// the second. Coefficients, RHS and solution belong to the current level,
// transfer maps to the coarse member of each pair.
kernel void multigrid(device const State& state [[buffer(6)]],
                      constant float2* poly [[buffer(16)]],
                      device float* next [[buffer(17)]],
                      constant CycleParams& params [[buffer(18)]],
                      constant int2& args [[buffer(20)]],
                      device const float* b [[buffer(21)]],
                      device float* x [[buffer(22)]],
                      device const int* offsets [[buffer(23)]],
                      device const int* cols [[buffer(24)]],
                      device const float* values [[buffer(25)]],
                      device const float* diag [[buffer(26)]],
                      device const int* map [[buffer(28)]],
                      device const int* fineCells [[buffer(29)]],
                      device float* other [[buffer(30)]],
                      uint i [[thread_position_in_grid]]) {
    if (state.steps || i >= uint(args.x)) return;
    auto subtract = [&](float s, int row, auto value) {
        return subtractNeighbours(s, row, offsets, cols, values, params, value);
    };
    auto current = [&](int c) { return x[c]; };
    // The iterate with the coarse correction applied on the fly.
    auto corrected = [&](int c) { return x[c]+params.coarse*other[map[c]]; };
    switch (args.y) {
    case 0: {
        // Both steps from zero.
        const float s = subtract(b[i], i, [&](int c) { return poly[0].y*b[c]/diag[c]; });
        const float x1 = poly[0].y*b[i]/diag[i];
        next[i] = x1 + poly[1].x*x1 + poly[1].y*(s/diag[i]-x1);
        break;
    }
    case 1:
    case 2: {
        constant float2& c = poly[args.y-1];
        const float s = subtract(b[i], i, current)/diag[i] - x[i];
        next[i] = x[i] + c.x*(x[i]-next[i]) + c.y*s;
        break;
    }
    case 3: {
        // First step after the coarse correction.
        const float s = subtract(b[i], i, corrected);
        const float x0 = corrected(i);
        next[i] = x0 + poly[0].y*(s/diag[i]-x0);
        break;
    }
    case 4: {
        // Second step after stage 3: next still lacks the coarse correction.
        const float s = subtract(b[i], i, current)/diag[i] - x[i];
        const float x0 = next[i]+params.coarse*other[map[i]];
        next[i] = x[i] + poly[1].x*(x[i]-x0) + poly[1].y*s;
        break;
    }
    case 5: {
        // Sum fine residuals directly into the coarse right-hand side.
        float sum = 0;
        for (int k = map[i]; k < map[i+1]; ++k) {
            const int c = fineCells[k];
            sum += subtract(b[c]-diag[c]*x[c], c, current);
        }
        other[i] = sum;
        break;
    }
    case 6: {
        // The dense inverse is prepared with the Galerkin matrices.
        float sum = 0;
        for (uint j = 0; j < uint(args.x); ++j) sum += values[i*args.x+j]*b[j];
        x[i] = sum;
        break;
    }
    case 7:
        // The residual, into the iterate that the next step overwrites.
        next[i] = subtract(b[i]-diag[i]*x[i], i, current);
        break;
    case 8: {
        // Sum the residuals of stage 7 into the coarse right-hand side.
        float sum = 0;
        for (int k = map[i]; k < map[i+1]; ++k) sum += x[fineCells[k]];
        other[i] = sum;
        break;
    }
    }
}
)msl"
