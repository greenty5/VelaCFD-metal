// VelaCFD - GPU-native finite-volume CFD
// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
#include "vela/linalg/metal_solver.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "metal_cycle.hpp"
#include "vela/core/exec.hpp"
#include "vela/linalg/vector_ops.hpp"

namespace vela::linalg {
namespace {

// Keep the low-overhead single-group kernel for small systems.
constexpr int smallGrid = 512;
// Iterations after which the velocity kernel restarts BiCG.
constexpr int bicgRestart = 48;
const char* source = R"msl(
#include <metal_stdlib>
using namespace metal;
// The time of the kernels is that of their memory traffic. Where every column
// is near its row, cols holds the 16-bit distances instead of the columns.
constant bool nearColumns [[function_constant(0)]];
inline int column(device const int* cols, int row, int j) {
    return nearColumns ? row + ((device const short*)cols)[j] : cols[j];
}
float sum256(float value, threadgroup float* tmp, uint t) {
    tmp[t] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 128; k; k >>= 1) {
        if (t < k) tmp[t] += tmp[t+k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float result = tmp[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}
kernel void pcg(device const int* offsets [[buffer(0)]],
                device const int* cols [[buffer(1)]],
                device const float* values [[buffer(2)]],
                device const float* diag [[buffer(3)]],
                device const float* rhs [[buffer(4)]],
                device float* delta [[buffer(5)]],
                device int* steps [[buffer(6)]],
                constant int2& args [[buffer(7)]],
                uint t [[thread_index_in_threadgroup]]) {
    threadgroup float r[512], p[512], ap[512], tmp[256];
    int n = args.x;
    // A zero iteration budget requests the independent SpMV validation pass.
    if (args.y == 0) {
        for (int i = t; i < n; i += 256) {
            float v = diag[i]*rhs[i];
            for (int j = offsets[i]; j < offsets[i+1]; ++j) v += values[j]*rhs[column(cols, i, j)];
            delta[i] = v;
        }
        return;
    }
    float rr = 0, rz = 0;
    for (int i = t; i < n; i += 256) {
        delta[i] = 0;
        r[i] = rhs[i];
        p[i] = r[i] / diag[i];
        rr += r[i]*r[i];
        rz += r[i]*p[i];
    }
    float initial = sum256(rr, tmp, t);
    float rho = sum256(rz, tmp, t);
    if (!(initial > 0) || !isfinite(initial)) return;
    for (int k = 1; k <= args.y; ++k) {
        float pap = 0;
        for (int i = t; i < n; i += 256) {
            float v = diag[i]*p[i];
            for (int j = offsets[i]; j < offsets[i+1]; ++j) v += values[j]*p[column(cols, i, j)];
            ap[i] = v;
            pap += p[i]*v;
        }
        float curvature = sum256(pap, tmp, t);
        if (!(curvature > 0) || !isfinite(curvature)) return;
        float alpha = rho / curvature;
        rr = 0;
        rz = 0;
        for (int i = t; i < n; i += 256) {
            delta[i] += alpha*p[i];
            r[i] -= alpha*ap[i];
            rr += r[i]*r[i];
            rz += r[i]*r[i]/diag[i];
        }
        float norm2 = sum256(rr, tmp, t);
        if (!isfinite(norm2)) return;
        if (norm2 <= initial*1e-4f) {
            if (t == 0) steps[0] = k;
            return;
        }
        float next = sum256(rz, tmp, t);
        for (int i = t; i < n; i += 256) p[i] = r[i]/diag[i] + (next/rho)*p[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        rho = next;
    }
    // Out of iterations: delta is still a valid correction.
    if (t == 0) steps[0] = args.y;
}
// Each dispatch is a global synchronization boundary. Each vector stage
// produces one pair of partial sums per group, consumed by one reduction.
// target: squared residual reduction of this correction.
struct State {
    float initial, rho, alpha, beta, omega, target;
    int steps;
};
// Reduce both inner products together. Only lane zero of the first SIMD
// group consumes the final sum, so no broadcast barrier is necessary.
float2 groupSum(float2 v, threadgroup float2* scratch, uint lane, uint simdGroup, uint width) {
    float2 total = simd_sum(v);
    if (lane == 0) scratch[simdGroup] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 partialSum = 0;
    if (simdGroup == 0) {
        for (uint j = lane; j < 256/width; j += width) partialSum += scratch[j];
        partialSum = simd_sum(partialSum);
    }
    return partialSum;
}

kernel void distributed(device const int* offsets [[buffer(0)]],
                        device const int* cols [[buffer(1)]],
                        device const float* values [[buffer(2)]],
                        device const float* diag [[buffer(3)]],
                        device const float* rhs [[buffer(4)]],
                        device float* delta [[buffer(5)]],
                        device State& state [[buffer(6)]],
                        constant int4& args [[buffer(7)]],
                        device float* r [[buffer(8)]],
                        device float* p [[buffer(9)]],
                        device float* ap [[buffer(10)]],
                        device float2* partial [[buffer(11)]],
                        device const float* z [[buffer(17)]],
                        uint t [[thread_index_in_threadgroup]],
                        uint i [[thread_position_in_grid]],
                        uint g [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint simdGroup [[simdgroup_index_in_threadgroup]],
                        uint width [[threads_per_simdgroup]]) {
    threadgroup float2 tmp[256];
    const uint n = args.x;
    const int stage = args.y;
    const bool preconditioned = args.w == 4;
    float2 v = 0;
    // Only the reduction dispatch writes state. Publish the early-out
    // decision to all lanes before any lane can update it.
    threadgroup int done;
    if (t == 0) done = state.steps;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (done) return;
    if (stage == 1 || stage == 3 || stage == 5) {
        for (uint j = t; j < (n+255)/256; j += 256) v += partial[j];
        float2 sum = groupSum(v, tmp, lane, simdGroup, width);
        float a = sum.x, b = sum.y;
        if (t != 0) return;
        if (!isfinite(a) || !isfinite(b) || a < 0) {
            state.steps = -1;
        } else if (stage == 1) {
            state.initial = a;
            state.rho = b;
            if (!(a > 0 && b > 0)) state.steps = -1;
        } else if (stage == 3) {
            if (a > 0) state.alpha = state.rho/a;
            else state.steps = -1;
        } else if (a <= state.initial*state.target) {
            state.steps = args.z;
        } else {
            state.beta = b/state.rho;
            state.rho = b;
        }
        return;
    }
    if (i < n) {
        if (stage == 0) {
            delta[i] = 0;
            r[i] = rhs[i];
            p[i] = preconditioned ? z[i] : r[i]/diag[i];
            v = float2(r[i]*r[i], r[i]*p[i]);
        } else if (stage == 2 || stage == 7) {
            device const float* x = stage == 7 ? rhs : p;
            float y = diag[i]*x[i];
            for (int j = offsets[i]; j < offsets[i+1]; ++j) y += values[j]*x[column(cols, i, j)];
            if (stage == 7) delta[i] = y;
            else {
                ap[i] = y;
                v.x = y*p[i];
            }
        } else if (stage == 4) {
            delta[i] += state.alpha*p[i];
            r[i] -= state.alpha*ap[i];
            v = float2(r[i]*r[i], r[i]*r[i]/diag[i]);
        } else if (stage == 6) {
            p[i] = (preconditioned ? z[i] : r[i]/diag[i]) + state.beta*p[i];
        } else if (stage == 8) {
            v = float2(r[i]*r[i], r[i]*z[i]);
        }
    }
    if (stage == 6 || stage == 7 || (stage == 4 && preconditioned)) return;
    float2 sum = groupSum(v, tmp, lane, simdGroup, width);
    if (t == 0) partial[g] = sum;
}
)msl"
#include "metal_preconditioners.inc"
#include "metal_velocity.inc"
    ;

// The constant part of the error, removed exactly in FP64. Closed domains fix
// the pressure level in one cell only, a nearly singular mode that FP32
// restarts resolve slowly.
class ConstantMode {
    Array<scalar> rowSum_;
    double energy_ = 0;

public:
    ConstantMode(const LduMatrix& A, Array<scalar>& tmp) : rowSum_(A.nCells()) {
        scalar* one = tmp.data();
        parallel_for(A.nCells(), [=](label i) { one[i] = 1; });
        A.Amul(rowSum_.span(), tmp.cspan());
        const scalar* row = rowSum_.data();
        energy_ = parallel_sum<scalar>(A.nCells(), [=](label i) { return row[i]; });
    }

    // Updates x and its residual. Returns the new L1 norm of the residual.
    double remove(int n, double sign, scalar* x, scalar* res, double norm) const {
        if (!(energy_ * sign > 0)) return norm;
        const double shift = parallel_sum<scalar>(n, [=](label i) { return res[i]; }) / energy_;
        const scalar* row = rowSum_.data();
        return parallel_sum<scalar>(n, [=](label i) {
            x[i] += shift;
            res[i] -= shift * row[i];
            return std::abs(res[i]);
        });
    }
};

// The matrix the GAMG levels on the GPU belong to. Pressure correctors solve
// the same one several times, each time in a new LduMatrix.
class CycleMatrix {
    Array<scalar> diag_, upper_;
    std::uint64_t addressing_ = 0, maps_ = 0;
    double coarseScale_ = 0;

    static bool equal(const Array<scalar>& a, Span<const scalar> b) {
        const scalar *p = a.data(), *q = b.data();
        return a.size() == b.size() && !parallel_sum<label>(b.size(), [=](label i) { return label(!(p[i] == q[i])); });
    }
    static void assign(Array<scalar>& a, Span<const scalar> b) {
        if (a.size() != b.size()) a = Array<scalar>(b.size());
        copy(a.span(), b);
    }

public:
    std::unique_ptr<ConstantMode> constant;

    void clear() { addressing_ = 0; }

    // Whether every FP64 coefficient, the levels and the scale are the same.
    // Interface weights could change without the coefficients.
    bool matches(const LduMatrix& A, const GAMGHierarchy& hierarchy, double coarseScale) const {
        return addressing_ && addressing_ == A.addressing().id() && hierarchy.holds(A.addressing()) &&
               maps_ == hierarchy.mapsId() && coarseScale_ == coarseScale && equal(diag_, A.diag()) &&
               equal(upper_, A.upper());
    }

    void set(const LduMatrix& A, const GAMGHierarchy& hierarchy, double coarseScale) {
        if (A.addressing().hasInterfaces()) return;
        assign(diag_, A.diag());
        assign(upper_, A.upper());
        maps_ = hierarchy.mapsId();
        coarseScale_ = coarseScale;
        addressing_ = A.addressing().id();
    }
};

struct Context {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    // One for 32-bit columns and one for 16-bit distances.
    using Pipelines = std::array<id<MTLComputePipelineState>, 2>;
    id<MTLComputePipelineState> pipeline;
    Pipelines multi, velocity, incomplete, multigrid;
    id<MTLBuffer> buffers[20] = {};
    MetalCycle cycle;
    CycleMatrix cycleMatrix;
    // LduAddressing::id() of the rows and of the colouring in the buffers, and
    // the sign of the uploaded coefficients.
    std::uint64_t rowsId = 0, coloringId = 0;
    bool nearColumns = false;  // form of the columns in the buffers
    double sign = 0;

    Context() {
        if (!queue) throw std::runtime_error("Metal device or queue unavailable");
        NSError* error = nil;
        auto options = [MTLCompileOptions new];
        // The kernels also need the Metal Shading Language 3.2 of that release.
        if (@available(macOS 15.0, *))
            options.mathMode = MTLMathModeSafe;
        else
            throw std::runtime_error("The Metal solvers require macOS 15 or newer");
        auto library = [device newLibraryWithSource:@(source) options:options error:&error];
        if (!library) throw std::runtime_error(error.localizedDescription.UTF8String);
        auto buildOne = [&](NSString* name, bool nearColumns) {
            NSError* failure = nil;
            auto constants = [MTLFunctionConstantValues new];
            [constants setConstantValue:&nearColumns type:MTLDataTypeBool atIndex:0];
            auto function = [library newFunctionWithName:name constantValues:constants error:&failure];
            auto state = function ? [device newComputePipelineStateWithFunction:function error:&failure] : nil;
            if (!state) throw std::runtime_error(failure.localizedDescription.UTF8String);
            if (state.maxTotalThreadsPerThreadgroup < 256) throw std::runtime_error("Metal threadgroup too small");
            return state;
        };
        auto build = [&](NSString* name) { return Pipelines{buildOne(name, false), buildOne(name, true)}; };
        static_assert(smallGrid <= farthestColumn);
        pipeline = buildOne(@"pcg", true);
        multi = build(@"distributed");
        velocity = build(@"velocity");
        incomplete = build(@"incomplete");
        multigrid = build(@"multigrid");
        std::printf("Metal device=%s\n", device.name.UTF8String);
    }

    template <class T>
    T* reserve(int slot, int n) {
        const size_t bytes = sizeof(T) * std::max(n, 1);
        if (buffers[slot].length < bytes)
            buffers[slot] = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buffers[slot]) throw std::runtime_error("Metal allocation failed");
        return static_cast<T*>(buffers[slot].contents);
    }

    enum Mode { Pressure = -1, BiCGStab, BiCG, GaussSeidel, SymGaussSeidel };

    enum class Precon { Diagonal, Incomplete, GAMG };

    int dispatchMulti(int n, int limit, Mode mode = Pressure, int colors = 0, Precon precon = Precon::Diagonal,
                      int cycles = 1, bool factor = false, double reduction = 1e-2) {
        const bool external = precon != Precon::Diagonal;
        const int groups = (n - 1) / 256 + 1;
        struct State {
            float initial, rho, alpha, beta, omega, target;
            int steps;
        };
        auto state = reserve<State>(6, 1);
        *state = {};
        state->target = reduction * reduction;
        for (int i = 8; i <= 10; ++i) reserve<float>(i, n);
        reserve<float>(11, 2 * groups);
        reserve<float>(17, external ? n : 1);
        reserve<float>(18, external && mode == BiCG ? n : 1);
        if (precon == Precon::Incomplete) reserve<float>(19, n);
        if (mode != Pressure) {
            reserve<float>(12, n);
            reserve<float>(13, mode == BiCG ? n : 1);
            reserve<float>(14, mode == BiCG ? n : 1);
            // Unused buffer arguments must still be bound.
            reserve<float>(15, 1);
            reserve<int>(16, 1);
        }
        // Batch iterations to avoid a CPU round trip for every dot product.
        int k = 0;
        using Clock = std::chrono::steady_clock;
        auto stats = metalStats;
        do {
            int launches = 0;
            const auto start = stats ? Clock::now() : Clock::time_point{};
            auto command = [queue commandBuffer];
            auto encoder = [command computeCommandEncoder];
            if (!encoder) throw std::runtime_error("Metal encoder unavailable");
            auto mainPipeline = (mode == Pressure ? multi : velocity)[nearColumns];
            [encoder setComputePipelineState:mainPipeline];
            for (int i = 0; i < (mode == Pressure ? 12 : 17); ++i)
                if (i != 7) [encoder setBuffer:buffers[i] offset:0 atIndex:i];
            [encoder setBuffer:buffers[17] offset:0 atIndex:17];
            [encoder setBuffer:buffers[18] offset:0 atIndex:18];
            const int operation = mode == Pressure ? (external ? 4 : -1) : int(mode) + (external ? 8 : 0);
            auto launch = [&](int stage, int count, int color = 0) {
                ++launches;
                int args[4] = {n, stage, k, stage == 11 ? color : operation};
                [encoder setBytes:args length:sizeof(args) atIndex:7];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            };
            auto apply = [&](int input, bool transposed = false) {
                const int output = transposed ? 18 : 17;
                const int before = launches;
                if (precon == Precon::GAMG) {
                    launches += cycle.encode(encoder, multigrid, buffers[input], buffers[output], cycles);
                    // The cycle binds its own buffers, and a one-level hierarchy never returns to the result.
                    [encoder setBuffer:buffers[output] offset:0 atIndex:output];
                } else {
                    [encoder setComputePipelineState:incomplete[nearColumns]];
                    for (int slot : {15, 16, 19}) [encoder setBuffer:buffers[slot] offset:0 atIndex:slot];
                    [encoder setBuffer:buffers[input] offset:0 atIndex:21];
                    [encoder setBuffer:buffers[output] offset:0 atIndex:22];
                    auto sweep = [&](int stage, int c) {
                        int args[] = {n, c, stage, int(transposed)};
                        [encoder setBytes:args length:sizeof(args) atIndex:20];
                        [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        ++launches;
                    };
                    if (factor) {
                        for (int c = 0; c < colors; ++c) sweep(0, c);
                        factor = false;
                    }
                    for (int c = 0; c < colors; ++c) sweep(1, c);
                    // The highest colour has no later neighbours.
                    for (int c = colors - 2; c >= 0; --c) sweep(2, c);
                }
                if (stats) stats->preconditionerDispatches += launches - before;
                [encoder setComputePipelineState:mainPipeline];
            };
            if (!limit)
                launch(7, groups);
            else if (!k) {
                if (external && mode != BiCGStab) {
                    apply(4);
                    if (mode == BiCG) apply(4, true);
                }
                launch(0, groups);
                launch(1, 1);
            }
            const int end = std::min(k + (mode == Pressure && !external ? 128 : 4), limit);
            while (k < end) {
                ++k;
                if (mode == GaussSeidel || mode == SymGaussSeidel) {
                    for (int c = 0; c < colors; ++c) launch(11, groups, c);
                    // Sweeping the highest colour twice in a row changes nothing.
                    if (mode == SymGaussSeidel)
                        for (int c = colors - 2; c >= 0; --c) launch(11, groups, c);
                    launch(12, groups);
                    launch(13, 1);
                    continue;
                }
                if (mode == BiCG || mode == BiCGStab) {
                    // Matrix products, alpha and intermediate residual. BiCGStab
                    // adds the second product, omega and residual update.
                    for (int stage = 2; stage <= (mode == BiCG ? 5 : 9); ++stage) {
                        if (external && mode == BiCGStab && (stage == 2 || stage == 6)) apply(stage == 2 ? 9 : 8);
                        if (external && mode == BiCG && stage == 5) {
                            apply(8);
                            apply(13, true);
                            launch(14, groups);
                        }
                        launch(stage, stage % 2 ? 1 : groups);
                    }
                    launch(10, groups);
                    continue;
                }
                launch(2, groups);  // A*p, p.A*p
                launch(3, 1);       // alpha
                launch(4, groups);  // delta, residual, r.r and r.z
                if (external) {
                    apply(8);
                    launch(8, groups);  // r.r and r.z with the new preconditioned residual
                }
                launch(5, 1);       // convergence and beta
                launch(6, groups);  // direction
            }
            [encoder endEncoding];
            [command commit];
            const auto submitted = stats ? Clock::now() : Clock::time_point{};
            [command waitUntilCompleted];
            if (stats) {
                const double gpuTime = command.GPUEndTime - command.GPUStartTime;
                ++stats->batches;
                stats->dispatches += launches;
                stats->encodeSeconds += std::chrono::duration<double>(submitted - start).count();
                stats->gpuSeconds += gpuTime;
                stats->waitSeconds += std::chrono::duration<double>(Clock::now() - submitted).count() - gpuTime;
            }
            if (command.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("Metal command failed");
        } while (!state->steps && k < limit);
        if (state->steps < 0) throw std::runtime_error("Metal Krylov breakdown");
        // Out of iterations, the iterate is still a valid correction.
        return state->steps ? state->steps : k;
    }

    int dispatch(int n, int limit) {
        if (n > smallGrid) return dispatchMulti(n, limit);
        int* steps = reserve<int>(6, 1);
        *steps = 0;
        auto command = [queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        if (!encoder) throw std::runtime_error("Metal encoder unavailable");
        [encoder setComputePipelineState:pipeline];
        for (int i = 0; i < 7; ++i) [encoder setBuffer:buffers[i] offset:0 atIndex:i];
        int args[] = {n, limit};
        [encoder setBytes:args length:sizeof(args) atIndex:7];
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("Metal command failed");
        if (metalStats) {
            ++metalStats->batches;
            ++metalStats->dispatches;
            metalStats->gpuSeconds += command.GPUEndTime - command.GPUStartTime;
        }
        if (limit && !*steps) throw std::runtime_error("Metal PCG breakdown");
        return *steps;
    }
};

// What the fvSolution entry selects.
struct Method {
    Context::Mode mode = Context::Pressure;
    Context::Precon precon = Context::Precon::Diagonal;

    explicit Method(const SolverControls& c) {
        const bool smooth = c.solver == "MetalSmoothSolver";
        if (c.solver == "MetalPBiCGStab") mode = Context::BiCGStab;
        if (c.solver == "MetalPBiCG") mode = Context::BiCG;
        if (smooth) {
            if (c.smoother != "GaussSeidel" && c.smoother != "symGaussSeidel")
                throw std::invalid_argument("MetalSmoothSolver needs GaussSeidel or symGaussSeidel");
            if (c.nSweeps != 1 || c.preconditioner != "none")
                throw std::invalid_argument("MetalSmoothSolver requires nSweeps 1 and no preconditioner");
            mode = c.smoother == "GaussSeidel" ? Context::GaussSeidel : Context::SymGaussSeidel;
        } else if (pressure() && c.preconditioner == "GAMG") {
            if (c.nVcycles < 1) throw std::invalid_argument("Metal GAMG requires nVcycles >= 1");
            precon = Context::Precon::GAMG;
        } else if (c.preconditioner == (pressure() ? "DIC" : "DILU")) {
            precon = Context::Precon::Incomplete;
        } else if (c.preconditioner != "diagonal") {
            throw std::invalid_argument(c.solver + " does not support preconditioner " + c.preconditioner);
        }
    }

    bool pressure() const { return mode == Context::Pressure; }
    bool smoother() const { return mode == Context::GaussSeidel || mode == Context::SymGaussSeidel; }
    bool gamg() const { return precon == Context::Precon::GAMG; }
    bool incomplete() const { return precon == Context::Precon::Incomplete; }
    bool singleGroup(int n) const { return pressure() && precon == Context::Precon::Diagonal && n <= smallGrid; }
};

void requireSupported(const LduMatrix& A, const Method& method, const SolverControls& c) {
    if (A.nCells() > 0 && !A.addressing().nHalo() && (!method.pressure() || A.symmetric()) && !A.normShift() &&
        !A.hasPsiAdjust() && !c.minIter)
        return;
    throw std::runtime_error(
        "Unsupported Metal system n=" + std::to_string(A.nCells()) + " halo=" + std::to_string(A.addressing().nHalo()) +
        " symmetric=" + std::to_string(A.symmetric()) + " shift=" + std::to_string(A.normShift() != nullptr) +
        " solver=" + c.solver + "/" + c.preconditioner + " minIter=" + std::to_string(c.minIter));
}

// Copy the matrix to the GPU in FP32, with the sign that makes its diagonal
// positive. sameOffDiagonals: only the diagonal differs from the last upload.
// Returns the number of colours of the coloured sweeps.
int upload(Context& gpu, const LduMatrix& A, const Method& method, double sign, bool sameOffDiagonals) {
    const int n = A.nCells();
    const auto m = A.view();
    const int entries = m.addr.rowOffsets[n];
    const auto id = A.addressing().id();
    gpu.cycleMatrix.clear();
    if (gpu.rowsId != id) {
        gpu.rowsId = 0;
        auto offsets = gpu.reserve<int>(0, n + 1);
        gpu.nearColumns = columnsAreNear(m.addr, n);
        void* cols = gpu.nearColumns ? static_cast<void*>(gpu.reserve<short>(1, entries))
                                     : gpu.reserve<int>(1, entries);
        parallel_for(n + 1, [=](label i) { offsets[i] = m.addr.rowOffsets[i]; });
        copyColumns(m.addr, n, gpu.nearColumns, cols);
        gpu.rowsId = id;
    }
    sameOffDiagonals = sameOffDiagonals && gpu.sign == sign;
    gpu.sign = sign;
    if (!sameOffDiagonals) {
        auto values = gpu.reserve<float>(2, entries);
        parallel_for(entries, [=](label j) { values[j] = sign * m.rowValues[j]; });
    }
    auto diag = gpu.reserve<float>(3, n);
    const label invalid = parallel_sum<label>(n, [=](label i) {
        diag[i] = sign * m.diag[i];
        return label(!(diag[i] > 0) || !std::isfinite(diag[i]));
    });
    if (invalid) throw std::runtime_error("Invalid Metal matrix diagonal");
    if (method.mode == Context::BiCG || method.incomplete()) {
        if (m.addr.rowWeights || A.addressing().hasInterfaces())
            throw std::invalid_argument("Metal transpose and incomplete factors require unweighted local LDU");
        if (!sameOffDiagonals) {
            auto transpose = gpu.reserve<float>(15, entries);
            parallel_for(entries, [=](label j) { transpose[j] = sign * m.offDiag(~m.addr.rowEntries[j]); });
        }
    }
    if (!method.smoother() && !method.incomplete()) return 0;
    const auto& coloring = A.addressing().coloring();
    if (gpu.coloringId != id) {
        gpu.coloringId = 0;
        std::copy_n(coloring.color.data(), n, gpu.reserve<int>(16, n));
        gpu.coloringId = id;
    }
    return coloring.nColors;
}

// Relative L2 difference between the FP32 product on the GPU and A.Amul.
double spmvError(Context& gpu, const LduMatrix& A, double sign, Array<scalar>& ax, Array<scalar>& tmp) {
    const int n = A.nCells();
    auto rhs = gpu.reserve<float>(4, n);
    auto product = gpu.reserve<float>(5, n);
    // A nonconstant probe also exercises the first system, whose x is zero.
    for (int i = 0; i < n; ++i) tmp.data()[i] = rhs[i] = (i * 17 % 31) - 15;
    gpu.dispatch(n, 0);
    A.Amul(ax.span(), tmp.cspan());
    double err2 = 0, ref2 = 0;
    for (int i = 0; i < n; ++i) {
        const double diff = sign * product[i] - ax.data()[i];
        err2 += diff * diff;
        ref2 += ax.data()[i] * ax.data()[i];
    }
    return std::sqrt(err2 / ref2);
}

// Bound of the L1 norm of the rounding errors in the FP64 residual b-Ax. A
// residual below it cannot be lowered reliably by any solver.
double residualNoise(const LduMatrix& A, Span<const scalar> x, Span<const scalar> b) {
    const auto m = A.view();
    return 0.5 * std::numeric_limits<scalar>::epsilon() * parallel_sum<scalar>(A.nCells(), [=](label i) {
               const label first = m.addr.rowOffsets[i], end = m.addr.rowOffsets[i + 1];
               scalar sum = std::abs(b[i]) + std::abs(m.diag[i] * x[i]);
               for (label j = first; j < end; ++j) sum += std::abs(m.rowValues[j] * x[m.addr.rowCols[j]]);
               return (end - first + 2) * sum;
           });
}

void printProfile(const std::string& name, const MetalStats& s) {
    std::printf(
        "MetalProfile %s levels=%d reused=%d iterations=%d dispatches=%d precon=%d batches=%d gpu_s=%.9g "
        "encode_s=%.9g wait_s=%.9g matrix_s=%.9g hierarchy_s=%.9g cycle_s=%.9g residual_s=%.9g solve_s=%.9g\n",
        name.c_str(), s.levels, s.reusedMatrices, s.iterations, s.dispatches, s.preconditionerDispatches, s.batches,
        s.gpuSeconds, s.encodeSeconds, s.waitSeconds, s.matrixSeconds, s.hierarchySeconds, s.cycleSeconds,
        s.residualSeconds, s.solveSeconds);
}

// Seconds since the construction or the last call.
struct Lap {
    using Clock = std::chrono::steady_clock;
    Clock::time_point last = Clock::now();
    double operator()() {
        const auto now = Clock::now();
        return std::chrono::duration<double>(now - std::exchange(last, now)).count();
    }
};

// Collects statistics for one solve: the caller's, or local ones to print
// with VELA_METAL_PROFILE=1.
struct StatsScope {
    MetalStats* previous = metalStats;
    const bool profile = !previous && std::getenv("VELA_METAL_PROFILE");
    MetalStats local;

    StatsScope() {
        // CLI diagnostics must not run the optional SpMV validation probe.
        local.validateSpmv = false;
        if (profile) metalStats = &local;
    }
    ~StatsScope() { metalStats = previous; }
    MetalStats& stats() { return previous ? *previous : local; }
};

}  // namespace

std::vector<SolverPerformance> MetalLinearSolver::solveComponents(LduMatrix& A,
                                                                  const std::vector<Span<const scalar>>& diags,
                                                                  const std::vector<Span<scalar>>& xs,
                                                                  const std::vector<Span<const scalar>>& bs) {
    struct Reset {
        bool& flag;
        ~Reset() { flag = false; }
    } reset{sameOffDiagonals_};
    std::vector<SolverPerformance> perfs;
    for (std::size_t d = 0; d < xs.size(); ++d) {
        copy(A.diag(), diags[d]);
        perfs.push_back(solve(A, xs[d], bs[d]));
        sameOffDiagonals_ = true;
    }
    return perfs;
}

SolverPerformance MetalLinearSolver::solve(const LduMatrix& A, Span<scalar> x, Span<const scalar> b) {
    @autoreleasepool {
        const Method method(controls_);
        requireSupported(A, method, controls_);
        Lap total;
        static thread_local Context gpu;
        StatsScope scope;
        auto& stats = scope.stats();
        const int n = A.nCells();
        stats.maxGroups = std::max(stats.maxGroups, method.singleGroup(n) ? 1 : (n - 1) / 256 + 1);
        Lap lap;
        A.cacheRowValues();
        const double sign = A.view().diag[0] > 0 ? 1 : -1;
        if (method.gamg()) {
            if (!gamg_) gamg_ = GAMGHierarchy::shared(controls_);
            GAMGHierarchy::acquire(gamg_, A.addressing());
        }
        const bool sameMatrix = method.gamg() && gpu.cycleMatrix.matches(A, *gamg_, controls_.metalCoarseScale);
        const int colors = sameMatrix ? 0 : upload(gpu, A, method, sign, sameOffDiagonals_);
        stats.reusedMatrices += sameMatrix;
        stats.matrixSeconds += lap();

        Array<scalar> ax(n), tmp(n);
        if (stats.validateSpmv) {
            const double error = spmvError(gpu, A, sign, ax, tmp);
            if (!(error <= 1e-5)) throw std::runtime_error("Metal SpMV disagrees with A.Amul");
            stats.maxSpmvError = std::max(stats.maxSpmvError, error);
            lap();
        }
        A.Amul(ax.span(), x);
        const double nf = normFactor(A, x, b, ax.cspan(), tmp.span());
        stats.residualSeconds += lap();

        SolverPerformance perf;
        perf.solverName = controls_.solver;
        if (method.gamg() || method.incomplete()) perf.solverName = controls_.preconditioner + controls_.solver;
        if (method.gamg() && !sameMatrix) {
            gamg_->updateMatrices(A);
            stats.hierarchySeconds += lap();
            gpu.cycle.setup(gpu.device, *gamg_, controls_.metalCoarseScale, sign, gpu.buffers[0], gpu.buffers[1],
                            gpu.buffers[2], gpu.buffers[3], gpu.nearColumns);
            gpu.cycleMatrix.constant = std::make_unique<ConstantMode>(A, tmp);
            gpu.cycleMatrix.set(A, *gamg_, controls_.metalCoarseScale);
            stats.cycleSeconds += lap();
        }
        const ConstantMode* constant = nullptr;
        if (method.gamg()) {
            stats.levels = gpu.cycle.levels();
            stats.regularRows = gpu.cycle.regularRows();
            stats.splitLevels = gpu.cycle.splitLevels();
            stats.nearLevels = gpu.cycle.nearLevels();
            constant = gpu.cycleMatrix.constant.get();
        }

        auto rhs = gpu.reserve<float>(4, n);
        auto delta = gpu.reserve<float>(5, n);
        scalar *axData = ax.data(), *res = tmp.data(), *solution = x.data();
        const scalar* source = b.data();
        // Corrections that reached their own target, and how many of the latest left the FP64 residual in place.
        int full = 0, stalled = 0;
        bool reached = false;
        auto finish = [&](bool converged) {
            stats.residualSeconds += lap();
            stats.solveSeconds += total();
            perf.converged = converged;
            ++stats.systems;
            stats.maxResidual = std::max(stats.maxResidual, perf.finalResidual);
            if (scope.profile) printProfile(perf.solverName, stats);
            return perf;
        };
        for (int outer = 0;; ++outer) {
            double norm = parallel_sum<scalar>(n, [=](label i) {
                res[i] = source[i] - axData[i];
                return std::abs(res[i]);
            });
            const double previous = perf.finalResidual;
            perf.finalResidual = norm / nf;
            if (!std::isfinite(perf.finalResidual)) throw std::runtime_error("Nonfinite Metal residual");
            if (!outer) perf.initialResidual = perf.finalResidual;
            if (perf.checkConvergence(controls_.tolerance, controls_.relTol)) return finish(true);
            // As in the CPU solvers, maxIter ends the solve and the run goes on.
            const int left = controls_.maxIter - perf.nIterations;
            if (left <= 0) return finish(false);
            // Corrections cut short by maxIter, the inner limit or a BiCG restart are ordinary restarts. One that
            // met its FP32 target without lowering the FP64 residual shows the limit of the refinement.
            if (reached) {
                ++full;
                stalled = perf.finalResidual > 0.9 * previous ? stalled + 1 : 0;
            }
            // At the limit of FP64 the CPU solvers do not converge either.
            if (stalled >= 2 && norm <= residualNoise(A, x, b)) return finish(false);
            if (stalled >= 2 || full >= 16)
                throw std::runtime_error(std::string("Metal refinement: ") +
                                         (stalled >= 2 ? "stagnation" : "correction limit") + " after " +
                                         std::to_string(outer) + " corrections: " + perf.str(12));
            // A million-cell cavity needs more than 2000 steps in one correction.
            const int limit = std::min(5000, left);
            if (constant) norm = constant->remove(n, sign, solution, res, norm);
            // The shift alone solves a system whose solution is uniform.
            if (!(norm > 0)) {
                perf.finalResidual = 0;
                return finish(true);
            }
            // Scale before casting so late corrections do not underflow in r.r.
            parallel_for(n, [=](label i) { rhs[i] = sign * res[i] / norm; });
            // Do not solve past the requested residual. The margin covers the
            // different norms (L2 in the correction, L1 outside). Far from it,
            // restarting after two digits costs least in FP32.
            const double need = 0.5 * std::max<double>(controls_.tolerance, controls_.relTol * perf.initialResidual) /
                                perf.finalResidual;
            const double reduction = need < (method.pressure() ? 1e-2 : 1e-3) ? 1e-2 : need;
            stats.residualSeconds += lap();
            const int steps = method.singleGroup(n) ? gpu.dispatch(n, limit)
                                                    : gpu.dispatchMulti(n, limit, method.mode, colors, method.precon,
                                                                        controls_.nVcycles, outer == 0, reduction);
            lap();
            reached = steps < limit && !(method.mode == Context::BiCG && steps == bicgRestart);
            if (!outer) ++stats.gpuSystems;
            ++stats.corrections;
            stats.iterations += steps;
            perf.nIterations += steps;
            parallel_for(n, [=](label i) { solution[i] += norm * delta[i]; });
            A.Amul(ax.span(), x);
        }
    }
}

}  // namespace vela::linalg
