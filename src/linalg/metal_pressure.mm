#include "vela/linalg/metal_pressure.hpp"
#include "metal_cycle.hpp"
#include "vela/core/exec.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace vela::linalg {
namespace {

// Keep the low-overhead single-group kernel for small systems.
constexpr int smallGrid = 512;
const char* source = R"msl(
#include <metal_stdlib>
using namespace metal;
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
            for (int j = offsets[i]; j < offsets[i+1]; ++j) v += values[j]*rhs[cols[j]];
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
            for (int j = offsets[i]; j < offsets[i+1]; ++j) v += values[j]*p[cols[j]];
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
            for (int j = offsets[i]; j < offsets[i+1]; ++j) y += values[j]*x[cols[j]];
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
#include "metal_velocity.inc"
#include "metal_preconditioners.inc"
;

struct Context {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLComputePipelineState> pipeline;
    id<MTLComputePipelineState> multi;
    id<MTLComputePipelineState> velocity;
    id<MTLComputePipelineState> incomplete, multigrid;
    id<MTLBuffer> buffers[20] = {};
    MetalCycle cycle;
    const bool allowFusion = !std::getenv("VELA_METAL_UNFUSED");

    Context() {
        if (!queue) throw std::runtime_error("Metal device or queue unavailable");
        NSError* error = nil;
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        auto library = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
        if (!library) throw std::runtime_error(error.localizedDescription.UTF8String);
        pipeline = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"pcg"] error:&error];
        if (!pipeline) throw std::runtime_error(error.localizedDescription.UTF8String);
        multi = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"distributed"] error:&error];
        if (!multi) throw std::runtime_error(error.localizedDescription.UTF8String);
        velocity = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"velocity"] error:&error];
        if (!velocity) throw std::runtime_error(error.localizedDescription.UTF8String);
        incomplete = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"incomplete"] error:&error];
        if (!incomplete) throw std::runtime_error(error.localizedDescription.UTF8String);
        multigrid = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"multigrid"] error:&error];
        if (!multigrid) throw std::runtime_error(error.localizedDescription.UTF8String);
        if (velocity.maxTotalThreadsPerThreadgroup < 256 || multi.maxTotalThreadsPerThreadgroup < 256 ||
            pipeline.maxTotalThreadsPerThreadgroup < 256 || incomplete.maxTotalThreadsPerThreadgroup < 256 ||
            multigrid.maxTotalThreadsPerThreadgroup < 256)
            throw std::runtime_error("Metal threadgroup too small");
        std::printf("Metal device=%s\n", device.name.UTF8String);
    }

    template<class T> T* reserve(int slot, int n) {
        const size_t bytes = sizeof(T)*std::max(n, 1);
        if (buffers[slot].length < bytes)
            buffers[slot] = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buffers[slot]) throw std::runtime_error("Metal allocation failed");
        return static_cast<T*>(buffers[slot].contents);
    }

    enum Mode { Pressure = -1, BiCGStab, BiCG, GaussSeidel, SymGaussSeidel };

    enum class Precon { Diagonal, Incomplete, GAMG };

    int dispatchMulti(int n, int limit, Mode mode = Pressure, int colors = 0,
                      Precon precon = Precon::Diagonal, int cycles = 1, bool factor = false,
                      double reduction = 1e-2) {
        const bool external = precon != Precon::Diagonal;
        const int groups = (n-1)/256+1;
        struct State {
            float initial, rho, alpha, beta, omega, target;
            int steps;
        };
        auto state = reserve<State>(6, 1);
        *state = {};
        state->target = reduction*reduction;
        for (int i = 8; i <= 10; ++i) reserve<float>(i, n);
        reserve<float>(11, 2*groups);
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
        auto stats = metalPressureStats;
        const bool fuse = allowFusion && !(stats && stats->unfused);
        do {
            int launches = 0;
            const auto start = stats ? Clock::now() : Clock::time_point{};
            auto command = [queue commandBuffer];
            auto encoder = [command computeCommandEncoder];
            if (!encoder) throw std::runtime_error("Metal encoder unavailable");
            auto mainPipeline = mode == Pressure ? multi : velocity;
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
                [encoder dispatchThreadgroups:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            };
            auto apply = [&](int input, bool transposed = false) {
                const int output = transposed ? 18 : 17;
                const int before = launches;
                if (precon == Precon::GAMG) {
                    [encoder setComputePipelineState:multigrid];
                    launches += cycle.encode(encoder, buffers[input], buffers[output], cycles, fuse);
                } else {
                    [encoder setComputePipelineState:incomplete];
                    for (int slot : {15, 16, 19}) [encoder setBuffer:buffers[slot] offset:0 atIndex:slot];
                    [encoder setBuffer:buffers[input] offset:0 atIndex:21];
                    [encoder setBuffer:buffers[output] offset:0 atIndex:22];
                    auto sweep = [&](int stage, int c) {
                        int args[] = {n, c, stage, int(transposed)};
                        [encoder setBytes:args length:sizeof(args) atIndex:20];
                        [encoder dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        ++launches;
                    };
                    if (factor) {
                        for (int c = 0; c < colors; ++c) sweep(0, c);
                        factor = false;
                    }
                    for (int c = 0; c < colors; ++c) sweep(1, c);
                    // The highest colour has no later neighbours.
                    for (int c = colors-1-int(fuse); c >= 0; --c) sweep(2, c);
                }
                if (stats) stats->preconditionerDispatches += launches-before;
                [encoder setComputePipelineState:mainPipeline];
            };
            if (!limit) launch(7, groups);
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
                    if (mode == SymGaussSeidel)
                        for (int c = colors-1; c >= 0; --c) launch(11, groups, c);
                    launch(12, groups);
                    launch(13, 1);
                    continue;
                }
                if (mode == BiCG || mode == BiCGStab) {
                    // Matrix products, alpha and intermediate residual. BiCGStab
                    // adds the second product, omega and residual update.
                    for (int stage = 2; stage <= (mode == BiCG ? 5 : 9); ++stage) {
                        if (external && mode == BiCGStab && (stage == 2 || stage == 6))
                            apply(stage == 2 ? 9 : 8);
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
                ++stats->batches;
                stats->dispatches += launches;
                stats->encodeSeconds += std::chrono::duration<double>(submitted-start).count();
                stats->waitSeconds += std::chrono::duration<double>(Clock::now()-submitted).count();
                stats->gpuSeconds += command.GPUEndTime - command.GPUStartTime;
            }
            if (command.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("Metal command failed");
        } while (!state->steps && k < limit);
        if (state->steps < 0) throw std::runtime_error("Metal Krylov breakdown");
        if (limit && !state->steps)
            throw std::runtime_error("Metal inner iteration limit " + std::to_string(limit));
        return state->steps;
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
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("Metal command failed");
        if (metalPressureStats) {
            ++metalPressureStats->batches;
            ++metalPressureStats->dispatches;
            metalPressureStats->gpuSeconds += command.GPUEndTime - command.GPUStartTime;
        }
        if (limit && !*steps) throw std::runtime_error("Metal PCG breakdown or inner iteration limit");
        return *steps;
    }
};

}  // namespace

SolverPerformance MetalLinearSolver::solve(const LduMatrix& A, Span<scalar> x, Span<const scalar> b) {
    const auto& controls = controls_;
    @autoreleasepool {
        const int n = A.nCells();
        Context::Mode mode = Context::Pressure;
        if (controls.solver == "MetalPBiCGStab") mode = Context::BiCGStab;
        if (controls.solver == "MetalPBiCG") mode = Context::BiCG;
        const bool smooth = controls.solver == "MetalSmoothSolver";
        if (smooth) {
            if (controls.smoother == "GaussSeidel") mode = Context::GaussSeidel;
            else if (controls.smoother == "symGaussSeidel") mode = Context::SymGaussSeidel;
            else throw std::invalid_argument("MetalSmoothSolver needs GaussSeidel or symGaussSeidel");
            if (controls.nSweeps != 1 || controls.preconditioner != "none")
                throw std::invalid_argument("MetalSmoothSolver requires nSweeps 1 and no preconditioner");
        }
        const bool gamg = mode == Context::Pressure && controls.preconditioner == "GAMG";
        const bool ilu = mode == Context::Pressure ? controls.preconditioner == "DIC"
                                                  : !smooth && controls.preconditioner == "DILU";
        const auto precon = gamg ? Context::Precon::GAMG :
                            ilu ? Context::Precon::Incomplete : Context::Precon::Diagonal;
        if (n <= 0 || A.addressing().nHalo() || (mode == Context::Pressure && !A.symmetric()) ||
            A.normShift() || A.hasPsiAdjust() || (!smooth && !gamg && !ilu && controls.preconditioner != "diagonal") ||
            controls.minIter)
            throw std::runtime_error("Unsupported Metal system n=" + std::to_string(n) +
                                     " halo=" + std::to_string(A.addressing().nHalo()) +
                                     " symmetric=" + std::to_string(A.symmetric()) +
                                     " shift=" + std::to_string(A.normShift() != nullptr) +
                                     " solver=" + controls.solver + "/" + controls.preconditioner +
                                     " minIter=" + std::to_string(controls.minIter));
        static thread_local Context gpu;
        MetalPressureStats local;
        // CLI diagnostics must not run the optional SpMV validation probe.
        struct ProfileScope {
            MetalPressureStats* previous = metalPressureStats;
            ~ProfileScope() { metalPressureStats = previous; }
        } scope;
        const bool profile = !scope.previous && std::getenv("VELA_METAL_PROFILE");
        if (profile) {
            local.validateSpmv = false;
            metalPressureStats = &local;
        }
        auto& stats = metalPressureStats ? *metalPressureStats : local;
        stats.maxGroups = std::max(stats.maxGroups, mode == Context::Pressure && !gamg && !ilu && n <= smallGrid ? 1 : (n-1)/256+1);
        A.cacheRowValues();
        auto m = A.view();
        const int entries = m.addr.rowOffsets[n];
        auto offsets = gpu.reserve<int>(0, n+1);
        auto cols = gpu.reserve<int>(1, entries);
        auto values = gpu.reserve<float>(2, entries);
        auto diag = gpu.reserve<float>(3, n);
        auto rhs = gpu.reserve<float>(4, n);
        auto delta = gpu.reserve<float>(5, n);
        const double sign = m.diag[0] > 0 ? 1 : -1;
        parallel_for(n+1, [=](label i) { offsets[i] = m.addr.rowOffsets[i]; });
        parallel_for(entries, [=](label j) {
            cols[j] = m.addr.rowCols[j];
            values[j] = sign*m.rowValues[j];
        });
        const label invalid = parallel_sum<label>(n, [=](label i) {
            diag[i] = sign*m.diag[i];
            return label(!(diag[i] > 0) || !std::isfinite(diag[i]));
        });
        if (invalid) throw std::runtime_error("Invalid Metal matrix diagonal");

        int colors = 0;
        if (smooth || ilu) {
            const auto& coloring = ilu ? A.addressing().diluColoring() : A.addressing().coloring();
            colors = coloring.nColors;
            std::copy_n(coloring.color.data(), n, gpu.reserve<int>(16, n));
        }
        if (mode == Context::BiCG || ilu) {
            if (m.addr.rowWeights || A.addressing().hasInterfaces())
                throw std::invalid_argument("Metal transpose and incomplete factors require unweighted local LDU");
            auto transpose = gpu.reserve<float>(15, entries);
            parallel_for(entries, [=](label j) { transpose[j] = sign*m.offDiag(~m.addr.rowEntries[j]); });
        }
        Array<scalar> ax(n), tmp(n);
        scalar *axData = ax.data(), *res = tmp.data(), *solution = x.data();
        const scalar* source = b.data();
        if (metalPressureStats && stats.validateSpmv) {
            // A nonconstant probe also exercises the first system, whose x is zero.
            for (int i = 0; i < n; ++i) {
                rhs[i] = (i*17 % 31) - 15;
                tmp.data()[i] = rhs[i];
            }
            gpu.dispatch(n, 0);
            A.Amul(ax.span(), tmp.cspan());
            double err2 = 0, ref2 = 0;
            for (int i = 0; i < n; ++i) {
                const double diff = sign*delta[i] - ax.data()[i];
                err2 += diff*diff;
                ref2 += ax.data()[i]*ax.data()[i];
            }
            const double error = std::sqrt(err2/ref2);
            if (!(error <= 1e-5)) throw std::runtime_error("Metal SpMV disagrees with A.Amul");
            stats.maxSpmvError = std::max(stats.maxSpmvError, error);
        }
        A.Amul(ax.span(), x);
        const double nf = normFactor(A, x, b, ax.cspan(), tmp.span());
        if (stats.snapshot && !stats.systems) {
            std::ofstream out(stats.snapshot);
            out.exceptions(std::ios::badbit | std::ios::failbit);
            out << std::setprecision(17) << n << " " << entries << " " << nf << "\n";
            for (int i = 0; i < n; ++i) {
                out << m.diag[i] << " " << b[i] << " " << x[i] << " " << offsets[i+1]-offsets[i];
                for (int j = offsets[i]; j < offsets[i+1]; ++j) out << " " << cols[j] << " " << m.rowValues[j];
                out << "\n";
            }
            out.close();
        }
        SolverPerformance perf;
        perf.solverName = (gamg || ilu) ? controls.preconditioner + controls.solver : controls.solver;
        if (gamg) {
            if (controls.nVcycles < 1) throw std::invalid_argument("Metal GAMG requires nVcycles >= 1");
            if (!gamg_) gamg_ = GAMGHierarchy::shared(controls);
            GAMGHierarchy::acquire(gamg_, A.addressing());
            gamg_->update(A);
            gpu.cycle.setup(gpu.device, *gamg_, controls, sign, gpu.buffers[0], gpu.buffers[1],
                            gpu.buffers[2], gpu.buffers[3], !stats.unfused);
            stats.levels = gamg_->nLevels();
            stats.regularRows = gpu.cycle.regularRows();
            if (profile) std::printf("MetalGAMG regularRows=%d\n", stats.regularRows);
        }
        // Constant vector and its energy. Closed domains fix the pressure level
        // in one cell only, a nearly singular mode that FP32 restarts resolve
        // slowly.
        Array<scalar> rowSum(gamg ? n : 0);
        double energy = 0;
        if (gamg) {
            parallel_for(n, [=](label i) { res[i] = 1; });
            A.Amul(rowSum.span(), tmp.cspan());
            const scalar* row = rowSum.data();
            energy = parallel_sum<scalar>(n, [=](label i) { return row[i]; });
        }
        int stalled = 0;
        for (int outer = 0; ; ++outer) {
            double sum = parallel_sum<scalar>(n, [=](label i) {
                res[i] = source[i] - axData[i];
                return std::abs(res[i]);
            });
            const double previous = perf.finalResidual;
            perf.finalResidual = sum/nf;
            if (!std::isfinite(perf.finalResidual)) throw std::runtime_error("Nonfinite Metal residual");
            if (!outer) perf.initialResidual = perf.finalResidual;
            if (perf.checkConvergence(controls.tolerance, controls.relTol)) {
                perf.converged = true;
                ++stats.systems;
                stats.maxResidual = std::max(stats.maxResidual, perf.finalResidual);
                if (profile)
                    std::printf("MetalProfile %s levels=%d iterations=%d dispatches=%d precon=%d batches=%d gpu_s=%.9g encode_s=%.9g\n",
                                perf.solverName.c_str(), stats.levels, stats.iterations, stats.dispatches,
                                stats.preconditionerDispatches, stats.batches, stats.gpuSeconds, stats.encodeSeconds);
                return perf;
            }
            stalled = outer && perf.finalResidual > 0.9*previous ? stalled+1 : 0;
            // A million-cell cavity needs more than 2000 steps in one correction.
            // The dictionary maxIter still bounds the whole solve.
            const int limit = std::min<int>(5000, controls.maxIter-perf.nIterations);
            if (stalled >= 2 || outer >= 16 || limit <= 0) {
                const char* reason = stalled >= 2 ? "stagnation" : limit <= 0 ? "maxIter" : "outer limit";
                throw std::runtime_error(std::string("Metal refinement: ") + reason +
                                         " after " + std::to_string(outer) + " corrections: " + perf.str(12));
            }
            if (gamg && energy*sign > 0) {
                // Remove the constant part of the error exactly.
                const double shift = parallel_sum<scalar>(n, [=](label i) { return res[i]; })/energy;
                const scalar* row = rowSum.data();
                sum = parallel_sum<scalar>(n, [=](label i) {
                    solution[i] += shift;
                    res[i] -= shift*row[i];
                    return std::abs(res[i]);
                });
            }
            // Scale before casting so late corrections do not underflow in r.r.
            if (!(sum > 0)) throw std::runtime_error("Zero residual with unmet tolerance");
            parallel_for(n, [=](label i) { rhs[i] = sign*res[i]/sum; });
            // Do not solve past the requested residual. The margin covers the
            // different norms (L2 in the correction, L1 outside). Far from it,
            // restarting after two digits costs least in FP32.
            const double need = 0.5*std::max<double>(controls.tolerance, controls.relTol*perf.initialResidual)/
                                perf.finalResidual;
            const double least = mode == Context::Pressure ? 1e-2 : 1e-3;
            const double reduction = need < least ? 1e-2 : need;
            int steps;
            if (mode == Context::Pressure && !gamg && !ilu && n <= smallGrid) steps = gpu.dispatch(n, limit);
            else steps = gpu.dispatchMulti(n, limit, mode, colors, precon, controls.nVcycles, outer == 0, reduction);
            if (!outer) ++stats.gpuSystems;
            stats.peakInner = std::max(stats.peakInner, steps);
            ++stats.corrections;
            stats.iterations += steps;
            perf.nIterations += steps;
            parallel_for(n, [=](label i) { solution[i] += sum*delta[i]; });
            A.Amul(ax.span(), x);
        }
    }
}

}  // namespace vela::linalg
