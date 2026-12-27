#pragma once
#include "vela/linalg/gamg.hpp"
#include <cstdlib>
#import <Metal/Metal.h>

namespace vela::linalg {

// Storage for one hierarchy. Upload only during setup; no CPU access to
// vectors between the downward and upward sweeps.
class MetalCycle {
    using Buffer = id<MTLBuffer>;
    struct Level {
        int n = 0, colors = 0, sweeps = 0;
        std::vector<int> boundaries;
        Buffer order;
        Buffer offsets, cols, values, diag, color, aggregate, starts, cells, b, x, y;
        float bound = 2;  // Gershgorin bound of the Jacobi-scaled matrix
    };
    std::vector<Level> levels_;
    id<MTLDevice> device_;
    struct Params {
        float omega;
        int delta[4];
        float coarse;
    } params_{1, {}, 1};
    bool chebyshev_ = false;
    Buffer fineStarts_;
    int regular_ = 0;

    // Reuse the common four-neighbour pattern only after verifying each
    // column. A negative start denotes a regular row in the GAMG view only.
    void markRows(Level& level, const LduMatrix& A) {
        const auto addr = A.view().addr;
        const int n = level.n;
        int probe = n/2;
        while (probe < n && addr.rowOffsets[probe+1]-addr.rowOffsets[probe] != 4) ++probe;
        if (probe == n) return;
        for (int k = 0; k < 4; ++k)
            params_.delta[k] = addr.rowCols[addr.rowOffsets[probe]+k]-probe;
        int* starts = allocate<int>(fineStarts_, n+1);
        for (int row = 0; row < n; ++row) {
            const int j = addr.rowOffsets[row];
            bool same = addr.rowOffsets[row+1]-j == 4;
            for (int k = 0; same && k < 4; ++k)
                same = addr.rowCols[j+k]-row == params_.delta[k];
            starts[row] = same ? ~j : j;
            regular_ += same;
        }
        starts[n] = addr.rowOffsets[n];
        if (regular_ >= n/2) level.offsets = fineStarts_;
        else regular_ = 0;
    }

    template<class T> T* allocate(Buffer __strong& buf, int count) {
        const size_t bytes = sizeof(T)*std::max(count, 1);
        if (buf.length < bytes)
            buf = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) throw std::runtime_error("Metal GAMG allocation failed");
        return static_cast<T*>(buf.contents);
    }

    // Keep every other level, about four fine cells per coarse one, and
    // compose the pairings. The Galerkin matrices stay those of the maps.
    void setupChebyshev(const GAMGHierarchy& hierarchy, double sign, Buffer fineOffsets, Buffer fineCols,
                        Buffer fineValues, Buffer fineDiag, bool useStencil) {
        const int last = hierarchy.nLevels()-1;
        std::vector<int> used{0};
        while (used.back() < last) used.push_back(std::min(used.back()+2, last));
        levels_.resize(used.size());
        for (int k = 0; k < int(used.size()); ++k) {
            const auto v = hierarchy.cycleView(used[k]);
            auto& level = levels_[k];
            const int n = level.n = v.matrix.nCells();
            allocate<float>(level.y, n);
            if (k) {
                allocate<float>(level.b, n);
                allocate<float>(level.x, n);
                const int nFine = levels_[k-1].n;
                int* map = allocate<int>(level.aggregate, nFine);
                std::copy_n(hierarchy.cycleView(used[k-1]+1).aggregate.data(), nFine, map);
                for (int l = used[k-1]+2; l <= used[k]; ++l) {
                    const label* next = hierarchy.cycleView(l).aggregate.data();
                    for (int c = 0; c < nFine; ++c) map[c] = next[map[c]];
                }
                int* starts = allocate<int>(level.starts, n+1);
                int* cells = allocate<int>(level.cells, nFine);
                std::fill_n(starts, n+1, 0);
                for (int c = 0; c < nFine; ++c) ++starts[map[c]+1];
                for (int c = 0; c < n; ++c) starts[c+1] += starts[c];
                std::vector<int> fill(starts, starts+n);
                for (int c = 0; c < nFine; ++c) cells[fill[map[c]]++] = c;
            }
            if (used[k] == last) {
                if (!v.inverse.size()) throw std::runtime_error("Metal GAMG requires a dense coarsest solve");
                if (k == 0) level = Level{};
                auto inv = allocate<float>(level.values, v.inverse.size());
                for (int j = 0; j < v.inverse.size(); ++j) inv[j] = sign*v.inverse[j];
                continue;
            }
            v.matrix.cacheRowValues();
            const auto m = v.matrix.view();
            double bound = 0;
            for (int c = 0; c < n; ++c) {
                double sum = 0;
                for (int j = m.addr.rowOffsets[c]; j < m.addr.rowOffsets[c+1]; ++j) sum += std::abs(m.rowValues[j]);
                bound = std::max(bound, sum/std::abs(m.diag[c]));
            }
            level.bound = 1+bound;
            if (k == 0) {
                level.offsets = fineOffsets;
                level.cols = fineCols;
                level.values = fineValues;
                level.diag = fineDiag;
                if (useStencil && n > 4096) markRows(level, v.matrix);
                continue;
            }
            const int entries = m.addr.rowOffsets[n];
            std::copy_n(m.addr.rowOffsets, n+1, allocate<int>(level.offsets, n+1));
            std::copy_n(m.addr.rowCols, entries, allocate<int>(level.cols, entries));
            float* a = allocate<float>(level.values, entries);
            float* d = allocate<float>(level.diag, n);
            for (int j = 0; j < entries; ++j) a[j] = sign*m.rowValues[j];
            for (int j = 0; j < n; ++j) d[j] = sign*m.diag[j];
        }
    }

    // Two steps of the optimal fourth-kind Chebyshev polynomial (Lottes, 2022)
    // before and after each coarse correction. It needs no lower eigenvalue
    // bound, and equal polynomials on both sides keep the cycle symmetric.
    int encodeChebyshev(id<MTLComputeCommandEncoder> encoder, Buffer rhs, Buffer result, int cycles) {
        enum Stage { Restrict = 2, Direct = 3, FromZero = 10, First, Second, FirstUp, SecondUp };
        constexpr float beta1 = 1.02387288f, beta2 = 1.26408905f;
        const int last = int(levels_.size())-1;
        int launches = 0;
        auto bind = [&](int slot, Buffer buf) { [encoder setBuffer:buf offset:0 atIndex:slot]; };
        auto launch = [&](int n, Stage stage) {
            int args[] = {n, stage, 0, 0};
            [encoder setBytes:args length:sizeof(args) atIndex:20];
            [encoder dispatchThreadgroups:MTLSizeMake((n+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            ++launches;
        };
        [encoder setBytes:&params_ length:sizeof(params_) atIndex:18];
        [encoder setThreadgroupMemoryLength:16 atIndex:0];
        // Unused buffer arguments must still be bound.
        for (int slot : {16, 17, 19, 22, 23, 24, 26, 27, 28, 29, 30}) bind(slot, rhs);
        // Each step swaps the two iterates of its level. The odd total leaves
        // the finest one in result.
        struct Pair { Buffer now, other; };
        std::vector<Pair> x{{levels_[0].y, result}};
        for (int i = 1; i <= last; ++i) x.push_back({levels_[i].x, levels_[i].y});
        auto step = [&](int i, Stage stage) {
            bind(22, x[i].now);
            bind(17, x[i].other);
            launch(levels_[i].n, stage);
            std::swap(x[i].now, x[i].other);
        };
        auto bindLevel = [&](int i) {
            const auto& a = levels_[i];
            const float poly[] = {0, 4*beta1/(3*a.bound), beta2/(5*beta1), 12*beta2/(5*a.bound)};
            [encoder setBytes:poly length:sizeof(poly) atIndex:16];
            bind(21, i ? a.b : rhs);
            bind(23, a.offsets);
            bind(24, a.cols);
            bind(25, a.values);
            bind(26, a.diag);
        };
        for (int cycle = 0; cycle < cycles; ++cycle) {
            for (int i = 0; i < last; ++i) {
                bindLevel(i);
                if (i || !cycle) {
                    step(i, FromZero);
                } else {
                    step(i, First);
                    step(i, Second);
                }
                const auto& coarse = levels_[i+1];
                bind(22, x[i].now);
                bind(28, coarse.starts);
                bind(29, coarse.cells);
                bind(30, coarse.b);
                launch(coarse.n, Restrict);
            }
            bind(21, last ? levels_[last].b : rhs);
            bind(22, last ? x[last].now : result);
            bind(25, levels_[last].values);
            launch(levels_[last].n, Direct);
            for (int i = last-1; i >= 0; --i) {
                bindLevel(i);
                bind(28, levels_[i+1].aggregate);
                bind(30, x[i+1].now);
                step(i, FirstUp);
                step(i, SecondUp);
            }
        }
        return launches;
    }

public:
    int regularRows() const { return regular_; }

    void setup(id<MTLDevice> device, const GAMGHierarchy& hierarchy, const SolverControls& controls, double sign,
               Buffer fineOffsets, Buffer fineCols, Buffer fineValues, Buffer fineDiag, bool useStencil) {
        device_ = device;
        regular_ = 0;
        chebyshev_ = controls.metalSmoother == "Chebyshev";
        // Use identical relaxation in forward and reverse sweeps for PCG.
        params_.omega = controls.metalRelaxation;
        params_.coarse = controls.metalCoarseScale;
        if (chebyshev_) {
            setupChebyshev(hierarchy, sign, fineOffsets, fineCols, fineValues, fineDiag, useStencil);
            return;
        }
        levels_.resize(hierarchy.nLevels());
        for (int i = 0; i < hierarchy.nLevels(); ++i) {
            auto v = hierarchy.cycleView(i);
            auto& level = levels_[i];
            const int n = level.n = v.matrix.nCells();
            level.sweeps = v.sweeps;
            if (i) {
                allocate<float>(level.b, n);
                allocate<float>(level.x, n);
                auto copy = [&](Buffer __strong& dst, Span<const label> src) {
                    std::copy_n(src.data(), src.size(), allocate<int>(dst, src.size()));
                };
                copy(level.aggregate, v.aggregate);
                copy(level.starts, v.offsets);
                copy(level.cells, v.fineCells);
            }
            if (i+1 == hierarchy.nLevels()) {
                if (!v.inverse.size()) throw std::runtime_error("Metal GAMG requires a dense coarsest solve");
                // A one-level hierarchy may follow a solve sharing PCG buffers.
                if (i == 0) level = Level{};
                auto inv = allocate<float>(level.values, v.inverse.size());
                for (int k = 0; k < v.inverse.size(); ++k) inv[k] = sign*v.inverse[k];
                continue;
            }
            const auto& colors = v.matrix.addressing().coloring();
            level.colors = colors.nColors;
            // Prefix offsets followed by cell IDs sorted by colour. The small
            // levels use both segments; large levels dispatch just one slice.
            level.boundaries.assign(colors.hostOffsets.begin(), colors.hostOffsets.end());
            int* order = allocate<int>(level.order, n + level.colors + 1);
            std::copy_n(colors.cells.data(), n, order + level.colors + 1);
            for (int c = 0; c <= level.colors; ++c) {
                level.boundaries[c] += level.colors + 1;
                order[c] = level.boundaries[c];
            }
            std::copy_n(colors.color.data(), n, allocate<int>(level.color, n));
            // matrix(0) is the original system. Share its signed CSR data
            // until this solve completes, then refresh on the next setup.
            if (i == 0) {
                level.offsets = fineOffsets;
                level.cols = fineCols;
                level.values = fineValues;
                level.diag = fineDiag;
                if (useStencil && n > 4096 && !std::getenv("VELA_METAL_GAMG_CSR")) markRows(level, v.matrix);
                continue;
            }
            v.matrix.cacheRowValues();
            const auto m = v.matrix.view();
            const int entries = m.addr.rowOffsets[n];
            std::copy_n(m.addr.rowOffsets, n+1, allocate<int>(level.offsets, n+1));
            std::copy_n(m.addr.rowCols, entries, allocate<int>(level.cols, entries));
            float* a = allocate<float>(level.values, entries);
            float* d = allocate<float>(level.diag, n);
            for (int j = 0; j < entries; ++j) a[j] = sign*m.rowValues[j];
            for (int j = 0; j < n; ++j) d[j] = sign*m.diag[j];
        }
    }

    int encode(id<MTLComputeCommandEncoder> encoder, Buffer rhs, Buffer result, int cycles, bool fuse) {
        if (chebyshev_) return encodeChebyshev(encoder, rhs, result, cycles);
        // Stage numbers match multigrid in metal_preconditioners.inc.
        enum Stage { Clear, Smooth, Restrict, Direct, Prolong, StartDown, Up, ResumeDown, ClearFirst, Slice };
        constexpr int sharedCells = 4096;
        int launches = 0;
        [encoder setBytes:&params_ length:sizeof(params_) atIndex:18];
        auto bind = [&](int slot, Buffer buf) {
            [encoder setBuffer:(buf ?: rhs) offset:0 atIndex:slot];
        };
        auto launch = [&](int n, Stage stage, int color = 0, int sweeps = 0) {
            int args[] = {n, stage, color, sweeps};
            const size_t bytes = sweeps ? ((n + 3)/4)*16 : 16;
            [encoder setThreadgroupMemoryLength:bytes atIndex:0];
            [encoder setBytes:args length:sizeof(args) atIndex:20];
            [encoder dispatchThreadgroups:MTLSizeMake(sweeps ? 1 : (n+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            ++launches;
        };
        auto smooth = [&](const Level& a, int c) {
            if (!fuse) return launch(a.n, Smooth, c);
            const int start = a.boundaries[c];
            launch(a.boundaries[c+1]-start, Slice, start);
        };
        const int last = int(levels_.size())-1;
        auto bindLevel = [&](int i) {
            const auto& a = levels_[i];
            bind(19, a.order);
            bind(21, i ? a.b : rhs);
            bind(22, i ? a.x : result);
            bind(23, a.offsets);
            bind(24, a.cols);
            bind(25, a.values);
            bind(26, a.diag);
            bind(27, a.color);
            if (i < last) {
                const auto& c = levels_[i+1];
                bind(28, c.starts);
                bind(29, c.cells);
                bind(30, c.b);
            } else {
                for (int slot = 28; slot <= 30; ++slot) bind(slot, rhs);
            }
        };
        for (int cycle = 0; cycle < cycles; ++cycle) {
            for (int i = 0; i < last; ++i) {
                bindLevel(i);
                const auto& a = levels_[i];
                const bool clear = i || !cycle;
                if (fuse && a.n <= sharedCells) {
                    launch(a.n, clear ? StartDown : ResumeDown, a.colors, a.sweeps);
                } else {
                    // From zero, the first colour depends only on b and diag.
                    if (clear) launch(a.n, fuse ? ClearFirst : Clear);
                    for (int sweep = 0; sweep < a.sweeps; ++sweep) {
                        const int first = fuse && clear && !sweep ? 1 : 0;
                        for (int c = first; c < a.colors; ++c) smooth(a, c);
                    }
                }
                launch(levels_[i+1].n, Restrict);
            }
            bindLevel(last);
            launch(levels_[last].n, Direct);
            for (int i = last-1; i >= 0; --i) {
                bindLevel(i);
                const auto& a = levels_[i];
                bind(28, levels_[i+1].aggregate);
                bind(30, levels_[i+1].x);
                if (fuse && a.n <= sharedCells) {
                    launch(a.n, Up, a.colors, a.sweeps);
                    continue;
                }
                launch(a.n, Prolong);
                for (int sweep = 0; sweep < a.sweeps; ++sweep)
                    for (int c = a.colors-1; c >= 0; --c) smooth(a, c);
            }
        }
        return launches;
    }
};

}  // namespace vela::linalg
