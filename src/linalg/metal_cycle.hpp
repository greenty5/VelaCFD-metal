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
        Buffer offsets, cols, values, diag, color, aggregate, starts, cells, b, x;
    };
    std::vector<Level> levels_;
    id<MTLDevice> device_;
    struct Params {
        float omega;
        int delta[4];
    } params_{1, {}};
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

public:
    int regularRows() const { return regular_; }

    void setup(id<MTLDevice> device, const GAMGHierarchy& hierarchy, double sign,
               Buffer fineOffsets, Buffer fineCols, Buffer fineValues, Buffer fineDiag, bool useStencil) {
        device_ = device;
        regular_ = 0;
        // Use identical relaxation in forward and reverse sweeps for PCG.
        params_.omega = 1;
        if (const char* env = std::getenv("VELA_METAL_GAMG_OMEGA")) {
            char* end = nullptr;
            params_.omega = std::strtof(env, &end);
            if (*end) throw std::invalid_argument("invalid VELA_METAL_GAMG_OMEGA");
        }
        if (!(params_.omega > 0 && params_.omega < 2)) throw std::invalid_argument("GAMG omega must be in (0,2)");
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

    int encode(id<MTLComputeCommandEncoder> encoder, Buffer rhs, Buffer result, int cycles, bool fuse) const {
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
