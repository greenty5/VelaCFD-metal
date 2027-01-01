// VelaCFD - GPU-native finite-volume CFD
// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
#pragma once
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

#include "vela/core/exec.hpp"
#include "vela/linalg/gamg.hpp"

namespace vela::linalg {

// A shared buffer of at least count elements of T, kept if it is large enough.
template <class T>
T* reserveBuffer(id<MTLDevice> device, id<MTLBuffer> __strong& buffer, int count) {
    const size_t bytes = sizeof(T) * std::max(count, 1);
    if (buffer.length < bytes) buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buffer) throw std::runtime_error("Metal allocation failed");
    return static_cast<T*>(buffer.contents);
}

// The GPU stores columns as 16-bit distances from their rows where all fit.
constexpr int farthestColumn = 32767;

// Fills the buffer with the columns of n rows. Returns whether they are stored as distances.
template <class Addressing>
bool storeColumns(id<MTLDevice> device, const Addressing& a, int n, id<MTLBuffer> __strong& buffer) {
    const int entries = a.rowOffsets[n];
    const label farthest = parallel_max<label>(
        n,
        [=](label row) {
            label far = 0;
            for (label j = a.rowOffsets[row]; j < a.rowOffsets[row + 1]; ++j)
                far = std::max(far, std::abs(a.rowCols[j] - row));
            return far;
        },
        0);
    if (farthest > farthestColumn) {
        int* cols = reserveBuffer<int>(device, buffer, entries);
        parallel_for(entries, [=](label j) { cols[j] = a.rowCols[j]; });
        return false;
    }
    short* cols = reserveBuffer<short>(device, buffer, entries);
    parallel_for(n, [=](label row) {
        for (label j = a.rowOffsets[row]; j < a.rowOffsets[row + 1]; ++j) cols[j] = short(a.rowCols[j] - row);
    });
    return true;
}

// Symmetric V-cycle on the GPU, using the CPU hierarchy's aggregation and
// Galerkin matrices. Upload only during setup; no CPU access to vectors
// between the downward and upward sweeps.
class MetalCycle {
    using Buffer = id<MTLBuffer>;
    struct Level {
        int n = 0;
        Buffer offsets, cols, values, diag;  // the matrix, or its dense inverse in values
        Buffer aggregate, starts, cells;     // transfer from the next finer level
        Buffer b, x, y;
        float bound = 2;     // Gershgorin bound of the Jacobi-scaled matrix
        bool split = false;  // restriction to this level in two dispatches
        bool near = false;   // 16-bit cols
    };
    std::vector<Level> levels_;
    id<MTLDevice> device_;
    // CycleParams in metal_preconditioners.inc.
    struct Params {
        int delta[4];
        float coarse;
    } params_{{}, 1};
    Buffer fineStarts_;
    int regular_ = 0;
    std::uint64_t mapsId_ = 0;  // agglomeration whose maps and addressing the buffers hold

    template <class T>
    T* allocate(Buffer __strong& buf, int count) {
        return reserveBuffer<T>(device_, buf, count);
    }

    // Reuse the common four-neighbour pattern only after verifying each
    // column. A negative start denotes a regular row in the GAMG view only.
    void markRows(const LduMatrix& A) {
        const auto addr = A.view().addr;
        const int n = A.nCells();
        int probe = n / 2;
        while (probe < n && addr.rowOffsets[probe + 1] - addr.rowOffsets[probe] != 4) ++probe;
        if (probe == n) return;
        for (int k = 0; k < 4; ++k) params_.delta[k] = addr.rowCols[addr.rowOffsets[probe] + k] - probe;
        int* starts = allocate<int>(fineStarts_, n + 1);
        for (int row = 0; row < n; ++row) {
            const int j = addr.rowOffsets[row];
            bool same = addr.rowOffsets[row + 1] - j == 4;
            for (int k = 0; same && k < 4; ++k) same = addr.rowCols[j + k] - row == params_.delta[k];
            starts[row] = same ? ~j : j;
            regular_ += same;
        }
        starts[n] = addr.rowOffsets[n];
        if (regular_ < n / 2) regular_ = 0;
    }

    // Whether to compute the fine residual in a dispatch of its own before
    // summing it. In one dispatch, all lanes of a SIMD group wait for the
    // coarse cell with the most fine entries: up to 1.7 times the mean work on
    // tetrahedra, 1.0 on structured hexahedra. On small levels a dispatch
    // costs more than the wait.
    static bool uneven(const Level& level, int nFine, const int* starts, const int* cells, const label* fineOffsets) {
        constexpr int width = 32;
        if (nFine < 4096) return false;
        double work = 0, held = 0;
        for (int first = 0; first < level.n; first += width) {
            int most = 0;
            for (int c = first; c < std::min(first + width, level.n); ++c) {
                int entries = 0;
                for (int k = starts[c]; k < starts[c + 1]; ++k)
                    entries += fineOffsets[cells[k] + 1] - fineOffsets[cells[k]];
                work += entries;
                most = std::max(most, entries);
            }
            held += double(width) * most;
        }
        return held > 1.2 * work;
    }

    // Compose the pairings from hierarchy level `from` to level `to`.
    void setTransfer(Level& level, int nFine, const GAMGHierarchy& hierarchy, int from, int to) {
        const int n = level.n;
        int* map = allocate<int>(level.aggregate, nFine);
        std::copy_n(hierarchy.cycleView(from + 1).aggregate.data(), nFine, map);
        for (int l = from + 2; l <= to; ++l) {
            const label* next = hierarchy.cycleView(l).aggregate.data();
            for (int c = 0; c < nFine; ++c) map[c] = next[map[c]];
        }
        int* starts = allocate<int>(level.starts, n + 1);
        int* cells = allocate<int>(level.cells, nFine);
        std::fill_n(starts, n + 1, 0);
        for (int c = 0; c < nFine; ++c) ++starts[map[c] + 1];
        for (int c = 0; c < n; ++c) starts[c + 1] += starts[c];
        std::vector<int> fill(starts, starts + n);
        for (int c = 0; c < nFine; ++c) cells[fill[map[c]]++] = c;
        level.split = uneven(level, nFine, starts, cells, hierarchy.cycleView(from).matrix.view().addr.rowOffsets);
    }

    void setMatrix(Level& level, const LduMatrix& A, double sign, bool sameMaps) {
        const int n = level.n;
        const auto m = A.view();
        const int entries = m.addr.rowOffsets[n];
        if (!sameMaps) {
            std::copy_n(m.addr.rowOffsets, n + 1, allocate<int>(level.offsets, n + 1));
            level.near = storeColumns(device_, m.addr, n, level.cols);
        }
        float* a = allocate<float>(level.values, entries);
        float* d = allocate<float>(level.diag, n);
        parallel_for(entries, [=](label j) { a[j] = sign * m.rowValues[j]; });
        parallel_for(n, [=](label j) { d[j] = sign * m.diag[j]; });
    }

    static float gershgorin(const LduMatrix& A) {
        const auto m = A.view();
        return 1 + parallel_max<double>(
                       A.nCells(),
                       [=](label c) {
                           double sum = 0;
                           for (int j = m.addr.rowOffsets[c]; j < m.addr.rowOffsets[c + 1]; ++j)
                               sum += std::abs(m.rowValues[j]);
                           return sum / std::abs(m.diag[c]);
                       },
                       0.0);
    }

public:
    int regularRows() const { return regular_; }
    int levels() const { return int(levels_.size()); }
    // The coarsest level holds a dense inverse without columns.
    int nearLevels() const {
        return int(std::count_if(levels_.begin(), levels_.end() - 1, [](const Level& level) { return level.near; }));
    }
    int splitLevels() const {
        return int(std::count_if(levels_.begin(), levels_.end(), [](const Level& level) { return level.split; }));
    }

    // Keep every other level, about four fine cells per coarse one, and
    // compose the pairings. The Galerkin matrices stay those of the maps.
    // The finest matrix shares the signed CSR buffers of the Krylov solver.
    void setup(id<MTLDevice> device, const GAMGHierarchy& hierarchy, double coarseScale, double sign,
               Buffer fineOffsets, Buffer fineCols, Buffer fineValues, Buffer fineDiag, bool nearColumns) {
        device_ = device;
        // Maps and addressing stay on the GPU until the mesh is agglomerated again.
        const bool sameMaps = mapsId_ == hierarchy.mapsId();
        mapsId_ = 0;
        if (!sameMaps) regular_ = 0;
        params_.coarse = coarseScale;
        const int last = hierarchy.nLevels() - 1;
        std::vector<int> used{0};
        while (used.back() < last) used.push_back(std::min(used.back() + 2, last));
        levels_.resize(used.size());
        for (int k = 0; k < int(used.size()); ++k) {
            const auto v = hierarchy.cycleView(used[k]);
            auto& level = levels_[k];
            const int n = level.n = v.matrix.nCells();
            allocate<float>(level.y, n);
            if (k) {
                allocate<float>(level.b, n);
                allocate<float>(level.x, n);
                if (!sameMaps) setTransfer(level, levels_[k - 1].n, hierarchy, used[k - 1], used[k]);
            }
            if (used[k] == last) {
                if (!v.inverse.size()) throw std::runtime_error("Metal GAMG requires a dense coarsest solve");
                // A one-level hierarchy may follow a solve sharing the CSR buffers.
                if (k == 0) level.values = nil;
                float* inv = allocate<float>(level.values, v.inverse.size());
                for (int j = 0; j < v.inverse.size(); ++j) inv[j] = sign * v.inverse[j];
                continue;
            }
            v.matrix.cacheRowValues();
            level.bound = gershgorin(v.matrix);
            if (k) {
                setMatrix(level, v.matrix, sign, sameMaps);
            } else {
                if (n > 4096 && !sameMaps) markRows(v.matrix);
                level.offsets = regular_ ? fineStarts_ : fineOffsets;
                level.cols = fineCols;
                level.near = nearColumns;
                level.values = fineValues;
                level.diag = fineDiag;
            }
        }
        mapsId_ = hierarchy.mapsId();
    }

    // Two steps of the optimal fourth-kind Chebyshev polynomial (Lottes, 2022)
    // before and after each coarse correction. It needs no lower eigenvalue
    // bound, and equal polynomials on both sides keep the cycle symmetric.
    // pipelines: for 32-bit columns and 16-bit distances. Returns the number of
    // dispatches.
    int encode(id<MTLComputeCommandEncoder> encoder, const std::array<id<MTLComputePipelineState>, 2>& pipelines,
               Buffer rhs, Buffer result, int cycles) const {
        // Stage numbers match multigrid in metal_preconditioners.inc.
        enum Stage { FromZero, First, Second, FirstUp, SecondUp, Restrict, Direct, Residual, Sum };
        constexpr float beta1 = 1.02387288f, beta2 = 1.26408905f;
        const int last = int(levels_.size()) - 1;
        int launches = 0;
        auto bind = [&](int slot, Buffer buf) { [encoder setBuffer:buf offset:0 atIndex:slot]; };
        auto launch = [&](int n, Stage stage) {
            int args[] = {n, stage};
            [encoder setBytes:args length:sizeof(args) atIndex:20];
            [encoder dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            ++launches;
        };
        [encoder setComputePipelineState:pipelines[0]];
        [encoder setBytes:&params_ length:sizeof(params_) atIndex:18];
        // Unused buffer arguments must still be bound.
        for (int slot : {16, 17, 22, 23, 24, 26, 28, 29, 30}) bind(slot, rhs);
        // Each step swaps the two iterates of its level. The odd total leaves
        // the finest one in result.
        struct Pair {
            Buffer now, other;
        };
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
            const float poly[] = {0, 4 * beta1 / (3 * a.bound), beta2 / (5 * beta1), 12 * beta2 / (5 * a.bound)};
            [encoder setBytes:poly length:sizeof(poly) atIndex:16];
            [encoder setComputePipelineState:pipelines[a.near]];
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
                const auto& coarse = levels_[i + 1];
                bind(22, x[i].now);
                bind(28, coarse.starts);
                bind(29, coarse.cells);
                bind(30, coarse.b);
                if (coarse.split) {
                    // The older iterate is free until the upward sweep.
                    bind(17, x[i].other);
                    launch(levels_[i].n, Residual);
                    bind(22, x[i].other);
                    launch(coarse.n, Sum);
                } else {
                    launch(coarse.n, Restrict);
                }
            }
            bind(21, last ? levels_[last].b : rhs);
            bind(22, last ? x[last].now : result);
            bind(25, levels_[last].values);
            launch(levels_[last].n, Direct);
            for (int i = last - 1; i >= 0; --i) {
                bindLevel(i);
                bind(28, levels_[i + 1].aggregate);
                bind(30, x[i + 1].now);
                step(i, FirstUp);
                step(i, SecondUp);
            }
        }
        return launches;
    }
};

}  // namespace vela::linalg
