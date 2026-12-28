// VelaCFD - GPU-native finite-volume CFD
// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Exercise both sides of the small-grid boundary and reductions spanning
// more partial sums than lanes in the last reduction group.
#include <cmath>
#include <cstdio>

#include "linalg/linalg_test_util.hpp"
#include "test_util.hpp"
#include "vela/linalg/metal_solver.hpp"

using namespace vela;
using namespace vela::linalg;

void checkSolver(const std::string& method, const char* option, int cycles = 1) {
    SolverControls c;
    const bool pressure = method == "MetalPCG";
    c.solver = method;
    if (method == "MetalSmoothSolver") {
        c.smoother = option;
        c.preconditioner = "none";
    } else {
        c.preconditioner = option;
    }
    c.nVcycles = cycles;
    c.tolerance = 1e-10;
    c.relTol = 0;
    auto solver = makeSolver(c);
    // Shrink again after a larger hierarchy has borrowed the finest matrix.
    const std::vector<int> sides = c.preconditioner == "GAMG" ? std::vector<int>{8, 9, 16, 17, 41, 65, 8, 3}
                                   : pressure                 ? std::vector<int>{8, 9, 41, 8}
                                                              : std::vector<int>{7, 10};
    for (int side : sides) {
        // A 65x65 plane exercises regular interiors and CSR edges together.
        const bool plane = side == 65;
        auto mesh = makeBoxMesh(side, side, plane ? 1 : side);
        auto addr = LduAddressing::fromMesh(mesh);
        LduMatrix A(addr);
        auto host = test::modelMatrix(mesh, true, pressure ? 0 : 0.15);
        host.upload(A);
        const int n = mesh.nCells;
        std::vector<double> exact(n);
        for (int i = 0; i < n; ++i) exact[i] = std::sin(0.17 * i);
        Array<scalar> b(host.mul(exact)), x(std::vector<double>(n, 0));
        MetalStats stats;
        metalStats = &stats;
        auto perf = solver->solve(A, x.span(), b.cspan());
        metalStats = nullptr;
        CHECK(perf.converged);
        CHECK(stats.gpuSystems == 1);
        CHECK(stats.maxGroups == (pressure && c.preconditioner == "diagonal" && n <= 512 ? 1 : (n + 255) / 256));
        // 27 cells are solved by the dense coarsest inverse alone.
        if (c.preconditioner == "GAMG") CHECK(side == 3 ? stats.iterations <= 2 * stats.corrections : stats.levels > 1);
        if (plane) CHECK(stats.regularRows == (side - 2) * (side - 2));
        if (c.preconditioner == "GAMG" || c.preconditioner == "DIC" || c.preconditioner == "DILU")
            CHECK(stats.preconditionerDispatches > 0);
        auto ax = host.mul(x.toHost());
        double rr = 0, bb = 0;
        for (int i = 0; i < n; ++i) {
            double diff = ax[i] - b.data()[i];
            rr += diff * diff;
            bb += b.data()[i] * b.data()[i];
        }
        std::printf("%s %s cells=%d groups=%d relativeResidual=%.8g\n", method.c_str(), option, n, stats.maxGroups,
                    std::sqrt(rr / bb));
        CHECK(std::sqrt(rr / bb) <= 1e-8);
    }
}

struct Model {
    PolyMesh mesh;
    LduAddressing addr;
    LduMatrix A;
    test::HostLdu host;

    Model(int side, double convection, double anisotropyZ = 1)
        : mesh(makeBoxMesh(side, side, side)),
          addr(LduAddressing::fromMesh(mesh)),
          A(addr),
          host(test::modelMatrix(mesh, true, convection, anisotropyZ)) {
        host.upload(A);
    }
};

SolverControls controls(const std::string& method, const std::string& preconditioner) {
    SolverControls c;
    c.solver = method;
    c.preconditioner = preconditioner;
    c.tolerance = 1e-10;
    c.relTol = 0;
    return c;
}

// The constant shift alone solves a system with a uniform solution.
void checkUniform() {
    Model m(17, 0);
    const int n = m.mesh.nCells;
    Array<scalar> b(m.host.mul(std::vector<double>(n, 3))), x(std::vector<double>(n, 0));
    MetalStats stats;
    metalStats = &stats;
    auto perf = makeSolver(controls("MetalPCG", "GAMG"))->solve(m.A, x.span(), b.cspan());
    metalStats = nullptr;
    CHECK(perf.converged);
    CHECK(test::maxAbsDiff(std::vector<double>(n, 3), x.toHost()) <= 1e-9);
    std::printf("uniform solution iterations=%d residual=%.3g\n", int(perf.nIterations), double(perf.finalResidual));
}

// As in the CPU solvers, maxIter ends the solve without an error.
void checkMaxIter() {
    for (const char* preconditioner : {"diagonal", "GAMG"}) {
        Model m(41, 0);
        const int n = m.mesh.nCells;
        std::vector<double> exact(n);
        for (int i = 0; i < n; ++i) exact[i] = std::sin(0.17 * i);
        Array<scalar> b(m.host.mul(exact)), x(std::vector<double>(n, 0));
        auto c = controls("MetalPCG", preconditioner);
        c.maxIter = preconditioner[0] == 'd' ? 30 : 3;
        auto perf = makeSolver(c)->solve(m.A, x.span(), b.cspan());
        CHECK(!perf.converged);
        CHECK(perf.nIterations == c.maxIter);
        CHECK(perf.finalResidual < perf.initialResidual);
    }
}

// More BiCG restarts than the limit on completed corrections.
void checkRestarts() {
    Model m(40, 0.15, 300);
    const int n = m.mesh.nCells;
    std::vector<double> exact(n);
    for (int i = 0; i < n; ++i) exact[i] = std::sin(0.17 * i);
    Array<scalar> b(m.host.mul(exact)), x(std::vector<double>(n, 0));
    auto c = controls("MetalPBiCG", "diagonal");
    c.maxIter = 20000;
    MetalStats stats;
    metalStats = &stats;
    auto perf = makeSolver(c)->solve(m.A, x.span(), b.cspan());
    metalStats = nullptr;
    CHECK(perf.converged);
    CHECK(stats.corrections > 16);
    std::printf("MetalPBiCG restarts corrections=%d iterations=%d\n", stats.corrections, stats.iterations);
}

void checkRefused(SolverControls c, double convection = 0) {
    Model m(8, convection);
    const int n = m.mesh.nCells;
    Array<scalar> b(std::vector<double>(n, 1)), x(std::vector<double>(n, 0));
    bool refused = false;
    try {
        makeSolver(c)->solve(m.A, x.span(), b.cspan());
    } catch (const std::exception& e) {
        std::printf("refused: %s\n", e.what());
        refused = true;
    }
    CHECK(refused);
}

int main() {
    checkSolver("MetalPCG", "diagonal");
    checkSolver("MetalPCG", "GAMG");
    checkSolver("MetalPCG", "GAMG", 2);
    checkSolver("MetalPCG", "DIC");
    checkSolver("MetalPBiCGStab", "DILU");
    checkSolver("MetalPBiCG", "DILU");
    checkSolver("MetalPBiCGStab", "diagonal");
    checkSolver("MetalPBiCG", "diagonal");
    checkSolver("MetalSmoothSolver", "GaussSeidel");
    checkSolver("MetalSmoothSolver", "symGaussSeidel");
    checkUniform();
    checkMaxIter();
    checkRestarts();
    checkRefused(controls("MetalPCG", "FDIC"));
    checkRefused(controls("MetalPBiCGStab", "DIC"));
    checkRefused(controls("MetalPCG", "diagonal"), 0.15);  // asymmetric
    auto invalid = controls("MetalPCG", "diagonal");
    invalid.minIter = 1;
    checkRefused(invalid);
    invalid = controls("MetalPCG", "GAMG");
    invalid.nVcycles = 0;
    checkRefused(invalid);
    invalid = controls("MetalSmoothSolver", "none");
    invalid.smoother = "GaussSeidel";
    invalid.nSweeps = 2;
    checkRefused(invalid);
    return test::failures() == 0 ? 0 : 1;
}
