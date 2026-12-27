// Exercise both sides of the small-grid boundary and reductions spanning
// more partial sums than lanes in the last reduction group.
#include "linalg/linalg_test_util.hpp"
#include "test_util.hpp"
#include "vela/linalg/metal_pressure.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace vela;
using namespace vela::linalg;

void checkSolver(const std::string& method, const char* option, int cycles = 1,
                 const std::string& smoother = "Chebyshev", double relaxation = 1) {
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
    c.metalSmoother = smoother;
    c.metalRelaxation = relaxation;
    // Only the coloured sweeps have a variant with separate dispatches.
    const bool fusable = c.preconditioner != "GAMG" || smoother == "GaussSeidel";
    c.tolerance = 1e-10;
    c.relTol = 0;
    auto solver = makeSolver(c);
    // Exercise the 4096-cell shared-memory boundary and shrink again
    // after a larger hierarchy has borrowed the finest PCG matrix.
    const std::vector<int> sides = c.preconditioner == "GAMG" ? std::vector<int>{8, 9, 16, 17, 41, 65, 8}
                                 : pressure ? std::vector<int>{8, 9, 41, 8} : std::vector<int>{7, 10};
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
        for (int i = 0; i < n; ++i) exact[i] = std::sin(0.17*i);
        Array<scalar> b(host.mul(exact)), x(std::vector<double>(n, 0));
        MetalPressureStats stats;
        metalPressureStats = &stats;
        auto perf = solver->solve(A, x.span(), b.cspan());
        metalPressureStats = nullptr;
        CHECK(perf.converged);
        CHECK(stats.gpuSystems == 1);
        CHECK(stats.maxGroups == (pressure && c.preconditioner == "diagonal" && n <= 512 ? 1 : (n+255)/256));
        if (c.preconditioner == "GAMG") CHECK(stats.levels > 1);
        if (plane && !std::getenv("VELA_METAL_GAMG_CSR"))
            CHECK(stats.regularRows == (side-2)*(side-2));
        if (c.preconditioner == "GAMG" || c.preconditioner == "DIC" || c.preconditioner == "DILU")
            CHECK(stats.preconditionerDispatches > 0);
        if (stats.preconditionerDispatches && !std::getenv("VELA_METAL_UNFUSED")) {
            // Repeat the same system and initial guess with per-colour dispatches.
            Array<scalar> reference(std::vector<double>(n, 0));
            MetalPressureStats baseline;
            baseline.unfused = true;
            metalPressureStats = &baseline;
            auto previous = solver->solve(A, reference.span(), b.cspan());
            metalPressureStats = nullptr;
            CHECK(previous.converged);
            CHECK(baseline.regularRows == 0);
            CHECK(stats.iterations == baseline.iterations);
            CHECK(!fusable || stats.dispatches < baseline.dispatches);
            CHECK(!fusable || stats.preconditionerDispatches < baseline.preconditionerDispatches);
            CHECK(x.toHost() == reference.toHost());
        }
        auto ax = host.mul(x.toHost());
        double rr = 0, bb = 0;
        for (int i = 0; i < n; ++i) {
            double diff = ax[i]-b.data()[i];
            rr += diff*diff;
            bb += b.data()[i]*b.data()[i];
        }
        std::printf("%s %s cells=%d groups=%d relativeResidual=%.8g\n", method.c_str(), option, n, stats.maxGroups,
                    std::sqrt(rr/bb));
        CHECK(std::sqrt(rr/bb) <= 1e-8);
    }
}

int main() {
    checkSolver("MetalPCG", "diagonal");
    checkSolver("MetalPCG", "GAMG");
    checkSolver("MetalPCG", "GAMG", 2);
    checkSolver("MetalPCG", "GAMG", 1, "GaussSeidel");
    checkSolver("MetalPCG", "GAMG", 2, "GaussSeidel", 1.75);
    checkSolver("MetalPCG", "DIC");
    checkSolver("MetalPBiCGStab", "DILU");
    checkSolver("MetalPBiCG", "DILU");
    checkSolver("MetalPBiCGStab", "diagonal");
    checkSolver("MetalPBiCG", "diagonal");
    checkSolver("MetalSmoothSolver", "GaussSeidel");
    checkSolver("MetalSmoothSolver", "symGaussSeidel");
    return test::failures() == 0 ? 0 : 1;
}
