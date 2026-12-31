// VelaCFD - GPU-native finite-volume CFD
// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Exercise both sides of the small-grid boundary and reductions spanning
// more partial sums than lanes in the last reduction group.
#include <cmath>
#include <cstdio>
#include <thread>
#include <utility>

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
        CHECK(stats.matrixSeconds > 0 && stats.residualSeconds > 0);
        CHECK((stats.cycleSeconds > 0) == (c.preconditioner == "GAMG"));
        CHECK(stats.matrixSeconds + stats.hierarchySeconds + stats.cycleSeconds + stats.residualSeconds +
                  stats.encodeSeconds + stats.gpuSeconds + stats.waitSeconds <=
              stats.solveSeconds);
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

// At the rounding limit of FP64 the solve ends unconverged, without an error.
void checkRoundingLimit() {
    Model m(17, 0);
    const int n = m.mesh.nCells;
    std::vector<double> exact(n);
    for (int i = 0; i < n; ++i) exact[i] = std::sin(0.17 * i);
    Array<scalar> b(m.host.mul(exact)), x(std::vector<double>(n, 0));
    auto c = controls("MetalPCG", "GAMG");
    c.tolerance = 1e-30;
    auto perf = makeSolver(c)->solve(m.A, x.span(), b.cspan());
    CHECK(!perf.converged);
    CHECK(perf.finalResidual < 1e-14);
    CHECK(test::maxAbsDiff(exact, x.toHost()) <= 1e-12);
}

// What stays on the GPU between solves must follow the matrix: components
// sharing off-diagonals, new coefficients on the same mesh, two solvers in
// turn, and another mesh of the same size. Returns the iterations of the last
// round.
int checkReuse(std::initializer_list<int> rounds) {
    int iterations = 0;
    auto pressure = makeSolver(controls("MetalPCG", "GAMG"));
    std::vector<std::unique_ptr<LinearSolver>> velocity;
    for (const char* preconditioner : {"DILU", "diagonal"})
        velocity.push_back(makeSolver(controls("MetalPBiCGStab", preconditioner)));
    auto smoother = controls("MetalSmoothSolver", "none");
    smoother.smoother = "GaussSeidel";
    velocity.push_back(makeSolver(smoother));
    const auto check = [](const Array<scalar>& x, const std::vector<double>& exact) {
        CHECK(test::maxAbsDiff(exact, x.toHost()) <= 1e-7);
    };
    const auto meshA = makeBoxMesh(12, 12, 12), meshB = makeBoxMesh(8, 12, 18);
    const auto addrA = LduAddressing::fromMesh(meshA), addrB = LduAddressing::fromMesh(meshB);
    const int n = meshA.nCells;
    std::vector<double> exact(n);
    for (int i = 0; i < n; ++i) exact[i] = std::sin(0.17 * i);
    for (int round : rounds) {
        iterations = 0;
        const bool first = round != 2;
        const auto& mesh = first ? meshA : meshB;
        const auto& addr = first ? addrA : addrB;
        {
            LduMatrix A(addr);
            auto host = test::modelMatrix(mesh, true, 0, 1 + round);
            // Finite-volume pressure matrices have a negative diagonal.
            if (round % 2)
                for (auto* values : {&host.diag, &host.upper, &host.lower})
                    for (auto& v : *values) v = -v;
            host.upload(A);
            Array<scalar> b(host.mul(exact)), x(std::vector<double>(n, 0));
            CHECK(pressure->solve(A, x.span(), b.cspan()).converged);
            check(x, exact);
        }
        LduMatrix A(addr);
        auto host = test::modelMatrix(mesh, true, 0.1 * (1 + round));
        host.upload(A);
        const auto diag = host.diag;
        std::vector<Array<scalar>> diags, bs;
        for (int d = 0; d < 3; ++d) {
            for (int i = 0; i < n; ++i) host.diag[i] = diag[i] * (1 + 0.5 * d);
            diags.emplace_back(host.diag);
            bs.emplace_back(host.mul(exact));
        }
        for (auto& solver : velocity) {
            std::vector<Array<scalar>> xs;
            std::vector<Span<const scalar>> ds, sources;
            std::vector<Span<scalar>> solutions;
            for (int d = 0; d < 3; ++d) xs.emplace_back(std::vector<double>(n, 0));
            for (int d = 0; d < 3; ++d) {
                ds.push_back(diags[d].cspan());
                sources.push_back(bs[d].cspan());
                solutions.push_back(xs[d].span());
            }
            for (const auto& perf : solver->solveComponents(A, ds, solutions, sources)) {
                CHECK(perf.converged);
                iterations += perf.nIterations;
            }
            for (const auto& x : xs) check(x, exact);
        }
    }
    return iterations;
}

// Pressure correctors solve the same matrix again, held by a new object and
// solved by another solver (pFinal). Only an identical one may skip the setup.
void checkSameMatrix() {
    Model first(17, 0), other(12, 0);
    const int n = first.mesh.nCells;
    std::vector<double> exact(n);
    for (int i = 0; i < n; ++i) exact[i] = std::sin(0.17 * i);
    auto p = makeSolver(controls("MetalPCG", "GAMG"));
    auto last = controls("MetalPCG", "GAMG");
    last.tolerance = 1e-11;
    auto pFinal = makeSolver(last);
    const auto solve = [&](LinearSolver& solver, const test::HostLdu& host, bool reused) {
        LduMatrix A(first.addr);
        host.upload(A);
        Array<scalar> b(host.mul(exact)), x(std::vector<double>(n, 0));
        MetalStats stats;
        metalStats = &stats;
        CHECK(solver.solve(A, x.span(), b.cspan()).converged);
        metalStats = nullptr;
        CHECK(stats.reusedMatrices == int(reused));
        CHECK(test::maxAbsDiff(exact, x.toHost()) <= 1e-7);
        return std::make_pair(stats.iterations, x.toHost());
    };
    const auto fresh = solve(*p, first.host, false);
    const auto again = solve(*p, first.host, true);
    CHECK(fresh == again);
    solve(*pFinal, first.host, true);

    // One coefficient, by one unit in the last place.
    auto changed = first.host;
    changed.diag[n / 2] = std::nextafter(changed.diag[n / 2], 1e30);
    solve(*p, changed, false);
    solve(*p, changed, true);
    auto& face = changed.upper[changed.upper.size() / 2];
    face = std::nextafter(face, 1e30);
    changed.lower[changed.upper.size() / 2] = face;
    solve(*p, changed, false);

    // Another cycle setting, and other systems in the same buffers.
    auto scaled = controls("MetalPCG", "GAMG");
    scaled.metalCoarseScale = 1.3;
    auto scaledSolver = makeSolver(scaled);
    solve(*scaledSolver, changed, false);
    solve(*p, first.host, false);
    for (auto* m : {&first, &other}) {
        const int size = m->mesh.nCells;
        Array<scalar> b(std::vector<double>(size, 1)), x(std::vector<double>(size, 0));
        makeSolver(controls("MetalPBiCGStab", "diagonal"))->solve(m->A, x.span(), b.cspan());
        CHECK(solve(*p, first.host, false) == fresh);
    }
}

// Uneven aggregates restrict in two dispatches, even ones in one. Either way
// the cycle has to stay a good preconditioner.
void checkSplitRestriction() {
    Model m(17, 0);
    const int n = m.mesh.nCells;
    std::vector<double> exact(n);
    for (int i = 0; i < n; ++i) exact[i] = std::sin(0.17 * i);
    for (int cycles : {1, 2}) {
        for (bool scattered : {false, true}) {
            auto c = controls("MetalPCG", "GAMG");
            c.nVcycles = cycles;
            c.agglomerationOrder = scattered ? "scattered" : "cellNumber";
            Array<scalar> b(m.host.mul(exact)), x(std::vector<double>(n, 0));
            MetalStats stats;
            metalStats = &stats;
            CHECK(makeSolver(c)->solve(m.A, x.span(), b.cspan()).converged);
            metalStats = nullptr;
            std::printf("cycles=%d scattered=%d split levels=%d iterations=%d\n", cycles, scattered, stats.splitLevels,
                        stats.iterations);
            CHECK((stats.splitLevels > 0) == scattered);
            CHECK(stats.iterations <= 20);
            CHECK(test::maxAbsDiff(exact, x.toHost()) <= 1e-7);
        }
    }
}

// Columns farther than 32767 from their row do not fit the 16-bit form. The
// coarse levels of such a matrix still use it, and so does the next matrix in
// the same buffers.
void checkFarColumns() {
    struct Slab {
        PolyMesh mesh;
        LduAddressing addr;
        LduMatrix A;
        test::HostLdu host;
        Slab(int nx, int ny, double convection)
            : mesh(makeBoxMesh(nx, ny, 2)),
              addr(LduAddressing::fromMesh(mesh)),
              A(addr),
              host(test::modelMatrix(mesh, true, convection)) {
            host.upload(A);
        }
    };
    const auto check = [](Slab& m, const std::string& method, const std::string& preconditioner, bool far) {
        const int n = m.mesh.nCells;
        std::vector<double> exact(n);
        for (int i = 0; i < n; ++i) exact[i] = std::sin(0.17 * i);
        Array<scalar> b(m.host.mul(exact)), x(std::vector<double>(n, 0));
        MetalStats stats;
        metalStats = &stats;
        CHECK(makeSolver(controls(method, preconditioner))->solve(m.A, x.span(), b.cspan()).converged);
        metalStats = nullptr;
        std::printf("%s %s n=%d far=%d near levels=%d/%d SpMV error=%.2e iterations=%d\n", method.c_str(),
                    preconditioner.c_str(), n, far, stats.nearLevels, stats.levels, stats.maxSpmvError, stats.iterations);
        CHECK(stats.maxSpmvError < 1e-6);
        CHECK(test::maxAbsDiff(exact, x.toHost()) <= 1e-6);
        if (preconditioner == "GAMG") CHECK(stats.nearLevels == stats.levels - 1 - int(far));
    };
    // One layer is one more than the limit, and exactly the limit.
    Slab far(256, 128, 0), farConvection(256, 128, 0.15), near(217, 151, 0), nearConvection(217, 151, 0.15);
    for (bool wide : {true, false, true}) {
        Slab &p = wide ? far : near, &u = wide ? farConvection : nearConvection;
        check(p, "MetalPCG", "GAMG", wide);
        check(p, "MetalPCG", "DIC", wide);
        check(u, "MetalPBiCGStab", "diagonal", wide);
        check(u, "MetalPBiCG", "DILU", wide);
    }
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
    checkRoundingLimit();
    // A new thread starts with an empty GPU context.
    const int reused = checkReuse({0, 1, 3, 2});
    int fresh = 0;
    std::thread([&] { fresh = checkReuse({2}); }).join();
    std::printf("iterations with reused buffers=%d, fresh=%d\n", reused, fresh);
    CHECK(reused == fresh);
    checkSameMatrix();
    checkSplitRestriction();
    checkFarColumns();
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
