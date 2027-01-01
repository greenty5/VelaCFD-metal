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

struct Model {
    PolyMesh mesh;
    LduAddressing addr;
    LduMatrix A;
    test::HostLdu host;

    Model(int nx, int ny, int nz, double convection, double anisotropyZ = 1)
        : mesh(makeBoxMesh(nx, ny, nz)),
          addr(LduAddressing::fromMesh(mesh)),
          A(addr),
          host(test::modelMatrix(mesh, true, convection, anisotropyZ)) {
        host.upload(A);
    }
    explicit Model(int side, double convection = 0) : Model(side, side, side, convection) {}
};

SolverControls controls(const std::string& method, const std::string& preconditioner) {
    SolverControls c;
    c.solver = method;
    c.preconditioner = preconditioner;
    c.tolerance = 1e-10;
    c.relTol = 0;
    return c;
}

std::vector<double> wave(int n) {
    std::vector<double> x(n);
    for (int i = 0; i < n; ++i) x[i] = std::sin(0.17 * i);
    return x;
}

struct Result {
    SolverPerformance perf;
    MetalStats stats;
    std::vector<double> x;
};

// Solves A x = b from zero. The solver may throw.
Result solveFor(LinearSolver& solver, const LduMatrix& A, const std::vector<double>& b) {
    Result r;
    Array<scalar> source(b), x(std::vector<double>(b.size(), 0));
    struct Collect {
        explicit Collect(MetalStats& stats) { metalStats = &stats; }
        ~Collect() { metalStats = nullptr; }
    } collect(r.stats);
    r.perf = solver.solve(A, x.span(), source.cspan());
    r.x = x.toHost();
    return r;
}

void checkSolver(const std::string& method, const char* option, int cycles = 1) {
    const bool pressure = method == "MetalPCG", smoother = method == "MetalSmoothSolver";
    auto c = controls(method, smoother ? "none" : option);
    if (smoother) c.smoother = option;
    c.nVcycles = cycles;
    auto solver = makeSolver(c);
    // Shrink again after a larger hierarchy has borrowed the finest matrix.
    const std::vector<int> sides = c.preconditioner == "GAMG" ? std::vector<int>{8, 9, 16, 17, 41, 65, 8, 3}
                                   : pressure                 ? std::vector<int>{8, 9, 41, 8}
                                                              : std::vector<int>{7, 10};
    for (int side : sides) {
        // A 65x65 plane exercises regular interiors and CSR edges together.
        const bool plane = side == 65;
        Model m(side, side, plane ? 1 : side, pressure ? 0 : 0.15);
        const int n = m.mesh.nCells;
        const auto b = m.host.mul(wave(n));
        const auto [perf, stats, x] = solveFor(*solver, m.A, b);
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
        const auto ax = m.host.mul(x);
        double rr = 0, bb = 0;
        for (int i = 0; i < n; ++i) {
            rr += (ax[i] - b[i]) * (ax[i] - b[i]);
            bb += b[i] * b[i];
        }
        std::printf("%s %s cells=%d groups=%d relativeResidual=%.8g\n", method.c_str(), option, n, stats.maxGroups,
                    std::sqrt(rr / bb));
        CHECK(std::sqrt(rr / bb) <= 1e-8);
    }
}

// The constant shift alone solves a system with a uniform solution.
void checkUniform() {
    Model m(17);
    const std::vector<double> exact(m.mesh.nCells, 3);
    const auto [perf, stats, x] = solveFor(*makeSolver(controls("MetalPCG", "GAMG")), m.A, m.host.mul(exact));
    CHECK(perf.converged);
    CHECK(test::maxAbsDiff(exact, x) <= 1e-9);
    std::printf("uniform solution iterations=%d residual=%.3g\n", int(perf.nIterations), double(perf.finalResidual));
}

// As in the CPU solvers, maxIter ends the solve without an error.
void checkMaxIter() {
    for (const char* preconditioner : {"diagonal", "GAMG"}) {
        Model m(41);
        auto c = controls("MetalPCG", preconditioner);
        c.maxIter = preconditioner[0] == 'd' ? 30 : 3;
        const auto perf = solveFor(*makeSolver(c), m.A, m.host.mul(wave(m.mesh.nCells))).perf;
        CHECK(!perf.converged);
        CHECK(perf.nIterations == c.maxIter);
        CHECK(perf.finalResidual < perf.initialResidual);
    }
}

// More BiCG restarts than the limit on completed corrections.
void checkRestarts() {
    Model m(40, 40, 40, 0.15, 300);
    auto c = controls("MetalPBiCG", "diagonal");
    c.maxIter = 20000;
    const auto [perf, stats, x] = solveFor(*makeSolver(c), m.A, m.host.mul(wave(m.mesh.nCells)));
    CHECK(perf.converged);
    CHECK(stats.corrections > 16);
    std::printf("MetalPBiCG restarts corrections=%d iterations=%d\n", stats.corrections, stats.iterations);
}

// At the rounding limit of FP64 the solve ends unconverged, without an error.
void checkRoundingLimit() {
    Model m(17);
    const auto exact = wave(m.mesh.nCells);
    auto c = controls("MetalPCG", "GAMG");
    c.tolerance = 1e-30;
    const auto [perf, stats, x] = solveFor(*makeSolver(c), m.A, m.host.mul(exact));
    CHECK(!perf.converged);
    CHECK(perf.finalResidual < 1e-14);
    CHECK(test::maxAbsDiff(exact, x) <= 1e-12);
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
    const auto meshA = makeBoxMesh(12, 12, 12), meshB = makeBoxMesh(8, 12, 18);
    const auto addrA = LduAddressing::fromMesh(meshA), addrB = LduAddressing::fromMesh(meshB);
    const int n = meshA.nCells;
    const auto exact = wave(n);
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
            const auto r = solveFor(*pressure, A, host.mul(exact));
            CHECK(r.perf.converged);
            CHECK(test::maxAbsDiff(exact, r.x) <= 1e-7);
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
            for (const auto& x : xs) CHECK(test::maxAbsDiff(exact, x.toHost()) <= 1e-7);
        }
    }
    return iterations;
}

// Pressure correctors solve the same matrix again, held by a new object and
// solved by another solver (pFinal). Only an identical one may skip the setup.
void checkSameMatrix() {
    Model first(17), other(12);
    const int n = first.mesh.nCells;
    const auto exact = wave(n);
    auto p = makeSolver(controls("MetalPCG", "GAMG"));
    auto last = controls("MetalPCG", "GAMG");
    last.tolerance = 1e-11;
    auto pFinal = makeSolver(last);
    const auto solve = [&](LinearSolver& solver, const test::HostLdu& host, bool reused) {
        LduMatrix A(first.addr);
        host.upload(A);
        const auto [perf, stats, x] = solveFor(solver, A, host.mul(exact));
        CHECK(perf.converged);
        CHECK(stats.reusedMatrices == int(reused));
        CHECK(test::maxAbsDiff(exact, x) <= 1e-7);
        return std::make_pair(stats.iterations, x);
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
        solveFor(*makeSolver(controls("MetalPBiCGStab", "diagonal")), m->A, std::vector<double>(m->mesh.nCells, 1));
        CHECK(solve(*p, first.host, false) == fresh);
    }
}

// Uneven aggregates restrict in two dispatches, even ones in one. Either way
// the cycle has to stay a good preconditioner.
void checkSplitRestriction() {
    Model m(17);
    const auto exact = wave(m.mesh.nCells);
    for (int cycles : {1, 2}) {
        for (bool scattered : {false, true}) {
            auto c = controls("MetalPCG", "GAMG");
            c.nVcycles = cycles;
            c.agglomerationOrder = scattered ? "scattered" : "cellNumber";
            const auto [perf, stats, x] = solveFor(*makeSolver(c), m.A, m.host.mul(exact));
            CHECK(perf.converged);
            std::printf("cycles=%d scattered=%d split levels=%d iterations=%d\n", cycles, scattered, stats.splitLevels,
                        stats.iterations);
            CHECK((stats.splitLevels > 0) == scattered);
            CHECK(stats.iterations <= 20);
            CHECK(test::maxAbsDiff(exact, x) <= 1e-7);
        }
    }
}

// Columns farther than 32767 from their row do not fit the 16-bit form. The
// coarse levels of such a matrix still use it, and so does the next matrix in
// the same buffers.
void checkFarColumns() {
    const auto check = [](Model& m, const std::string& method, const std::string& preconditioner, bool far) {
        const int n = m.mesh.nCells;
        const auto exact = wave(n);
        const auto [perf, stats, x] = solveFor(*makeSolver(controls(method, preconditioner)), m.A, m.host.mul(exact));
        CHECK(perf.converged);
        std::printf("%s %s n=%d far=%d near levels=%d/%d SpMV error=%.2e iterations=%d\n", method.c_str(),
                    preconditioner.c_str(), n, far, stats.nearLevels, stats.levels, stats.maxSpmvError,
                    stats.iterations);
        CHECK(stats.maxSpmvError < 1e-6);
        CHECK(test::maxAbsDiff(exact, x) <= 1e-6);
        if (preconditioner == "GAMG") CHECK(stats.nearLevels == stats.levels - 1 - int(far));
    };
    // One layer is one more than the limit, and exactly the limit.
    Model far(256, 128, 2, 0), farConvection(256, 128, 2, 0.15), near(217, 151, 2, 0),
        nearConvection(217, 151, 2, 0.15);
    for (bool wide : {true, false, true}) {
        Model &p = wide ? far : near, &u = wide ? farConvection : nearConvection;
        check(p, "MetalPCG", "GAMG", wide);
        check(p, "MetalPCG", "DIC", wide);
        check(u, "MetalPBiCGStab", "diagonal", wide);
        check(u, "MetalPBiCG", "DILU", wide);
    }
}

void checkRefused(SolverControls c, double convection = 0) {
    Model m(8, convection);
    bool refused = false;
    try {
        solveFor(*makeSolver(c), m.A, std::vector<double>(m.mesh.nCells, 1));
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
