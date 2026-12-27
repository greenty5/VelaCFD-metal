// VelaCFD - GPU-native finite-volume CFD
// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
//
// End-to-end tests of the incompressible solvers on small generated cases:
//  * lid-driven cavity (PISO/PIMPLE) against OpenFOAM v1912 pimpleFoam
//    values on the same mesh (tight linear-solver tolerances, so the
//    comparison checks the discretisation and algorithm, not solver paths);
//  * pressure-driven plane Poiseuille flow (SIMPLE and SIMPLEC) against the
//    analytical profile.
#include <cstdlib>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <filesystem>
#ifdef VELA_TEST_METAL_CAVITY
#include "vela/linalg/metal_pressure.hpp"
#endif
#include <sstream>

#include "solver_test_util.hpp"
#include "vela/solvers/incompressible.hpp"

using namespace vela;
using vela::test::header;
using vela::test::TempDir;
using vela::test::writeMesh;
using vela::test::writeText;

namespace {

const char* kCavityRef[] = {
    // cell, Ux, Uy, p   (OpenFOAM v1912 pimpleFoam, t = 0.1)
    "105 -0.0820165 0.0587811 -0.00823471",
    "215 -0.127 -0.198301 0.16035",
    "310 0.0235531 -0.00698733 -0.0276321",
    "390 0.850294 -0.000392534 -0.014695",
};

struct FlowFields {
    std::vector<Vec3> U;
    std::vector<scalar> p;
    double seconds = 0;
    int iterations = 0;
};

// Export fresh input decks for independent CLI timing, before running the solver.
void exportCase(const std::string& c, const std::string& name) {
    const char* root = std::getenv("VELA_TEST_EXPORT_CASES");
    if (root && *root) {
        std::filesystem::create_directories(root);
        std::filesystem::copy(c, std::filesystem::path(root)/name, std::filesystem::copy_options::recursive);
    }
}

FlowFields testCavity(const std::string& preconditioner = "DIC", const std::string& solverName = "DICPCG", int side = 20, int steps = 20, const std::string& deck = {}) {
    const bool benchmark = side != 20;
    TempDir dir("cavity");
    const std::string c = dir.str();
    // xMin, xMax, yMin: fixedWalls; yMax: movingWall (contiguous after
    // renaming only if fixed walls come first, so put the lid last).
    writeMesh(c, side, side, {0.1, 0.1, 0.01},
              {{"fixedWalls", "wall"},
               {"fixedWalls", "wall"},
               {"fixedWalls", "wall"},
               {"movingWall", "wall"},
               {"frontAndBack", "empty"},
               {"frontAndBack", "empty"}});
    const double dt = benchmark ? 0.0001 : 0.005;
    const std::string timeSettings = "endTime " + std::to_string(dt*steps) + "; deltaT " +
        std::to_string(dt) + "; writeControl timeStep; writeInterval " + std::to_string(steps) + "; ";
    writeText(c + "/system/controlDict", header("dictionary", "system", "controlDict") +
                                             "application pimpleFoam;\nstartFrom startTime;\nstartTime 0;\n"
                                             "stopAt endTime; " + timeSettings + "writeFormat ascii;\nwritePrecision 10;\n");
    writeText(c + "/system/fvSchemes",
              header("dictionary", "system", "fvSchemes") +
                  "ddtSchemes { default Euler; }\ngradSchemes { default Gauss linear; grad(p) Gauss linear; }\n"
                  "divSchemes { default none; div(phi,U) Gauss linear; div((nuEff*dev2(T(grad(U))))) Gauss linear; }\n"
                  "laplacianSchemes { default Gauss linear orthogonal; }\n"
                  "interpolationSchemes { default linear; }\nsnGradSchemes { default orthogonal; }\n");
    const bool dp64 = vela::test::tol(1, 0) == 1;
    const std::string tol = benchmark ? "1e-9" : dp64 ? "1e-13" : "1e-6";
    const std::string method = solverName == "MetalPCG" ? "MetalPCG" : "PCG";
    const std::string maxIter = benchmark ? "20000" : dp64 ? "5000" : "300";
    writeText(c + "/system/fvSolution",
              header("dictionary", "system", "fvSolution") +
                  "solvers\n{\n    p { solver " + method + "; preconditioner " + preconditioner + "; tolerance " + tol + "; relTol 0; maxIter " +
                  maxIter +
                  "; }\n"
                  "    pFinal { $p; }\n"
                  "    \"U|UFinal\" { solver smoothSolver; smoother symGaussSeidel; tolerance " +
                  tol + "; relTol 0; maxIter " + maxIter +
                  "; }\n}\n"
                  "PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; "
                  "pRefValue 0; }\n");
    writeText(c + "/constant/transportProperties",
              header("dictionary", "constant", "transportProperties") + "transportModel Newtonian;\nnu 0.01;\n");
    writeText(c + "/constant/turbulenceProperties",
              header("dictionary", "constant", "turbulenceProperties") + "simulationType laminar;\n");
    writeText(c + "/0/U", header("volVectorField", "0", "U") +
                              "dimensions [0 1 -1 0 0 0 0];\ninternalField uniform (0 0 0);\nboundaryField\n{\n"
                              "    movingWall { type fixedValue; value uniform (1 0 0); }\n"
                              "    fixedWalls { type noSlip; }\n    frontAndBack { type empty; }\n}\n");
    writeText(c + "/0/p", header("volScalarField", "0", "p") +
                              "dimensions [0 2 -2 0 0 0 0];\ninternalField uniform 0;\nboundaryField\n{\n"
                              "    movingWall { type zeroGradient; }\n    fixedWalls { type zeroGradient; }\n"
                              "    frontAndBack { type empty; }\n}\n");

    std::ostringstream log;
    if (!deck.empty()) {
        std::filesystem::copy(c, deck, std::filesystem::copy_options::recursive);
        return {};
    }
    if (!benchmark && preconditioner == "diagonal") exportCase(c, "cavity_" + method);
    const auto start = std::chrono::steady_clock::now();
    solvers::PimpleSolver s(c, log);
    CHECK(s.run() == 0);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    CHECK(std::abs(s.runTime().value() - dt*steps) < 1e-12);
    if (benchmark) {
        std::istringstream lines(log.str());
        int iterations = 0, solves = 0;
        for (std::string line; std::getline(lines, line); ) {
            if (line.find(solverName + ":  Solving for p,") == std::string::npos) continue;
            iterations += std::stoi(line.substr(line.find_last_of(' ')+1));
            ++solves;
        }
        CHECK(solves == 2*steps);
        return {s.U().internalToHost(), s.p().internalToHost(), seconds, iterations};
    }
    const auto U = s.U().internalToHost();
    const auto p = s.p().internalToHost();
    const double tU = vela::test::tol(2e-6, 2e-4), tp = vela::test::tol(2e-6, 2e-3);
    for (const char* line : kCavityRef) {
        std::istringstream is(line);
        int cell;
        double ux, uy, pv;
        is >> cell >> ux >> uy >> pv;
        CHECK_NEAR(U[cell].x, ux, tU);
        CHECK_NEAR(U[cell].y, uy, tU);
        CHECK_NEAR(p[cell], pv, tp);
    }
    // Written at t = 0.1 (writeInterval 20 steps), restartable.
    CHECK(io::fileExists(c + "/0.1/U") && io::fileExists(c + "/0.1/p") && io::fileExists(c + "/0.1/phi"));
    CHECK(io::fileExists(c + "/0.1/uniform/time"));
    CHECK(log.str().find("PIMPLE: iteration 1") != std::string::npos);
    CHECK(log.str().find(solverName + ":  Solving for p") != std::string::npos);
    return {U, p};
}

// Plane Poiseuille flow between walls at y = 0 and y = H, driven by a fixed
// pressure drop: U = G/(2 nu) y (H - y), G = dp/L.
FlowFields testPoiseuille(bool consistent, int scale = 1, const std::string& method = "GAMG") {
    TempDir dir(consistent ? "poiseuilleC" : "poiseuille");
    const std::string c = dir.str();
    const double L = 1, H = 0.1, nu = 0.01, dp = 1;
    const label ny = 20*scale;
    const bool dp64 = vela::test::tol(1, 0) == 1;
    const std::string endTime = dp64 ? "3000" : "600";
    writeMesh(c, 10*scale, ny, {scalar(L), scalar(H), scalar(0.01)},
              {{"inlet", "patch"},
               {"outlet", "patch"},
               {"walls", "wall"},
               {"walls", "wall"},
               {"frontAndBack", "empty"},
               {"frontAndBack", "empty"}});
    writeText(c + "/system/controlDict", header("dictionary", "system", "controlDict") +
                                             "application simpleFoam;\nstartFrom startTime;\nstartTime 0;\n"
                                             "stopAt endTime;\nendTime " +
                                             endTime +
                                             ";\ndeltaT 1;\nwriteControl timeStep;\n"
                                             "writeInterval " +
                                             endTime + ";\nwriteFormat ascii;\nwritePrecision 8;\n");
    writeText(c + "/system/fvSchemes",
              header("dictionary", "system", "fvSchemes") +
                  "ddtSchemes { default steadyState; }\ngradSchemes { default Gauss linear; }\n"
                  "divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U);\n"
                  "    div((nuEff*dev2(T(grad(U))))) Gauss linear; }\n"
                  "laplacianSchemes { default Gauss linear corrected; }\n"
                  "interpolationSchemes { default linear; }\nsnGradSchemes { default corrected; }\n");
    const std::string relax = consistent ? "relaxationFactors { equations { U 0.9; } }\n"
                                         : "relaxationFactors { fields { p 0.3; } equations { U 0.7; } }\n";
    // Single precision cannot reach tight residuals: fixed iteration count,
    // looser solver tolerances. (Uy is round-off noise, so only p is
    // under residual control.)
    const std::string lsTol = dp64 ? "1e-10; maxIter 1000" : "1e-5; maxIter 50";
    const std::string pressure = method == "GAMG" ? "GAMG; smoother GaussSeidel" :
                                 method + "; preconditioner diagonal; solverSelection exact";
    // The fine grid is still accelerating at the original pressure threshold.
    const std::string control = method == "GAMG" ? (dp64 ? " residualControl { p 1e-8; }" : "")
                                                 : " residualControl { p 1e-10; }";
    const std::string pressureTol = method == "GAMG" ? lsTol : "1e-12; maxIter 1000";
    writeText(c + "/system/fvSolution", header("dictionary", "system", "fvSolution") +
                                            "solvers\n{\n    p { solver " + pressure + "; tolerance " +
                                            pressureTol +
                                            "; relTol 0.05; }\n"
                                            "    U { solver smoothSolver; smoother symGaussSeidel; tolerance " +
                                            lsTol +
                                            "; relTol 0.1; }\n}\n"
                                            "SIMPLE { nNonOrthogonalCorrectors 0; consistent " +
                                            std::string(consistent ? "yes" : "no") + ";" + control + " }\n" + relax);
    writeText(c + "/constant/transportProperties",
              header("dictionary", "constant", "transportProperties") + "transportModel Newtonian;\nnu 0.01;\n");
    writeText(c + "/0/U", header("volVectorField", "0", "U") +
                              "dimensions [0 1 -1 0 0 0 0];\ninternalField uniform (0 0 0);\nboundaryField\n{\n"
                              "    inlet { type zeroGradient; }\n    outlet { type zeroGradient; }\n"
                              "    walls { type noSlip; }\n    frontAndBack { type empty; }\n}\n");
    writeText(c + "/0/p", header("volScalarField", "0", "p") +
                              "dimensions [0 2 -2 0 0 0 0];\ninternalField uniform 0;\nboundaryField\n{\n"
                              "    inlet { type fixedValue; value uniform 1; }\n"
                              "    outlet { type fixedValue; value uniform 0; }\n"
                              "    walls { type zeroGradient; }\n    frontAndBack { type empty; }\n}\n");
    std::ostringstream log;
    if (method != "GAMG") exportCase(c, "channel" + std::to_string(scale) + "_" + method);
    solvers::SimpleSolver s(c, log);
    CHECK(s.run() == 0);
    if (dp64) {
        CHECK(log.str().find("SIMPLE solution converged in") != std::string::npos);
        CHECK(s.runTime().timeIndex() < 3000);
    }
    if (vela::test::failures() || std::getenv("VELA_TEST_LOG"))
        std::fprintf(stderr, "%s\n", log.str().substr(log.str().size() > 3000 ? log.str().size() - 3000 : 0).c_str());
    const auto U = s.U().internalToHost();
    const auto& Cc = s.context().mesh().hostGeometry().cellCentres;
    const double G = dp / L;
    double maxErr = 0, maxU = 0;
    for (std::size_t i = 0; i < U.size(); ++i) {
        const double y = Cc[i].y;
        const double exact = G / (2 * nu) * y * (H - y);
        maxErr = std::max(maxErr, std::abs(U[i].x - exact));
        maxU = std::max(maxU, exact);
        CHECK(std::abs(U[i].y) < vela::test::tol(1e-6, 1e-3) * maxU + 1e-9);
    }
    if (method != "GAMG") {
        const auto name = method == "MetalPCG" ? "MetalPCG" : "diagonalPCG";
        CHECK(log.str().find(std::string(name) + ":  Solving for p") != std::string::npos);
        double mean = 0;
        for (const auto& u : U) mean += u.x/U.size();
        const double flowError = std::abs(mean/(G*H*H/(12*nu))-1);
        std::printf("%s cells=%zu SIMPLE=%d profile=%.8g flow=%.8g\n",
                    method.c_str(), U.size(), int(s.runTime().timeIndex()), maxErr/maxU, flowError);
        CHECK(flowError < 0.01/(scale*scale));
    }
    // Second-order scheme: wall cells carry an O(dy^2) error.
    CHECK(maxErr < vela::test::tol(5e-3, 2e-2) * maxU);
    if (maxErr >= vela::test::tol(5e-3, 2e-2) * maxU)
        std::fprintf(stderr, "Poiseuille max error %g of %g\n", maxErr, maxU);
    // Results are written at the convergence iteration (or the end time).
    CHECK(io::fileExists(c + "/" + s.runTime().timeName() + "/U"));
    return {U, s.p().internalToHost()};
}

#ifdef VELA_TEST_METAL_CAVITY
std::pair<double, double> compare(const FlowFields& cpu, const FlowFields& metal, const linalg::MetalPressureStats& stats, bool closed) {
    CHECK(stats.gpuSystems > 0);
    std::printf("gpuSystems=%d groups=%d maxSpMV_L2=%.9g\n",
                stats.gpuSystems, stats.maxGroups, stats.maxSpmvError);
    double du = 0, u2 = 0, dp = 0, p2 = 0;
    for (size_t i = 0; i < cpu.p.size(); ++i) {
        const auto diff = metal.U[i] - cpu.U[i];
        du += diff.x*diff.x + diff.y*diff.y + diff.z*diff.z;
        const auto v = cpu.U[i];
        u2 += v.x*v.x + v.y*v.y + v.z*v.z;
        const double ref = cpu.p[i] - (closed ? cpu.p[0] : 0);
        const double err = metal.p[i] - (closed ? metal.p[0] : 0) - ref;
        dp += err*err;
        p2 += ref*ref;
    }
    std::printf("systems=%d corrections=%d iterations=%d maxResidual=%.9g U_L2=%.9g p_L2=%.9g\n",
                stats.systems, stats.corrections, stats.iterations, stats.maxResidual,
                std::sqrt(du/u2), std::sqrt(dp/p2));
    CHECK(std::sqrt(du/u2) <= 1e-5);
    CHECK(std::sqrt(dp/p2) <= 1e-5);
    return {std::sqrt(du/u2), std::sqrt(dp/p2)};
}

void benchmarkCavity(const char* output, int trials, int steps) {
    std::ofstream csv(output);
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv << "cells,steps,trial,cpu_s,metal_s,cpu_iters,metal_iters,peak_inner,corrections,batches,dispatches,"
           "encode_s,wait_s,gpu_s,U_L2,p_L2,max_residual\n" << std::setprecision(12);
    for (int side : {100, 200, 316}) {
        for (int trial = 0; trial <= trials; ++trial) {
            linalg::MetalPressureStats stats;
            stats.validateSpmv = false;
            FlowFields cpu, metal;
            auto runCpu = [&] { cpu = testCavity("diagonal", "diagonalPCG", side, steps); };
            if (trial % 2 == 0) runCpu();
            linalg::metalPressureStats = &stats;
            metal = testCavity("diagonal", "MetalPCG", side, steps);
            linalg::metalPressureStats = nullptr;
            if (trial % 2) runCpu();
            CHECK(stats.gpuSystems == 2*steps);
            CHECK(stats.iterations == metal.iterations);
            auto errors = compare(cpu, metal, stats, true);
            csv << side*side << ',' << steps << ',' << trial << ',' << cpu.seconds << ',' << metal.seconds << ','
                << cpu.iterations << ',' << stats.iterations << ',' << stats.peakInner << ','
                << stats.corrections << ',' << stats.batches << ',' << stats.dispatches << ','
                << stats.encodeSeconds << ',' << stats.waitSeconds << ',' << stats.gpuSeconds << ','
                << errors.first << ',' << errors.second << ',' << stats.maxResidual << std::endl;
        }
    }
}
#endif

}  // namespace

int main(int argc, char** argv) {
#ifdef VELA_TEST_METAL_CAVITY
    if (argc > 1 && std::string(argv[1]) == "export") {
        if (argc != 6 || std::stoi(argv[2]) <= 20 || std::stoi(argv[3]) < 1 ||
            std::filesystem::exists(argv[5])) return 2;
        const std::string method = argv[4];
        if (method != "diagonalPCG" && method != "MetalPCG") return 2;
        testCavity("diagonal", method, std::stoi(argv[2]), std::stoi(argv[3]), argv[5]);
    } else if (argc > 1 && std::string(argv[1]) == "benchmark") {
        if (argc != 5 || std::stoi(argv[3]) < 0 || std::stoi(argv[4]) < 1) return 2;
        benchmarkCavity(argv[2], std::stoi(argv[3]), std::stoi(argv[4]));
    } else if (argc == 2 && std::string(argv[1]) == "channel") {
        for (int scale : {1, 2}) {
            const auto cpu = testPoiseuille(false, scale, "PCG");
            linalg::MetalPressureStats stats;
            linalg::metalPressureStats = &stats;
            const auto metal = testPoiseuille(false, scale, "MetalPCG");
            linalg::metalPressureStats = nullptr;
            CHECK(stats.gpuSystems == stats.systems);
            if (scale == 2) CHECK(stats.maxGroups > 1);
            compare(cpu, metal, stats, false);
        }
    } else {
        const auto cpu = testCavity("diagonal", "diagonalPCG");
        linalg::MetalPressureStats stats;
        stats.snapshot = "cavity_pressure.txt";
        linalg::metalPressureStats = &stats;
        const auto metal = testCavity("diagonal", "MetalPCG");
        linalg::metalPressureStats = nullptr;
        CHECK(stats.systems == 40);
        CHECK(stats.gpuSystems == stats.systems);
        compare(cpu, metal, stats, true);
    }
#else
    testCavity();
    testPoiseuille(false);
    testPoiseuille(true);
#endif
    return vela::test::failures() == 0 ? 0 : 1;
}
