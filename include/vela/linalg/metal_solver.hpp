// VelaCFD - GPU-native finite-volume CFD
// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
#pragma once

#include <memory>
#include <vector>

#include "vela/linalg/solver.hpp"

namespace vela::linalg {

// Optional diagnostics for validation runs. The dictionary selects the solver.
struct MetalStats {
    int systems = 0;
    int batches = 0;
    int dispatches = 0;
    int levels = 0;  // of the GPU cycle
    int regularRows = 0;
    int nearLevels = 0;      // levels whose columns are stored in 16 bits
    int splitLevels = 0;     // levels whose restriction takes two dispatches
    int reusedMatrices = 0;  // systems whose matrix and GAMG levels were still on the GPU
    int preconditionerDispatches = 0;
    double encodeSeconds = 0;
    double gpuSeconds = 0;
    // Wall time of the other parts of the solve, on the CPU.
    double waitSeconds = 0;       // for the GPU, beyond its execution time
    double matrixSeconds = 0;     // row values and their conversion to FP32
    double hierarchySeconds = 0;  // GAMG coarse matrices
    double cycleSeconds = 0;      // conversion of the coarse levels, eigenvalue bounds, constant mode
    double residualSeconds = 0;   // FP64 residuals and updates of the solution
    double solveSeconds = 0;      // all of the above and the rest
    int maxGroups = 0;
    bool validateSpmv = true;
    int gpuSystems = 0;
    double maxSpmvError = 0;
    int corrections = 0;
    int iterations = 0;
    double maxResidual = 0;
};
inline thread_local MetalStats* metalStats = nullptr;

// MetalPCG for pressure, MetalPBiCGStab, MetalPBiCG and MetalSmoothSolver for
// velocity components: FP32 corrections on the GPU refined in FP64 on the CPU.
class MetalLinearSolver final : public LinearSolver {
public:
    using LinearSolver::LinearSolver;
    SolverPerformance solve(const LduMatrix&, Span<scalar>, Span<const scalar>) override;
    // Uploads the off-diagonal coefficients once for all components.
    std::vector<SolverPerformance> solveComponents(LduMatrix&, const std::vector<Span<const scalar>>&,
                                                   const std::vector<Span<scalar>>&,
                                                   const std::vector<Span<const scalar>>&) override;

private:
    bool sameOffDiagonals_ = false;  // as in the previous solve
    std::shared_ptr<class GAMGHierarchy> gamg_;
};

}  // namespace vela::linalg
