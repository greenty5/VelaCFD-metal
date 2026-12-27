#pragma once

#include "vela/linalg/solver.hpp"

namespace vela::linalg {

// Optional diagnostics for validation runs. The dictionary selects the solver.
struct MetalPressureStats {
    int systems = 0;
    int batches = 0;
    int dispatches = 0;
    int peakInner = 0;
    int levels = 0;
    int regularRows = 0;
    int preconditionerDispatches = 0;
    double encodeSeconds = 0;
    double waitSeconds = 0;
    double gpuSeconds = 0;
    int maxGroups = 0;
    bool validateSpmv = true;
    bool unfused = false;  // Compare with a separate dispatch for each colour.
    int gpuSystems = 0;
    double maxSpmvError = 0;
    int corrections = 0;
    int iterations = 0;
    double maxResidual = 0;
    const char* snapshot = nullptr;
};
inline thread_local MetalPressureStats* metalPressureStats = nullptr;
class MetalLinearSolver final : public LinearSolver {
public:
    using LinearSolver::LinearSolver;
    SolverPerformance solve(const LduMatrix&, Span<scalar>, Span<const scalar>) override;

private:
    std::shared_ptr<class GAMGHierarchy> gamg_;
};

}  // namespace vela::linalg
