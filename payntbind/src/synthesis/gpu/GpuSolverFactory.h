#pragma once

#include <storm/solver/LinearEquationSolver.h>
#include <storm/solver/SolverRequirement.h>
#include <storm/storage/SparseMatrix.h>
#include <storm/environment/Environment.h>
#include <memory>

namespace synthesis {
namespace gpu {

/**
 * Factory for creating GPU-accelerated linear equation solvers
 */
class GpuSolverFactory {
public:
    /**
     * Create a GPU-accelerated linear equation solver
     */
    template<typename ValueType>
    static std::unique_ptr<storm::solver::LinearEquationSolver<ValueType>> create(
        storm::Environment const& env,
        storm::storage::SparseMatrix<ValueType> const& matrix
    );

    /**
     * Check if GPU acceleration should be used based on environment and matrix properties
     */
    template<typename ValueType>
    static bool shouldUseGpu(
        storm::Environment const& env,
        storm::storage::SparseMatrix<ValueType> const& matrix
    );
};

} // namespace gpu
} // namespace synthesis