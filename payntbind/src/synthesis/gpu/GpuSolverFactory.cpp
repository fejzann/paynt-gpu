#include "GpuSolverFactory.h"
#include "GpuLinearEquationSolver.h"
#include <storm/solver/NativeLinearEquationSolver.h>
#include <iostream>

namespace synthesis {
namespace gpu {

template<typename ValueType>
std::unique_ptr<storm::solver::LinearEquationSolver<ValueType>> GpuSolverFactory::create(
    storm::Environment const& env,
    storm::storage::SparseMatrix<ValueType> const& matrix
) {
    if (shouldUseGpu(env, matrix)) {
        auto gpu_solver = std::make_unique<GpuLinearEquationSolver<ValueType>>();
        gpu_solver->setMatrix(matrix);
        return std::move(gpu_solver);
    } else {
        // Fallback to standard native solver
        return std::make_unique<storm::solver::NativeLinearEquationSolver<ValueType>>();
    }
}

template<typename ValueType>
bool GpuSolverFactory::shouldUseGpu(
    storm::Environment const& env,
    storm::storage::SparseMatrix<ValueType> const& matrix
) {
    // Check if GPU is available
    if (!GpuLinearEquationSolver<ValueType>::isGpuAvailable()) {
        return false;
    }
    
    // Check if Jacobi method is selected
    if (env.solver().native().getMethod() != storm::solver::NativeLinearEquationSolverMethod::Jacobi) {
        return false;
    }
    
    // Check matrix size thresholds - GPU is more beneficial for larger matrices
    size_t numRows = matrix.getRowCount();
    size_t numNonZeros = matrix.getNonzeroEntryCount();
    
    // Use GPU if matrix is reasonably large
    // Smaller matrices may not benefit from GPU acceleration due to overhead
    if (numRows < 100 || numNonZeros < 1000) {
        std::cout << "GPU: Matrix too small (" << numRows << "x" << numRows 
                  << ", " << numNonZeros << " nnz), using CPU" << std::endl;
        return false;
    }
    
    std::cout << "GPU: Matrix suitable for GPU acceleration (" << numRows << "x" << numRows 
              << ", " << numNonZeros << " nnz)" << std::endl;
    return true;
}

// Explicit template instantiations
template std::unique_ptr<storm::solver::LinearEquationSolver<double>> GpuSolverFactory::create(
    storm::Environment const&, storm::storage::SparseMatrix<double> const&);
template bool GpuSolverFactory::shouldUseGpu(
    storm::Environment const&, storm::storage::SparseMatrix<double> const&);

} // namespace gpu
} // namespace synthesis