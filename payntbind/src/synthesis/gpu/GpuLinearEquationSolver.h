#pragma once

#include <storm/solver/NativeLinearEquationSolver.h>
#include <storm/storage/SparseMatrix.h>
#include <vector>

#ifdef ENABLE_CUDA
#include "CudaJacobiSolver.h"
#endif

namespace synthesis {
namespace gpu {

/**
 * GPU-accelerated linear equation solver wrapper for Storm integration
 * Provides seamless GPU/CPU fallback for Jacobi method
 */
template<typename ValueType>
class GpuLinearEquationSolver : public storm::solver::NativeLinearEquationSolver<ValueType> {
public:
    /**
     * Constructor
     */
    GpuLinearEquationSolver();
    
    /**
     * Destructor  
     */
    virtual ~GpuLinearEquationSolver() = default;

    /**
     * Solve linear system using GPU-accelerated Jacobi method
     */
    bool internalSolveEquations(
        storm::Environment const& env,
        std::vector<ValueType>& x, 
        std::vector<ValueType> const& b
    ) const override;

    /**
     * Set the matrix for the linear system
     */
    void setMatrix(storm::storage::SparseMatrix<ValueType> const& matrix);

    /**
     * Check if GPU acceleration is available
     */
    static bool isGpuAvailable();

private:
#ifdef ENABLE_CUDA
    mutable std::unique_ptr<CudaJacobiSolver> gpu_solver_;
#endif
    storm::storage::SparseMatrix<ValueType> const* matrix_;
    mutable bool gpu_initialized_;
    
    /**
     * Initialize GPU solver if available
     */
    bool initializeGpuSolver(double precision, size_t maxIterations) const;
};

} // namespace gpu  
} // namespace synthesis