#include "GpuLinearEquationSolver.h"
#include <storm/exceptions/UnexpectedException.h>
#include <storm/utility/macros.h>
#include <iostream>

namespace synthesis {
namespace gpu {

template<typename ValueType>
GpuLinearEquationSolver<ValueType>::GpuLinearEquationSolver() 
    : storm::solver::NativeLinearEquationSolver<ValueType>(),
      matrix_(nullptr), gpu_initialized_(false) {
#ifdef ENABLE_CUDA
    gpu_solver_ = nullptr;
#endif
}

template<typename ValueType>
bool GpuLinearEquationSolver<ValueType>::internalSolveEquations(
    storm::Environment const& env,
    std::vector<ValueType>& x, 
    std::vector<ValueType> const& b
) const {
    
    STORM_LOG_DEBUG("GpuLinearEquationSolver: Starting GPU-accelerated Jacobi solve");
    
    if (!matrix_) {
        STORM_LOG_ERROR("Matrix not set for GPU linear equation solver");
        return false;
    }

#ifdef ENABLE_CUDA
    // Try GPU solving first
    double precision = storm::utility::convertNumber<double>(env.solver().native().getPrecision());
    size_t maxIterations = env.solver().native().getMaximalNumberOfIterations();
    
    if (initializeGpuSolver(precision, maxIterations)) {
        try {
            std::vector<double> b_double(b.begin(), b.end());
            std::vector<double> x_double(x.begin(), x.end());
            
            size_t iterations = gpu_solver_->solve(b_double, x_double);
            
            // Copy result back
            for (size_t i = 0; i < x.size(); ++i) {
                x[i] = static_cast<ValueType>(x_double[i]);
            }
            
            STORM_LOG_INFO("GPU Jacobi solver completed in " << iterations << " iterations");
            return true;
            
        } catch (const std::exception& e) {
            STORM_LOG_WARN("GPU solving failed: " << e.what() << ", falling back to CPU");
        }
    }
#endif

    // Fallback to CPU Jacobi
    STORM_LOG_INFO("Using CPU Jacobi method");
    return storm::solver::NativeLinearEquationSolver<ValueType>::internalSolveEquations(env, x, b);
}

template<typename ValueType>
void GpuLinearEquationSolver<ValueType>::setMatrix(storm::storage::SparseMatrix<ValueType> const& matrix) {
    matrix_ = &matrix;
    gpu_initialized_ = false; // Force re-initialization with new matrix
}

template<typename ValueType>
bool GpuLinearEquationSolver<ValueType>::isGpuAvailable() {
#ifdef ENABLE_CUDA
    // Simple CUDA device check
    int deviceCount = 0;
    cudaError_t error = cudaGetDeviceCount(&deviceCount);
    return (error == cudaSuccess && deviceCount > 0);
#else
    return false;
#endif
}

template<typename ValueType>
bool GpuLinearEquationSolver<ValueType>::initializeGpuSolver(double precision, size_t maxIterations) const {
#ifdef ENABLE_CUDA
    if (gpu_initialized_ && gpu_solver_) {
        return true;
    }
    
    if (!matrix_) {
        return false;
    }
    
    try {
        gpu_solver_ = std::make_unique<CudaJacobiSolver>(*matrix_, precision, maxIterations);
        gpu_initialized_ = gpu_solver_->isInitialized();
        
        if (gpu_initialized_) {
            STORM_LOG_INFO("GPU Jacobi solver initialized successfully");
        } else {
            STORM_LOG_WARN("GPU Jacobi solver initialization failed");
        }
        
        return gpu_initialized_;
        
    } catch (const std::exception& e) {
        STORM_LOG_WARN("Failed to initialize GPU solver: " << e.what());
        gpu_initialized_ = false;
        return false;
    }
#else
    return false;
#endif
}

// Explicit template instantiations
template class GpuLinearEquationSolver<double>;

} // namespace gpu
} // namespace synthesis