#pragma once

#include <vector>
#include <memory>
#include <storm/storage/SparseMatrix.h>

#ifdef ENABLE_CUDA
#include <cusparse.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/functional.h>
#endif

namespace synthesis {
namespace gpu {

/**
 * CUDA-accelerated Jacobi solver for sparse linear systems Ax = b
 * Optimized for Storm's SparseMatrix format and Markov chain model checking
 * 
 * Uses CUSPARSE for high-performance SpMV and Thrust for parallel reductions
 */
class CudaJacobiSolver {
public:
    /**
     * Constructor
     * @param matrix The sparse matrix A in CSR format
     * @param precision Convergence tolerance
     * @param maxIterations Maximum number of iterations
     */
    template<typename ValueType>
    CudaJacobiSolver(
        const storm::storage::SparseMatrix<ValueType>& matrix,
        double precision = 1e-6,
        size_t maxIterations = 10000
    );

    ~CudaJacobiSolver();

    /**
     * Solve the linear system Ax = b using GPU-accelerated Jacobi iteration
     * @param b Right-hand side vector
     * @param x Initial guess and solution vector (modified in-place)
     * @return Number of iterations performed
     */
    template<typename ValueType>
    size_t solve(const std::vector<ValueType>& b, std::vector<ValueType>& x);

    /**
     * Check if CUDA is available and solver is properly initialized
     */
    bool isInitialized() const { return initialized_; }

private:
#ifdef ENABLE_CUDA
    // CUSPARSE handles and descriptors
    cusparseHandle_t cusparseHandle_;
    cusparseSpMatDescr_t matA_;
    cusparseDnVecDescr_t vecX_;
    cusparseDnVecDescr_t vecY_;
    cusparseDnVecDescr_t vecB_;
    
    // Thrust device vectors for efficient memory management
    thrust::device_vector<double> d_values_;      // CSR values array
    thrust::device_vector<int> d_rowPtr_;         // CSR row pointer array  
    thrust::device_vector<int> d_colIdx_;         // CSR column indices array
    thrust::device_vector<double> d_diagonal_;    // Diagonal elements (1/A[i][i])
    thrust::device_vector<double> d_b_;           // Right-hand side vector
    thrust::device_vector<double> d_x_old_;       // Previous iteration vector
    thrust::device_vector<double> d_x_new_;       // Current iteration vector
    thrust::device_vector<double> d_temp_;        // Temporary vector for SpMV result

    // CUDA streams for async operations
    cudaStream_t stream_;
    
    // SpMV operation buffer
    void* d_buffer_;
    size_t bufferSize_;
#endif

    // Matrix properties
    size_t numRows_;
    size_t numNonZeros_;
    double precision_;
    size_t maxIterations_;
    bool initialized_;

    /**
     * Initialize GPU memory and copy matrix data
     */
    template<typename ValueType>
    bool initializeGPU(const storm::storage::SparseMatrix<ValueType>& matrix);

    /**
     * Extract CSR format from Storm's SparseMatrix
     */
    template<typename ValueType>
    void extractCSRData(
        const storm::storage::SparseMatrix<ValueType>& matrix,
        thrust::host_vector<double>& values,
        thrust::host_vector<int>& rowPtr,
        thrust::host_vector<int>& colIdx,
        thrust::host_vector<double>& diagonal
    );

    /**
     * Free GPU memory
     */
    void cleanup();
};

} // namespace gpu
} // namespace synthesis