#include "CudaJacobiSolver.h"

#ifdef ENABLE_CUDA
#include <cuda_runtime.h>
#include <cusparse.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/functional.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <iostream>
#include <cmath>

namespace synthesis {
namespace gpu {

// Thrust functor for Jacobi update: (b[i] - temp[i]) * diag[i]
struct jacobi_update_functor {
    __host__ __device__
    double operator()(const thrust::tuple<double, double, double>& t) const {
        double b_val = thrust::get<0>(t);      // b[i]
        double temp_val = thrust::get<1>(t);   // A*x result
        double diag_val = thrust::get<2>(t);   // diagonal[i] = 1/A[i][i]
        return (b_val - temp_val) * diag_val;
    }
};

// Thrust functor for computing squared difference: (x_new[i] - x_old[i])^2
struct squared_difference_functor {
    __host__ __device__
    double operator()(const thrust::tuple<double, double>& t) const {
        double diff = thrust::get<0>(t) - thrust::get<1>(t);
        return diff * diff;
    }
};

#define CUSPARSE_CHECK(call) \
    do { \
        cusparseStatus_t status = call; \
        if (status != CUSPARSE_STATUS_SUCCESS) { \
            std::cerr << "CUSPARSE error at " << __FILE__ << ":" << __LINE__ \
                     << " - Status: " << status << std::endl; \
            return false; \
        } \
    } while (0)

template<typename ValueType>
CudaJacobiSolver::CudaJacobiSolver(
    const storm::storage::SparseMatrix<ValueType>& matrix,
    double precision,
    size_t maxIterations
) : cusparseHandle_(nullptr), matA_(nullptr), vecX_(nullptr), vecY_(nullptr), vecB_(nullptr),
    precision_(precision), maxIterations_(maxIterations), initialized_(false),
    stream_(nullptr), d_buffer_(nullptr), bufferSize_(0) {
    
    initialized_ = initializeGPU(matrix);
}

CudaJacobiSolver::~CudaJacobiSolver() {
    cleanup();
}

template<typename ValueType>
bool CudaJacobiSolver::initializeGPU(const storm::storage::SparseMatrix<ValueType>& matrix) {
    numRows_ = matrix.getRowCount();
    numNonZeros_ = matrix.getNonzeroEntryCount();
    
    if (numRows_ == 0 || numNonZeros_ == 0) {
        std::cerr << "Invalid matrix dimensions" << std::endl;
        return false;
    }
    
    // Create CUDA stream
    if (cudaStreamCreate(&stream_) != cudaSuccess) {
        std::cerr << "Failed to create CUDA stream" << std::endl;
        return false;
    }
    
    // Initialize CUSPARSE
    CUSPARSE_CHECK(cusparseCreate(&cusparseHandle_));
    CUSPARSE_CHECK(cusparseSetStream(cusparseHandle_, stream_));
    
    // Extract CSR data from Storm matrix
    thrust::host_vector<double> h_values;
    thrust::host_vector<int> h_rowPtr;
    thrust::host_vector<int> h_colIdx;
    thrust::host_vector<double> h_diagonal;
    
    extractCSRData(matrix, h_values, h_rowPtr, h_colIdx, h_diagonal);
    
    // Copy data to device using Thrust
    d_values_ = h_values;
    d_rowPtr_ = h_rowPtr;
    d_colIdx_ = h_colIdx;
    d_diagonal_ = h_diagonal;
    
    // Resize device vectors
    d_b_.resize(numRows_);
    d_x_old_.resize(numRows_);
    d_x_new_.resize(numRows_);
    d_temp_.resize(numRows_);
    
    // Create CUSPARSE matrix descriptor
    CUSPARSE_CHECK(cusparseCreateCsr(&matA_, 
                                     numRows_, numRows_, numNonZeros_,
                                     thrust::raw_pointer_cast(d_rowPtr_.data()),
                                     thrust::raw_pointer_cast(d_colIdx_.data()),
                                     thrust::raw_pointer_cast(d_values_.data()),
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
    
    // Create dense vector descriptors
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecX_, numRows_, 
                                       thrust::raw_pointer_cast(d_x_old_.data()), CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecY_, numRows_, 
                                       thrust::raw_pointer_cast(d_temp_.data()), CUDA_R_64F));
    
    // Allocate SpMV buffer
    double alpha = 1.0, beta = 0.0;
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(cusparseHandle_, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           &alpha, matA_, vecX_, &beta, vecY_,
                                           CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &bufferSize_));
    
    if (cudaMalloc(&d_buffer_, bufferSize_) != cudaSuccess) {
        std::cerr << "Failed to allocate SpMV buffer" << std::endl;
        return false;
    }
    
    return true;
}

template<typename ValueType>
void CudaJacobiSolver::extractCSRData(
    const storm::storage::SparseMatrix<ValueType>& matrix,
    thrust::host_vector<double>& values,
    thrust::host_vector<int>& rowPtr,
    thrust::host_vector<int>& colIdx,
    thrust::host_vector<double>& diagonal
) {
    values.reserve(numNonZeros_);
    colIdx.reserve(numNonZeros_);
    rowPtr.resize(numRows_ + 1);
    diagonal.resize(numRows_);
    
    size_t nnzCount = 0;
    rowPtr[0] = 0;
    
    for (size_t row = 0; row < numRows_; ++row) {
        double diagValue = 0.0;
        bool diagFound = false;
        
        for (auto it = matrix.begin(row); it != matrix.end(row); ++it) {
            values.push_back(static_cast<double>(it->getValue()));
            colIdx.push_back(static_cast<int>(it->getColumn()));
            
            if (it->getColumn() == row) {
                diagValue = static_cast<double>(it->getValue());
                diagFound = true;
            }
            nnzCount++;
        }
        
        rowPtr[row + 1] = static_cast<int>(nnzCount);
        
        // Store inverse of diagonal for efficiency: D_i = 1/A_ii
        if (diagFound && std::abs(diagValue) > 1e-12) {
            diagonal[row] = 1.0 / diagValue;
        } else {
            diagonal[row] = 1.0;  // Handle singular matrix case
        }
    }
}

template<typename ValueType>
size_t CudaJacobiSolver::solve(const std::vector<ValueType>& b, std::vector<ValueType>& x) {
    if (!initialized_) {
        std::cerr << "CUDA Jacobi solver not properly initialized" << std::endl;
        return 0;
    }
    
    // Copy input vectors to device
    thrust::host_vector<double> h_b(b.begin(), b.end());
    thrust::host_vector<double> h_x(x.begin(), x.end());
    
    d_b_ = h_b;
    d_x_old_ = h_x;
    
    // CUSPARSE SpMV parameters
    double alpha = 1.0, beta = 0.0;
    
    size_t iteration = 0;
    bool converged = false;
    
    std::cout << "Starting CUSPARSE/Thrust GPU Jacobi solver..." << std::endl;
    
    for (iteration = 0; iteration < maxIterations_ && !converged; ++iteration) {
        // Step 1: CUSPARSE SpMV - Compute A * x_old
        cusparseDnVecSetValues(vecX_, thrust::raw_pointer_cast(d_x_old_.data()));
        cusparseDnVecSetValues(vecY_, thrust::raw_pointer_cast(d_temp_.data()));
        
        cusparseStatus_t status = cusparseSpMV(cusparseHandle_, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                               &alpha, matA_, vecX_, &beta, vecY_,
                                               CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, d_buffer_);
        
        if (status != CUSPARSE_STATUS_SUCCESS) {
            std::cerr << "CUSPARSE SpMV failed" << std::endl;
            break;
        }
        
        // Step 2: Thrust Transform - Jacobi update
        auto zip_begin = thrust::make_zip_iterator(thrust::make_tuple(
            d_b_.begin(), d_temp_.begin(), d_diagonal_.begin()));
        auto zip_end = thrust::make_zip_iterator(thrust::make_tuple(
            d_b_.end(), d_temp_.end(), d_diagonal_.end()));
        
        thrust::transform(zip_begin, zip_end, d_x_new_.begin(), jacobi_update_functor());
        
        // Step 3: Thrust Reduction - Check convergence (every 5 iterations)
        if (iteration % 5 == 0) {
            auto diff_zip_begin = thrust::make_zip_iterator(thrust::make_tuple(
                d_x_new_.begin(), d_x_old_.begin()));
            auto diff_zip_end = thrust::make_zip_iterator(thrust::make_tuple(
                d_x_new_.end(), d_x_old_.end()));
            
            double normSquared = thrust::transform_reduce(
                diff_zip_begin, diff_zip_end,
                squared_difference_functor(),
                0.0,
                thrust::plus<double>()
            );
            
            if (std::sqrt(normSquared) < precision_) {
                converged = true;
            }
        }
        
        // Step 4: Swap vectors efficiently
        d_x_old_.swap(d_x_new_);
    }
    
    // Copy result back to host
    thrust::host_vector<double> h_result = d_x_old_;
    for (size_t i = 0; i < numRows_; ++i) {
        x[i] = static_cast<ValueType>(h_result[i]);
    }
    
    std::cout << "GPU Jacobi completed: " << iteration << " iterations, converged: " << converged << std::endl;
    
    return iteration;
}

void CudaJacobiSolver::cleanup() {
    // Clean up CUSPARSE descriptors
    if (vecY_) cusparseDestroyDnVec(vecY_);
    if (vecX_) cusparseDestroyDnVec(vecX_);
    if (matA_) cusparseDestroySpMat(matA_);
    if (cusparseHandle_) cusparseDestroy(cusparseHandle_);
    
    // Clean up CUDA resources
    if (d_buffer_) cudaFree(d_buffer_);
    if (stream_) cudaStreamDestroy(stream_);
    
    initialized_ = false;
}

// Explicit template instantiations
template CudaJacobiSolver::CudaJacobiSolver(const storm::storage::SparseMatrix<double>&, double, size_t);
template size_t CudaJacobiSolver::solve(const std::vector<double>&, std::vector<double>&);
template bool CudaJacobiSolver::initializeGPU(const storm::storage::SparseMatrix<double>&);
template void CudaJacobiSolver::extractCSRData(const storm::storage::SparseMatrix<double>&, 
    thrust::host_vector<double>&, thrust::host_vector<int>&, thrust::host_vector<int>&, thrust::host_vector<double>&);

} // namespace gpu
} // namespace synthesis

#else // !ENABLE_CUDA

namespace synthesis {
namespace gpu {

template<typename ValueType>
CudaJacobiSolver::CudaJacobiSolver(const storm::storage::SparseMatrix<ValueType>&, double, size_t)
    : numRows_(0), numNonZeros_(0), precision_(0), maxIterations_(0), initialized_(false) {
    std::cerr << "CUDA support not enabled at compile time" << std::endl;
}

CudaJacobiSolver::~CudaJacobiSolver() = default;

template<typename ValueType>
size_t CudaJacobiSolver::solve(const std::vector<ValueType>&, std::vector<ValueType>&) {
    std::cerr << "CUDA support not enabled" << std::endl;
    return 0;
}

template<typename ValueType>
bool CudaJacobiSolver::initializeGPU(const storm::storage::SparseMatrix<ValueType>&) {
    return false;
}

void CudaJacobiSolver::cleanup() {}

// Template instantiations for non-CUDA build
template CudaJacobiSolver::CudaJacobiSolver(const storm::storage::SparseMatrix<double>&, double, size_t);
template size_t CudaJacobiSolver::solve(const std::vector<double>&, std::vector<double>&);
template bool CudaJacobiSolver::initializeGPU(const storm::storage::SparseMatrix<double>&);

} // namespace gpu
} // namespace synthesis

#endif // ENABLE_CUDA