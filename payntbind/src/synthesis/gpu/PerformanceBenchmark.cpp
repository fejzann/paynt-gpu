#include "PerformanceBenchmark.h"
#include "CudaJacobiSolver.h"
#include <storm/solver/NativeLinearEquationSolver.h>
#include <storm/environment/Environment.h>
#include <chrono>
#include <fstream>
#include <iostream>

namespace synthesis {
namespace gpu {

template<typename ValueType>
std::vector<BenchmarkResult> PerformanceBenchmark::compareSolvers(
    const storm::storage::SparseMatrix<ValueType>& matrix,
    const std::vector<ValueType>& b,
    const std::vector<ValueType>& x0,
    double precision,
    size_t max_iterations
) {
    std::vector<BenchmarkResult> results;

    // Calculate matrix properties
    size_t matrix_size = matrix.getRowCount();
    double sparsity = static_cast<double>(matrix.getNonzeroEntryCount()) / (matrix_size * matrix_size);

#ifdef ENABLE_CUDA
    // Benchmark GPU solver
    try {
        BenchmarkResult gpu_result = benchmarkGpuSolver(matrix, b, x0, precision, max_iterations);
        results.push_back(gpu_result);
    } catch (const std::exception& e) {
        std::cerr << "GPU benchmark failed: " << e.what() << std::endl;
    }
#endif

    // Benchmark CPU solver
    try {
        BenchmarkResult cpu_result = benchmarkCpuSolver(matrix, b, x0, precision, max_iterations);
        results.push_back(cpu_result);
    } catch (const std::exception& e) {
        std::cerr << "CPU benchmark failed: " << e.what() << std::endl;
    }

    return results;
}

template<typename ValueType>
BenchmarkResult PerformanceBenchmark::benchmarkGpuSolver(
    const storm::storage::SparseMatrix<ValueType>& matrix,
    const std::vector<ValueType>& b,
    const std::vector<ValueType>& x0,
    double precision,
    size_t max_iterations
) {
    size_t matrix_size = matrix.getRowCount();
    double sparsity = static_cast<double>(matrix.getNonzeroEntryCount()) / (matrix_size * matrix_size);

#ifdef ENABLE_CUDA
    CudaJacobiSolver solver(matrix, precision, max_iterations);
    
    if (!solver.isInitialized()) {
        return BenchmarkResult("CUDA Jacobi (Failed)", 0.0, 0, false, matrix_size, sparsity);
    }

    std::vector<ValueType> x = x0;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    size_t iterations = solver.solve(b, x);
    auto end_time = std::chrono::high_resolution_clock::now();
    
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    double solve_time = duration.count() / 1000000.0;  // Convert to seconds
    
    bool converged = (iterations < max_iterations);
    
    return BenchmarkResult("CUDA Jacobi", solve_time, iterations, converged, matrix_size, sparsity);
#else
    return BenchmarkResult("CUDA Jacobi (Not Available)", 0.0, 0, false, matrix_size, sparsity);
#endif
}

template<typename ValueType>
BenchmarkResult PerformanceBenchmark::benchmarkCpuSolver(
    const storm::storage::SparseMatrix<ValueType>& matrix,
    const std::vector<ValueType>& b,
    const std::vector<ValueType>& x0,
    double precision,
    size_t max_iterations
) {
    size_t matrix_size = matrix.getRowCount();
    double sparsity = static_cast<double>(matrix.getNonzeroEntryCount()) / (matrix_size * matrix_size);

    // Set up Storm environment for CPU Jacobi
    storm::Environment env;
    env.solver().setLinearEquationSolverType(storm::solver::EquationSolverType::Native);
    env.solver().native().setMethod(storm::solver::NativeLinearEquationSolverMethod::Jacobi);
    env.solver().native().setPrecision(storm::utility::convertNumber<storm::RationalNumber>(precision));
    env.solver().native().setMaximalNumberOfIterations(max_iterations);

    // Create and configure solver
    storm::solver::NativeLinearEquationSolver<ValueType> solver;
    solver.setMatrix(matrix);

    std::vector<ValueType> x = x0;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    bool converged = solver.solveEquations(env, x, b);
    auto end_time = std::chrono::high_resolution_clock::now();
    
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    double solve_time = duration.count() / 1000000.0;  // Convert to seconds
    
    // Get iteration count (if available)
    size_t iterations = max_iterations;  // Default if we can't get actual count
    
    return BenchmarkResult("CPU Jacobi", solve_time, iterations, converged, matrix_size, sparsity);
}

void PerformanceBenchmark::exportToCsv(
    const std::vector<BenchmarkResult>& results,
    const std::string& filename
) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file for writing: " + filename);
    }

    // Write CSV header
    file << "solver_name,solve_time,iterations,converged,matrix_size,sparsity\n";

    // Write results
    for (const auto& result : results) {
        file << result.solver_name << ","
             << result.solve_time << ","
             << result.iterations << ","
             << (result.converged ? "true" : "false") << ","
             << result.matrix_size << ","
             << result.sparsity << "\n";
    }

    file.close();
}

void PerformanceBenchmark::printResults(const std::vector<BenchmarkResult>& results) {
    std::cout << "Benchmark Results:\n";
    std::cout << "=================\n";
    
    for (const auto& result : results) {
        std::cout << "Solver: " << result.solver_name << "\n";
        std::cout << "  Time: " << result.solve_time << "s\n";
        std::cout << "  Iterations: " << result.iterations << "\n";
        std::cout << "  Converged: " << (result.converged ? "Yes" : "No") << "\n";
        std::cout << "  Matrix: " << result.matrix_size << "x" << result.matrix_size << "\n";
        std::cout << "  Sparsity: " << result.sparsity << "\n\n";
    }
}

// Explicit template instantiations
template std::vector<BenchmarkResult> PerformanceBenchmark::compareSolvers<double>(
    const storm::storage::SparseMatrix<double>&, const std::vector<double>&, 
    const std::vector<double>&, double, size_t);

template BenchmarkResult PerformanceBenchmark::benchmarkGpuSolver<double>(
    const storm::storage::SparseMatrix<double>&, const std::vector<double>&, 
    const std::vector<double>&, double, size_t);

template BenchmarkResult PerformanceBenchmark::benchmarkCpuSolver<double>(
    const storm::storage::SparseMatrix<double>&, const std::vector<double>&, 
    const std::vector<double>&, double, size_t);

} // namespace gpu
} // namespace synthesis