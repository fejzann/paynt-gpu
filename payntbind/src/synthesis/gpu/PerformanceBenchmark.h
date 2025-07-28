#pragma once

#include <vector>
#include <string>
#include <storm/storage/SparseMatrix.h>

namespace synthesis {
namespace gpu {

/**
 * Result of a single solver benchmark
 */
struct BenchmarkResult {
    std::string solver_name;
    double solve_time;
    size_t iterations;
    bool converged;
    size_t matrix_size;
    double sparsity;
    
    BenchmarkResult(const std::string& name, double time, size_t iters, bool conv, size_t size, double sp)
        : solver_name(name), solve_time(time), iterations(iters), converged(conv), matrix_size(size), sparsity(sp) {}
};

/**
 * Performance benchmarking utilities for GPU vs CPU comparison
 */
class PerformanceBenchmark {
public:
    /**
     * Compare GPU and CPU solver performance on the same problem
     */
    template<typename ValueType>
    static std::vector<BenchmarkResult> compareSolvers(
        const storm::storage::SparseMatrix<ValueType>& matrix,
        const std::vector<ValueType>& b,
        const std::vector<ValueType>& x0,
        double precision = 1e-6,
        size_t max_iterations = 1000
    );

    /**
     * Export benchmark results to CSV file
     */
    static void exportToCsv(
        const std::vector<BenchmarkResult>& results,
        const std::string& filename
    );

    /**
     * Print benchmark results to console
     */
    static void printResults(const std::vector<BenchmarkResult>& results);

private:
    /**
     * Benchmark GPU solver
     */
    template<typename ValueType>
    static BenchmarkResult benchmarkGpuSolver(
        const storm::storage::SparseMatrix<ValueType>& matrix,
        const std::vector<ValueType>& b,
        const std::vector<ValueType>& x0,
        double precision,
        size_t max_iterations
    );

    /**
     * Benchmark CPU solver
     */
    template<typename ValueType>
    static BenchmarkResult benchmarkCpuSolver(
        const storm::storage::SparseMatrix<ValueType>& matrix,
        const std::vector<ValueType>& b,
        const std::vector<ValueType>& x0,
        double precision,
        size_t max_iterations
    );
};

} // namespace gpu
} // namespace synthesis