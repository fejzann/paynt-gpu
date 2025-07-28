#include "synthesis.h"

#ifdef ENABLE_CUDA
#include "src/synthesis/gpu/CudaJacobiSolver.h"
#include "src/synthesis/gpu/GpuLinearEquationSolver.h"
#include "src/synthesis/gpu/GpuSolverFactory.h"
#include "src/synthesis/gpu/PerformanceBenchmark.h"
#endif

void bindings_gpu(py::module &m) {
#ifdef ENABLE_CUDA
    py::module gpu = m.def_submodule("gpu", "GPU acceleration support");
    
    py::class_<synthesis::gpu::CudaJacobiSolver>(gpu, "CudaJacobiSolver", "CUDA-accelerated Jacobi solver")
        .def(py::init<const storm::storage::SparseMatrix<double>&, double, size_t>(),
             "matrix"_a, "precision"_a = 1e-6, "maxIterations"_a = 10000,
             "Create CUDA Jacobi solver")
        .def("solve", &synthesis::gpu::CudaJacobiSolver::solve<double>,
             "b"_a, "x"_a, "Solve linear system using GPU-accelerated Jacobi")
        .def("is_initialized", &synthesis::gpu::CudaJacobiSolver::isInitialized,
             "Check if CUDA solver is properly initialized");
    
    py::class_<synthesis::gpu::GpuLinearEquationSolver<double>>(gpu, "GpuLinearEquationSolver", 
             "GPU-accelerated linear equation solver wrapper")
        .def(py::init<>(), "Create GPU linear equation solver")
        .def("set_matrix", &synthesis::gpu::GpuLinearEquationSolver<double>::setMatrix,
             "matrix"_a, "Set the matrix for the linear system")
        .def_static("is_gpu_available", &synthesis::gpu::GpuLinearEquationSolver<double>::isGpuAvailable,
             "Check if GPU acceleration is available");
    
    py::class_<synthesis::gpu::GpuSolverFactory>(gpu, "GpuSolverFactory", "Factory for GPU solvers")
        .def_static("should_use_gpu", &synthesis::gpu::GpuSolverFactory::shouldUseGpu<double>,
             "env"_a, "matrix"_a, "Check if GPU should be used for given environment and matrix");

    // Benchmark result structure
    py::class_<synthesis::gpu::BenchmarkResult>(gpu, "BenchmarkResult", "Single benchmark result")
        .def_readonly("solver_name", &synthesis::gpu::BenchmarkResult::solver_name)
        .def_readonly("solve_time", &synthesis::gpu::BenchmarkResult::solve_time)
        .def_readonly("iterations", &synthesis::gpu::BenchmarkResult::iterations)
        .def_readonly("converged", &synthesis::gpu::BenchmarkResult::converged)
        .def_readonly("matrix_size", &synthesis::gpu::BenchmarkResult::matrix_size)
        .def_readonly("sparsity", &synthesis::gpu::BenchmarkResult::sparsity);

    // Performance benchmarking
    py::class_<synthesis::gpu::PerformanceBenchmark>(gpu, "PerformanceBenchmark", "GPU performance benchmarking")
        .def_static("compare_solvers", &synthesis::gpu::PerformanceBenchmark::compareSolvers<double>,
             "matrix"_a, "b"_a, "x0"_a, "precision"_a = 1e-6, "max_iterations"_a = 1000,
             "Compare GPU and CPU solver performance")
        .def_static("export_to_csv", &synthesis::gpu::PerformanceBenchmark::exportToCsv,
             "results"_a, "filename"_a, "Export benchmark results to CSV")
        .def_static("print_results", &synthesis::gpu::PerformanceBenchmark::printResults,
             "results"_a, "Print benchmark results to console");

    gpu.def("cuda_device_count", []() {
        int deviceCount = 0;
        if (cudaGetDeviceCount(&deviceCount) == cudaSuccess) {
            return deviceCount;
        }
        return 0;
    }, "Get number of available CUDA devices");
    
    gpu.def("cuda_device_info", [](int device) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            py::dict info;
            info["name"] = prop.name;
            info["major"] = prop.major;
            info["minor"] = prop.minor;
            info["memory"] = prop.totalGlobalMem;
            info["multiProcessorCount"] = prop.multiProcessorCount;
            return info;
        }
        return py::dict();
    }, "device"_a, "Get CUDA device information");

#endif // ENABLE_CUDA
}