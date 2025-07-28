#!/usr/bin/env python3
"""
Direct GPU vs CPU Jacobi Comparison for PAYNT
=============================================

This script compares the performance of GPU-accelerated Jacobi method
with the standard CPU implementation in PAYNT's GameAbstractionSolver.
"""

import sys
import os
import time
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import stormpy
from payntbind import synthesis
import numpy as np

def create_test_matrix(size=1000, sparsity=0.01):
    """Create a test sparse matrix for Jacobi comparison"""
    print(f"Creating {size}x{size} sparse matrix with {sparsity:.3f} sparsity")
    
    builder = stormpy.SparseMatrixBuilder(size, size, force_dimensions=True)
    
    # Ensure diagonal dominance for Jacobi convergence
    np.random.seed(42)  # For reproducible results
    
    for row in range(size):
        # Add diagonal entry (dominant)
        diag_value = 2.0 + np.random.random()
        builder.add_next_value(row, row, diag_value)
        
        # Add off-diagonal entries
        num_off_diag = int(size * sparsity)
        off_diag_cols = np.random.choice(
            [col for col in range(size) if col != row], 
            size=min(num_off_diag, size-1), 
            replace=False
        )
        
        off_diag_sum = 0
        for col in off_diag_cols:
            value = 0.1 * np.random.random()  # Small off-diagonal values
            builder.add_next_value(row, col, value)
            off_diag_sum += value
        
        # Ensure diagonal dominance
        if off_diag_sum >= diag_value:
            builder.add_next_value(row, row, off_diag_sum + 1.0)
    
    return builder.build()

def benchmark_jacobi_solver(matrix, method_name, use_gpu=False):
    """Benchmark Jacobi solver with given configuration"""
    
    size = matrix.get_row_count()
    print(f"\n--- {method_name} Jacobi Benchmark ---")
    print(f"Matrix size: {size}x{size}")
    print(f"Non-zeros: {matrix.get_nnz_count()}")
    print(f"Density: {matrix.get_nnz_count() / (size * size):.6f}")
    
    # Create test vectors
    b = [1.0 if i < size // 10 else 0.1 for i in range(size)]
    x0 = [1.0 / size] * size
    
    try:
        if use_gpu and hasattr(synthesis, 'gpu'):
            # Use GPU-accelerated solver
            print("Using GPU-accelerated Jacobi solver")
            results = synthesis.gpu.PerformanceBenchmark.compare_solvers(
                matrix, b, x0, precision=1e-6, max_iterations=1000
            )
            
            # Find GPU result
            gpu_result = None
            for result in results:
                if "CUDA" in result.solver_name:
                    gpu_result = result
                    break
            
            if gpu_result:
                print(f"GPU Time: {gpu_result.solve_time:.4f}s")
                print(f"GPU Iterations: {gpu_result.iterations}")
                print(f"GPU Converged: {gpu_result.converged}")
                return gpu_result.solve_time, gpu_result.iterations
            else:
                print("GPU solver not found in results")
                return None, None
                
        else:
            # Use CPU solver directly through Storm
            print("Using CPU Jacobi solver")
            
            # Set up Storm environment for Jacobi
            env = stormpy.Environment()
            env.solver().setLinearEquationSolverType(stormpy.EquationSolverType.Native)
            env.solver().native().setMethod(stormpy.NativeLinearEquationSolverMethod.Jacobi)
            env.solver().native().setPrecision(1e-6)
            env.solver().native().setMaximalNumberOfIterations(1000)
            
            # Create solver and solve
            solver_factory = stormpy.NativeLinearEquationSolverFactory()
            solver = solver_factory.create(env)
            solver.setMatrix(matrix)
            
            start_time = time.time()
            x_result = x0.copy()
            converged = solver.solveEquations(env, x_result, b)
            end_time = time.time()
            
            solve_time = end_time - start_time
            iterations = solver.getIterationCount() if hasattr(solver, 'getIterationCount') else 0
            
            print(f"CPU Time: {solve_time:.4f}s")
            print(f"CPU Iterations: {iterations}")
            print(f"CPU Converged: {converged}")
            
            return solve_time, iterations
            
    except Exception as e:
        print(f"Error during {method_name} solve: {e}")
        return None, None

def compare_gpu_cpu_jacobi():
    """Main comparison function"""
    
    print("PAYNT GPU vs CPU Jacobi Comparison")
    print("=" * 50)
    
    # Check GPU availability
    gpu_available = False
    if hasattr(synthesis, 'gpu'):
        try:
            gpu_available = synthesis.gpu.PerformanceBenchmark
            print("GPU acceleration available")
        except:
            print("GPU benchmarking not available")
    else:
        print("GPU module not compiled - build with ENABLE_CUDA=ON")
    
    # Test different matrix sizes
    test_cases = [
        (500, 0.02),   # Small matrix
        (1000, 0.015), # Medium matrix
        (2000, 0.01),  # Large matrix
        (3000, 0.008), # Very large matrix
    ]
    
    results = []
    
    for size, sparsity in test_cases:
        print(f"\n" + "="*60)
        print(f"Testing {size}x{size} matrix with {sparsity:.3f} sparsity")
        print("="*60)
        
        # Create test matrix
        matrix = create_test_matrix(size, sparsity)
        
        # CPU benchmark
        cpu_time, cpu_iterations = benchmark_jacobi_solver(matrix, "CPU", use_gpu=False)
        
        # GPU benchmark
        gpu_time, gpu_iterations = None, None
        if gpu_available:
            gpu_time, gpu_iterations = benchmark_jacobi_solver(matrix, "GPU", use_gpu=True)
        
        # Calculate speedup
        if cpu_time and gpu_time and gpu_time > 0:
            speedup = cpu_time / gpu_time
            print(f"\nSpeedup: {speedup:.2f}x")
        else:
            speedup = None
            print("\nSpeedup: N/A")
        
        results.append({
            'size': size,
            'sparsity': sparsity,
            'cpu_time': cpu_time,
            'cpu_iterations': cpu_iterations,
            'gpu_time': gpu_time,
            'gpu_iterations': gpu_iterations,
            'speedup': speedup
        })
    
    # Summary
    print(f"\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    print(f"{'Size':<8} {'Sparsity':<10} {'CPU Time':<12} {'GPU Time':<12} {'Speedup':<10}")
    print("-" * 60)
    
    total_speedup = 0
    valid_speedups = 0
    
    for result in results:
        size_str = f"{result['size']}x{result['size']}"
        sparsity_str = f"{result['sparsity']:.3f}"
        cpu_time_str = f"{result['cpu_time']:.4f}s" if result['cpu_time'] else "N/A"
        gpu_time_str = f"{result['gpu_time']:.4f}s" if result['gpu_time'] else "N/A"
        speedup_str = f"{result['speedup']:.2f}x" if result['speedup'] else "N/A"
        
        print(f"{size_str:<8} {sparsity_str:<10} {cpu_time_str:<12} {gpu_time_str:<12} {speedup_str:<10}")
        
        if result['speedup']:
            total_speedup += result['speedup']
            valid_speedups += 1
    
    if valid_speedups > 0:
        avg_speedup = total_speedup / valid_speedups
        print(f"\nAverage GPU speedup: {avg_speedup:.2f}x")
    else:
        print(f"\nNo valid speedup measurements")
    
    # Save results
    import csv
    with open('jacobi_gpu_cpu_comparison.csv', 'w', newline='') as csvfile:
        fieldnames = ['matrix_size', 'sparsity', 'cpu_time', 'gpu_time', 'speedup', 'cpu_iterations', 'gpu_iterations']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for result in results:
            writer.writerow({
                'matrix_size': result['size'],
                'sparsity': result['sparsity'],
                'cpu_time': result['cpu_time'],
                'gpu_time': result['gpu_time'],
                'speedup': result['speedup'],
                'cpu_iterations': result['cpu_iterations'],
                'gpu_iterations': result['gpu_iterations']
            })
    
    print(f"\nDetailed results saved to jacobi_gpu_cpu_comparison.csv")

if __name__ == "__main__":
    try:
        compare_gpu_cpu_jacobi()
        print(f"\nComparison completed successfully!")
        
    except KeyboardInterrupt:
        print(f"\nComparison interrupted by user")
    except Exception as e:
        print(f"\nComparison failed: {e}")
        import traceback
        traceback.print_exc()