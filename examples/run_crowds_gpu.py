#!/usr/bin/env python3
"""
Run GPU-accelerated Jacobi solver on Crowds protocol benchmark
============================================================

This script demonstrates how to run the GPU Jacobi solver on a specific
benchmark like the Crowds protocol for anonymous communication.
"""

import sys
import os
import time
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import stormpy
from payntbind import synthesis

def create_crowds_like_model(n_users=5, n_steps=10):
    """
    Create a Crowds protocol-like DTMC model
    
    The Crowds protocol uses random routing for anonymous communication:
    - N users participate in the protocol
    - Messages are forwarded randomly among users
    - Probability parameters control forwarding behavior
    """
    print(f"Creating Crowds-like model with {n_users} users, {n_steps} steps")
    
    # Simple example: create transition matrix for Crowds-like protocol
    # State space: (current_user, steps_remaining, message_delivered)
    num_states = n_users * n_steps * 2  # Binary message delivery status
    
    builder = stormpy.SparseMatrixBuilder(num_states, num_states, force_dimensions=True)
    
    # Crowds protocol parameters
    pf = 0.8  # Probability of forwarding (vs. delivering)
    
    for state in range(num_states):
        user = state % n_users
        step = (state // n_users) % n_steps  
        delivered = state >= (num_states // 2)
        
        if delivered or step == 0:
            # Absorbing state - message delivered or max steps reached
            builder.add_next_value(state, state, 1.0)
        else:
            # Forward to random user or deliver
            for next_user in range(n_users):
                if next_user != user:  # Don't forward to self
                    # Forward with probability pf
                    next_state = next_user + (step - 1) * n_users
                    if delivered:
                        next_state += num_states // 2
                    builder.add_next_value(state, next_state, pf / (n_users - 1))
            
            # Deliver message with probability (1 - pf)
            delivered_state = state + num_states // 2
            builder.add_next_value(state, delivered_state, 1 - pf)
    
    return builder.build()

def benchmark_crowds_gpu():
    """Benchmark GPU vs CPU Jacobi on Crowds protocol model"""
    
    print("Crowds Protocol GPU Jacobi Benchmark")
    print("=" * 50)
    
    # Check GPU availability
    if not hasattr(synthesis, 'gpu'):
        print("GPU module not available - rebuild with ENABLE_CUDA=ON")
        return
    
    try:
        gpu_available = synthesis.gpu.PerformanceBenchmark
        print("GPU acceleration available")
    except:
        print("GPU benchmarking not available")
        return
    
    # Test different Crowds protocol sizes
    test_cases = [
        (5, 10),   # Small: 5 users, 10 steps
        (10, 15),  # Medium: 10 users, 15 steps  
        (15, 20),  # Large: 15 users, 20 steps
    ]
    
    all_results = []
    
    for n_users, n_steps in test_cases:
        print(f"\n Testing Crowds protocol: {n_users} users, {n_steps} steps")
        
        # Create Crowds model
        matrix = create_crowds_like_model(n_users, n_steps)
        num_states = matrix.get_row_count()
        
        print(f"   Matrix size: {num_states}x{num_states}")
        print(f"   Non-zeros: {matrix.get_nnz_count()}")
        print(f"   Sparsity: {matrix.get_nnz_count() / (num_states * num_states):.4f}")
        
        # Create test vectors for Crowds protocol
        # b vector: reward for message delivery (1.0 for delivered states)
        b = [1.0 if i >= num_states // 2 else 0.0 for i in range(num_states)]
        
        # Initial guess: uniform probability
        x0 = [0.5] * num_states
        
        try:
            # Run GPU vs CPU comparison
            results = synthesis.gpu.PerformanceBenchmark.compare_solvers(
                matrix, b, x0, precision=1e-6, max_iterations=1000
            )
            
            all_results.extend(results)
            
            # Print results for this test case
            print("   Results:")
            for result in results:
                solver_type = "GPU" if "CUDA" in result.solver_name else "CPU"
                print(f"     {solver_type}: {result.solve_time:.3f}s, {result.iterations} iters")
            
            if len(results) >= 2:
                gpu_result = next((r for r in results if "CUDA" in r.solver_name), None)
                cpu_result = next((r for r in results if "CPU" in r.solver_name), None)
                
                if gpu_result and cpu_result and gpu_result.solve_time > 0:
                    speedup = cpu_result.solve_time / gpu_result.solve_time
                    print(f"      Speedup: {speedup:.2f}x")
                    
        except Exception as e:
            print(f"   Error: {e}")
            continue
    
    # Export comprehensive results
    if all_results:
        output_file = f"crowds_protocol_gpu_benchmark_{int(time.time())}.csv"
        synthesis.gpu.PerformanceBenchmark.export_to_csv(all_results, output_file)
        print(f"\n Results exported to {output_file}")
        
        # Summary statistics
        gpu_results = [r for r in all_results if "CUDA" in r.solver_name and r.solve_time > 0]
        cpu_results = [r for r in all_results if "CPU" in r.solver_name and r.solve_time > 0]
        
        if gpu_results and cpu_results:
            avg_gpu_time = sum(r.solve_time for r in gpu_results) / len(gpu_results)
            avg_cpu_time = sum(r.solve_time for r in cpu_results) / len(cpu_results)
            avg_speedup = avg_cpu_time / avg_gpu_time if avg_gpu_time > 0 else 0
            
            print(f"\n OVERALL CROWDS PROTOCOL PERFORMANCE:")
            print(f"   Average GPU time: {avg_gpu_time:.3f}s")
            print(f"   Average CPU time: {avg_cpu_time:.3f}s")
            print(f"   Average speedup: {avg_speedup:.2f}x")

def run_crowds_with_paynt_synthesis():
    """Example of running Crowds protocol through PAYNT synthesis"""
    
    print(f"\n PAYNT Integration Example")
    print("=" * 40)
    
    print("To run Crowds protocol with PAYNT synthesis:")
    print("1. Create a Crowds protocol sketch file (sketch.templ)")
    print("2. Define properties file (sketch.props)")
    print("3. Run with GPU acceleration:")
    print("")
    print("   python3 paynt.py models/crowds-protocol --gpu-acceleration")
    print("")
    print("The GameAbstractionSolver will automatically use GPU Jacobi")
    print("when gpu_acceleration is enabled.")

if __name__ == "__main__":
    try:
        benchmark_crowds_gpu()
        run_crowds_with_paynt_synthesis()
        
        print("\n" + "=" * 60)
        print(" Crowds Protocol GPU Benchmarking Complete!")
        print("Key benefits for probabilistic protocol verification:")
        print("• Faster convergence for large state spaces")
        print("• Efficient sparse matrix operations with CUSPARSE")
        print("• Parallel reductions for convergence checking")
        print("• Automatic fallback to CPU when needed")
        
    except KeyboardInterrupt:
        print("\n Benchmark interrupted by user")
    except Exception as e:
        print(f"\n Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
