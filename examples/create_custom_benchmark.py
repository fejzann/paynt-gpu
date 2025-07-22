#!/usr/bin/env python3
"""
Create custom benchmarks for GPU Jacobi testing
=============================================

Examples of creating various protocol benchmarks for testing GPU acceleration.
"""

import stormpy
from payntbind import synthesis
import numpy as np

def create_crowds_protocol_dtmc(n_users=8, n_rounds=15, pf=0.7):
    """
    Create Crowds anonymity protocol DTMC
    
    Parameters:
    - n_users: Number of participants
    - n_rounds: Maximum forwarding rounds  
    - pf: Forwarding probability
    """
    # State: (current_user, rounds_left, observed_initiator)
    num_states = n_users * (n_rounds + 1) * 2
    
    builder = stormpy.SparseMatrixBuilder(num_states, num_states, force_dimensions=True)
    
    for state in range(num_states):
        user = state % n_users
        rounds = (state // n_users) % (n_rounds + 1)
        observed = state >= (num_states // 2)
        
        if rounds == 0 or observed:
            # Terminal states
            builder.add_next_value(state, state, 1.0)
        else:
            # Forward to other users with probability pf
            for next_user in range(n_users):
                if next_user != user:
                    next_state = next_user + (rounds - 1) * n_users
                    if observed:
                        next_state += num_states // 2
                    builder.add_next_value(state, next_state, pf / (n_users - 1))
            
            # Deliver (and potentially observe initiator) with probability (1-pf)
            terminal_state = user + 0 * n_users + (num_states // 2 if np.random.random() > 0.5 else 0)
            builder.add_next_value(state, terminal_state, 1 - pf)
    
    return builder.build()

def create_dining_philosophers_dtmc(n_philosophers=5):
    """
    Create Dining Philosophers protocol DTMC
    
    State space represents fork availability and philosopher states
    """
    # Simplified state space: each philosopher can be thinking, hungry, or eating
    # Each fork can be available or taken
    num_states = (3 ** n_philosophers) * (2 ** n_philosophers)  # Simplified
    num_states = min(num_states, 10000)  # Cap for feasibility
    
    builder = stormpy.SparseMatrixBuilder(num_states, num_states, force_dimensions=True)
    
    # Create transitions based on philosopher protocol
    for state in range(num_states):
        # Simplified random transitions for demo
        num_transitions = min(5, num_states // 100)
        prob = 1.0 / num_transitions
        
        for i in range(num_transitions):
            next_state = (state + i + 1) % num_states
            builder.add_next_value(state, next_state, prob)
    
    return builder.build()

def create_leader_election_dtmc(n_processes=6, ring_topology=True):
    """
    Create leader election protocol DTMC
    
    Models probabilistic leader election in distributed systems
    """
    if ring_topology:
        # Ring topology: each process communicates with neighbors
        num_states = n_processes * n_processes * 2  # (leader_elected, current_leader, round)
    else:
        # All-to-all topology
        num_states = 2 ** n_processes * n_processes  # More complex state space
    
    num_states = min(num_states, 5000)  # Keep manageable
    
    builder = stormpy.SparseMatrixBuilder(num_states, num_states, force_dimensions=True)
    
    # Model leader election dynamics
    for state in range(num_states):
        if state < n_processes:
            # Leader already elected - absorbing states
            builder.add_next_value(state, state, 1.0)
        else:
            # Election in progress - probabilistic transitions
            election_prob = 0.3  # Probability of electing leader
            continue_prob = 0.7  # Probability of continuing election
            
            # Elect leader
            leader = state % n_processes
            builder.add_next_value(state, leader, election_prob)
            
            # Continue election
            next_states = min(3, num_states // 50)
            for i in range(next_states):
                next_state = (state + i * 13) % num_states
                if next_state >= n_processes:  # Not absorbing
                    builder.add_next_value(state, next_state, continue_prob / next_states)
    
    return builder.build()

def benchmark_protocol(protocol_name, matrix, description=""):
    """Benchmark a specific protocol with GPU vs CPU"""
    
    print(f"\nBenchmarking {protocol_name}")
    print(f"{description}")
    print(f"Matrix: {matrix.get_row_count()}x{matrix.get_row_count()}")
    print(f"Non-zeros: {matrix.get_nnz_count()}")
    
    # Create test vectors
    n = matrix.get_row_count()
    b = [1.0 if i < n // 10 else 0.0 for i in range(n)]  # Reward first 10% of states
    x0 = [1.0 / n] * n  # Uniform initial distribution
    
    try:
        # Run GPU/CPU comparison
        results = synthesis.gpu.PerformanceBenchmark.compare_solvers(
            matrix, b, x0, precision=1e-6, max_iterations=500
        )
        
        # Display results
        for result in results:
            solver_type = "GPU" if "CUDA" in result.solver_name else "CPU"
            print(f"  {solver_type}: {result.solve_time:.3f}s ({result.iterations} iterations)")
        
        # Calculate speedup
        if len(results) >= 2:
            gpu_time = next((r.solve_time for r in results if "CUDA" in r.solver_name), None)
            cpu_time = next((r.solve_time for r in results if "CPU" in r.solver_name), None)
            
            if gpu_time and cpu_time and gpu_time > 0:
                speedup = cpu_time / gpu_time
                print(f"   GPU Speedup: {speedup:.2f}x")
        
        return results
        
    except Exception as e:
        print(f"   Benchmark error: {e}")
        return []

def main():
    """Run protocol benchmarks"""
    
    print("Protocol Benchmark Suite for GPU-Accelerated Jacobi")
    print("=" * 60)
    
    if not hasattr(synthesis, 'gpu'):
        print(" GPU support not available - build with ENABLE_CUDA=ON")
        return
    
    all_results = []
    
    # 1. Crowds Protocol
    print("\n CROWDS ANONYMITY PROTOCOL")
    crowds_matrix = create_crowds_protocol_dtmc(n_users=6, n_rounds=12, pf=0.75)
    results = benchmark_protocol(
        "Crowds Protocol", 
        crowds_matrix,
        "Anonymous communication with probabilistic forwarding"
    )
    all_results.extend(results)
    
    # 2. Dining Philosophers  
    print("\n  DINING PHILOSOPHERS PROTOCOL")
    philosophers_matrix = create_dining_philosophers_dtmc(n_philosophers=5)
    results = benchmark_protocol(
        "Dining Philosophers",
        philosophers_matrix, 
        "Deadlock-free resource allocation protocol"
    )
    all_results.extend(results)
    
    # 3. Leader Election
    print("\n LEADER ELECTION PROTOCOL") 
    leader_matrix = create_leader_election_dtmc(n_processes=7, ring_topology=True)
    results = benchmark_protocol(
        "Leader Election",
        leader_matrix,
        "Probabilistic distributed leader election"
    )
    all_results.extend(results)
    
    # Summary
    if all_results:
        print(f"\n PROTOCOL BENCHMARK SUMMARY")
        print("=" * 40)
        
        gpu_results = [r for r in all_results if "CUDA" in r.solver_name and r.solve_time > 0]
        cpu_results = [r for r in all_results if "CPU" in r.solver_name and r.solve_time > 0]
        
        if gpu_results and cpu_results:
            avg_gpu_time = sum(r.solve_time for r in gpu_results) / len(gpu_results)
            avg_cpu_time = sum(r.solve_time for r in cpu_results) / len(cpu_results)
            
            print(f"Average GPU time: {avg_gpu_time:.3f}s")
            print(f"Average CPU time: {avg_cpu_time:.3f}s")
            print(f"Average speedup: {avg_cpu_time/avg_gpu_time:.2f}x")
            
            # Export results
            synthesis.gpu.PerformanceBenchmark.export_to_csv(all_results, "protocol_benchmarks.csv")
            print(f" Results saved to protocol_benchmarks.csv")

if __name__ == "__main__":
    main()
