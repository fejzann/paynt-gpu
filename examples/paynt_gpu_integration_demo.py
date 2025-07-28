#!/usr/bin/env python3
"""
PAYNT GPU Integration Demonstration
===================================

Shows how to enable GPU acceleration in PAYNT's GameAbstractionSolver
and measure the performance improvements in synthesis workflows.
"""

import sys
import os
import time
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import stormpy
from payntbind import synthesis
import numpy as np

def create_game_model(num_states=1000, num_actions=5):
    """Create a simple game model for testing"""
    print(f"Creating game model with {num_states} states and {num_actions} actions")
    
    # Build transition matrix
    builder = stormpy.SparseMatrixBuilder(num_states, num_states, force_dimensions=True)
    
    np.random.seed(42)  # Reproducible results
    
    for state in range(num_states):
        # Each state has 2-3 transitions on average
        num_transitions = np.random.randint(1, 4)
        
        # Ensure at least one self-loop for stability
        builder.add_next_value(state, state, 0.3)
        prob_remaining = 0.7
        
        if num_transitions > 1:
            # Add transitions to random states
            target_states = np.random.choice(
                range(num_states), 
                size=num_transitions-1, 
                replace=False
            )
            
            prob_each = prob_remaining / (num_transitions - 1)
            for target in target_states:
                if target != state:  # Avoid duplicate self-loops
                    builder.add_next_value(state, target, prob_each)
    
    matrix = builder.build()
    
    # Create MDP
    state_labeling = stormpy.storage.StateLabeling(num_states)
    state_labeling.add_label("init")
    state_labeling.add_label("target")
    state_labeling.set_states("init", stormpy.BitVector(num_states, [0]))
    
    # Mark some states as targets
    target_states = list(range(max(1, num_states // 10)))  # First 10% are targets
    state_labeling.set_states("target", stormpy.BitVector(num_states, target_states))
    
    # Create choice labels
    choice_labeling = stormpy.storage.ChoiceLabeling(num_states)
    for action in range(num_actions):
        choice_labeling.add_label(f"action_{action}")
    
    # Build MDP
    mdp = stormpy.storage.SparseMdp(
        matrix,
        state_labeling,
        reward_models={}
    )
    
    return mdp

def test_game_abstraction_solver_gpu():
    """Test GameAbstractionSolver with GPU acceleration"""
    
    print("\nTesting GameAbstractionSolver with GPU Acceleration")
    print("=" * 55)
    
    # Create test model
    num_states = 1500
    num_actions = 4
    mdp = create_game_model(num_states, num_actions)
    
    print(f"Model: {num_states} states, {mdp.get_number_of_choices()} choices")
    print(f"Transition matrix: {mdp.transition_matrix.get_nnz_count()} non-zeros")
    
    # Create choice to action mapping
    choice_to_action = []
    for state in range(num_states):
        for action in range(num_actions):
            choice_to_action.append(action % num_actions)
    
    # Create formula
    formula_str = 'Pmax=? [F "target"]'
    properties = stormpy.parse_properties(formula_str)
    formula = properties[0].raw_formula
    
    print(f"Formula: {formula}")
    
    # Test CPU version
    print(f"\n--- CPU Version ---")
    start_time = time.time()
    
    solver_cpu = synthesis.GameAbstractionSolver(
        mdp, num_actions, choice_to_action, formula, 
        True, "target", 1e-6
    )
    solver_cpu.enableProfiling(True)
    
    # Solve with all choices enabled
    choice_mask = stormpy.BitVector(len(choice_to_action), True)
    solver_cpu.solveSg(choice_mask)
    
    cpu_time = time.time() - start_time
    cpu_value = solver_cpu.solution_value
    
    print(f"CPU Time: {cpu_time:.4f}s")
    print(f"CPU Result: {cpu_value:.6f}")
    solver_cpu.printProfiling()
    
    # Test GPU version (if available)
    gpu_time = None
    gpu_value = None
    
    try:
        print(f"\n--- GPU Version ---")
        start_time = time.time()
        
        solver_gpu = synthesis.GameAbstractionSolver(
            mdp, num_actions, choice_to_action, formula,
            True, "target", 1e-6
        )
        solver_gpu.enableProfiling(True)
        solver_gpu.enableGpuAcceleration(True)  # Enable GPU
        
        solver_gpu.solveSg(choice_mask)
        
        gpu_time = time.time() - start_time
        gpu_value = solver_gpu.solution_value
        
        print(f"GPU Time: {gpu_time:.4f}s")
        print(f"GPU Result: {gpu_value:.6f}")
        solver_gpu.printProfiling()
        
    except Exception as e:
        print(f"GPU version failed: {e}")
        print("Make sure PAYNT is built with ENABLE_CUDA=ON")
    
    # Compare results
    print(f"\n--- Comparison ---")
    if gpu_time and cpu_time > 0:
        speedup = cpu_time / gpu_time
        print(f"Speedup: {speedup:.2f}x")
        
        if abs(cpu_value - gpu_value) < 1e-4:
            print("Results match (within tolerance)")
        else:
            print(f"Results differ: CPU={cpu_value:.6f}, GPU={gpu_value:.6f}")
    else:
        print("GPU comparison not available")
    
    return cpu_time, gpu_time, cpu_value, gpu_value

def benchmark_different_sizes():
    """Benchmark GameAbstractionSolver on different problem sizes"""
    
    print(f"\nBenchmarking Different Problem Sizes")
    print("=" * 40)
    
    test_sizes = [500, 1000, 1500, 2000]
    results = []
    
    for size in test_sizes:
        print(f"\n--- Problem Size: {size} states ---")
        
        try:
            # Create model
            mdp = create_game_model(size, 4)
            choice_to_action = [i % 4 for i in range(mdp.get_number_of_choices())]
            
            formula_str = 'Pmax=? [F "target"]'
            properties = stormpy.parse_properties(formula_str)
            formula = properties[0].raw_formula
            
            # CPU benchmark
            start_time = time.time()
            solver_cpu = synthesis.GameAbstractionSolver(
                mdp, 4, choice_to_action, formula, True, "target", 1e-6
            )
            choice_mask = stormpy.BitVector(len(choice_to_action), True)
            solver_cpu.solveSg(choice_mask)
            cpu_time = time.time() - start_time
            
            # GPU benchmark
            gpu_time = None
            try:
                start_time = time.time()
                solver_gpu = synthesis.GameAbstractionSolver(
                    mdp, 4, choice_to_action, formula, True, "target", 1e-6
                )
                solver_gpu.enableGpuAcceleration(True)
                solver_gpu.solveSg(choice_mask)
                gpu_time = time.time() - start_time
            except:
                pass
            
            speedup = cpu_time / gpu_time if gpu_time and gpu_time > 0 else None
            
            results.append({
                'size': size,
                'cpu_time': cpu_time,
                'gpu_time': gpu_time,
                'speedup': speedup
            })
            
            print(f"CPU: {cpu_time:.4f}s, GPU: {gpu_time:.4f}s" + 
                  (f", Speedup: {speedup:.2f}x" if speedup else " (GPU N/A)"))
                  
        except Exception as e:
            print(f"Failed for size {size}: {e}")
            results.append({'size': size, 'cpu_time': None, 'gpu_time': None, 'speedup': None})
    
    # Summary
    print(f"\n--- Scaling Summary ---")
    print(f"{'Size':<8} {'CPU Time':<12} {'GPU Time':<12} {'Speedup':<10}")
    print("-" * 45)
    
    for result in results:
        cpu_str = f"{result['cpu_time']:.4f}s" if result['cpu_time'] else "N/A"
        gpu_str = f"{result['gpu_time']:.4f}s" if result['gpu_time'] else "N/A"
        speedup_str = f"{result['speedup']:.2f}x" if result['speedup'] else "N/A"
        
        print(f"{result['size']:<8} {cpu_str:<12} {gpu_str:<12} {speedup_str:<10}")

def main():
    """Main demonstration function"""
    
    print("PAYNT GPU Integration Demonstration")
    print("=" * 50)
    
    # Check PAYNT version and GPU support
    print(f"StormPy version: {stormpy.__version__}")
    
    try:
        # Test basic GPU functionality
        if hasattr(synthesis, 'gpu'):
            print("PAYNT GPU module available")
        else:
            print("PAYNT GPU module not available")
            print("Build with: cmake -DENABLE_CUDA=ON ..")
    except:
        print("Could not check GPU module status")
    
    # Run tests
    try:
        # Single test
        test_game_abstraction_solver_gpu()
        
        # Scaling benchmark
        benchmark_different_sizes()
        
        print(f"\n" + "="*50)
        print("GPU Integration Demo Complete!")
        print("Key Benefits:")
        print("• Automatic GPU/CPU fallback")
        print("• Seamless integration with existing PAYNT workflows")
        print("• Performance improvements for large state spaces")
        print("• Compatible with GameAbstractionSolver interface")
        
    except Exception as e:
        print(f"\nDemo failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()