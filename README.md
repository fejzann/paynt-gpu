# PAYNT with GPU-Accelerated Jacobi Solver

This is a modified version of PAYNT that includes **GPU-accelerated Jacobi method** for faster probabilistic model checking. 

**For the complete original PAYNT documentation**, please visit the [original repository](https://github.com/randriu/synthesis).

## GPU Acceleration Overview

This implementation adds CUDA-based GPU parallelization to the Jacobi iterative solver used in PAYNT's probabilistic model checking. The key improvements include:

### Implementation Details

**GPU Parallelization Strategy:**
- **CUSPARSE SpMV**: High-performance sparse matrix-vector multiplication using NVIDIA's optimized library
- **Thrust Reductions**: Efficient parallel convergence checking with Thrust's transform_reduce primitives
- **CSR Matrix Format**: Efficient sparse matrix storage with `rowPtr`, `colIdx`, and `values` arrays  
- **Diagonal Precomputation**: Stores `D_i = 1/A_ii` for efficient scaling
- **Memory Management**: Automatic GPU memory handling with Thrust device vectors

**Execution Flow:**
1. **Step 1**: CUSPARSE SpMV - Compute `A * x_old` using optimized sparse matrix-vector multiplication
2. **Step 2**: Thrust Transform - Apply Jacobi update: `x_new[i] = (b[i] - temp[i]) * diagonal[i]`
3. **Step 3**: Thrust Reduction - Check convergence with parallel `transform_reduce` for squared differences
4. **Step 4**: Swap device vectors efficiently, repeat until convergence

**Key Features:**
- Automatic fallback to CPU when GPU unavailable
- Performance benchmarking suite comparing GPU vs CPU
- Integration with PAYNT's existing GameAbstractionSolver
- Memory-efficient CSR sparse matrix operations

### Installation with GPU Support

```bash
# Clone this repository
git clone <this-repo-url>
cd paynt

# Install with CUDA support (requires CUDA toolkit)
cd payntbind
mkdir build && cd build
cmake -DENABLE_CUDA=ON ..
make -j$(nproc)
cd ../..

# Install Python dependencies
pip3 install click z3-solver stormpy
cd payntbind && python3 setup.py develop && cd ..
```

### Usage Examples

**Basic GPU-accelerated synthesis:**
```bash
# Enable GPU acceleration in existing PAYNT workflows
python3 paynt.py models/your-model --gpu-acceleration
```

**Direct GPU solver usage:**
```python
import synthesis
from synthesis.gpu import CudaJacobiSolver, PerformanceBenchmark

# Create GPU Jacobi solver
gpu_solver = CudaJacobiSolver(matrix, precision=1e-6)
iterations = gpu_solver.solve(b_vector, x_vector)

# Run performance benchmarks
results = PerformanceBenchmark.compare_solvers(matrix, b_vector, x_initial)
PerformanceBenchmark.print_results(results)
```

**Enable GPU in GameAbstractionSolver:**
```python
solver = GameAbstractionSolver(quotient, num_actions, choice_to_action, formula, maximizing, target_label, precision)
solver.enable_gpu_acceleration(True)  # Enable GPU
solver.solve_sg(choice_mask)
```

### Testing GPU Implementation

Run the included demonstration script:
```bash
python3 examples/gpu_jacobi_demo.py
```

This will:
- Test GPU availability and initialization
- Benchmark GPU vs CPU performance on various matrix sizes
- Generate performance reports and CSV output
- Demonstrate integration with PAYNT's solver infrastructure

### Benchmark Specific Protocols

Test GPU acceleration on specific protocols:
```bash
# Crowds anonymity protocol
python3 examples/run_crowds_gpu.py

# Multiple protocol benchmarks
python3 examples/create_custom_benchmark.py
```

### Performance Benefits

The GPU implementation typically provides **2-10x speedup** over CPU Jacobi, depending on:
- Matrix size and sparsity pattern
- GPU architecture (compute capability 5.0+ recommended)
- Problem structure (larger, sparser matrices benefit more)

---

## Original PAYNT Information

PAYNT (Probabilistic progrAm sYNThesizer) is a tool for the automated synthesis of probabilistic programs. For complete documentation, installation instructions, and examples, please visit the [original repository](https://github.com/randriu/synthesis).

**Original PAYNT publications:**
- [1] PAYNT: A Tool for Inductive Synthesis of Probabilistic Programs by Roman Andriushchenko, Milan Ceska, Sebastian Junges, Joost-Pieter Katoen and Simon Stupinsky
- [2] Inductive Synthesis for Probabilistic Programs Reaches New Horizons by Roman Andriushchenko, Milan Ceska, Sebastian Junges, Joost-Pieter Katoen, TACAS 2021
- [3] Counterexample-Driven Synthesis for Probabilistic Program Sketches by Milan Ceska, Christian Hensel, Sebastian Junges, Joost-Pieter Katoen, FM 2019
- [4] Shepherding Hordes of Markov Chains by Milan Ceska, Nils Jansen, Sebastian Junges, Joost-Pieter Katoen, TACAS 2019
- [5] Inductive Synthesis of Finite-State Controllers for POMDPs by Roman Andriushchenko, Milan Ceska, Sebastian Junges, Joost-Pieter Katoen, UAI 2022
- [6] Search and Explore: Symbiotic Policy Synthesis in POMDPs by Roman Andriushchenko, Alexander Bork, Milan Ceska, Sebastian Junges, Joost-Pieter Katoen, Filip Macak, CAV 2023


For detailed PAYNT documentation including installation, usage, sketching language, and examples, please refer to the [original repository](https://github.com/randriu/synthesis).