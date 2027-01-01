# Metal linear solvers on macOS

This page and the Metal solvers belong to VelaCFD-metal, an unofficial modified version. They are not part of the
original VelaCFD.

Experimental. On Apple Silicon Macs, the linear systems for pressure and velocity can be solved on the GPU with Metal.
Everything else (discretisation, matrix assembly, boundary conditions, output) runs on the CPU backend. This page covers
what is supported, how to build and select the solvers, and what was measured.

## Supported cases

- macOS 15 or newer on Apple Silicon, in a double-precision CPU build without CUDA or MPI. Only macOS 27 on an M5 Pro
  was tested.
- Fixed, single-region meshes. Hexahedral, skewed, snappyHexMesh and tetrahedral meshes were tested.
- The scalar pressure `p` and the velocity `U` solved component by component. Other fields, such as `p_rgh`, `k` or
  `epsilon`, keep their usual CPU solvers.

Coupled patches (`cyclic`, `cyclicAMI`, processor), overset meshes, coupled velocity solves and `minIter` are not
supported. The run then stops with an error. There is no automatic fallback to the CPU: change the entry in
`fvSolution` instead.

A solve that reaches `maxIter` returns unconverged and the run continues, as with the CPU solvers. So does one that
stagnates below the rounding error of the double-precision residual: on fine meshes a tolerance such as 1e-9 can be out
of reach, for the CPU solvers as well. Otherwise the run stops when the single-precision corrections no longer lower the
residual: a breakdown of the Krylov method, two corrections in a row that reach their own target and lower the residual
by less than 10%, or 16 corrections that reach it.
One correction runs at most 5000 iterations before the residual is recomputed in double precision, and `MetalPBiCG`
restarts every 48.

Turbulent flow has been tried in two short runs (k-epsilon, and LES with WALE on hexahedra) and in one of 4000 steps
(WALE on tetrahedra, stable). Over 200 steps of the last one, the fields agreed with OpenFOAM's (see
[Performance](#performance)); the other two were not compared. Moving meshes have not been tried.

## Building

Install Apple's Command Line Tools, CMake 3.24 or newer, and `libomp` (`brew install libomp`). Without `libomp` the CPU
part runs on one thread.

```bash
cmake -S . -B build-metal -DCMAKE_BUILD_TYPE=Release -DVELA_ENABLE_CUDA=OFF -DVELA_ENABLE_MPI=OFF \
  -DVELA_ENABLE_METAL_LINALG=ON -DOpenMP_ROOT="$(brew --prefix libomp)"
cmake --build build-metal -j --target vela_cli test_linear_solvers test_incompressible test_metal_pcg test_metal_cavity
OMP_NUM_THREADS=1 ctest --test-dir build-metal --output-on-failure \
  -R '^test_(linear_solvers|incompressible|metal_pcg|metal_cavity|metal_channel)$'
```

The shaders are compiled when the first Metal solve starts, so Xcode is not needed.

A few test data files of the full suite differ only in letter case. On a case-insensitive volume, the macOS default,
they overwrite each other: Git shows four files as modified, and the tests that read them can fail.

## Selecting the solvers

Set them in `system/fvSolution`. This is the recommended choice:

```
solvers
{
    p
    {
        solver          MetalPCG;
        preconditioner  GAMG;
        nVcycles        1;
        tolerance       1e-8;
        relTol          0.01;
        maxIter         20000;
    }
    pFinal { $p; relTol 0; }

    U
    {
        solver          MetalPBiCGStab;
        preconditioner  diagonal;
        tolerance       1e-8;
        relTol          0.1;
        maxIter         20000;
    }
    UFinal { $U; relTol 0; }
}
```

```bash
OMP_NUM_THREADS=5 build-metal/vela -case path/to/case
```

Use one thread for meshes of up to about ten thousand cells: on 12,225 cells, 15 threads took three times as long as
one. For larger ones, start with the number of cores in the fastest class, `sysctl -n hw.perflevel0.physicalcpu`: 5 on
the M5 Pro. Near a million cells use more: 12 of its 15 cores were the fastest or level with 15. The thread count
changes the order of the sums, and so the iteration counts slightly.

| Solver | Field | `preconditioner` |
|---|---|---|
| `MetalPCG` | `p` | `GAMG` (recommended), `DIC`, `diagonal` |
| `MetalPBiCGStab` | `U` | `diagonal` (recommended), `DILU` |
| `MetalPBiCG` | `U` | `diagonal`, `DILU` |
| `MetalSmoothSolver` | `U` | none; `smoother` is `GaussSeidel` or `symGaussSeidel`, `nSweeps` is 1 |

For `U`, DILU needs about half the iterations of the diagonal, but each one costs more because its sweeps run one cell
colour after the other. The diagonal was as fast or faster on every case below, most of all on snappyHexMesh meshes. Try
DILU if the diagonal needs many times more iterations, as with large time steps.

`metalCoarseScale` (default 1.5, greater than 0 and at most 2) in the `p` entry scales the coarse-grid corrections of
the GAMG preconditioner. In single runs during development, values from 1.35 to 1.65 gave times within about 7% of each
other on the meshes below. The sweep and smoother entries of GAMG do not apply to the Metal cycle.

On tetrahedral meshes, first renumber the cells of a copy of the case with `vela renumberMesh -overwrite`, which
rewrites the mesh and the initial fields. Then add these entries to `p`:

```
agglomerationOrder  scattered;   // default cellNumber
metalCoarseScale    1.9;
```

On 1.1 million renumbered tetrahedra (LES, 20 PIMPLE steps with 2 correctors and 2 non-orthogonal correctors), they
halved the pressure iterations, from 1984 to 986, and cut the time of the steps from 7.9 s to 5.8 s. Those steps start
from rest. Once the flow has developed, the systems are easier and the entries save less: 8% over 1000 steps there. On
hexahedral and snappyHexMesh meshes keep the defaults: these entries made them slower.

The GPU time is mostly that of reading the matrix. Where all neighbours of a cell are within 32767 cell numbers, the
solvers store them in half the space, which cut the GPU time of the pressure solver by 12-14%. Tetrahedral and
snappyHexMesh meshes near a million cells usually need `renumberMesh` for this. With both, 20 PIMPLE steps on the
tetrahedra above took 5.5 s, and 30 SIMPLEC iterations on 0.9 million snappyHexMesh cells 3.3 s instead of 3.5 s. Do not
renumber structured blockMesh cases: on one of them the pressure solver then needed 19% more iterations.

While the pressure matrix stays the same, as between the correctors of a PIMPLE step, the solver keeps the multigrid
levels on the GPU. This does not change the results.

Set `VELA_METAL_PROFILE=1` to print the iterations, dispatches and times of every solve, in seconds. `reused=1` marks a
solve that kept the multigrid levels of the previous one.

| Entry | Time spent on |
|---|---|
| `gpu_s` | execution on the GPU |
| `encode_s`, `wait_s` | encoding the GPU commands; waiting for the GPU beyond its execution time |
| `matrix_s` | gathering the matrix rows and converting them to single precision |
| `hierarchy_s` | GAMG: updating the coarse matrices, and building the hierarchy in the first solve |
| `cycle_s` | GAMG: converting the coarse levels, eigenvalue bounds and the constant part of the error |
| `residual_s` | double-precision residuals and updates of the solution |
| `solve_s` | the whole solve; the remainder is mostly the shader compilation in the first solve |

`VELA_PROFILE=1` prints the times of the other phases, such as the matrix assembly.

## Accuracy

Metal has no double precision. The solvers therefore use iterative refinement: the GPU solves for a correction in single
precision, and the CPU adds it to the solution and recomputes the residual in double precision. Convergence is decided
on that residual with OpenFOAM's normalisation, so `tolerance` and `relTol` keep their meaning.

With every system solved to 1e-9, the final fields of three cases (110k to 365k cells) differed from the CPU solvers'
by at most 8.3e-9 (U) and 1.4e-8 (p) in relative L2 norm. With looser tolerances, unconverged intermediate fields differ
more, as they do between any two linear solvers.

## Performance

Wall time in seconds, including start-up and output, on one Apple M5 Pro (5 super and 10 performance cores, 16 GPU
cores, 24 GB, macOS 27.3) on 28 December 2026. Runs were made one at a time, with the programs alternating. Metal is the
median of three runs. The references are medians of three to six, from two sessions on the same day. Each column is the
fastest configuration measured. All flows are laminar. The speed-ups made after that day (see `changelog.d/`) are not
included, and some of them also apply to the CPU column.

| Case | Cells | VelaCFD CPU | OpenFOAM MPI | Metal | Time saved over CPU | Against OpenFOAM |
|---|---:|---:|---:|---:|---:|---|
| Backward-facing step (refined pitzDaily), 30 SIMPLEC iterations | 110,025 | 1.30 | 0.66 | 0.80 | 38% | OpenFOAM 1.2x faster |
| | 990,225 | 11.40 | 4.79 | 4.70 | 59% | about equal |
| Cubic cavity skewed by 35 degrees, 20 PIMPLE steps | 262,144 | 3.45 | 2.37 | 1.97 | 43% | Metal 1.2x faster |
| | 1,000,000 | 13.89 | 12.30 | 7.45 | 46% | Metal 1.7x faster |
| Duct with a sphere and a cylinder (snappyHexMesh), 30 SIMPLEC iterations | 365,141 | 3.52 | 1.79 | 2.43 | 31% | OpenFOAM 1.4x faster |
| | 917,764 | 7.32 | 4.73 | 5.41 | 26% | OpenFOAM 1.1x faster |
| 2D cavity solved to 1e-9, 20 PIMPLE steps | 99,856 | 5.25 | - | 1.12 | 79% | not measured |
| | 1,000,000 | 54.35 | 56.3 | 8.93 | 84% | Metal 6.3x faster |

- **Tolerances.** The 2D cavity was solved to 1e-9 with `relTol 0`. The others were solved to 1e-8 with `relTol` 0.01
  (p) and 0.1 (U), and 0 in the final corrector of each PIMPLE step. The programs used the same meshes, schemes,
  tolerances and step counts, but different linear solvers, so their iteration counts differ.
- **VelaCFD CPU** is the faster of 5 and 8 threads, with `GAMG` for p and PBiCGStab for U, preconditioned by
  DILU, or by the diagonal on the snappyHexMesh meshes, where that was faster. On the 2D cavity, GAMG-preconditioned PCG
  was faster and is shown, at 5 threads.
- **OpenFOAM** is v2606 in Docker's Linux virtual machine, which had all 15 cores, on 12 ranks: the fastest of four
  configurations, two with GAMG and two with GAMG-preconditioned PCG for p. On the 2D cavity, nine configurations on 5
  to 12 ranks were tried once and the best ones repeated. A native macOS build was not measured and may be faster. The
  times exclude `decomposePar`.
- **Metal** is the faster of 5 and 8 CPU threads, with the entries recommended above.
- **Spread.** OpenFOAM's iteration counts and times changed from run to run for the same input. The ratio to Metal
  ranged from 0.9 to 1.6 on the large backward-facing step, from 1.4 to 2.0 on the large skewed cavity and from 4.3 to
  7.9 on the 2D cavity. GAMG-preconditioned PCG did not converge in OpenFOAM on the 2D cavity.

Metal gains most when the pressure solve dominates: closed domains and tight tolerances. The GPU was busy for 60% of
the run on the large 2D cavity, but only for 20% to 39% on the six other meshes. The rest is CPU work such as
discretisation, matrix assembly, multigrid setup and double-precision residuals, which more GPU speed cannot shorten.
Expect no gain on small meshes: in an earlier version, a 4,096-cell cavity ran faster on the CPU.

On the 1.1 million tetrahedra above, with a developed flow and steps of 3.5 microseconds, Metal was 1.2x faster than
OpenFOAM over 100 steps (1 January 2027, time of the steps without start-up and output, medians of three runs):

| Steps | VelaCFD CPU, 12 threads | OpenFOAM MPI, 12 ranks | OpenFOAM MPI, 14 ranks | Metal, 12 threads |
|---:|---:|---:|---:|---:|
| 20 | 8.3 | 5.3 | 4.9 | 4.5 |
| 100 | - | 26.3 | 25.7 | 21.3 |

The tolerances are those of the other PIMPLE cases, and OpenFOAM ran the fastest of five solver settings. After 200
steps the fields differed from OpenFOAM's by 2.1e-7 (U), 6.5e-7 (p) and 1.3e-6 (the eddy viscosity `nut`) in relative L2
norm.

With every system solved to 1e-9, the final Metal fields agreed with OpenFOAM's to 1.3e-8 (U) and 8.7e-8 (p) in relative
L2 norm on the 110k, 262k and 365k-cell cases.

### Repeating the measurements

These are short runs on one machine. Measure your own case before relying on them. `OPENFOAM_IMAGE` is a Docker image
with OpenFOAM under `/usr/lib/openfoam` and `python3`.

```bash
cd build-metal
python3 -B ../tests/solvers/metal_mesh_suite.py make CASES_DIR OPENFOAM_IMAGE
python3 -B ../tests/solvers/metal_mesh_suite.py run CASES_DIR RUN_DIR 3 step1m,skew1m,snappy1m \
  gamg:8 gamg:8:U.preconditioner=diagonal metal:8
python3 -B ../tests/solvers/openfoam_mpi.py CASES_DIR OPENFOAM_IMAGE 3 step1m,skew1m,snappy1m \
  gamg:12 mix:12 pcg:12 sym:12
python3 -B ../tests/solvers/metal_cpu_threads.py CAVITY_DIR 1000 20 3 cpu:5 gamg:5 metal:5 metal:8
SUITE_TIGHT=1 python3 -B ../tests/solvers/openfoam_mpi.py CAVITY_DIR OPENFOAM_IMAGE 3 template symmix:12 mix:8
```

## Related work

[openfoam-metal-solver](https://github.com/andrewcoyle1/openfoam-metal-solver) is a plugin that adds a Metal PCG solver
and a coloured Gauss-Seidel GAMG smoother to OpenFOAM 11. It is independent of this project.

## Implementation

| File | Contents |
|---|---|
| `src/linalg/metal_solver.mm` | Iterative refinement, Krylov loops, PCG kernels |
| `src/linalg/metal_velocity.inc` | BiCGStab, BiCG and Gauss-Seidel kernels |
| `src/linalg/metal_preconditioners.inc` | DIC/DILU and multigrid kernels |
| `src/linalg/metal_cycle.hpp` | Multigrid setup and V-cycle |

The GAMG preconditioner reuses the CPU hierarchy. It keeps every other level, about 4x coarsening, and smooths with two
steps of an optimal fourth-kind Chebyshev polynomial (Lottes, 2022) before and after each coarse correction. Unlike
Gauss-Seidel this needs no cell colouring, so each step is one dispatch on any mesh. Before each correction, the
constant part of the error is removed in double precision, because it converges slowly in closed domains.
