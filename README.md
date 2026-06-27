# 2D Heat Diffusion

Simulates heat spreading across a 2D plate using Jacobi iteration: each interior
point is repeatedly set to the average of its four neighbours until the values stop
changing (or a maximum number of iterations is reached). The grid is 1000x1000.

This repository contains parallel versions of the simulation written with MPI and
with OpenMP.

## Source files

- `src/heat_mpi.c` - MPI version. The rows are split into contiguous blocks, one
  block per process, with ghost rows exchanged between neighbours each step.
- `src/heat_mpi_optimized.c` - optimized MPI version. Same idea, but the
  convergence check is folded into the sweep and the ghost-row exchange uses
  non-blocking communication that overlaps with computation.
- `src/heat_openmp.c` - OpenMP version. The row loops are shared across threads.

## Building

Build everything:

```
make all
```

Or build them one at a time:

```
make heat_mpi
make optimized      # heat_mpi_optimized
make openmp         # heat_openmp
make clean          # remove the binaries
```

## Running

MPI versions (set N to the number of processes):

```
mpirun -np 4 ./heat_mpi
mpirun -np 4 ./heat_mpi_optimized
```

If N is larger than the number of cores on the machine, add `--oversubscribe`:

```
mpirun -np 8 --oversubscribe ./heat_mpi
```

OpenMP version (set the thread count with `OMP_NUM_THREADS`):

```
OMP_NUM_THREADS=4 ./heat_openmp
```

Each program prints the number of iterations, the final maximum change, and the
execution time.

## Testing

All three versions were tested at 1, 2, 4 and 8 processes/threads and give the same
iteration count and final result as the serial program.
