# Makefile for the 2D Heat Diffusion challenge.

CC           = mpicc
OMPCC        = gcc
CFLAGS       = -O2 -Wall
OPENMP_FLAGS = -fopenmp
LIBM         = -lm

all: heat_mpi heat_mpi_optimized heat_openmp

# Part 1 - MPI parallel version
heat_mpi: src/heat_mpi.c
	$(CC) $(CFLAGS) -o heat_mpi src/heat_mpi.c $(LIBM)

# Part 2 - optimized MPI version
optimized: heat_mpi_optimized
heat_mpi_optimized: src/heat_mpi_optimized.c
	$(CC) $(CFLAGS) -o heat_mpi_optimized src/heat_mpi_optimized.c $(LIBM)

# Part 3 - OpenMP parallel version
openmp: heat_openmp
heat_openmp: src/heat_openmp.c
	$(OMPCC) $(OPENMP_FLAGS) $(CFLAGS) -o heat_openmp src/heat_openmp.c $(LIBM)

# Run targets. Override N (processes) on the command line, e.g. make run-mpi N=4.
# For OpenMP, set the thread count with OMP_NUM_THREADS, e.g.
#   OMP_NUM_THREADS=4 make run-openmp
N ?= 4
run-mpi: heat_mpi
	mpirun -np $(N) ./heat_mpi
run-opt: heat_mpi_optimized
	mpirun -np $(N) ./heat_mpi_optimized
run-openmp: heat_openmp
	./heat_openmp

clean:
	rm -f heat_mpi heat_mpi_optimized heat_openmp

.PHONY: all optimized openmp run-mpi run-opt run-openmp clean
