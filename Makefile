# Makefile for the 2D Heat Diffusion challenge.
# (Further targets for the optimized MPI and OpenMP versions are added later.)

CC      = mpicc
CFLAGS  = -O2 -Wall
LIBM    = -lm

all: heat_mpi

# Part 1 - MPI parallel version
heat_mpi: src/heat_mpi.c
	$(CC) $(CFLAGS) -o heat_mpi src/heat_mpi.c $(LIBM)

# Part 2 - optimized MPI version
optimized: heat_mpi_optimized
heat_mpi_optimized: src/heat_mpi_optimized.c
	$(CC) $(CFLAGS) -o heat_mpi_optimized src/heat_mpi_optimized.c $(LIBM)

# Run the MPI versions (override N on the command line, e.g. make run-mpi N=4)
N ?= 4
run-mpi: heat_mpi
	mpirun -np $(N) ./heat_mpi
run-opt: heat_mpi_optimized
	mpirun -np $(N) ./heat_mpi_optimized

clean:
	rm -f heat_mpi heat_mpi_optimized

.PHONY: all optimized run-mpi run-opt clean
