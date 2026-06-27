// 2D Heat Diffusion Simulation using Jacobi Iteration (OpenMP Parallel Version)
//
// Shared-memory parallel version of the serial program. It keeps the serial
// two-pass structure (one pass to compute the new temperatures, a second pass to
// measure the largest change for the convergence test) and parallelizes each pass
// with OpenMP work-sharing directives from Module 9:
//   - the Jacobi sweep with  #pragma omp parallel for  over the row index, and
//   - the maximum-change pass with  #pragma omp parallel for reduction(max:...).
// All other behaviour (initial/boundary conditions, iteration count, pointer swap,
// convergence test and printed output) is identical to the serial program, so the
// result matches the serial baseline bit-for-bit at any thread count.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#define NX 1000      // Grid dimension in X direction
#define NY 1000      // Grid dimension in Y direction
#define MAX_ITER 10000
#define TOLERANCE 1e-6

// Initialize the grid with boundary conditions (identical to the serial code).
void initialize(double **grid, double **new_grid) {
    for (int i = 0; i < NX; i++) {
        for (int j = 0; j < NY; j++) {
            if (i == 0 || i == NX-1 || j == 0 || j == NY-1) {
                grid[i][j] = 100.0;        // Hot boundary
                new_grid[i][j] = 100.0;
            } else {
                grid[i][j] = 0.0;          // Interior starts cold
                new_grid[i][j] = 0.0;
            }
        }
    }
    grid[NX/2][NY/2] = 200.0;              // Heat source
    new_grid[NX/2][NY/2] = 200.0;
}

// Allocate 2D grid (identical to the serial code).
double **allocate_grid() {
    double **grid = (double **)malloc(NX * sizeof(double *));
    for (int i = 0; i < NX; i++) {
        grid[i] = (double *)malloc(NY * sizeof(double));
    }
    return grid;
}

// Free 2D grid (identical to the serial code).
void free_grid(double **grid) {
    for (int i = 0; i < NX; i++) free(grid[i]);
    free(grid);
}

int main() {
    double **grid = allocate_grid();
    double **new_grid = allocate_grid();

    initialize(grid, new_grid);

    // Time the iteration loop with wall-clock time, not CPU time.
    double start = omp_get_wtime();

    int iter = 0;
    double max_diff = 0.0;

    for (iter = 0; iter < MAX_ITER; iter++) {

        // ---- Jacobi sweep (parallel over rows) -----------------------------
        // The row loop is split across threads. The inner loop variable j is
        // declared inside the loop so each thread has its own private copy; the
        // grids are shared. Each new_grid[i][j] is written by exactly one thread
        // (the one that owns row i), so there is no race condition. The
        // four-neighbour average is identical to the serial code, so the result
        // matches bit-for-bit.
        #pragma omp parallel for
        for (int i = 1; i < NX-1; i++) {
            for (int j = 1; j < NY-1; j++) {
                new_grid[i][j] = (grid[i-1][j] +
                                  grid[i+1][j] +
                                  grid[i][j-1] +
                                  grid[i][j+1]) / 4.0;
            }
        }

        // ---- Maximum-change pass (parallel reduction) ----------------------
        // Each thread finds the largest change over its share of rows; the
        // reduction(max:max_diff) clause combines those per-thread maxima into one
        // final maximum safely (no race on max_diff). "max" is a slide-listed
        // OpenMP reduction operator. Because max is order-independent, the result
        // equals the serial value exactly.
        max_diff = 0.0;
        #pragma omp parallel for reduction(max:max_diff)
        for (int i = 1; i < NX-1; i++) {
            for (int j = 1; j < NY-1; j++) {
                double diff = fabs(new_grid[i][j] - grid[i][j]);
                if (diff > max_diff) max_diff = diff;
            }
        }

        // Swap grids (pointer swap, like the serial code).
        double **temp = grid;
        grid = new_grid;
        new_grid = temp;

        if (max_diff < TOLERANCE) break;
    }

    double end = omp_get_wtime();
    double time_taken = end - start;

    printf("Converged after %d iterations\n", iter + 1);
    printf("Final maximum change: %e\n", max_diff);
    printf("Execution time: %.4f seconds\n", time_taken);

    free_grid(grid);
    free_grid(new_grid);

    return 0;
}
