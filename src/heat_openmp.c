// 2D heat diffusion (Jacobi iteration), OpenMP version.
// The two serial loops are each split across threads: the sweep uses
// #pragma omp parallel for, the max-change pass uses reduction(max:...).
// Everything else matches the serial code, so the result is the same.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#define NX 1000
#define NY 1000
#define MAX_ITER 10000
#define TOLERANCE 1e-6

// Allocate NX rows of NY doubles; one malloc per row.
static double **grid_alloc(void) {
    double **g = (double **)malloc(NX * sizeof(double *));
    for (int r = 0; r < NX; r++)
        g[r] = (double *)malloc(NY * sizeof(double));
    return g;
}

static void grid_free(double **g) {
    for (int r = 0; r < NX; r++) free(g[r]);
    free(g);
}

// Hot border on all four edges, cold interior, heat source at the centre.
static void init_grid(double **g, double **ng) {
    for (int i = 0; i < NX; i++) {
        for (int j = 0; j < NY; j++) {
            if (i == 0 || i == NX - 1 || j == 0 || j == NY - 1) {
                g[i][j]  = 100.0;
                ng[i][j] = 100.0;
            } else {
                g[i][j]  = 0.0;
                ng[i][j] = 0.0;
            }
        }
    }
    g[NX / 2][NY / 2]  = 200.0;
    ng[NX / 2][NY / 2] = 200.0;
}

// One Jacobi update, rows split across threads.
static void jacobi_sweep(double **dst, double **src) {
    #pragma omp parallel for
    for (int i = 1; i < NX - 1; i++)
        for (int j = 1; j < NY - 1; j++)
            dst[i][j] = (src[i - 1][j] + src[i + 1][j] +
                         src[i][j - 1] + src[i][j + 1]) / 4.0;
}

// Largest change this iteration; reduction(max) merges the per-thread maxima.
static double max_change(double **dst, double **src) {
    double max_diff = 0.0;
    #pragma omp parallel for reduction(max:max_diff)
    for (int i = 1; i < NX - 1; i++)
        for (int j = 1; j < NY - 1; j++) {
            double diff = fabs(dst[i][j] - src[i][j]);
            if (diff > max_diff) max_diff = diff;
        }
    return max_diff;
}

int main(void) {
    double **grid     = grid_alloc();
    double **new_grid = grid_alloc();
    init_grid(grid, new_grid);

    // Time the iteration loop with wall-clock time, not CPU time.
    // omp_get_wtime() returns wall-clock time in seconds.
    // Ref: Chapman, Jost & van der Pas, "Using OpenMP", MIT Press, 2007.
    double start = omp_get_wtime();

    int iter = 0;
    double max_diff = 0.0;
    for (iter = 0; iter < MAX_ITER; iter++) {
        jacobi_sweep(new_grid, grid);
        max_diff = max_change(new_grid, grid);

        double **temp = grid; grid = new_grid; new_grid = temp;
        if (max_diff < TOLERANCE) break;
    }

    double time_taken = omp_get_wtime() - start;

    printf("Converged after %d iterations\n", iter + 1);
    printf("Final maximum change: %e\n", max_diff);
    printf("Execution time: %.4f seconds\n", time_taken);

    grid_free(grid);
    grid_free(new_grid);

    return 0;
}
