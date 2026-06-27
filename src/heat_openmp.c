// 2D heat diffusion (Jacobi iteration), OpenMP version.
// The two row loops (the sweep and the max-change pass) are shared across
// threads. The result is the same as the serial program.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#define NX 1000
#define NY 1000
#define MAX_ITER 10000
#define TOLERANCE 1e-6

static double **grid_alloc(void) {
    double **g = (double **)malloc(NX * sizeof(double *));
    for (int i = 0; i < NX; i++)
        g[i] = (double *)malloc(NY * sizeof(double));
    return g;
}

static void grid_free(double **g) {
    for (int i = 0; i < NX; i++) free(g[i]);
    free(g);
}

// Boundary and initial conditions, identical to the serial code.
static void init_grid(double **grid, double **new_grid) {
    for (int i = 0; i < NX; i++)
        for (int j = 0; j < NY; j++) {
            if (i == 0 || i == NX - 1 || j == 0 || j == NY - 1) {
                grid[i][j]     = 100.0;
                new_grid[i][j] = 100.0;
            } else {
                grid[i][j]     = 0.0;
                new_grid[i][j] = 0.0;
            }
        }
    grid[NX / 2][NY / 2]     = 200.0;
    new_grid[NX / 2][NY / 2] = 200.0;
}

// Jacobi sweep, rows split across threads. Each cell is written by one thread,
// so there is no race.
static void jacobi_sweep(double **dst, double **src) {
    #pragma omp parallel for
    for (int i = 1; i < NX - 1; i++)
        for (int j = 1; j < NY - 1; j++)
            dst[i][j] = (src[i - 1][j] + src[i + 1][j] +
                         src[i][j - 1] + src[i][j + 1]) / 4.0;
}

// Largest change; a max reduction combines each thread's partial maximum.
static double compute_max(double **dst, double **src) {
    double m = 0.0;
    #pragma omp parallel for reduction(max:m)
    for (int i = 1; i < NX - 1; i++)
        for (int j = 1; j < NY - 1; j++) {
            double d = fabs(dst[i][j] - src[i][j]);
            if (d > m) m = d;
        }
    return m;
}

int main(void) {
    double **grid     = grid_alloc();
    double **new_grid = grid_alloc();
    init_grid(grid, new_grid);

    // omp_get_wtime() returns wall-clock time in seconds.
    // Ref: Chapman, Jost & van der Pas, "Using OpenMP", MIT Press, 2007.
    double start = omp_get_wtime();

    int iter = 0;
    double max_diff = 0.0;
    for (iter = 0; iter < MAX_ITER; iter++) {
        jacobi_sweep(new_grid, grid);
        max_diff = compute_max(new_grid, grid);

        double **tmp = grid; grid = new_grid; new_grid = tmp;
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
