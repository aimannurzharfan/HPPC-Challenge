// 2D heat diffusion (Jacobi iteration), MPI version.
// The rows are split into contiguous blocks, one per process, and each block
// carries a ghost row above and below that is refreshed every step.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

#define NX 1000
#define NY 1000
#define MAX_ITER 10000
#define TOLERANCE 1e-6

// Message tags: edge row going up to rank-1, or down to rank+1.
#define TAG_UP   0
#define TAG_DOWN 1

// Allocate "rows" rows of NY doubles; one malloc per row so a whole row can be
// sent in a single message.
static double **grid_alloc(int rows) {
    double **g = (double **)malloc(rows * sizeof(double *));
    for (int r = 0; r < rows; r++)
        g[r] = (double *)malloc(NY * sizeof(double));
    return g;
}

static void grid_free(double **g, int rows) {
    for (int r = 0; r < rows; r++) free(g[r]);
    free(g);
}

// Set up this block: zero everything (ghost rows included), set the hot border,
// then drop the centre heat source on whichever rank owns that global row.
static void init_block(double **g, double **ng, int nrows, int gstart) {
    for (int r = 0; r < nrows + 2; r++)
        for (int c = 0; c < NY; c++)
            g[r][c] = ng[r][c] = 0.0;

    for (int r = 1; r <= nrows; r++) {
        int grow = gstart + r - 1;            // global row index of local row r
        for (int c = 0; c < NY; c++) {
            if (grow == 0 || grow == NX - 1 || c == 0 || c == NY - 1) {
                g[r][c]  = 100.0;
                ng[r][c] = 100.0;
            }
        }
    }

    int centre = NX / 2;
    if (centre >= gstart && centre <= gstart + nrows - 1) {
        int r = centre - gstart + 1;
        g[r][NY / 2]  = 200.0;
        ng[r][NY / 2] = 200.0;
    }
}

// Blocking halo exchange. Even ranks send then receive, odd ranks receive then
// send; opposite parity on the two ends keeps this deadlock-free.
static void exchange_halo(double **g, int nrows, int north, int south,
                          int nprocs, int rank) {
    MPI_Status st;
    if (rank % 2 == 0) {
        if (north >= 0) {
            MPI_Send(g[1], NY, MPI_DOUBLE, north, TAG_UP, MPI_COMM_WORLD);
            MPI_Recv(g[0], NY, MPI_DOUBLE, north, TAG_DOWN, MPI_COMM_WORLD, &st);
        }
        if (south < nprocs) {
            MPI_Send(g[nrows], NY, MPI_DOUBLE, south, TAG_DOWN, MPI_COMM_WORLD);
            MPI_Recv(g[nrows + 1], NY, MPI_DOUBLE, south, TAG_UP, MPI_COMM_WORLD, &st);
        }
    } else {
        if (north >= 0) {
            MPI_Recv(g[0], NY, MPI_DOUBLE, north, TAG_DOWN, MPI_COMM_WORLD, &st);
            MPI_Send(g[1], NY, MPI_DOUBLE, north, TAG_UP, MPI_COMM_WORLD);
        }
        if (south < nprocs) {
            MPI_Recv(g[nrows + 1], NY, MPI_DOUBLE, south, TAG_UP, MPI_COMM_WORLD, &st);
            MPI_Send(g[nrows], NY, MPI_DOUBLE, south, TAG_DOWN, MPI_COMM_WORLD);
        }
    }
}

// One Jacobi update over local rows first..last.
static void sweep(double **dst, double **src, int first, int last) {
    for (int r = first; r <= last; r++)
        for (int c = 1; c < NY - 1; c++)
            dst[r][c] = (src[r - 1][c] + src[r + 1][c] +
                         src[r][c - 1] + src[r][c + 1]) / 4.0;
}

// Largest change over local rows first..last.
static double max_change(double **dst, double **src, int first, int last) {
    double m = 0.0;
    for (int r = first; r <= last; r++)
        for (int c = 1; c < NY - 1; c++) {
            double d = fabs(dst[r][c] - src[r][c]);
            if (d > m) m = d;
        }
    return m;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    // Hand each rank a contiguous block of rows; the first (NX % nprocs) ranks
    // take one extra. gstart is the global index of this rank's first real row.
    int chunk  = NX / nprocs;
    int extra  = NX % nprocs;
    int nrows  = chunk + (rank < extra ? 1 : 0);
    int gstart = rank * chunk + (rank < extra ? rank : extra);

    double **grid     = grid_alloc(nrows + 2);
    double **new_grid = grid_alloc(nrows + 2);
    init_block(grid, new_grid, nrows, gstart);

    int north = rank - 1;
    int south = rank + 1;

    // Decide once which local rows are interior (global boundary rows excluded),
    // so the sweep never has to retest the boundary every iteration.
    int first = (gstart == 0) ? 2 : 1;
    int last  = (gstart + nrows - 1 == NX - 1) ? nrows - 1 : nrows;

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    int iter = 0;
    double max_diff = 0.0;
    for (iter = 0; iter < MAX_ITER; iter++) {
        exchange_halo(grid, nrows, north, south, nprocs, rank);
        sweep(new_grid, grid, first, last);

        double local_diff = max_change(new_grid, grid, first, last);
        // Global max so every rank agrees and they all stop together.
        MPI_Allreduce(&local_diff, &max_diff, 1, MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);

        double **tmp = grid; grid = new_grid; new_grid = tmp;
        if (max_diff < TOLERANCE) break;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double time_taken = MPI_Wtime() - start;

    if (rank == 0) {
        printf("Converged after %d iterations\n", iter + 1);
        printf("Final maximum change: %e\n", max_diff);
        printf("Execution time: %.4f seconds\n", time_taken);
    }

    grid_free(grid, nrows + 2);
    grid_free(new_grid, nrows + 2);

    MPI_Finalize();
    return 0;
}
