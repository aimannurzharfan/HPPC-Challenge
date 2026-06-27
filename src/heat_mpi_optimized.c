// 2D heat diffusion (Jacobi iteration), optimized MPI version.
// Same row decomposition as heat_mpi.c with two changes: the largest change is
// found inside the sweep, and the halo exchange is non-blocking so the inner
// rows update while the ghost rows are still travelling. Result is unchanged.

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

// Zero the block, set the hot border, place the centre heat source.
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

// Post the non-blocking receives/sends for the ghost rows; return request count.
static int post_halo(double **g, int nrows, int north, int south,
                     int nprocs, MPI_Request *reqs) {
    int n = 0;
    if (north >= 0) {
        MPI_Irecv(g[0], NY, MPI_DOUBLE, north, TAG_DOWN, MPI_COMM_WORLD, &reqs[n++]);
        MPI_Isend(g[1], NY, MPI_DOUBLE, north, TAG_UP,   MPI_COMM_WORLD, &reqs[n++]);
    }
    if (south < nprocs) {
        MPI_Irecv(g[nrows + 1], NY, MPI_DOUBLE, south, TAG_UP,   MPI_COMM_WORLD, &reqs[n++]);
        MPI_Isend(g[nrows],     NY, MPI_DOUBLE, south, TAG_DOWN, MPI_COMM_WORLD, &reqs[n++]);
    }
    return n;
}

// Update rows first..last and return the largest change, fused in one pass.
static double sweep_rows(double **dst, double **src, int first, int last) {
    double m = 0.0;
    for (int r = first; r <= last; r++)
        for (int c = 1; c < NY - 1; c++) {
            dst[r][c] = (src[r - 1][c] + src[r + 1][c] +
                         src[r][c - 1] + src[r][c + 1]) / 4.0;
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

    int chunk  = NX / nprocs;
    int extra  = NX % nprocs;
    int nrows  = chunk + (rank < extra ? 1 : 0);
    int gstart = rank * chunk + (rank < extra ? rank : extra);

    double **grid     = grid_alloc(nrows + 2);
    double **new_grid = grid_alloc(nrows + 2);
    init_block(grid, new_grid, nrows, gstart);

    int north = rank - 1;
    int south = rank + 1;

    // Interior local rows (global boundary excluded), worked out once.
    int first = (gstart == 0) ? 2 : 1;
    int last  = (gstart + nrows - 1 == NX - 1) ? nrows - 1 : nrows;

    // Inner rows do not touch a ghost row, so they can update during the
    // exchange. Edge rows (1 and nrows) wait for their ghost row first.
    int in_first = first > 2 ? first : 2;
    int in_last  = last < nrows - 1 ? last : nrows - 1;

    int edge[2], nedge = 0;
    if (first == 1)               edge[nedge++] = 1;
    if (nrows > 1 && last == nrows) edge[nedge++] = nrows;

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    int iter = 0;
    double max_diff = 0.0;
    for (iter = 0; iter < MAX_ITER; iter++) {
        MPI_Request reqs[4];
        MPI_Status  stats[4];
        int nreq = post_halo(grid, nrows, north, south, nprocs, reqs);

        // Overlap: compute the inner rows while the ghost rows are in flight.
        double local_diff = sweep_rows(new_grid, grid, in_first, in_last);

        // Now the ghost rows have arrived; finish the edge rows.
        MPI_Waitall(nreq, reqs, stats);
        for (int e = 0; e < nedge; e++) {
            double d = sweep_rows(new_grid, grid, edge[e], edge[e]);
            if (d > local_diff) local_diff = d;
        }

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
