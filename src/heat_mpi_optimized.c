// 2D heat diffusion (Jacobi iteration), optimized MPI version.
// Same row decomposition and ghost rows as heat_mpi.c, with two changes:
//   1. The largest change is found inside the sweep instead of in a second pass.
//   2. The halo exchange uses non-blocking sends/receives, so the interior rows
//      can be updated while the ghost rows are still in transit.
// The result is the same as the plain MPI version.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

#define NX 1000      // Grid dimension in X direction (number of rows)
#define NY 1000      // Grid dimension in Y direction (number of columns)
#define MAX_ITER 10000
#define TOLERANCE 1e-6

// Tags for the halo exchange: a row sent up to rank-1, or down to rank+1.
#define TAG_UP   0
#define TAG_DOWN 1

// Allocate a grid of nrows x NY. Each row is its own malloc so a whole row can be
// sent in one go as NY doubles.
double **allocate_local_grid(int nrows) {
    double **grid = (double **)malloc(nrows * sizeof(double *));
    for (int i = 0; i < nrows; i++) {
        grid[i] = (double *)malloc(NY * sizeof(double));
    }
    return grid;
}

// Free a local grid of "nrows" rows.
void free_local_grid(double **grid, int nrows) {
    for (int i = 0; i < nrows; i++) free(grid[i]);
    free(grid);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Split the rows between processes. The first (NX % size) ranks get one extra
    // row. offset is the global index of this rank's first real row. Works for any
    // size, including 1.
    int base      = NX / size;
    int remainder = NX % size;
    int local_nrows = base + (rank < remainder ? 1 : 0);
    int offset      = rank * base + (rank < remainder ? rank : remainder);

    // Real rows are 1..local_nrows; row 0 and row local_nrows+1 are ghost rows.
    int total_rows = local_nrows + 2;
    double **grid     = allocate_local_grid(total_rows);
    double **new_grid = allocate_local_grid(total_rows);

    // Same init as the serial code, but using global indices: local row li is
    // global row gi = offset + li - 1. Border cells are hot (100.0), interior cold.
    for (int li = 1; li <= local_nrows; li++) {
        int gi = offset + li - 1;
        for (int j = 0; j < NY; j++) {
            if (gi == 0 || gi == NX-1 || j == 0 || j == NY-1) {
                grid[li][j]     = 100.0;   // Hot boundary
                new_grid[li][j] = 100.0;
            } else {
                grid[li][j]     = 0.0;     // Interior starts cold
                new_grid[li][j] = 0.0;
            }
        }
    }
    // Clear the ghost rows; they get filled by the halo exchange.
    for (int j = 0; j < NY; j++) {
        grid[0][j] = 0.0;     new_grid[0][j] = 0.0;
        grid[local_nrows+1][j] = 0.0;  new_grid[local_nrows+1][j] = 0.0;
    }

    // Heat source at the centre, on whichever rank owns that global row.
    if (NX/2 >= offset && NX/2 <= offset + local_nrows - 1) {
        int li = NX/2 - offset + 1;
        grid[li][NY/2]     = 200.0;
        new_grid[li][NY/2] = 200.0;
    }

    // Neighbours above and below (-1 or size means none).
    int up   = rank - 1;
    int down = rank + 1;

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    int iter = 0;
    double max_diff = 0.0;

    for (iter = 0; iter < MAX_ITER; iter++) {

        // Start the halo exchange without blocking: post the receives for the two
        // ghost rows and the sends of our edge rows, then carry on. Rank 0 and the
        // last rank skip the missing side; with one process there is nothing here.
        MPI_Request reqs[4];
        MPI_Status  stats[4];
        int nreq = 0;
        if (up >= 0) {
            MPI_Irecv(grid[0], NY, MPI_DOUBLE, up, TAG_DOWN,
                      MPI_COMM_WORLD, &reqs[nreq++]);
            MPI_Isend(grid[1], NY, MPI_DOUBLE, up, TAG_UP,
                      MPI_COMM_WORLD, &reqs[nreq++]);
        }
        if (down < size) {
            MPI_Irecv(grid[local_nrows+1], NY, MPI_DOUBLE, down, TAG_UP,
                      MPI_COMM_WORLD, &reqs[nreq++]);
            MPI_Isend(grid[local_nrows], NY, MPI_DOUBLE, down, TAG_DOWN,
                      MPI_COMM_WORLD, &reqs[nreq++]);
        }

        // Update the inner rows (2..local_nrows-1) while the messages are in
        // flight; these don't touch the ghost rows. The largest change is tracked
        // here in the same loop so there's no separate pass. The rows being sent
        // (1 and local_nrows) are only read, not written, so the sends stay valid.
        double local_max = 0.0;
        for (int li = 2; li <= local_nrows-1; li++) {
            int gi = offset + li - 1;
            if (gi < 1 || gi > NX-2) continue;          // global boundary row
            for (int j = 1; j < NY-1; j++) {
                new_grid[li][j] = (grid[li-1][j] +
                                   grid[li+1][j] +
                                   grid[li][j-1] +
                                   grid[li][j+1]) / 4.0;
                double diff = fabs(new_grid[li][j] - grid[li][j]);
                if (diff > local_max) local_max = diff;
            }
        }

        // Wait for the ghost rows, then do the two edge rows that need them. The
        // local_nrows > 1 guard avoids updating one row twice when a rank owns one.
        MPI_Waitall(nreq, reqs, stats);

        int edge_rows[2];
        int n_edges = 0;
        edge_rows[n_edges++] = 1;
        if (local_nrows > 1) edge_rows[n_edges++] = local_nrows;
        for (int e = 0; e < n_edges; e++) {
            int li = edge_rows[e];
            int gi = offset + li - 1;
            if (gi < 1 || gi > NX-2) continue;          // global boundary row
            for (int j = 1; j < NY-1; j++) {
                new_grid[li][j] = (grid[li-1][j] +
                                   grid[li+1][j] +
                                   grid[li][j-1] +
                                   grid[li][j+1]) / 4.0;
                double diff = fabs(new_grid[li][j] - grid[li][j]);
                if (diff > local_max) local_max = diff;
            }
        }

        // Reduce to the global maximum so every rank stops on the same iteration.
        MPI_Allreduce(&local_max, &max_diff, 1, MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);

        // Swap grids (pointer swap, like the serial code).
        double **temp = grid;
        grid = new_grid;
        new_grid = temp;

        if (max_diff < TOLERANCE) break;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double end = MPI_Wtime();
    double time_taken = end - start;

    // Rank 0 prints the results, same format as the serial program.
    if (rank == 0) {
        printf("Converged after %d iterations\n", iter + 1);
        printf("Final maximum change: %e\n", max_diff);
        printf("Execution time: %.4f seconds\n", time_taken);
    }

    free_local_grid(grid, total_rows);
    free_local_grid(new_grid, total_rows);

    MPI_Finalize();
    return 0;
}
