// 2D Heat Diffusion Simulation using Jacobi Iteration (Optimized MPI Version)
//
// This builds on the Part 1 MPI version (1-D row decomposition with ghost rows)
// and applies two optimizations that do NOT change the numerical result:
//
//   1. Fused convergence check. Part 1 did a full Jacobi sweep and then a second
//      full pass over the grid to compute the maximum change. Here the maximum of
//      fabs(new-old) is tracked inline while each interior cell is computed, so
//      the redundant second pass is removed (about half the per-iteration grid
//      work). The max value is identical to before (max of fabs is exact and
//      order independent).
//
//   2. Communication/computation overlap. Instead of a blocking halo exchange
//      followed by the sweep, the ghost rows are exchanged with the non-blocking
//      routines from Module 6a (MPI_Irecv / MPI_Isend), following the three-phase
//      pattern: (a) initiate the exchange, (b) compute the interior rows that do
//      not depend on the ghost cells while the messages are in flight, (c) wait
//      for the exchange to finish (MPI_Waitall) and then compute the two edge
//      rows that need the ghost data. This is safe because the sweep reads from
//      old_grid (the send buffers) and writes only to new_grid, so the buffers
//      being sent are never modified during the overlap.
//
// MPI routines used are restricted to those covered in the course material:
//   - MPI_Init / MPI_Comm_size / MPI_Comm_rank / MPI_Finalize  (Module 5)
//   - MPI_Isend / MPI_Irecv / MPI_Waitall and MPI_Wtime        (Module 6a)
//   - MPI_Barrier and MPI_Allreduce with MPI_MAX               (Modules 6b / 7b)

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

#define NX 1000      // Grid dimension in X direction (number of rows)
#define NY 1000      // Grid dimension in Y direction (number of columns)
#define MAX_ITER 10000
#define TOLERANCE 1e-6

// Message tags for the halo exchange.
// TAG_UP   : a row travelling upward   (sent to rank-1, becomes its bottom ghost)
// TAG_DOWN : a row travelling downward (sent to rank+1, becomes its top ghost)
#define TAG_UP   0
#define TAG_DOWN 1

// Allocate a local grid of "nrows" rows by NY columns. Each row is a separate
// contiguous block of NY doubles, so a whole row can be sent as NY MPI_DOUBLE.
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

    // ---- Row decomposition --------------------------------------------------
    // Distribute NX rows as evenly as possible. The first (NX % size) ranks get
    // one extra row. "offset" is the global index of this rank's first real row.
    // Works for any "size", including size == 1 (one block = the whole grid).
    int base      = NX / size;
    int remainder = NX % size;
    int local_nrows = base + (rank < remainder ? 1 : 0);
    int offset      = rank * base + (rank < remainder ? rank : remainder);

    // Real rows are 1 .. local_nrows; row 0 is the top ghost, row local_nrows+1
    // is the bottom ghost.
    int total_rows = local_nrows + 2;
    double **grid     = allocate_local_grid(total_rows);
    double **new_grid = allocate_local_grid(total_rows);

    // ---- Initialization (using GLOBAL indices) ------------------------------
    // Reproduce the serial initial/boundary conditions exactly. A real local row
    // "li" corresponds to global row gi = offset + li - 1.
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
    // Ghost rows are filled by the halo exchange; initialize them so the unused
    // ghosts on rank 0 (top) and rank size-1 (bottom) are well defined.
    for (int j = 0; j < NY; j++) {
        grid[0][j] = 0.0;     new_grid[0][j] = 0.0;
        grid[local_nrows+1][j] = 0.0;  new_grid[local_nrows+1][j] = 0.0;
    }

    // Central heat source at global (NX/2, NY/2) on the owning rank, in both grids.
    if (NX/2 >= offset && NX/2 <= offset + local_nrows - 1) {
        int li = NX/2 - offset + 1;
        grid[li][NY/2]     = 200.0;
        new_grid[li][NY/2] = 200.0;
    }

    // Neighbour ranks in the 1-D chain (-1 / size means "no neighbour").
    int up   = rank - 1;
    int down = rank + 1;

    // ---- Timed iteration loop ----------------------------------------------
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    int iter = 0;
    double max_diff = 0.0;

    for (iter = 0; iter < MAX_ITER; iter++) {

        // ---- Phase (a): initiate the halo exchange (non-blocking) ----------
        // Post the receives for the ghost rows and the sends of our edge rows.
        // Receives are posted before sends, as recommended in the slides. The
        // requests are completed later with MPI_Waitall. Rank 0 has no neighbour
        // above and rank size-1 none below, so those exchanges are skipped; with
        // size == 1 there is no exchange at all (nreq stays 0).
        MPI_Request reqs[4];
        MPI_Status  stats[4];
        int nreq = 0;
        if (up >= 0) {
            // receive top ghost (row 0) from rank-1; send our row 1 up to rank-1
            MPI_Irecv(grid[0], NY, MPI_DOUBLE, up, TAG_DOWN,
                      MPI_COMM_WORLD, &reqs[nreq++]);
            MPI_Isend(grid[1], NY, MPI_DOUBLE, up, TAG_UP,
                      MPI_COMM_WORLD, &reqs[nreq++]);
        }
        if (down < size) {
            // receive bottom ghost (row local_nrows+1) from rank+1; send our row
            // local_nrows down to rank+1
            MPI_Irecv(grid[local_nrows+1], NY, MPI_DOUBLE, down, TAG_UP,
                      MPI_COMM_WORLD, &reqs[nreq++]);
            MPI_Isend(grid[local_nrows], NY, MPI_DOUBLE, down, TAG_DOWN,
                      MPI_COMM_WORLD, &reqs[nreq++]);
        }

        // ---- Phase (b): compute interior rows that need no ghost data -------
        // Rows 2 .. local_nrows-1 depend only on real rows (1 .. local_nrows),
        // never on the ghost rows being exchanged, so they can be computed while
        // the messages are still in flight. This is the overlap. The send buffers
        // (rows 1 and local_nrows) are only read, never written, during this phase.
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

        // ---- Phase (c): complete the exchange, then compute the edge rows ---
        // Wait for the ghost rows to arrive, then update the two edge rows that
        // depend on them: row 1 (needs top ghost) and row local_nrows (needs
        // bottom ghost). The guard local_nrows > 1 avoids updating the same row
        // twice when a rank owns a single row.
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

        // ---- Global convergence check --------------------------------------
        // Combine every rank's local maximum into one global maximum so all ranks
        // agree on max_diff and stop on the same iteration.
        MPI_Allreduce(&local_max, &max_diff, 1, MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);

        // Swap the two local grids with a pointer swap, like the serial code.
        double **temp = grid;
        grid = new_grid;
        new_grid = temp;

        if (max_diff < TOLERANCE) break;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double end = MPI_Wtime();
    double time_taken = end - start;

    // ---- Output (rank 0) ----------------------------------------------------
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
