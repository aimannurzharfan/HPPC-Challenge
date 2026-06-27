// 2D Heat Diffusion Simulation using Jacobi Iteration (MPI Parallel Version)
//
// Parallelization strategy: 1-D row decomposition. The NX x NY grid is split
// into contiguous blocks of rows, one block per MPI process. Each process holds
// its own rows plus one "ghost" row above and one below, which mirror the
// neighbouring processes' edge rows. Before every Jacobi sweep the processes
// exchange these ghost rows (halo exchange) so that each process has the data it
// needs to update its own interior rows. The arithmetic of the sweep is kept
// identical to the serial program so that the result matches bit-for-bit.
//
// MPI routines used are restricted to those covered in the course material:
//   - MPI_Init / MPI_Comm_size / MPI_Comm_rank / MPI_Finalize  (Module 5)
//   - MPI_Send / MPI_Recv (blocking point-to-point) and MPI_Wtime  (Module 6a)
//   - MPI_Barrier and MPI_Allreduce with MPI_MAX  (Modules 6b / 7b)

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
// contiguous block of NY doubles, matching the double-pointer layout of the
// serial code, so that a whole row can be sent as NY contiguous MPI_DOUBLE.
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
    // This works for any "size", including size == 1 (one block = the whole grid).
    int base      = NX / size;
    int remainder = NX % size;
    int local_nrows = base + (rank < remainder ? 1 : 0);
    int offset      = rank * base + (rank < remainder ? rank : remainder);

    // Each rank stores its real rows (1 .. local_nrows) plus a top ghost row
    // (index 0) and a bottom ghost row (index local_nrows+1).
    int total_rows = local_nrows + 2;
    double **grid     = allocate_local_grid(total_rows);
    double **new_grid = allocate_local_grid(total_rows);

    // ---- Initialization (using GLOBAL indices) ------------------------------
    // Reproduce the serial initial/boundary conditions exactly. A real local row
    // "li" (1 .. local_nrows) corresponds to global row gi = offset + li - 1.
    // Boundary cells (global border) are 100.0; the interior starts at 0.0.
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
    // Ghost rows are filled by the halo exchange; initialize them to 0.0 so that
    // the unused ghosts on rank 0 (top) and rank size-1 (bottom) are well defined.
    for (int j = 0; j < NY; j++) {
        grid[0][j] = 0.0;     new_grid[0][j] = 0.0;
        grid[local_nrows+1][j] = 0.0;  new_grid[local_nrows+1][j] = 0.0;
    }

    // Place the central heat source at global (NX/2, NY/2) on the rank that owns
    // global row NX/2. Set it in both grids, exactly as the serial code does.
    if (NX/2 >= offset && NX/2 <= offset + local_nrows - 1) {
        int li = NX/2 - offset + 1;
        grid[li][NY/2]     = 200.0;
        new_grid[li][NY/2] = 200.0;
    }

    // Neighbour ranks in the 1-D chain (-1 / size means "no neighbour").
    int up   = rank - 1;          // process holding the rows above us
    int down = rank + 1;          // process holding the rows below us

    MPI_Status status;

    // ---- Timed iteration loop ----------------------------------------------
    // Barrier so every rank starts the clock together, then take the wall time.
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    int iter = 0;
    double max_diff = 0.0;

    for (iter = 0; iter < MAX_ITER; iter++) {

        // ---- Halo exchange (ghost-row swap) --------------------------------
        // Performed BEFORE the sweep so each rank's ghost rows hold the current
        // edge values of its neighbours. We use only blocking MPI_Send/MPI_Recv.
        //
        // To avoid deadlock with the standard blocking send (which may behave
        // synchronously for large messages), the order of operations is split by
        // parity: even ranks SEND first then RECEIVE, odd ranks RECEIVE first
        // then SEND. Because neighbours in the chain always have opposite parity,
        // every send is matched by a receive that is already (or about to be)
        // posted, so the exchange never blocks indefinitely.
        //
        // Directions:
        //   - send real row 1 UP to rank-1; receive top ghost (row 0) from rank-1
        //   - send real row local_nrows DOWN to rank+1; receive bottom ghost
        //     (row local_nrows+1) from rank+1
        // Rank 0 has no neighbour above; rank size-1 has none below, so those
        // exchanges are skipped. With size == 1 there are no neighbours at all
        // and this whole block does nothing.
        if (rank % 2 == 0) {
            // Even ranks: send, then receive.
            if (up >= 0) {
                MPI_Send(grid[1], NY, MPI_DOUBLE, up, TAG_UP, MPI_COMM_WORLD);
                MPI_Recv(grid[0], NY, MPI_DOUBLE, up, TAG_DOWN,
                         MPI_COMM_WORLD, &status);
            }
            if (down < size) {
                MPI_Send(grid[local_nrows], NY, MPI_DOUBLE, down, TAG_DOWN,
                         MPI_COMM_WORLD);
                MPI_Recv(grid[local_nrows+1], NY, MPI_DOUBLE, down, TAG_UP,
                         MPI_COMM_WORLD, &status);
            }
        } else {
            // Odd ranks: receive, then send.
            if (up >= 0) {
                MPI_Recv(grid[0], NY, MPI_DOUBLE, up, TAG_DOWN,
                         MPI_COMM_WORLD, &status);
                MPI_Send(grid[1], NY, MPI_DOUBLE, up, TAG_UP, MPI_COMM_WORLD);
            }
            if (down < size) {
                MPI_Recv(grid[local_nrows+1], NY, MPI_DOUBLE, down, TAG_UP,
                         MPI_COMM_WORLD, &status);
                MPI_Send(grid[local_nrows], NY, MPI_DOUBLE, down, TAG_DOWN,
                         MPI_COMM_WORLD);
            }
        }

        // ---- Jacobi sweep ---------------------------------------------------
        // Update only the TRUE interior cells: global rows 1..NX-2 and columns
        // 1..NY-2. A local real row "li" maps to global row gi = offset+li-1, so
        // we update it only when 1 <= gi <= NX-2. This makes rank 0 skip its row
        // that is global row 0, and rank size-1 skip its row that is global row
        // NX-1; those boundary rows stay 100.0, exactly as in the serial code.
        // The four-neighbour average expression is identical to the serial code,
        // so the floating-point results match bit-for-bit.
        // This mirrors the serial program's structure: the sweep here, then a
        // separate pass below to measure the change (jacobi_iteration followed
        // by compute_max_diff).
        for (int li = 1; li <= local_nrows; li++) {
            int gi = offset + li - 1;
            if (gi < 1 || gi > NX-2) continue;      // skip global boundary rows
            for (int j = 1; j < NY-1; j++) {
                new_grid[li][j] = (grid[li-1][j] +
                                   grid[li+1][j] +
                                   grid[li][j-1] +
                                   grid[li][j+1]) / 4.0;
            }
        }

        // ---- Local convergence measure (separate pass) ---------------------
        // A second pass over the same interior cells finds the largest change
        // between the new and old values on this rank, exactly like the serial
        // compute_max_diff. (The optimized version later fuses this into the
        // sweep above to avoid the extra pass over the grid.)
        double local_max = 0.0;
        for (int li = 1; li <= local_nrows; li++) {
            int gi = offset + li - 1;
            if (gi < 1 || gi > NX-2) continue;      // skip global boundary rows
            for (int j = 1; j < NY-1; j++) {
                double diff = fabs(new_grid[li][j] - grid[li][j]);
                if (diff > local_max) local_max = diff;
            }
        }

        // ---- Global convergence check --------------------------------------
        // Combine every rank's local maximum change into one global maximum with
        // MPI_Allreduce/MPI_MAX, so all ranks obtain the same max_diff and decide
        // to stop on the same iteration (no divergent control flow / deadlock).
        MPI_Allreduce(&local_max, &max_diff, 1, MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);

        // Swap the two local grids with a pointer swap, like the serial code.
        double **temp = grid;
        grid = new_grid;
        new_grid = temp;

        if (max_diff < TOLERANCE) break;
    }

    // Barrier so the clock stops only after every rank has finished.
    MPI_Barrier(MPI_COMM_WORLD);
    double end = MPI_Wtime();
    double time_taken = end - start;

    // ---- Output (rank 0) ----------------------------------------------------
    // Rank 0 participated fully in the computation above and now prints the final
    // results, in the same format and wording as the serial program.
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
