- The Metal pressure solver keeps its multigrid levels while the matrix stays the same, as between the correctors of a
  PIMPLE step. `VELA_METAL_PROFILE=1` prints `reused=1` for such solves.
