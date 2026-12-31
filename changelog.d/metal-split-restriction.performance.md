- The Metal multigrid cycle computes the residual before summing it onto the coarse level where the coarse cells are
  uneven, as on tetrahedra: 10% less GPU time in the pressure solver there, 7% on snappyHexMesh. The results do not
  change.
