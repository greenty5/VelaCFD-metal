- pimpleFoam, simpleFoam and the other incompressible solvers build the pressure matrix once for all non-orthogonal
  correctors. With two of them the time steps take 3.5% less time on tetrahedra, and the results do not change.
