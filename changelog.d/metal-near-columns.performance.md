- The Metal solvers store matrix columns as 16-bit distances from their rows where every column of a level lies within
  32767 rows. The pressure solver takes 12-14% less GPU time on such meshes, and the results do not change. Many
  unstructured meshes get there with `vela renumberMesh`.
