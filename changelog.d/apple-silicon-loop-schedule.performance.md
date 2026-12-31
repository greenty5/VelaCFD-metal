- CPU kernels hand out their loop iterations in shrinking chunks, so that Apple Silicon's slower cores no longer hold
  up the faster ones. Results at a given thread count are unchanged.
