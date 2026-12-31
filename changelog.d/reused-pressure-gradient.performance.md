- The incompressible SIMPLE solvers (`simpleFoam`, ...) keep the last pressure gradient and use it again while the
  pressure is unchanged: one gradient per SIMPLEC iteration instead of five. The results do not change.
