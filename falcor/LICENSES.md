# Where the code here comes from

- `OpticalNavPT/` starts from Falcor's MinimalPathTracer (NVIDIA, BSD-3-Clause; the notices are in the files). The Falcor tree itself is not here:
  https://github.com/juhyeonkim95/FalcorComp commit f1876d231b4d0bf125f306a175fc3d35df8a6bdc.
- The BSDFs in `OpticalNavPT.rt.slang` are ported from Mitsuba 3 (BSD-3-Clause, Wenzel Jakob et al.).
- `CyclesNodes.slang` ports Blender Cycles' SVM nodes (Apache-2.0, Blender Foundation); its Perlin noise is from Open Shading Language
  (BSD-3-Clause, Sony Pictures Imageworks).
