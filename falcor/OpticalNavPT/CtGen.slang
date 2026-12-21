// opticalnav: default (no scene): every program interpreted. falcor_render.py overwrites the build copy per scene.
float3 ctRunGen(uint off, float3 p, float3 nrm, float2 uv) { return ctRun(off, p, nrm, uv); }
