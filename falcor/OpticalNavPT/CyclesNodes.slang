// opticalnav: Cycles shader-node programs (Mitsuba's cyclestex plugin, opticalnav_rb/mitsuba/cyclestex.cpp) run per
// shading point. The procedural functions follow Cycles' SVM (intern/cycles/kernel/svm, Apache-2.0; Perlin noise from
// OSL, BSD-3-Clause), as the Mitsuba plugin does. Program encoding: to_falcor.py encode_program().
// Not supported here (return 0.5 / 0): img, imgat (image lookups), attr (colour attributes), orco's per-vertex attribute
// (world position used, as the plugin's fallback), checker, gradient, whitenoise, wave, voronoi, magic.

StructuredBuffer<float4> gCtProg;
StructuredBuffer<float> gCtRamps;

static const int kCtMaxRegs = 64;

uint ctRot(uint x, int k) { return (x << k) | (x >> (32 - k)); }
void ctFinal(inout uint a, inout uint b, inout uint c)
{
    c ^= b; c -= ctRot(b, 14); a ^= c; a -= ctRot(c, 11); b ^= a; b -= ctRot(a, 25); c ^= b; c -= ctRot(b, 16);
    a ^= c; a -= ctRot(c, 4);  b ^= a; b -= ctRot(a, 14); c ^= b; c -= ctRot(b, 24);
}
uint ctHash2(uint x, uint y)
{
    uint a = 0xdeadbeefu + (2u << 2) + 13u, b = a, c = a;
    b += y; a += x;
    ctFinal(a, b, c);
    return c;
}
uint ctHash3(uint x, uint y, uint z)
{
    uint a = 0xdeadbeefu + (3u << 2) + 13u, b = a, c = a;
    c += z; b += y; a += x;
    ctFinal(a, b, c);
    return c;
}
float ctFloorfrac(float x, out uint i) { const float f = floor(x); i = uint(int(f)); return x - f; }
float ctFade(float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }
float ctNeg(float v, uint bit) { return bit != 0u ? -v : v; }
float ctGrad2(uint h, float x, float y)
{
    h &= 7u;
    const float u = h < 4u ? x : y, v = 2.f * (h < 4u ? y : x);
    return ctNeg(u, h & 1u) + ctNeg(v, h & 2u);
}
float ctGrad3(uint h, float x, float y, float z)
{
    h &= 15u;
    const float u = h < 8u ? x : y;
    const float vt = (h == 12u || h == 14u) ? x : z;
    const float v = h < 4u ? y : vt;
    return ctNeg(u, h & 1u) + ctNeg(v, h & 2u);
}
float ctPerlin2(float x, float y)
{
    uint X, Y;
    const float fx = ctFloorfrac(x, X), fy = ctFloorfrac(y, Y), u = ctFade(fx), v = ctFade(fy);
    const float v0 = ctGrad2(ctHash2(X, Y), fx, fy), v1 = ctGrad2(ctHash2(X + 1u, Y), fx - 1.f, fy);
    const float v2 = ctGrad2(ctHash2(X, Y + 1u), fx, fy - 1.f), v3 = ctGrad2(ctHash2(X + 1u, Y + 1u), fx - 1.f, fy - 1.f);
    const float x1 = 1.f - u;
    return (1.f - v) * (v0 * x1 + v1 * u) + v * (v2 * x1 + v3 * u);
}
float ctPerlin3(float x, float y, float z)
{
    uint X, Y, Z;
    const float fx = ctFloorfrac(x, X), fy = ctFloorfrac(y, Y), fz = ctFloorfrac(z, Z);
    const float u = ctFade(fx), v = ctFade(fy), w = ctFade(fz);
    const float v0 = ctGrad3(ctHash3(X, Y, Z), fx, fy, fz);
    const float v1 = ctGrad3(ctHash3(X + 1u, Y, Z), fx - 1.f, fy, fz);
    const float v2 = ctGrad3(ctHash3(X, Y + 1u, Z), fx, fy - 1.f, fz);
    const float v3 = ctGrad3(ctHash3(X + 1u, Y + 1u, Z), fx - 1.f, fy - 1.f, fz);
    const float v4 = ctGrad3(ctHash3(X, Y, Z + 1u), fx, fy, fz - 1.f);
    const float v5 = ctGrad3(ctHash3(X + 1u, Y, Z + 1u), fx - 1.f, fy, fz - 1.f);
    const float v6 = ctGrad3(ctHash3(X, Y + 1u, Z + 1u), fx, fy - 1.f, fz - 1.f);
    const float v7 = ctGrad3(ctHash3(X + 1u, Y + 1u, Z + 1u), fx - 1.f, fy - 1.f, fz - 1.f);
    const float x1 = 1.f - u, y1 = 1.f - v, z1 = 1.f - w;
    return z1 * (y1 * (v0 * x1 + v1 * u) + v * (v2 * x1 + v3 * u)) + w * (y1 * (v4 * x1 + v5 * u) + v * (v6 * x1 + v7 * u));
}
float ctWrap(float p) { return p - trunc(p / 100000.f) * 100000.f + (abs(p) >= 1000000.f ? .5f : 0.f); }
float ctSnoise(float3 p, int dims)
{
    return dims == 2 ? 0.6616f * ctPerlin2(ctWrap(p.x), ctWrap(p.y)) : 0.9820f * ctPerlin3(ctWrap(p.x), ctWrap(p.y), ctWrap(p.z));
}
float ctFbm(float3 p, int dims, float detail, float roughness, float lacunarity, bool normalize)
{
    float fscale = 1.f, amp = 1.f, maxamp = 0.f, sum = 0.f;
    for (int i = 0; i <= int(detail); i++)
    {
        if (!(i > 0 && amp < 1e-4f * maxamp)) sum += ctSnoise(p * fscale, dims) * amp;
        maxamp += amp; amp *= roughness; fscale *= lacunarity;
    }
    float rmd = detail - floor(detail);
    if (rmd != 0.f && (amp < 1e-4f * maxamp)) rmd = 0.f; // the plugin's "silent" octave (its test as at i = 1, approximated)
    if (rmd != 0.f)
    {
        const float sum2 = sum + ctSnoise(p * fscale, dims) * amp;
        return normalize ? lerp(.5f * sum / maxamp + .5f, .5f * sum2 / (maxamp + amp) + .5f, rmd) : lerp(sum, sum2, rmd);
    }
    return normalize ? .5f * sum / maxamp + .5f : sum;
}
float ctOffset(float seed, float k) { return 100.f + float(ctHash2(asuint(seed), asuint(k))) * (1.f / 4294967295.f) * 100.f; }
float3 ctOff(float seed, int dims) { return float3(ctOffset(seed, 0.f), ctOffset(seed, 1.f), dims == 2 ? 0.f : ctOffset(seed, 2.f)); }
float3 ctNoise(float3 p, int dims, float detail, float roughness, float lacunarity, float distortion, bool normalize, bool colour)
{
    if (dims == 2) p.z = 0.f;
    if (distortion != 0.f)
        p += float3(ctSnoise(p + ctOff(0.f, dims), dims), ctSnoise(p + ctOff(1.f, dims), dims),
                    dims == 2 ? 0.f : ctSnoise(p + ctOff(2.f, dims), dims)) * distortion;
    const float value = ctFbm(p, dims, detail, roughness, lacunarity, normalize);
    if (!colour) return float3(value);
    const float s1 = dims == 2 ? 2.f : 3.f, s2 = dims == 2 ? 3.f : 4.f;
    return float3(value, ctFbm(p + ctOff(s1, dims), dims, detail, roughness, lacunarity, normalize),
                  ctFbm(p + ctOff(s2, dims), dims, detail, roughness, lacunarity, normalize));
}

float3 ctRgbToHsv(float3 rgb)
{
    const float cmax = max(rgb.x, max(rgb.y, rgb.z)), cmin = min(rgb.x, min(rgb.y, rgb.z)), cd = cmax - cmin;
    const float s = cmax != 0.f ? cd / cmax : 0.f;
    const float3 c = (float3(cmax) - rgb) / (cd != 0.f ? cd : 1.f);
    float h = rgb.x == cmax ? c.z - c.y : (rgb.y == cmax ? 2.f + c.x - c.z : 4.f + c.y - c.x);
    h /= 6.f;
    if (h < 0.f) h += 1.f;
    return float3(s != 0.f ? h : 0.f, s, cmax);
}
float3 ctHsvToRgb(float3 hsv)
{
    const float h = (hsv.x == 1.f ? 0.f : hsv.x) * 6.f, s = hsv.y, v = hsv.z;
    const float i = floor(h), f = h - i, p = v * (1.f - s), q = v * (1.f - s * f), t = v * (1.f - s * (1.f - f));
    float3 rgb = i == 0.f ? float3(v, t, p) : i == 1.f ? float3(q, v, p) : i == 2.f ? float3(p, v, t)
               : i == 3.f ? float3(p, q, v) : i == 4.f ? float3(t, p, v) : float3(v, p, q);
    return s != 0.f ? rgb : float3(v);
}
float3 ctInterp(float3 a, float3 b, float t) { return (1.f - t) * a + t * b; }

float3 ctMix(int kind, float t, float3 c1, float3 c2)
{
    const float3 one = float3(1.f); const float tm = 1.f - t;
    switch (kind)
    {
    case 0: return ctInterp(c1, c2, t);
    case 1: return ctInterp(c1, c1 + c2, t);
    case 2: return ctInterp(c1, c1 * c2, t);
    case 3: return one - (float3(tm) + t * (one - c2)) * (one - c1);
    case 4: { const float3 lo = c1 * (float3(tm) + 2.f * t * c2), hi = one - (float3(tm) + 2.f * t * (one - c2)) * (one - c1);
              return float3(c1.x < .5f ? lo.x : hi.x, c1.y < .5f ? lo.y : hi.y, c1.z < .5f ? lo.z : hi.z); }
    case 5: return ctInterp(c1, c1 - c2, t);
    case 6: return float3(c2.x != 0.f ? tm * c1.x + t * c1.x / c2.x : c1.x, c2.y != 0.f ? tm * c1.y + t * c1.y / c2.y : c1.y,
                          c2.z != 0.f ? tm * c1.z + t * c1.z / c2.z : c1.z);
    case 7: return ctInterp(c1, abs(c1 - c2), t);
    case 8: return max(ctInterp(c1, c1 + c2 - 2.f * c1 * c2, t), 0.f);
    case 9: return ctInterp(c1, min(c1, c2), t);
    case 10: return ctInterp(c1, max(c1, c2), t);
    case 13: case 14: {
        const float3 hsv2 = ctRgbToHsv(c2); float3 hsv = ctRgbToHsv(c1);
        hsv.x = hsv2.x; if (kind == 14) hsv.y = hsv2.y;
        return hsv2.y != 0.f ? ctInterp(c1, ctHsvToRgb(hsv), t) : c1; }
    case 15: { float3 hsv = ctRgbToHsv(c1); const float3 hsv2 = ctRgbToHsv(c2);
               const float s0 = hsv.y; hsv.y = tm * hsv.y + t * hsv2.y; return s0 != 0.f ? ctHsvToRgb(hsv) : c1; }
    case 16: { float3 hsv = ctRgbToHsv(c1); const float3 hsv2 = ctRgbToHsv(c2); hsv.z = tm * hsv.z + t * hsv2.z; return ctHsvToRgb(hsv); }
    case 17: { const float3 scr = one - (one - c2) * (one - c1); return tm * c1 + t * ((one - c1) * c2 * c1 + c1 * scr); }
    case 18: return c1 + t * (2.f * c2 - one);
    default: return ctInterp(c1, c2, t); // ponytail: DODGE / BURN (unused in our scenes) fall back to MIX
    }
}

float ctMath1(int op, float a, float b, float c)
{
    switch (op)
    {
    case 0: return a + b;
    case 1: return a - b;
    case 2: return a * b;
    case 3: return b != 0.f ? a / b : 0.f;
    case 4: return a * b + c;
    case 5: { float r = pow(abs(a), b); const float odd = b - 2.f * floor(b * .5f);
              if (a < 0.f && odd == 1.f) r = -r; return (a < 0.f && b != floor(b)) ? 0.f : r; }
    case 6: return (a > 0.f && b > 0.f) ? log(max(a, 1e-30f)) / log(b > 0.f ? b : 2.f) : 0.f;
    case 7: return a > 0.f ? sqrt(a) : 0.f;
    case 8: return a > 0.f ? rsqrt(max(a, 1e-30f)) : 0.f;
    case 9: return abs(a);
    case 10: return exp(a);
    case 11: return min(a, b);
    case 12: return max(a, b);
    case 13: return a < b ? 1.f : 0.f;
    case 14: return a > b ? 1.f : 0.f;
    case 15: return a > 0.f ? 1.f : (a < 0.f ? -1.f : 0.f);
    case 16: return abs(a - b) <= max(c, 1e-5f) ? 1.f : 0.f;
    case 17: return floor(a + .5f);
    case 18: return floor(a);
    case 19: return ceil(a);
    case 20: return trunc(a);
    case 21: return a - floor(a);
    case 22: return b != 0.f ? a - trunc(a / b) * b : 0.f;
    case 23: return b != 0.f ? a - floor(a / b) * b : 0.f;
    case 24: return b != 0.f ? floor(a / b) * b : 0.f;
    case 25: { if (b == 0.f) return 0.f; const float f = (a - b) / (b * 2.f); return abs((f - floor(f)) * b * 2.f - b); }
    case 26: return sin(a);
    case 27: return cos(a);
    case 28: return tan(a);
    case 29: return asin(clamp(a, -1.f, 1.f));
    case 30: return acos(clamp(a, -1.f, 1.f));
    case 31: return atan(a);
    case 32: return atan2(a, b);
    case 33: return (exp(a) - exp(-a)) * .5f;
    case 34: return (exp(a) + exp(-a)) * .5f;
    case 35: return tanh(a);
    case 36: case 37: { const float s = op == 36 ? 1.f : -1.f, x = a * s, y = b * s;
                        const float h = max(c - abs(x - y), 0.f) / (c != 0.f ? c : 1.f);
                        return (c != 0.f ? min(x, y) - h * h * h * c * (1.f / 6.f) : min(x, y)) * s; }
    case 38: { const float r = b - c; return r != 0.f ? a - r * floor((a - c) / r) : c; }
    case 39: return a * (M_PI / 180.f);
    case 40: return a * (180.f / M_PI);
    }
    return 0.f;
}
float3 ctMath(int op, float3 a, float3 b, float3 c)
{
    return float3(ctMath1(op, a.x, b.x, c.x), ctMath1(op, a.y, b.y, c.y), ctMath1(op, a.z, b.z, c.z));
}

int ctTmod(int a, int b) { return a - (a / b) * b; }
float ctBrickNoise(uint n0)
{
    uint n = (n0 + 1013u) & 0x7fffffffu;
    n = (n >> 13) ^ n;
    const uint nn = (n * (n * n * 60493u + 19990303u) + 1376312589u) & 0x7fffffffu;
    return .5f * (float(nn) / 1073741824.f);
}
float2 ctBrick(float3 p, float msize, float msmooth, float bias, float bwidth, float rheight, float offAmt, int offFreq, float sqAmt, int sqFreq)
{
    const int rownum = int(floor(p.y / rheight));
    float offset = 0.f;
    if (offFreq != 0 && sqFreq != 0)
    {
        bwidth *= ctTmod(rownum, sqFreq) != 0 ? 1.f : sqAmt;
        offset = ctTmod(rownum, offFreq) != 0 ? 0.f : bwidth * offAmt;
    }
    const int bricknum = int(floor((p.x + offset) / bwidth));
    const float x = (p.x + offset) - bwidth * float(bricknum), y = p.y - rheight * float(rownum);
    const uint seed = asuint((rownum << 16) + (bricknum & 0xFFFF));
    const float tint = clamp(ctBrickNoise(seed) + bias, 0.f, 1.f);
    const float minDist = min(min(x, y), min(bwidth - x, rheight - y));
    const float md = 1.f - minDist / (msize != 0.f ? msize : 1.f);
    const float t = md / (msmooth != 0.f ? msmooth : 1.f);
    const float smooth = md < msmooth ? t * t * (3.f - 2.f * t) : 1.f;
    const float mortar = minDist >= msize ? 0.f : (msmooth == 0.f ? 1.f : smooth);
    return float2(tint, mortar);
}
float ctSmoothstep(float e0, float e1, float x)
{
    const float t = (x - e0) / (e1 - e0);
    return x < e0 ? 0.f : (x >= e1 ? 1.f : (3.f - 2.f * t) * t * t);
}

/// One instruction: A its arguments (registers resolved), N their first words. ctgen.py calls it with literal op/sub
/// and constant arguments, so the compiler folds the switch away.
float3 ctStep(int op, int sub, float3 A[15], float N[15], float3 p, float3 nrm, float2 uv)
{
        float3 out;
        switch (op)
        {
        case 1: out = float3(N[0] * p.x + N[1] * p.y + N[2] * p.z + N[9], N[3] * p.x + N[4] * p.y + N[5] * p.z + N[10],
                             N[6] * p.x + N[7] * p.y + N[8] * p.z + N[11]); break;              // opos
        case 2: case 3: out = p; break;                                                        // pos, orco (fallback)
        case 4: out = nrm; break;                                                              // nrm
        case 5: out = float3(0.f); break;                                                      // attr (absent: 0)
        case 6: out = A[0]; break;                                                             // const
        case 7: { const float3 x = A[0];                                                       // affine
                  out = float3(N[1] * x.x + N[2] * x.y + N[3] * x.z + N[10], N[4] * x.x + N[5] * x.y + N[6] * x.z + N[11],
                               N[7] * x.x + N[8] * x.y + N[9] * x.z + N[12]); break; }
        case 8: out = ctNoise(A[0], int(N[1]), clamp(N[2], 0.f, 15.f), max(N[3], 0.f), N[4], N[5], N[6] != 0.f, N[7] != 0.f); break;
        case 9: out = ctMath(sub, A[0], A[1], A[2]); break;                                    // math (op word dropped)
        case 10: out = saturate(A[0]); break;
        case 11: out = min(max(A[0], A[1]), A[2]); break;
        case 12: {                                                                             // maprange
            const float x = A[0].x, fmin = A[1].x, fmax = A[2].x, tmin = A[3].x, tmax = A[4].x, steps = A[5].x;
            const int type = int(N[6]);
            float fac = (x - fmin) / (fmax != fmin ? fmax - fmin : 1.f);
            if (type == 1) fac = steps > 0.f ? floor(fac * (steps + 1.f)) / steps : 0.f;
            else if (type >= 2)
            {
                const float e0 = N[1], e1 = N[2], lo = min(e0, e1), hi = max(e0, e1);
                float st;
                if (type == 2) st = ctSmoothstep(lo, hi, x);
                else { const float u = saturate((x - lo) / (hi - lo)); st = u * u * u * (u * (u * 6.f - 15.f) + 10.f); }
                fac = e0 > e1 ? 1.f - st : st;
            }
            out = float3(fmax != fmin ? tmin + fac * (tmax - tmin) : 0.f); break; }
        case 13: out = ctMix(sub, A[0].x, A[1], A[2]); if (N[3] != 0.f) out = saturate(out); break; // mix (word dropped)
        case 14: out = A[1] + A[0] * (A[2] - A[1]); break;                                     // lerp
        case 15: case 16: {                                                                    // ramp, ramp_a
            const int tbl = int(N[1]); const bool lin = N[2] != 0.f;
            const float x = saturate(A[0].x) * 255.f;
            const int i = clamp(int(x), 0, 255), j = min(i + 1, 255);
            const float w = x - float(i);
            float4 c0, c1;
            for (int ch = 0; ch < 4; ch++)
            {
                c0[ch] = gCtRamps[(tbl * 256 + i) * 4 + ch];
                c1[ch] = gCtRamps[(tbl * 256 + j) * 4 + ch];
            }
            const float4 c = (lin && w > 0.f) ? (1.f - w) * c0 + w * c1 : c0;
            out = op == 15 ? c.xyz : float3(c.w); break; }
        case 17: {                                                                             // hsv
            const float3 inC = A[4]; float3 c = ctRgbToHsv(inC);
            const float hh = c.x + A[0].x + .5f; c.x = hh - trunc(hh);
            c.y = saturate(c.y * A[1].x); c.z = c.z * A[2].x;
            c = ctHsvToRgb(c);
            out = max(A[3].x * c + (1.f - A[3].x) * inC, 0.f); break; }
        case 18: out = float3(dot(A[0], float3(0.2126729f, 0.7151522f, 0.0721750f))); break;  // gray
        case 19: out = float3((A[0].x + A[0].y + A[0].z) / 3.f); break;                      // avg
        case 20: { const int c = int(N[1]); out = float3(c == 0 ? A[0].x : (c == 1 ? A[0].y : A[0].z)); break; } // sep
        case 21: out = float3(A[0].x, A[1].x, A[2].x); break;                                  // comb
        case 22: out = A[0] + A[1]; break;
        case 23: out = A[0] - A[1]; break;
        case 24: out = A[0] * A[1]; break;
        case 25: out = A[0] * A[1].x; break;
        case 26: out = float3(length(A[0])); break;
        case 27: out = float3(dot(A[0], A[1])); break;
        case 28: {                                                                             // brick
            const float2 tm = ctBrick(A[0] * A[4].x, A[5].x, A[6].x, A[7].x, A[8].x, A[9].x, N[10], int(N[11]), N[12], int(N[13]));
            const float3 c1 = tm.y != 1.f ? (1.f - tm.x) * A[1] + tm.x * A[2] : A[1];
            out = N[14] != 0.f ? float3(tm.y) : (1.f - tm.y) * c1 + tm.y * A[3]; break; }
        case 31: { const float3 c = A[1]; out = ctInterp(c, float3(1.f) - c, A[0].x); break; } // invert
        case 32: { const float3 c = A[0]; out = float3(c.x > 0.f ? pow(c.x, A[1].x) : c.x, c.y > 0.f ? pow(c.y, A[1].x) : c.y,
                                                       c.z > 0.f ? pow(c.z, A[1].x) : c.z); break; } // gamma
        case 33: out = max((1.f + A[2].x) * A[0] + (A[1].x - A[2].x * .5f), 0.f); break;     // bc
        case 34: out = float3(uv, 0.f); break;                                                 // uv
        default: out = float3(0.5f); break;                                                    // img, imgat, unsupported
        }
        return out;
}

/// Runs the program at gCtProg[off]: the last register (a colour, or a float broadcast). Fallback of ctRunGen.
float3 ctRun(uint off, float3 p, float3 nrm, float2 uv)
{
    float3 r[kCtMaxRegs];
    const int n = int(gCtProg[off].x);
    uint ptr = off + 1;
    float3 out = float3(0.f);
    for (int k = 0; k < n && k < kCtMaxRegs; k++)
    {
        const float4 h = gCtProg[ptr];
        const int op = int(h.x), na = int(h.y), sub = int(h.z);
        const uint base = ptr + 1;
        ptr += 1 + na;
        float3 A[15];
        float N[15];
        for (int i = 0; i < 15; i++)
        {
            const float4 w = i < na ? gCtProg[base + i] : float4(0.f, 0.f, 0.f, -1.f);
            A[i] = w.w >= 0.f ? r[int(w.w)] : w.xyz;
            N[i] = w.x;
        }
        out = ctStep(op, sub, A, N, p, nrm, uv);
        r[k] = out;
    }
    return out;
}

#include "CtGen.slang" // ctRunGen: the scene's programs as straight code (falcor_render.py writes it; default: ctRun)

/// rgb2nir's rule on a colour (override, a, b): the NIR reflectance.
float ctNir(float3 c, float3 rule, uint prog)
{
    if (rule.x >= 0.f) return rule.x;
    if (rule.y >= 0.f) return saturate(rule.y + rule.z * dot(c, float3(0.2126f, 0.7152f, 0.0722f)));
    const float2 lh = gCtProg[prog].yz;
    c = saturate(c);
    return lh.x + (lh.y - lh.x) * (dot(max(c, 1.f - c), float3(0.229f, 0.587f, 0.114f)) - .5f) * 2.f;
}
