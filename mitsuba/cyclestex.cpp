#include <mitsuba/render/texture.h>
#include <mitsuba/render/interaction.h>
#include <mitsuba/render/shape.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/string.h>
#include <cstring>
#include <cstdlib>
#include <sstream>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _texture-cyclestex:

Cycles shader nodes (:monosp:`cyclestex`)
-----------------------------------------

A Blender material's texture nodes (Noise, Map Range, Mix, Math, Color Ramp, Hue/Saturation, Mapping, Image,
Attribute, ...) evaluated per lookup, as Cycles' SVM evaluates them: the procedural functions are Cycles' own
(``intern/cycles/kernel/svm``, Apache-2.0; Perlin noise adapted there from OSL, BSD-3-Clause), so a pattern lands
where Blender draws it. tools/blend_to_pack.py writes the node graph as ``program``; the graph is fixed per
material, so the instruction list is walked once while the kernel is traced and every node becomes plain
Dr.Jit arithmetic inside the render kernel (no interpreter at render time).

.. pluginparameters::

 * - program
   - |string|
   - Instructions separated by ``;``, each ``op arg ...``; instruction k's result is register ``%k`` (a
     3-vector: colours, vectors, and floats broadcast). An argument is ``%k``, a number, ``[x,y,z]`` or a word.
     The last instruction's register is the output.
 * - img0 ... img7
   - |texture|
   - Image textures the ``img`` instruction looks up (at the surface's uv, as Mitsuba's ``bitmap`` does).
 * - ramps
   - |string|
   - Colour ramp tables, 256 RGBA entries each (Cycles' RAMP_TABLE_SIZE), numbers separated by spaces.
 * - flat_value
   - |float|
   - A float socket's (a roughness's) quick form: a render traced while the environment has OPTICALNAV_CTEX_FLAT=1 looks this
     value up and holds no code of the program. A frozen recording keeps the form it was traced in. (A switch read at render
     time left the programs in the kernel and most of their cost with them.) (Default: absent, the program always)
 * - preview
   - |texture|
   - What a viewer without this plugin shows (the raster preview reads ``preview.data``): the material's main image
     or its mean colour. Not used for rendering.

Coordinates: ``orco`` is the mesh attribute ``vertex_orco`` (Blender's Object coordinates, written per vertex by
the converter), else the world position; ``attr NAME`` reads ``vertex_NAME`` (a colour attribute), 0 if absent,
as Cycles does.
 */

namespace cycles_scalar {  // the scalar side: the seeds' random offsets (noisetex.h random_float*_offset)
inline uint32_t rot(uint32_t x, int k) { return (x << k) | (x >> (32 - k)); }
inline void final_(uint32_t &a, uint32_t &b, uint32_t &c) {
    c ^= b; c -= rot(b, 14); a ^= c; a -= rot(c, 11); b ^= a; b -= rot(a, 25); c ^= b; c -= rot(b, 16);
    a ^= c; a -= rot(c, 4);  b ^= a; b -= rot(a, 14); c ^= b; c -= rot(b, 24);
}
inline uint32_t hash_uint2(uint32_t kx, uint32_t ky) {
    uint32_t a, b, c;
    a = b = c = 0xdeadbeefu + (2u << 2) + 13u;
    b += ky; a += kx;
    final_(a, b, c);
    return c;
}
inline float as_float_incl(uint32_t n) { return (float) n * (1.0f / (float) 0xFFFFFFFFu); }
inline uint32_t as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float offset(float seed, float k) { return 100.0f + as_float_incl(hash_uint2(as_uint(seed), as_uint(k))) * 100.0f; }
}  // namespace cycles_scalar

template <typename Float, typename Spectrum>
class CyclesTexture final : public Texture<Float, Spectrum> {
public:
    MI_IMPORT_TYPES(Texture)
    using V3 = Color3f;
    using FloatStorage = DynamicBuffer<Float>;
    static constexpr int MaxImages = 8;
    static constexpr int RampSize = 256;

    struct Tok { int reg = -1; ScalarColor3f c = ScalarColor3f(0.f); std::string s; bool word = false; };
    struct Ins { std::string op; std::vector<Tok> t; };

    CyclesTexture(const Properties &props) : Texture(props) {
        m_source = props.get<std::string>("program");
        for (int k = 0; k < MaxImages; ++k)
            m_img[k] = props.get_texture<Texture>("img" + std::to_string(k), 0.f);
        m_preview = props.get_texture<Texture>("preview", .5f);
        m_has_flat = props.has_property("flat_value");
        m_flat_value = dr::opaque<Float>(props.get<ScalarFloat>("flat_value", .5f));   // data, not code: one callable for all
        m_bump_strength = props.get<ScalarFloat>("bump_strength", 1.f);
        m_bump_distance = props.get<ScalarFloat>("bump_distance", 1.f);
        // OPTICALNAV_CTEX_BUMP=0: a height's gradient is 0 (no relief), to measure what the three runs of a bump cost
        if (const char *e = std::getenv("OPTICALNAV_CTEX_BUMP"))
            m_bump_off = std::strcmp(e, "0") == 0;
        // its mean read now, on the host: a BSDF may ask for it while a frozen render records (a read of a device
        // value there fails the recording)
        m_mean = dr::slice(m_preview->mean());
        std::vector<ScalarFloat> ramps;
        {
            std::istringstream is(props.get<std::string>("ramps", std::string("")));
            ScalarFloat v;
            while (is >> v)
                ramps.push_back(v);
        }
        if (ramps.empty())
            ramps.assign(4 * RampSize, 0.f);
        m_n_ramps = (int) (ramps.size() / (4 * RampSize));
        m_ramps = dr::load<FloatStorage>(ramps.data(), ramps.size());
        parse();
    }

    void parse() {
        std::string src = m_source;
        size_t start = 0;
        while (start <= src.size()) {
            size_t end = src.find(';', start);
            if (end == std::string::npos)
                end = src.size();
            std::istringstream line(src.substr(start, end - start));
            start = end + 1;
            Ins ins;
            if (!(line >> ins.op))
                continue;
            std::string w;
            while (line >> w) {
                Tok t;
                if (w[0] == '%') {
                    t.reg = std::stoi(w.substr(1));
                    if (t.reg >= (int) m_prog.size())
                        Throw("cyclestex: instruction %zu reads %s before it is set", m_prog.size(), w);
                } else if (w[0] == '[') {
                    float x, y, z;
                    if (std::sscanf(w.c_str(), "[%f,%f,%f]", &x, &y, &z) != 3)
                        Throw("cyclestex: bad vector %s", w);
                    t.c = ScalarColor3f(x, y, z);
                } else if ((w[0] >= '0' && w[0] <= '9') || w[0] == '-' || w[0] == '.') {
                    t.c = ScalarColor3f(std::stof(w));
                } else {
                    t.s = w;
                    t.word = true;
                }
                ins.t.push_back(t);
            }
            m_prog.push_back(ins);
        }
        if (m_prog.empty())
            Throw("cyclestex: an empty program");
    }

    void traverse(TraversalCallback *cb) override {
        // preview first: an image it shares with img0 is listed under the first name only (the raster preview reads
        // ``preview.data``)
        cb->put("preview", m_preview, ParamFlags::NonDifferentiable);
        for (int k = 0; k < MaxImages; ++k)
            cb->put("img" + std::to_string(k), m_img[k], ParamFlags::NonDifferentiable);
        cb->put("ramps", m_ramps, ParamFlags::NonDifferentiable);
    }

    // ------------------------------------------------ Cycles' noise (kernel/svm/noise.h, fractal_noise.h, util/hash.h)
    static UInt32 rot(const UInt32 &x, int k) { return (x << k) | (x >> (32 - k)); }
    static void final_(UInt32 &a, UInt32 &b, UInt32 &c) {
        c ^= b; c -= rot(b, 14); a ^= c; a -= rot(c, 11); b ^= a; b -= rot(a, 25); c ^= b; c -= rot(b, 16);
        a ^= c; a -= rot(c, 4);  b ^= a; b -= rot(a, 14); c ^= b; c -= rot(b, 24);
    }
    static UInt32 hash2(const UInt32 &x, const UInt32 &y) {
        UInt32 a(0xdeadbeefu + (2u << 2) + 13u), b = a, c = a;
        b += y; a += x;
        final_(a, b, c);
        return c;
    }
    static UInt32 hash3(const UInt32 &x, const UInt32 &y, const UInt32 &z) {
        UInt32 a(0xdeadbeefu + (3u << 2) + 13u), b = a, c = a;
        c += z; b += y; a += x;
        final_(a, b, c);
        return c;
    }
    static Float floorfrac(const Float &x, UInt32 &i) {
        Float f = dr::floor(x);
        if constexpr (dr::is_jit_v<Float>)
            i = dr::reinterpret_array<UInt32>(Int32(f));
        else
            i = (uint32_t) (int32_t) f;
        return x - f;
    }
    static Float fade(const Float &t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }
    static Float negate_if(const Float &v, const UInt32 &bit) { return dr::select(bit != 0u, -v, v); }
    static Float grad2(UInt32 h, const Float &x, const Float &y) {
        h = h & 7u;
        Float u = dr::select(h < 4u, x, y);
        Float v = 2.f * dr::select(h < 4u, y, x);
        return negate_if(u, h & 1u) + negate_if(v, h & 2u);
    }
    static Float grad3(UInt32 h, const Float &x, const Float &y, const Float &z) {
        h = h & 15u;
        Float u = dr::select(h < 8u, x, y);
        Float vt = dr::select((h == 12u) || (h == 14u), x, z);
        Float v = dr::select(h < 4u, y, vt);
        return negate_if(u, h & 1u) + negate_if(v, h & 2u);
    }
    static Float perlin2(const Float &x, const Float &y) {
        UInt32 X, Y;
        Float fx = floorfrac(x, X), fy = floorfrac(y, Y);
        Float u = fade(fx), v = fade(fy);
        Float v0 = grad2(hash2(X, Y), fx, fy), v1 = grad2(hash2(X + 1u, Y), fx - 1.f, fy),
              v2 = grad2(hash2(X, Y + 1u), fx, fy - 1.f), v3 = grad2(hash2(X + 1u, Y + 1u), fx - 1.f, fy - 1.f);
        Float x1 = 1.f - u;
        return (1.f - v) * (v0 * x1 + v1 * u) + v * (v2 * x1 + v3 * u);
    }
    static Float perlin3(const Float &x, const Float &y, const Float &z) {
        UInt32 X, Y, Z;
        Float fx = floorfrac(x, X), fy = floorfrac(y, Y), fz = floorfrac(z, Z);
        Float u = fade(fx), v = fade(fy), w = fade(fz);
        Float v0 = grad3(hash3(X, Y, Z), fx, fy, fz);
        Float v1 = grad3(hash3(X + 1u, Y, Z), fx - 1.f, fy, fz);
        Float v2 = grad3(hash3(X, Y + 1u, Z), fx, fy - 1.f, fz);
        Float v3 = grad3(hash3(X + 1u, Y + 1u, Z), fx - 1.f, fy - 1.f, fz);
        Float v4 = grad3(hash3(X, Y, Z + 1u), fx, fy, fz - 1.f);
        Float v5 = grad3(hash3(X + 1u, Y, Z + 1u), fx - 1.f, fy, fz - 1.f);
        Float v6 = grad3(hash3(X, Y + 1u, Z + 1u), fx, fy - 1.f, fz - 1.f);
        Float v7 = grad3(hash3(X + 1u, Y + 1u, Z + 1u), fx - 1.f, fy - 1.f, fz - 1.f);
        Float x1 = 1.f - u, y1 = 1.f - v, z1 = 1.f - w;
        return z1 * (y1 * (v0 * x1 + v1 * u) + v * (v2 * x1 + v3 * u)) +
               w * (y1 * (v4 * x1 + v5 * u) + v * (v6 * x1 + v7 * u));
    }
    static Float wrap_coord(const Float &p) {   // fmod(p, 100000) + precision_correction (snoise_*d)
        Float corr = dr::select(dr::abs(p) >= 1000000.f, .5f, 0.f);
        return p - dr::trunc(p / 100000.f) * 100000.f + corr;
    }
    static Float snoise2(const Float &x, const Float &y) { return 0.6616f * perlin2(wrap_coord(x), wrap_coord(y)); }
    static Float snoise3(const V3 &p) { return 0.9820f * perlin3(wrap_coord(p.x()), wrap_coord(p.y()), wrap_coord(p.z())); }

    /// noise_fbm (fractal_noise.h), 2D or 3D: the octave loop runs while the kernel is traced (detail is a constant)
    static Float fbm(const V3 &p, int dims, float detail, float roughness, float lacunarity, bool normalize) {
        float fscale = 1.f, amp = 1.f, maxamp = 0.f;
        Float sum(0.f);
        auto sn = [&](float s) { return dims == 2 ? snoise2(p.x() * s, p.y() * s) : snoise3(p * s); };
        // An octave whose amplitude is under 1e-4 of the amplitudes before it moves the value by less than a display step and
        // is not evaluated (its share of the normalisation stays): GYEONGGI14_02's 13 bump heights of detail 14 at roughness
        // 0.0078 are 2 Perlin lookups instead of 15, three times a shading point.
        auto silent = [&](int i) { return i > 0 && amp < 1e-4f * maxamp; };
        for (int i = 0; i <= (int) detail; i++) {
            if (!silent(i))
                sum += sn(fscale) * amp;
            maxamp += amp;
            amp *= roughness;
            fscale *= lacunarity;
        }
        float rmd = detail - std::floor(detail);
        if (rmd != 0.f && silent(1))
            rmd = 0.f;
        if (rmd != 0.f) {
            Float t = sn(fscale);
            Float sum2 = sum + t * amp;
            return normalize ? dr::lerp(.5f * sum / maxamp + .5f, .5f * sum2 / (maxamp + amp) + .5f, rmd)
                             : dr::lerp(sum, sum2, rmd);
        }
        return normalize ? .5f * sum / maxamp + .5f : sum;
    }

    /// noise_texture_2d / 3d (noisetex.h), FBM: the value, or the colour (the value and two seeded copies)
    static V3 noise(V3 p, int dims, float detail, float roughness, float lacunarity, float distortion, bool normalize,
                    bool colour) {
        using namespace cycles_scalar;
        auto off = [&](float seed) {
            return dims == 2 ? V3(offset(seed, 0.f), offset(seed, 1.f), 0.f)
                             : V3(offset(seed, 0.f), offset(seed, 1.f), offset(seed, 2.f));
        };
        auto sn = [&](const V3 &q) { return dims == 2 ? snoise2(q.x(), q.y()) : snoise3(q); };
        if (dims == 2)
            p.z() = 0.f;
        if (distortion != 0.f) {
            V3 d(sn(p + off(0.f)) * distortion, sn(p + off(1.f)) * distortion,
                 dims == 2 ? Float(0.f) : sn(p + off(2.f)) * distortion);
            p += d;
        }
        Float value = fbm(p, dims, detail, roughness, lacunarity, normalize);
        if (!colour)
            return V3(value);
        float s1 = dims == 2 ? 2.f : 3.f, s2 = dims == 2 ? 3.f : 4.f;
        return V3(value, fbm(p + off(s1), dims, detail, roughness, lacunarity, normalize),
                  fbm(p + off(s2), dims, detail, roughness, lacunarity, normalize));
    }

    // ------------------------------------------------ colour helpers (util/color.h, kernel/svm/color_util.h)
    static V3 rgb_to_hsv(const V3 &rgb) {
        Float cmax = dr::maximum(rgb.x(), dr::maximum(rgb.y(), rgb.z()));
        Float cmin = dr::minimum(rgb.x(), dr::minimum(rgb.y(), rgb.z()));
        Float cdelta = cmax - cmin;
        Float s = dr::select(cmax != 0.f, cdelta / cmax, 0.f);
        V3 c = (V3(cmax) - rgb) / dr::select(cdelta != 0.f, cdelta, 1.f);
        Float h = dr::select(rgb.x() == cmax, c.z() - c.y(),
                             dr::select(rgb.y() == cmax, 2.f + c.x() - c.z(), 4.f + c.y() - c.x()));
        h /= 6.f;
        h = dr::select(h < 0.f, h + 1.f, h);
        h = dr::select(s != 0.f, h, 0.f);
        return V3(h, s, cmax);
    }
    static V3 hsv_to_rgb(const V3 &hsv) {
        Float h = dr::select(hsv.x() == 1.f, 0.f, hsv.x()) * 6.f, s = hsv.y(), v = hsv.z();
        Float i = dr::floor(h), f = h - i;
        Float p = v * (1.f - s), q = v * (1.f - s * f), t = v * (1.f - s * (1.f - f));
        V3 rgb = dr::select(i == 0.f, V3(v, t, p),
                 dr::select(i == 1.f, V3(q, v, p),
                 dr::select(i == 2.f, V3(p, v, t),
                 dr::select(i == 3.f, V3(p, q, v),
                 dr::select(i == 4.f, V3(t, p, v), V3(v, p, q))))));
        return dr::select(s != 0.f, rgb, V3(v));
    }
    static V3 interp(const V3 &a, const V3 &b, const Float &t) { return (1.f - t) * a + t * b; }

    static V3 mix(const std::string &kind, const Float &t, const V3 &c1, const V3 &c2) {
        const V3 one(1.f);
        Float tm = 1.f - t;
        if (kind == "MIX")       return interp(c1, c2, t);
        if (kind == "ADD")       return interp(c1, c1 + c2, t);
        if (kind == "MULTIPLY")  return interp(c1, c1 * c2, t);
        if (kind == "SCREEN")    return one - (V3(tm) + t * (one - c2)) * (one - c1);
        if (kind == "OVERLAY") {
            V3 lo = c1 * (V3(tm) + 2.f * t * c2), hi = one - (V3(tm) + 2.f * t * (one - c2)) * (one - c1);
            return dr::select(c1 < .5f, lo, hi);
        }
        if (kind == "SUBTRACT")  return interp(c1, c1 - c2, t);
        if (kind == "DIVIDE")    return dr::select(c2 != 0.f, tm * c1 + t * c1 / dr::select(c2 != 0.f, c2, 1.f), c1);
        if (kind == "DIFFERENCE")return interp(c1, dr::abs(c1 - c2), t);
        if (kind == "EXCLUSION") return dr::maximum(interp(c1, c1 + c2 - 2.f * c1 * c2, t), 0.f);
        if (kind == "DARKEN")    return interp(c1, dr::minimum(c1, c2), t);
        if (kind == "LIGHTEN")   return interp(c1, dr::maximum(c1, c2), t);
        if (kind == "DODGE") {
            V3 tmp = one - t * c2;
            V3 q = c1 / dr::select(tmp > 0.f, tmp, 1.f);
            V3 r = dr::select(tmp <= 0.f, one, dr::select(q > 1.f, one, q));
            return dr::select(c1 != 0.f, r, c1);
        }
        if (kind == "BURN") {
            V3 tmp = V3(tm) + t * c2;
            V3 q = one - (one - c1) / dr::select(tmp > 0.f, tmp, 1.f);
            return dr::select(tmp <= 0.f, V3(0.f), dr::clip(q, 0.f, 1.f));
        }
        if (kind == "HUE" || kind == "COLOR") {
            V3 hsv2 = rgb_to_hsv(c2), hsv = rgb_to_hsv(c1);
            hsv.x() = hsv2.x();
            if (kind == "COLOR")
                hsv.y() = hsv2.y();
            return dr::select(hsv2.y() != 0.f, interp(c1, hsv_to_rgb(hsv), t), c1);
        }
        if (kind == "SATURATION") {
            V3 hsv = rgb_to_hsv(c1), hsv2 = rgb_to_hsv(c2);
            V3 out = hsv;
            out.y() = tm * hsv.y() + t * hsv2.y();
            return dr::select(hsv.y() != 0.f, hsv_to_rgb(out), c1);
        }
        if (kind == "VALUE") {
            V3 hsv = rgb_to_hsv(c1), hsv2 = rgb_to_hsv(c2);
            hsv.z() = tm * hsv.z() + t * hsv2.z();
            return hsv_to_rgb(hsv);
        }
        if (kind == "SOFT_LIGHT") {
            V3 scr = one - (one - c2) * (one - c1);
            return tm * c1 + t * ((one - c1) * c2 * c1 + c1 * scr);
        }
        if (kind == "LINEAR_LIGHT") return c1 + t * (2.f * c2 - one);
        Throw("cyclestex: mix blend %s", kind);
    }

    // ------------------------------------------------ more of Cycles' textures (kernel/svm/brick.h, checker.h, gradient.h,
    // white_noise.h, wave.h, voronoi.h, magic.h; util/hash.h): straight-line arithmetic, no loops left in the kernel
    static void mix_(UInt32 &a, UInt32 &b, UInt32 &c) {
        a -= c; a ^= rot(c, 4);  c += b; b -= a; b ^= rot(a, 6);  a += c; c -= b; c ^= rot(b, 8);
        b += a; a -= c; a ^= rot(c, 16); c += b; b -= a; b ^= rot(a, 19); a += c; c -= b; c ^= rot(b, 4); b += a;
    }
    static UInt32 hash4(const UInt32 &x, const UInt32 &y, const UInt32 &z, const UInt32 &w) {
        UInt32 a(0xdeadbeefu + (4u << 2) + 13u), b = a, c = a;
        a += x; b += y; c += z;
        mix_(a, b, c);
        a += w;
        final_(a, b, c);
        return c;
    }
    static Float to_unit(const UInt32 &h) { return Float(h) * (1.0f / (float) 0xFFFFFFFFu); }
    static UInt32 bits(const Float &x) { return dr::reinterpret_array<UInt32>(x); }
    static Float hash_f3(const V3 &k) { return to_unit(hash3(bits(k.x()), bits(k.y()), bits(k.z()))); }
    static V3 hash_f3_3(const V3 &k) {
        return V3(hash_f3(k), to_unit(hash4(bits(k.x()), bits(k.y()), bits(k.z()), bits(Float(1.f)))),
                  to_unit(hash4(bits(k.x()), bits(k.y()), bits(k.z()), bits(Float(2.f)))));
    }
    static V3 hash_i3_3(const Int32 &x, const Int32 &y, const Int32 &z) {
        UInt32 ux = dr::reinterpret_array<UInt32>(x), uy = dr::reinterpret_array<UInt32>(y), uz = dr::reinterpret_array<UInt32>(z);
        return V3(to_unit(hash3(ux, uy, uz)), to_unit(hash4(ux, uy, uz, UInt32(1u))), to_unit(hash4(ux, uy, uz, UInt32(2u))));
    }
    static Int32 tmod(const Int32 &a, int b) { return a - (a / b) * b; }   // C's %, as Cycles' int arithmetic

    static Float brick_noise(const UInt32 &n0) {
        UInt32 n = (n0 + 1013u) & 0x7fffffffu;
        n = (n >> 13) ^ n;
        UInt32 nn = (n * (n * n * 60493u + 19990303u) + 1376312589u) & 0x7fffffffu;
        return .5f * (Float(nn) / 1073741824.f);
    }
    /// svm_brick: (tint, mortar)
    static std::pair<Float, Float> brick(const V3 &p, const Float &mortar_size, const Float &mortar_smooth, const Float &bias,
                                         Float brick_width, const Float &row_height, float offset_amount, int offset_freq,
                                         float squash_amount, int squash_freq) {
        Int32 rownum = Int32(dr::floor(p.y() / row_height));
        Float offset(0.f);
        if (offset_freq && squash_freq) {
            brick_width *= dr::select(tmod(rownum, squash_freq) != 0, 1.f, squash_amount);
            offset = dr::select(tmod(rownum, offset_freq) != 0, 0.f, brick_width * offset_amount);
        }
        Int32 bricknum = Int32(dr::floor((p.x() + offset) / brick_width));
        Float x = (p.x() + offset) - brick_width * Float(bricknum), y = p.y() - row_height * Float(rownum);
        UInt32 seed = dr::reinterpret_array<UInt32>((rownum << 16) + (bricknum & 0xFFFF));
        Float tint = dr::clip(brick_noise(seed) + bias, 0.f, 1.f);
        Float min_dist = dr::minimum(dr::minimum(x, y), dr::minimum(brick_width - x, row_height - y));
        Float md = 1.f - min_dist / dr::select(mortar_size != 0.f, mortar_size, 1.f);
        Float t = md / dr::select(mortar_smooth != 0.f, mortar_smooth, 1.f);
        Float smooth = dr::select(md < mortar_smooth, t * t * (3.f - 2.f * t), 1.f);
        Float mortar = dr::select(min_dist >= mortar_size, 0.f, dr::select(mortar_smooth == 0.f, 1.f, smooth));
        return { tint, mortar };
    }
    static Float checker(V3 p) {
        p = (p + 1e-6f) * 0.999999f;
        Int32 xi = dr::abs(Int32(dr::floor(p.x()))), yi = dr::abs(Int32(dr::floor(p.y()))), zi = dr::abs(Int32(dr::floor(p.z())));
        Mask same = (xi & 1) == (yi & 1), odd_z = (zi & 1) != 0;
        return dr::select(!(same ^ odd_z), 1.f, 0.f);
    }
    static Float gradient(const V3 &p, const std::string &type) {
        Float x = p.x(), y = p.y(), len = dr::sqrt(p.x() * p.x() + p.y() * p.y() + p.z() * p.z());
        Float r;
        if (type == "LINEAR") r = x;
        else if (type == "QUADRATIC") { Float q = dr::maximum(x, 0.f); r = q * q; }
        else if (type == "EASING") { Float q = dr::clip(x, 0.f, 1.f), t = q * q; r = 3.f * t - 2.f * t * q; }
        else if (type == "DIAGONAL") r = (x + y) * .5f;
        else if (type == "RADIAL") r = dr::atan2(y, x) / (2.f * dr::Pi<float>) + .5f;
        else if (type == "QUADRATIC_SPHERE") { Float q = dr::maximum(1.f - len, 0.f); r = q * q; }
        else r = dr::maximum(1.f - len, 0.f);   // SPHERICAL
        return dr::clip(r, 0.f, 1.f);
    }
    static Float wave(V3 p, const std::string &type, const std::string &dir, const std::string &profile, const Float &distortion,
                      float detail, const Float &dscale, float droughness, const Float &phase) {
        p = (p + 1e-6f) * 0.999999f;
        Float n;
        if (type == "BANDS") {
            if (dir == "X") n = p.x() * 20.f;
            else if (dir == "Y") n = p.y() * 20.f;
            else if (dir == "Z") n = p.z() * 20.f;
            else n = (p.x() + p.y() + p.z()) * 10.f;
        } else {
            V3 rp = p;
            if (dir == "X") rp.x() = 0.f;
            else if (dir == "Y") rp.y() = 0.f;
            else if (dir == "Z") rp.z() = 0.f;
            n = dr::sqrt(rp.x() * rp.x() + rp.y() * rp.y() + rp.z() * rp.z()) * 20.f;
        }
        n += phase;
        n += distortion * (fbm(p * dscale, 3, detail, droughness, 2.f, true) * 2.f - 1.f);
        if (profile == "SAW") { n /= 2.f * dr::Pi<float>; return n - dr::floor(n); }
        if (profile == "TRI") { n /= 2.f * dr::Pi<float>; return dr::abs(n - dr::floor(n + .5f)) * 2.f; }
        return .5f + .5f * dr::sin(n - .5f * dr::Pi<float>);
    }
    /// voronoi F1 (3D, or 2D with z = 0): (distance, colour, position)
    static void voronoi(const V3 &coord, const Float &randomness, const std::string &metric, int dims,
                        Float &dist, V3 &colour, V3 &pos) {
        V3 cell = dr::floor(coord), local = coord - cell;
        Int32 cx = Int32(cell.x()), cy = Int32(cell.y()), cz = Int32(cell.z());
        Float best(1e30f);
        V3 best_off(0.f), best_pt(0.f);
        int kz0 = dims == 2 ? 0 : -1, kz1 = dims == 2 ? 0 : 1;
        for (int k = kz0; k <= kz1; ++k)
            for (int j = -1; j <= 1; ++j)
                for (int i = -1; i <= 1; ++i) {
                    V3 off((float) i, (float) j, (float) k);
                    V3 h = hash_i3_3(cx + i, cy + j, cz + k);
                    if (dims == 2) h.z() = 0.f;
                    V3 pt = off + h * randomness;
                    V3 d = pt - local;
                    Float dd;
                    if (metric == "MANHATTAN") dd = dr::abs(d.x()) + dr::abs(d.y()) + dr::abs(d.z());
                    else if (metric == "CHEBYCHEV") dd = dr::maximum(dr::abs(d.x()), dr::maximum(dr::abs(d.y()), dr::abs(d.z())));
                    else dd = dr::sqrt(d.x() * d.x() + d.y() * d.y() + d.z() * d.z());
                    auto closer = dd < best;
                    best = dr::select(closer, dd, best);
                    best_off = dr::select(closer, off, best_off);
                    best_pt = dr::select(closer, pt, best_pt);
                }
        dist = best;
        colour = hash_i3_3(cx + Int32(best_off.x()), cy + Int32(best_off.y()), cz + Int32(best_off.z()));
        if (dims == 2) colour.z() = to_unit(hash4(dr::reinterpret_array<UInt32>(cx + Int32(best_off.x())),
                                                  dr::reinterpret_array<UInt32>(cy + Int32(best_off.y())), UInt32(0u), UInt32(2u)));
        pos = best_pt + cell;
    }
    static V3 magic(V3 p, int n, const Float &distortion) {
        float m = 4.f * dr::Pi<float>;
        p = p - dr::trunc(p / m) * m;
        Float x = dr::sin((p.x() + p.y() + p.z()) * 5.f), y = dr::cos((-p.x() + p.y() - p.z()) * 5.f),
              z = -dr::cos((-p.x() - p.y() + p.z()) * 5.f);
        if (n > 0) {
            x *= distortion; y *= distortion; z *= distortion;
            y = -dr::cos(x - y + z) * distortion;
            if (n > 1) { x = dr::cos(x - y - z) * distortion;
            if (n > 2) { z = dr::sin(-x - y - z) * distortion;
            if (n > 3) { x = -dr::cos(-x + y - z) * distortion;
            if (n > 4) { y = -dr::sin(-x + y + z) * distortion;
            if (n > 5) { y = -dr::cos(-x + y + z) * distortion;
            if (n > 6) { x = dr::cos(x + y + z) * distortion;
            if (n > 7) { z = dr::sin(x + y - z) * distortion;
            if (n > 8) { x = -dr::cos(-x - y + z) * distortion;
            if (n > 9) { y = -dr::sin(x - y + z) * distortion; } } } } } } } } }
        }
        Float d2 = dr::select(distortion != 0.f, distortion * 2.f, 1.f);
        return V3(.5f - x / d2, .5f - y / d2, .5f - z / d2);
    }

    static Float smoothstep(float e0, float e1, const Float &x) {
        Float t = (x - e0) / (e1 - e0);
        return dr::select(x < e0, 0.f, dr::select(x >= e1, 1.f, (3.f - 2.f * t) * t * t));
    }

    static V3 math(const std::string &op, const V3 &a, const V3 &b, const V3 &c) {
        auto safe = [](const V3 &d) { return dr::select(d != 0.f, d, 1.f); };
        if (op == "ADD") return a + b;
        if (op == "SUBTRACT") return a - b;
        if (op == "MULTIPLY") return a * b;
        if (op == "DIVIDE") return dr::select(b != 0.f, a / safe(b), 0.f);
        if (op == "MULTIPLY_ADD") return a * b + c;
        if (op == "POWER") {   // safe_powf: a negative base needs an integer exponent
            V3 r = dr::pow(dr::abs(a), b);
            V3 odd = b - 2.f * dr::floor(b * .5f);
            r = dr::select((a < 0.f) && (odd == 1.f), -r, r);
            return dr::select((a < 0.f) && (b != dr::floor(b)), 0.f, r);
        }
        if (op == "LOGARITHM") return dr::select((a > 0.f) && (b > 0.f), dr::log(dr::maximum(a, 1e-30f)) / dr::log(dr::select(b > 0.f, b, 2.f)), 0.f);
        if (op == "SQRT") return dr::select(a > 0.f, dr::sqrt(dr::maximum(a, 0.f)), 0.f);
        if (op == "INVERSE_SQRT") return dr::select(a > 0.f, dr::rsqrt(dr::maximum(a, 1e-30f)), 0.f);
        if (op == "ABSOLUTE") return dr::abs(a);
        if (op == "EXPONENT") return dr::exp(a);
        if (op == "MINIMUM") return dr::minimum(a, b);
        if (op == "MAXIMUM") return dr::maximum(a, b);
        if (op == "LESS_THAN") return dr::select(a < b, 1.f, 0.f);
        if (op == "GREATER_THAN") return dr::select(a > b, 1.f, 0.f);
        if (op == "SIGN") return dr::select(a > 0.f, 1.f, dr::select(a < 0.f, -1.f, 0.f));
        if (op == "COMPARE") return dr::select(dr::abs(a - b) <= dr::maximum(c, 1e-5f), 1.f, 0.f);
        if (op == "ROUND") return dr::floor(a + .5f);
        if (op == "FLOOR") return dr::floor(a);
        if (op == "CEIL") return dr::ceil(a);
        if (op == "TRUNC") return dr::trunc(a);
        if (op == "FRACT") return a - dr::floor(a);
        if (op == "MODULO") return dr::select(b != 0.f, a - dr::trunc(a / safe(b)) * b, 0.f);
        if (op == "FLOORED_MODULO") return dr::select(b != 0.f, a - dr::floor(a / safe(b)) * b, 0.f);
        if (op == "SNAP") return dr::select(b != 0.f, dr::floor(a / safe(b)) * b, 0.f);
        if (op == "PINGPONG") {
            V3 f = (a - b) / safe(b * 2.f);
            return dr::select(b != 0.f, dr::abs((f - dr::floor(f)) * b * 2.f - b), 0.f);
        }
        if (op == "SINE") return dr::sin(a);
        if (op == "COSINE") return dr::cos(a);
        if (op == "TANGENT") return dr::tan(a);
        // Cycles' safe_asinf / safe_acosf: outside [-1, 1] the end values
        if (op == "ARCSINE") return dr::asin(dr::clip(a, -1.f, 1.f));
        if (op == "ARCCOSINE") return dr::acos(dr::clip(a, -1.f, 1.f));
        if (op == "ARCTANGENT") return dr::atan(a);
        if (op == "ARCTAN2") return dr::atan2(a, b);
        if (op == "SINH") return (dr::exp(a) - dr::exp(-a)) * .5f;
        if (op == "COSH") return (dr::exp(a) + dr::exp(-a)) * .5f;
        if (op == "TANH") return dr::tanh(a);
        if (op == "SMOOTH_MIN" || op == "SMOOTH_MAX") {   // smoothminf; smooth max = -smoothmin(-a, -b, c)
            V3 s = op == "SMOOTH_MIN" ? V3(1.f) : V3(-1.f), x = a * s, y = b * s;
            V3 h = dr::maximum(c - dr::abs(x - y), 0.f) / dr::select(c != 0.f, c, 1.f);
            V3 m = dr::select(c != 0.f, dr::minimum(x, y) - h * h * h * c * (1.f / 6.f), dr::minimum(x, y));
            return m * s;
        }
        if (op == "WRAP") { V3 r = b - c; return dr::select(r != 0.f, a - r * dr::floor((a - c) / safe(r)), c); }
        if (op == "RADIANS") return a * (dr::Pi<float> / 180.f);
        if (op == "DEGREES") return a * (180.f / dr::Pi<float>);
        Throw("cyclestex: math %s", op);
    }

    // ------------------------------------------------ the program
    V3 run(const SurfaceInteraction3f &si, Mask active) const {
        std::vector<V3> r;
        r.reserve(m_prog.size());
        for (const Ins &ins : m_prog) {
            const auto &t = ins.t;
            auto a = [&](size_t i) -> V3 { return t.at(i).reg >= 0 ? r[t[i].reg] : V3(t.at(i).c); };
            auto n = [&](size_t i) -> float { return t.at(i).c.x(); };
            auto f = [&](size_t i) -> Float { return a(i).x(); };
            const std::string &op = ins.op;
            V3 out;
            if (op == "orco" || op == "attr") {
                std::string name = op == "orco" ? std::string("vertex_orco") : "vertex_" + t.at(0).s;
                V3 fallback = op == "orco" ? V3(si.p) : V3(0.f);
                if constexpr (dr::is_jit_v<Float>) {
                    // one dispatch: a mesh without the attribute gives 0 (Cycles' value for a missing attribute)
                    out = si.shape->eval_attribute_3(name, si, active);
                    if (op == "orco")
                        out = dr::select(out == V3(0.f), fallback, out);
                } else {
                    out = (si.shape && si.shape->has_attribute(name, active)) ? si.shape->eval_attribute_3(name, si, active)
                                                                              : fallback;
                }
            } else if (op == "opos") {     // m00 .. m22 t0 t1 t2: the hit position through the object's inverse transform
                // (the converter folds Object / Generated coordinates in per object: no per-mesh attribute read, which
                // is a dispatch over every shape of the scene at each lookup)
                Point3f q = si.p;
                out = V3(n(0) * q.x() + n(1) * q.y() + n(2) * q.z() + n(9),
                         n(3) * q.x() + n(4) * q.y() + n(5) * q.z() + n(10),
                         n(6) * q.x() + n(7) * q.y() + n(8) * q.z() + n(11));
            } else if (op == "uv") {
                out = V3(si.uv.x(), si.uv.y(), 0.f);
            } else if (op == "pos") {
                out = V3(si.p);
            } else if (op == "const") {
                out = a(0);
            } else if (op == "affine") {   // x, m00 m01 m02 m10 .. m22, t0 t1 t2
                V3 x = a(0);
                out = V3(n(1) * x.x() + n(2) * x.y() + n(3) * x.z() + n(10),
                         n(4) * x.x() + n(5) * x.y() + n(6) * x.z() + n(11),
                         n(7) * x.x() + n(8) * x.y() + n(9) * x.z() + n(12));
            } else if (op == "noise") {    // x dims detail roughness lacunarity distortion normalize colour (x already scaled)
                out = noise(a(0), (int) n(1), dr::clip(n(2), 0.f, 15.f), std::max(n(3), 0.f), n(4), n(5), n(6) != 0.f,
                            n(7) != 0.f);
            } else if (op == "math") {     // OP a b c
                out = math(t.at(0).s, a(1), a(2), a(3));
            } else if (op == "sat") {
                out = dr::clip(a(0), 0.f, 1.f);
            } else if (op == "clamp") {    // x lo hi (Cycles' MINMAX)
                out = dr::minimum(dr::maximum(a(0), a(1)), a(2));
            } else if (op == "maprange") { // x fmin fmax tmin tmax steps type(0 linear 1 stepped 2 smooth 3 smoother)
                Float x = f(0), fmin = f(1), fmax = f(2), tmin = f(3), tmax = f(4), steps = f(5);
                int type = (int) n(6);
                Float fac = (x - fmin) / dr::select(fmax != fmin, fmax - fmin, 1.f);
                if (type == 1)
                    fac = dr::select(steps > 0.f, dr::floor(fac * (steps + 1.f)) / dr::select(steps > 0.f, steps, 1.f), 0.f);
                else if (type >= 2) {   // edges are constants here (the converter falls back otherwise)
                    float e0 = n(1), e1 = n(2);
                    auto st = [&](float lo, float hi) -> Float {
                        if (type == 2)
                            return smoothstep(lo, hi, x);
                        Float u = dr::clip((x - lo) / (hi - lo), 0.f, 1.f);
                        return u * u * u * (u * (u * 6.f - 15.f) + 10.f);
                    };
                    fac = e0 > e1 ? 1.f - st(e1, e0) : st(e0, e1);
                }
                out = V3(dr::select(fmax != fmin, tmin + fac * (tmax - tmin), 0.f));
            } else if (op == "mix") {      // BLEND fac a b clamp_result
                out = mix(t.at(0).s, f(1), a(2), a(3));
                if (n(4) != 0.f)
                    out = dr::clip(out, 0.f, 1.f);
            } else if (op == "lerp") {     // fac a b (a vector fac mixes per channel)
                V3 fac = a(0);
                out = a(1) + fac * (a(2) - a(1));
            } else if (op == "ramp" || op == "ramp_a") {   // x table interpolate
                int k = (int) n(1);
                bool lin = n(2) != 0.f;
                Float x = dr::clip(f(0), 0.f, 1.f) * (RampSize - 1);
                Int32 i = dr::clip(Int32(x), 0, RampSize - 1);
                Float w = x - Float(i);
                Int32 j = dr::minimum(i + 1, RampSize - 1);
                UInt32 base = UInt32(k * RampSize * 4);
                auto at = [&](const Int32 &idx, int ch) {
                    return dr::gather<Float>(m_ramps, base + UInt32(idx) * 4u + (uint32_t) ch, active);
                };
                auto chan = [&](int ch) { return lin ? dr::select(w > 0.f, (1.f - w) * at(i, ch) + w * at(j, ch), at(i, ch)) : at(i, ch); };
                out = op == "ramp" ? V3(chan(0), chan(1), chan(2)) : V3(chan(3));
            } else if (op == "hsv") {      // hue sat val fac colour
                V3 in = a(4), c = rgb_to_hsv(in);
                Float h = c.x() + f(0) + .5f;
                c.x() = h - dr::trunc(h);   // fmodf of a positive number
                c.y() = dr::clip(c.y() * f(1), 0.f, 1.f);
                c.z() = c.z() * f(2);
                c = hsv_to_rgb(c);
                Float fac = f(3);
                out = dr::maximum(fac * c + (1.f - fac) * in, 0.f);
            } else if (op == "gray") {     // linear_rgb_to_gray (Rec. 709)
                V3 c = a(0);
                out = V3(0.2126729f * c.x() + 0.7151522f * c.y() + 0.0721750f * c.z());
            } else if (op == "avg") {
                V3 c = a(0);
                out = V3((c.x() + c.y() + c.z()) * (1.f / 3.f));
            } else if (op == "sep") {
                out = V3(a(0)[(int) n(1)]);
            } else if (op == "comb") {
                out = V3(f(0), f(1), f(2));
            } else if (op == "img") {
                // eval, not eval_3: a single-channel image (a roughness map) is broadcast, where eval_3 throws
                UnpolarizedSpectrum v = m_img[(int) n(0)]->eval(si, active);
                if constexpr (is_rgbn_v<Spectrum>)
                    out = V3(v[0], v[1], v[2]);
                else if constexpr (is_monochromatic_v<Spectrum>)
                    out = V3(v[0]);
                else
                    out = V3(v);
            } else if (op == "imgat") {    // x k: image k at the uv (x, y) of a computed vector (a triplanar or projected lookup)
                SurfaceInteraction3f si2(si);
                V3 x = a(0);
                si2.uv = Point2f(x.x(), x.y());
                UnpolarizedSpectrum v = m_img[(int) n(1)]->eval(si2, active);
                if constexpr (is_rgbn_v<Spectrum>)
                    out = V3(v[0], v[1], v[2]);
                else if constexpr (is_monochromatic_v<Spectrum>)
                    out = V3(v[0]);
                else
                    out = V3(v);
            } else if (op == "nrm") {      // the shading normal (Mitsuba world; the converter turns it into Blender's)
                out = V3(si.sh_frame.n);
            } else if (op == "invert") {   // fac colour
                V3 c = a(1);
                out = interp(c, V3(1.f) - c, f(0));
            } else if (op == "gamma") {
                V3 c = a(0);
                out = dr::select(c > 0.f, dr::pow(dr::maximum(c, 1e-30f), a(1)), c);
            } else if (op == "bc") {       // colour bright contrast
                Float ca = 1.f + f(2), cb = f(1) - f(2) * .5f;
                out = dr::maximum(ca * a(0) + cb, 0.f);
            } else if (op == "vadd") { out = a(0) + a(1);
            } else if (op == "vsub") { out = a(0) - a(1);
            } else if (op == "vmul") { out = a(0) * a(1);
            } else if (op == "vscale") { out = a(0) * f(1);
            } else if (op == "vlength") { V3 c = a(0); out = V3(dr::sqrt(c.x() * c.x() + c.y() * c.y() + c.z() * c.z()));
            } else if (op == "vdot") { V3 c = a(0), d = a(1); out = V3(c.x() * d.x() + c.y() * d.y() + c.z() * d.z());
            } else if (op == "brick") {    // x c1 c2 mortar scale msize msmooth bias bwidth rheight offset offfreq squash sqfreq fac
                auto [tint, mortar] = brick(a(0) * f(4), f(5), f(6), f(7), f(8), f(9), n(10), (int) n(11), n(12), (int) n(13));
                V3 c1 = dr::select(mortar != 1.f, (1.f - tint) * a(1) + tint * a(2), a(1));
                out = n(14) != 0.f ? V3(mortar) : (1.f - mortar) * c1 + mortar * a(3);
            } else if (op == "checker") {  // x c1 c2 scale fac
                Float fc = checker(a(0) * f(3));
                out = n(4) != 0.f ? V3(fc) : dr::select(fc == 1.f, a(1), a(2));
            } else if (op == "gradient") { // x TYPE
                out = V3(gradient(a(0), t.at(1).s));
            } else if (op == "whitenoise") { // x colour
                out = n(1) != 0.f ? hash_f3_3(a(0)) : V3(hash_f3(a(0)));
            } else if (op == "wave") {     // x scale distortion detail dscale droughness phase TYPE DIR PROFILE
                out = V3(wave(a(0) * f(1), t.at(7).s, t.at(8).s, t.at(9).s, f(2), dr::clip(n(3), 0.f, 15.f), f(4),
                              std::max(n(5), 0.f), f(6)));
            } else if (op == "voronoi") {  // x scale randomness METRIC OUT dims
                Float dist; V3 col, pos;
                voronoi(a(0) * f(1), dr::clip(f(2), 0.f, 1.f), t.at(3).s, (int) n(5), dist, col, pos);
                const std::string &which = t.at(4).s;
                out = which == "dist" ? V3(dist) : which == "color" ? col : pos;
            } else if (op == "magic") {    // x scale depth distortion fac
                V3 c = magic(a(0) * f(1), (int) n(2), f(3));
                out = n(4) != 0.f ? V3((c.x() + c.y() + c.z()) * (1.f / 3.f)) : c;
            } else {
                Throw("cyclestex: unknown instruction %s", op);
            }
            r.push_back(out);
        }
        return r.back();
    }

    UnpolarizedSpectrum eval(const SurfaceInteraction3f &si, Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::TextureEvaluate, active);
        V3 c = run(si, active);
        if constexpr (is_rgbn_v<Spectrum>)
            return rgb_to_color<UnpolarizedSpectrum>(c);
        else if constexpr (is_monochromatic_v<Spectrum>)
            return UnpolarizedSpectrum(luminance(c));
        else if constexpr (is_rgb_v<Spectrum>)
            return c;
        else
            Throw("cyclestex: spectral variants are not supported");
    }

    Color3f eval_3(const SurfaceInteraction3f &si, Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::TextureEvaluate, active);
        return run(si, active);
    }

    Float eval_1(const SurfaceInteraction3f &si, Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::TextureEvaluate, active);
        if (m_has_flat && flat_trace())
            return m_flat_value;
        return run(si, active).x();   // a float socket's program ends broadcast (the converter adds gray / avg)
    }
    /// Read while a render is traced: that recording then holds no program behind a roughness with a flat value at all
    static bool flat_trace() {
        const char *e = std::getenv("OPTICALNAV_CTEX_FLAT");
        return e && std::strcmp(e, "1") == 0;
    }

    /// The height's gradient over (u, v) for Mitsuba's ``bumpmap``: the program again 1 cm along dp_du and along dp_dv
    /// (its position and uv moved together: a world-position, Object or uv pattern all follow), as Cycles' bump takes the
    /// height's differentials. Three runs of the program, for a bump's height only.
    Vector2f eval_1_grad(const SurfaceInteraction3f &si, Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::TextureEvaluate, active);
        if (m_bump_off)
            return Vector2f(0.f);
        Float h0 = run(si, active).x();
        // a step near a pixel's footprint on a wall a few metres away (1.5 mm made a brick edge's slope near vertical: black)
        Float eu = 1e-2f / dr::maximum(dr::norm(si.dp_du), 1e-6f), ev = 1e-2f / dr::maximum(dr::norm(si.dp_dv), 1e-6f);
        SurfaceInteraction3f su(si), sv(si);
        su.p = dr::fmadd(si.dp_du, eu, si.p);
        su.uv.x() += eu;
        sv.p = dr::fmadd(si.dp_dv, ev, si.p);
        sv.uv.y() += ev;
        Float hu = run(su, active).x(), hv = run(sv, active).x();
        Float gu = (hu - h0) / eu * m_bump_distance, gv = (hv - h0) / ev * m_bump_distance;   // metres of height per uv
        if (m_bump_strength >= 1.f)
            return Vector2f(gu, gv);
        // Cycles' Bump: the bumped normal mixed with the surface's by Strength, n' = normalize(s n_b + (1 - s) n); as a
        // slope: tan' = s g / ((1 - s) sqrt(1 + g^2) + s), g the slope per metre (a strength under 1 caps how far it tilts)
        Float mu = gu / dr::maximum(dr::norm(si.dp_du), 1e-6f), mv = gv / dr::maximum(dr::norm(si.dp_dv), 1e-6f);
        float st = std::max(m_bump_strength, 0.f);
        Float k = st / ((1.f - st) * dr::sqrt(1.f + mu * mu + mv * mv) + st);
        return Vector2f(k * gu, k * gv);
    }

    Float mean() const override { return Float(m_mean); }
    bool m_bump_off = false;   // OPTICALNAV_CTEX_BUMP=0 (a measurement)
    ScalarFloat m_bump_strength = 1.f, m_bump_distance = 1.f;   // a Bump node's Strength and Distance (eval_1_grad)
    bool is_spatially_varying() const override { return true; }

    std::string to_string() const override {
        std::ostringstream oss;
        oss << "CyclesTexture[" << m_prog.size() << " instructions, " << m_n_ramps << " ramps]";
        return oss.str();
    }

    MI_DECLARE_CLASS(CyclesTexture)
protected:
    std::string m_source;
    std::vector<Ins> m_prog;
    ref<Texture> m_img[MaxImages];
    ref<Texture> m_preview;
    bool m_has_flat = false;
    Float m_flat_value;
    FloatStorage m_ramps;
    int m_n_ramps = 0;
    ScalarFloat m_mean = .5f;

    /// A named texture is one of the scene's own (a top-level ``ctex_img_k``, a preview by ``<ref>``): the scene traverses
    /// it already, and a frozen function's input reached again by another path is copied. Every program sharing an image
    /// copied it once more (PH56: past 20 GB of GPU memory at its first recording); only inline textures are traversed here.
    static bool scene_level(const Texture *t) {
        if (!t)
            return true;
        std::string_view id = t->id();
        return !id.empty() && !string::starts_with(id, "_unnamed_");
    }

    void traverse_1_cb_ro(void *payload, drjit::detail::traverse_callback_ro fn) const override {
        if (!jit_flag(JitFlag::EnableObjectTraversal))
            return;
        Texture::traverse_1_cb_ro(payload, fn);
        for (size_t k = 0; k < MaxImages; ++k)
            if (!scene_level(m_img[k].get()))
                drjit::traverse_1_fn_ro(m_img[k], payload, fn);
        if (!scene_level(m_preview.get()))
            drjit::traverse_1_fn_ro(m_preview, payload, fn);
        if (m_has_flat)
            drjit::traverse_1_fn_ro(m_flat_value, payload, fn);
        drjit::traverse_1_fn_ro(m_ramps, payload, fn);
    }

    void traverse_1_cb_rw(void *payload, drjit::detail::traverse_callback_rw fn) override {
        if (!jit_flag(JitFlag::EnableObjectTraversal))
            return;
        Texture::traverse_1_cb_rw(payload, fn);
        for (size_t k = 0; k < MaxImages; ++k)
            if (!scene_level(m_img[k].get()))
                drjit::traverse_1_fn_rw(m_img[k], payload, fn);
        if (!scene_level(m_preview.get()))
            drjit::traverse_1_fn_rw(m_preview, payload, fn);
        if (m_has_flat)
            drjit::traverse_1_fn_rw(m_flat_value, payload, fn);
        drjit::traverse_1_fn_rw(m_ramps, payload, fn);
    }
};

MI_EXPORT_PLUGIN(CyclesTexture)
NAMESPACE_END(mitsuba)
