/***************************************************************************
 # Copyright (c) 2015-24, NVIDIA CORPORATION. All rights reserved.
 #
 # Redistribution and use in source and binary forms, with or without
 # modification, are permitted provided that the following conditions
 # are met:
 #  * Redistributions of source code must retain the above copyright
 #    notice, this list of conditions and the following disclaimer.
 #  * Redistributions in binary form must reproduce the above copyright
 #    notice, this list of conditions and the following disclaimer in the
 #    documentation and/or other materials provided with the distribution.
 #  * Neither the name of NVIDIA CORPORATION nor the names of its
 #    contributors may be used to endorse or promote products derived
 #    from this software without specific prior written permission.
 #
 # THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS "AS IS" AND ANY
 # EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 # IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 # PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 # CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 # EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 # PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 # PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 # OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 # (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 # OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************/

/**
 * Minimal path tracer.
 *
 * The purpose is to use it for validation of more complex renderers.
 * The implementation here should be kept as simple/naive as possible.
 *
 * At each hit point (including the primary hit loaded from the V-buffer),
 * analytic light sources (point, directional) are sampled uniformly using
 * 1 shadow ray, and 1 scatter ray is traced to sample the hemisphere.
 * At hit/miss the scatter ray includes light from emissive surface and
 * the environment map, respectively. Traversal stops at a fixed path length.
 *
 * Each type of light (analytic, emissive, env map) can be individually
 * enabled/disabled from the host. This clutters the code a bit, but it is
 * important as not all other renderes may support all three light types.
 *
 * The host sets the following defines:
 *
 * MAX_BOUNCES             Maximum number of indirect bounces (0 means no indirect).
 * COMPUTE_DIRECT          Nonzero if direct illumination should be included.
 * USE_IMPORTANCE_SAMPLING Nonzero if importance sampling should be used for sampling materials.
 * USE_ANALYTIC_LIGHTS     Nonzero if Falcor's analytic lights should be used.
 * USE_EMISSIVE_LIGHTS     Nonzero if emissive geometry should be used as lights.
 * USE_ENV_LIGHT           Nonzero if env map is available and should be used as light source.
 * USE_ENV_BACKGROUND      Nonzero if env map is available and should be used as background.
 * is_valid_<name>         1 if optional I/O buffer with this name should be used.
 */

#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"

import Scene.Raytracing;
import Scene.Intersection;
import Utils.Math.MathHelpers;
import Utils.Geometry.GeometryHelpers;
import Utils.Sampling.SampleGenerator;
import Rendering.Lights.LightHelpers;
import Rendering.Lights.EnvMapSampler;
import Rendering.Lights.EmissiveLightSampler;
#include "CyclesNodes.slang"

cbuffer CB
{
    uint gFrameCount;    // Frame count since scene was loaded.
    uint gPRNGDimension; // First available PRNG dimension.
    float gEnvNir;       // opticalnav: the sky's NIR = gEnvNir x its luminance (server NIR_DEFAULTS daylight)
    float gClampIndirect; // opticalnav: Cycles' Clamp Indirect on the RGB lanes (0: off)
    uint gDebug;         // opticalnav: debug views (OpticalNavPT.h mDebug)
}
StructuredBuffer<float4> gOnMat;  // opticalnav: 12 float4 a material (to_falcor.py onmat)
static const uint kOnRows = 12;
StructuredBuffer<float> gLightNir; // opticalnav: NIR level of each analytic light
EnvMapSampler gEnvMapSampler;           // opticalnav: sky NEE (Mitsuba samples the envmap emitter too)
EmissiveLightSampler gEmissiveSampler;  // opticalnav: emissive-triangle NEE (power-weighted)

// Inputs
Texture2D<PackedHitInfo> gVBuffer;
Texture2D<float4> gViewW; // Optional

// Outputs
RWTexture2D<float4> gOutputColor;

// Static configuration based on defines set from the host.
#define is_valid(name) (is_valid_##name != 0)
static const uint kMaxBounces = MAX_BOUNCES;
static const bool kComputeDirect = COMPUTE_DIRECT;
static const bool kUseImportanceSampling = USE_IMPORTANCE_SAMPLING;
static const bool kUseAnalyticLights = USE_ANALYTIC_LIGHTS;
static const bool kUseEmissiveLights = USE_EMISSIVE_LIGHTS;
static const bool kUseEnvLight = USE_ENV_LIGHT;
static const bool kUseEnvBackground = USE_ENV_BACKGROUND;
static const float3 kDefaultBackgroundColor = float3(0, 0, 0);
static const float kRayTMax = FLT_MAX;

/**
 * Payload for shadow ray.
 */
struct ShadowRayData
{
    bool visible;
};

/**
 * Payload for scatter ray (up to 72B).
 */
struct ScatterRayData
{
    float4 radiance;  ///< Accumulated outgoing radiance from path (R, G, B, NIR).
    bool terminated;  ///< Set to true when path is terminated.
    float4 thp;       ///< Current path throughput (RGBN).
    uint pathLength;  ///< Path length in number of path segments (0 at origin, 1 at first secondary hit, etc.). Max 2^31.
    float3 origin;    ///< Next path segment origin.
    float3 direction; ///< Next path segment direction.

    SampleGenerator sg; ///< Per-ray state for the sample generator (up to 16B).
    float lastPdf;    ///< opticalnav: solid-angle pdf of the BSDF sample that made this ray (0: camera or delta), for MIS
    float3 lastPos;   ///< opticalnav: the vertex it left from

    /**
     * Initializes ray payload with default parameters.
     */
    __init(SampleGenerator sg)
    {
        this.terminated = false;
        this.pathLength = 0;
        this.radiance = float4(0.f);
        this.thp = float4(1.f);
        this.origin = float3(0, 0, 0);
        this.direction = float3(0, 0, 0);
        this.sg = sg;
        this.lastPdf = 0.f;
        this.lastPos = float3(0.f);
    }
};

/**
 * Setup ShadingData based on loaded vertex/material attributes for a hit point.
 * @param[in] hit Hit information.
 * @param[in] rayOrigin Ray origin.
 * @param[in] rayDir Normalized ray direction.
 * @return ShadingData struct.
 */
ShadingData loadShadingData(const HitInfo hit, const float3 rayOrigin, const float3 rayDir)
{
    VertexData v = {};
    uint materialID = {};

#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_TRIANGLE_MESH)
    if (hit.getType() == HitType::Triangle)
    {
        const TriangleHit triangleHit = hit.getTriangleHit();
        v = gScene.getVertexData(triangleHit);
        materialID = gScene.getMaterialID(triangleHit.instanceID);
    }
#endif
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_DISPLACED_TRIANGLE_MESH)
    if (hit.getType() == HitType::DisplacedTriangle)
    {
        const DisplacedTriangleHit displacedTriangleHit = hit.getDisplacedTriangleHit();
        v = gScene.getVertexData(displacedTriangleHit, -rayDir);
        materialID = gScene.getMaterialID(displacedTriangleHit.instanceID);
    }
#endif
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_CURVE)
    if (hit.getType() == HitType::Curve)
    {
        const CurveHit curveHit = hit.getCurveHit();
        v = gScene.getVertexDataFromCurve(curveHit);
        materialID = gScene.getMaterialID(curveHit.instanceID);
    }
#endif
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_SDF_GRID)
    if (hit.getType() == HitType::SDFGrid)
    {
        const SDFGridHit sdfGridHit = hit.getSDFGridHit();
        v = gScene.getVertexDataFromSDFGrid(sdfGridHit, rayOrigin, rayDir);
        materialID = gScene.getMaterialID(sdfGridHit.instanceID);
    }
#endif

    ShadingData sd = gScene.materials.prepareShadingData(v, materialID, -rayDir);

    return sd;
}

/**
 * Returns the primary ray's direction.
 */
float3 getPrimaryRayDir(uint2 launchIndex, uint2 launchDim, const Camera camera)
{
    if (is_valid(gViewW))
    {
        // If we have the view vector bound as a buffer, just fetch it. No need to compute anything.
        return -gViewW[launchIndex].xyz;
    }
    else
    {
        // Compute the view vector. This must exactly match what the G-buffer pass is doing (jitter etc.).
        // Note that we do not take depth-of-field into account as it would require exactly matching the
        // sample generator between the passes, which is error prone. The host side will issue a warning instead.
        return camera.computeRayPinhole(launchIndex, launchDim).dir;
    }
}

/**
 * Traces a shadow ray towards a light source.
 * @param[in] origin Ray origin for the shadow ray.
 * @param[in] dir Direction from shading point towards the light source (normalized).
 * @param[in] distance Distance to the light source.
 * @return True if light is visible, false otherwise.
 */
bool traceShadowRay(float3 origin, float3 dir, float distance)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.f;
    ray.TMax = distance;

    ShadowRayData rayData;
    rayData.visible = false; // Set to true by miss shader if ray is not terminated before
    TraceRay(
        gScene.rtAccel,
        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
        0xff /* instanceInclusionMask */,
        1 /* hitIdx */,
        rayTypeCount,
        1 /* missIdx */,
        ray,
        rayData
    );

    return rayData.visible;
}

/**
 * Traces a scatter ray based on ray parameters stored in the ray payload.
 * @param[in] rayData Describes the ray parameters. The struct is modified based on the result.
 */
void traceScatterRay(inout ScatterRayData rayData)
{
    RayDesc ray;
    ray.Origin = rayData.origin;
    ray.Direction = rayData.direction;
    ray.TMin = 0.f;
    ray.TMax = kRayTMax;

    uint rayFlags = 0; // TODO: Set cull mode from the app
    TraceRay(gScene.rtAccel, rayFlags, 0xff /* instanceInclusionMask */, 0 /* hitIdx */, rayTypeCount, 0 /* missIdx */, ray, rayData);
}

// ---------------------------------------------------------------------------------------------------------------------
// opticalnav: Mitsuba 3's BSDFs (pplastic, roughconductor with Beckmann, conductor, dielectric, diffuse, blendbsdf,
// twosided), unpolarized, in 4 lanes (R, G, B, NIR), from the material table gOnMat. Ported from mitsuba3 3.9.1
// src/bsdfs/*.cpp and include/mitsuba/render/{fresnel,microfacet}.h (BSD-3, Wenzel Jakob et al.).
// ---------------------------------------------------------------------------------------------------------------------

static const int kNone = 0, kDiffuse = 1, kPPlastic = 2, kRoughConductor = 3, kConductor = 4, kDielectric = 5;

struct OnLobe
{
    int type;
    float4 eta, k, refl;
    float alpha;
};

struct OnBsdf
{
    OnLobe l[2];
    float w;        // blend weight of lobe 1 (0: lobe 0 only)
    bool twosided;
};

float lum3(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

/// Fresnel reflectance of a dielectric interface (mitsuba fresnel()); cosT signed like Mitsuba's.
float fresnelDielectric(float cosI, float eta, out float cosT, out float etaTI)
{
    const bool outside = cosI >= 0.f;
    const float etaIT = outside ? eta : 1.f / eta;
    etaTI = outside ? 1.f / eta : eta;
    const float cosTSqr = 1.f - etaTI * etaTI * (1.f - cosI * cosI);
    const float ci = abs(cosI), ct = sqrt(max(cosTSqr, 0.f));
    const float as = (ci - etaIT * ct) / (ci + etaIT * ct);
    const float ap = (ct - etaIT * ci) / (ct + etaIT * ci);
    float r = 0.5f * (as * as + ap * ap);
    if (eta == 1.f || ci == 0.f) r = eta == 1.f ? 0.f : 1.f;
    if (cosTSqr < 0.f) r = 1.f;
    cosT = outside ? -ct : ct;
    return r;
}

float fresnelD(float cosI, float eta) { float ct, e; return fresnelDielectric(cosI, eta, ct, e); }

/// Fresnel reflectance of a conductor (mitsuba fresnel_conductor), per lane.
float4 fresnelConductor(float cosI, float4 eta, float4 k)
{
    const float c2 = cosI * cosI, s2 = 1.f - c2, s4 = s2 * s2;
    const float4 t1 = eta * eta - k * k - s2;
    const float4 a2pb2 = sqrt(t1 * t1 + 4.f * k * k * eta * eta);
    const float4 a = sqrt(max(0.5f * (a2pb2 + t1), 0.f));
    const float4 term1 = a2pb2 + c2, term2 = 2.f * cosI * a;
    const float4 rs = (term1 - term2) / (term1 + term2);
    const float4 term3 = a2pb2 * c2 + s4, term4 = term2 * s2;
    const float4 rp = rs * (term3 - term4) / (term3 + term4);
    return 0.5f * (rs + rp);
}

float beckmannD(float3 m, float a)
{
    if (m.z <= 0.f) return 0.f;
    const float c2 = m.z * m.z, t2 = (1.f - c2) / c2;
    return exp(-t2 / (a * a)) / (M_PI * a * a * c2 * c2);
}

float smithG1(float3 v, float3 m, float a)
{
    const float xy = a * a * (v.x * v.x + v.y * v.y);
    if (dot(v, m) * v.z <= 0.f) return 0.f;
    if (xy == 0.f) return 1.f;
    const float b = rsqrt(xy / (v.z * v.z));
    return b >= 1.6f ? 1.f : (3.535f * b + 2.181f * b * b) / (1.f + 2.276f * b + 2.577f * b * b);
}

float3 sampleBeckmann(float2 u, float a)
{
    const float t2 = -a * a * log(1.f - u.x);
    const float c = rsqrt(1.f + t2), s = sqrt(max(1.f - c * c, 0.f));
    const float phi = 2.f * M_PI * u.y;
    return float3(s * cos(phi), s * sin(phi), c);
}

float pdfBeckmannReflect(float3 wi, float3 wo, float a)
{
    const float3 h = normalize(wi + wo);
    const float d = dot(wo, h);
    return d > 0.f ? beckmannD(h, a) * h.z / (4.f * d) : 0.f;
}

float3 cosineHemisphere(float2 u)
{
    const float r = sqrt(u.x), phi = 2.f * M_PI * u.y;
    return float3(r * cos(phi), r * sin(phi), sqrt(max(1.f - u.x, 0.f)));
}

float plasticSpecProb(OnLobe l) { return 1.f / (1.f + (l.refl.x + l.refl.y + l.refl.z) / 3.f); }

/// f(wi, wo) cos(wo) of one lobe (both in the local frame, wi.z > 0 for reflection lobes).
float4 evalLobe(OnLobe l, float3 wi, float3 wo)
{
    if (wi.z <= 0.f || wo.z <= 0.f) return float4(0.f);
    if (l.type == kDiffuse) return l.refl * M_1_PI * wo.z;
    if (l.type == kPPlastic)
    {
        const float3 h = normalize(wi + wo);
        const float spec = fresnelD(dot(wi, h), l.eta.x) * beckmannD(h, l.alpha) * smithG1(wi, h, l.alpha) * smithG1(wo, h, l.alpha) / (4.f * wi.z);
        const float t = (1.f - fresnelD(wo.z, l.eta.x)) * (1.f - fresnelD(wi.z, l.eta.x));
        return float4(spec) + l.refl * t * M_1_PI * wo.z;
    }
    if (l.type == kRoughConductor)
    {
        const float3 h = normalize(wi + wo);
        const float g = beckmannD(h, l.alpha) * smithG1(wi, h, l.alpha) * smithG1(wo, h, l.alpha) / (4.f * wi.z);
        return l.refl * fresnelConductor(dot(wi, h), l.eta, l.k) * g;
    }
    return float4(0.f); // delta lobes
}

float pdfLobe(OnLobe l, float3 wi, float3 wo)
{
    if (wi.z <= 0.f || wo.z <= 0.f) return 0.f;
    if (l.type == kDiffuse) return wo.z * M_1_PI;
    if (l.type == kPPlastic)
    {
        const float ps = plasticSpecProb(l);
        return ps * pdfBeckmannReflect(wi, wo, l.alpha) + (1.f - ps) * wo.z * M_1_PI;
    }
    if (l.type == kRoughConductor) return pdfBeckmannReflect(wi, wo, l.alpha);
    return 0.f;
}

/// Samples one lobe: wo and weight = f cos / pdf. Returns false when the sample is invalid.
bool sampleLobe(OnLobe l, float3 wi, inout SampleGenerator sg, out float3 wo, out float4 weight, out bool transmit)
{
    wo = float3(0.f); weight = float4(0.f); transmit = false;
    if (l.type == kDielectric)
    {
        float cosT, etaTI;
        const float r = fresnelDielectric(wi.z, l.eta.x, cosT, etaTI);
        if (sampleNext1D(sg) < r)
        {
            wo = float3(-wi.x, -wi.y, wi.z);
        }
        else
        {
            wo = float3(-etaTI * wi.x, -etaTI * wi.y, cosT); // refract (mitsuba refract(wi, cos_theta_t, eta_ti))
            transmit = true;
        }
        // Mitsuba dielectric: specular_reflectance or specular_transmittance (k row), and radiance's eta_ti^2 on refraction
        weight = transmit ? l.k * (etaTI * etaTI) : l.refl;
        return true;
    }
    if (wi.z <= 0.f) return false;
    if (l.type == kConductor)
    {
        wo = float3(-wi.x, -wi.y, wi.z);
        weight = l.refl * fresnelConductor(wi.z, l.eta, l.k);
        return true;
    }
    const float2 u = sampleNext2D(sg);
    if (l.type == kDiffuse || (l.type == kPPlastic && sampleNext1D(sg) >= plasticSpecProb(l)))
        wo = cosineHemisphere(u);
    else if (l.type == kPPlastic || l.type == kRoughConductor)
    {
        const float3 m = sampleBeckmann(u, l.alpha);
        wo = 2.f * dot(wi, m) * m - wi;
    }
    else
        return false;
    const float pdf = pdfLobe(l, wi, wo);
    if (wo.z <= 0.f || pdf <= 0.f) return false;
    weight = evalLobe(l, wi, wo) / pdf;
    return true;
}

bool isDeltaLobe(int t) { return t == kConductor || t == kDielectric; }

/// The BSDF at a shading point: the table row block, with the textured lobe's reflectance and the blend weight read
/// from Falcor's material textures (base colour: RGB, transmission: NIR, specular.b: weight).
OnBsdf loadBsdf(const ShadingData sd)
{
    const uint b = sd.materialID * kOnRows;
    const float4 h0 = gOnMat[b], h4 = gOnMat[b + 4];
    OnBsdf o;
    o.twosided = h0.w > 0.5f;
    o.w = h0.z;
    if (gDebug == 10) // cost study: every material a grey Lambertian (no textures, no node programs)
    {
        o.twosided = true; o.w = 0.f; o.l[0] = {}; o.l[1] = {};
        o.l[0].type = kDiffuse; o.l[0].refl = float4(0.5f); o.l[1].type = kNone;
        return o;
    }
    for (int i = 0; i < 2; i++)
    {
        o.l[i].type = int(i == 0 ? h0.x : h0.y);
        o.l[i].eta = gOnMat[b + 1 + 4 * i];
        o.l[i].k = gOnMat[b + 2 + 4 * i];
        o.l[i].refl = gOnMat[b + 3 + 4 * i];
        o.l[i].alpha = max(i == 0 ? h4.x : h4.y, 1e-3f);
    }
    if (o.l[0].type == kNone && o.l[1].type == kNone)
    {
        o.l[0].type = kDiffuse; o.l[0].refl = float4(0.5f); // no BSDF exported: Mitsuba's default diffuse
    }
    const int tl = int(h4.z);
    if ((tl >= 0 || o.w < 0.f) && gDebug != 11) // 11: cost study, BSDFs kept, textures and node programs off
    {
        let lod = ExplicitLodTextureSampler(0.f);
        const BasicMaterialData md = gScene.materials.getBasicMaterialData(sd.materialID);
        SamplerState s = gScene.materials.getTextureSampler(gScene.materials.getMaterialHeader(sd.materialID).getDefaultTextureSamplerID());
        if (tl >= 0)
        {
            const float3 rgb = gScene.materials.sampleTexture(md.texBaseColor, s, sd.uv, float4(md.baseColor), lod).rgb;
            const float nir = gScene.materials.sampleTexture(md.texTransmission, s, sd.uv, float4(float3(md.transmission), 1.f), lod).r;
            o.l[tl].refl = float4(rgb, nir);
        }
        if (o.w < 0.f)
            o.w = gScene.materials.sampleTexture(md.texSpecular, s, sd.uv, float4(md.specular), lod).b;
    }
    const float4 h9 = gOnMat[b + 9];
    for (int i = 0; i < 2; i++)
    {
        const float pg = i == 0 ? h9.x : h9.y;
        if (pg >= 0.f && gDebug != 11 && gDebug != 13) // 13: cost study, colour programs off // a Cycles node colour: its program here, rgb2nir's rule for the NIR lane
        {
            const float3 c = ctRunGen(uint(pg), sd.posW, sd.frame.N, sd.uv);
            o.l[i].refl = float4(c, ctNir(c, gOnMat[b + 10 + i].xyz, uint(pg)));
        }
    }
    if (o.w < 0.f) o.w = 0.5f; // (cost study 11: the blend weight texture not read)
    if (o.l[1].type == kNone) o.w = 0.f;
    return o;
}

/// wi in the BSDF's frame: twosided flips the back side to the front (Falcor already flips doubleSided frames).
float3 localDir(const ShadingData sd, const OnBsdf bsdf, float3 dirW)
{
    return sd.frame.toLocal(dirW);
}

float4 evalBsdf(const OnBsdf bsdf, float3 wi, float3 wo)
{
    if (bsdf.twosided && wi.z < 0.f) { wi.z = -wi.z; wo.z = -wo.z; }
    float4 f = evalLobe(bsdf.l[0], wi, wo) * (1.f - bsdf.w);
    if (bsdf.w > 0.f) f += evalLobe(bsdf.l[1], wi, wo) * bsdf.w;
    return f;
}

float pdfBsdf(const OnBsdf bsdf, float3 wi, float3 wo)
{
    if (bsdf.twosided && wi.z < 0.f) { wi.z = -wi.z; wo.z = -wo.z; }
    float p = pdfLobe(bsdf.l[0], wi, wo) * (1.f - bsdf.w);
    if (bsdf.w > 0.f) p += pdfLobe(bsdf.l[1], wi, wo) * bsdf.w;
    return p;
}

/// Mitsuba's power heuristic.
float misPower(float a, float b) { a *= a; b *= b; return a / max(a + b, 1e-30f); }

/// pdf: the whole BSDF's solid-angle pdf of wo (blend: both children), 0 when a delta child made it.
bool sampleBsdf(const OnBsdf bsdf, float3 wi, inout SampleGenerator sg, out float3 wo, out float4 weight, out bool transmit, out float pdf)
{
    bool flip = bsdf.twosided && wi.z < 0.f;
    if (flip) wi.z = -wi.z;
    const int i = (bsdf.w > 0.f && sampleNext1D(sg) < bsdf.w) ? 1 : 0; // mitsuba blendbsdf: one child, its own weight
    const bool ok = sampleLobe(bsdf.l[i], wi, sg, wo, weight, transmit);
    const int ti = bsdf.l[i].type;
    pdf = (ti == kConductor || ti == kDielectric) ? 0.f : pdfLobe(bsdf.l[0], wi, wo) * (1.f - bsdf.w) + (bsdf.w > 0.f ? pdfLobe(bsdf.l[1], wi, wo) * bsdf.w : 0.f);
    if (flip) wo.z = -wo.z;
    return ok && any(weight > 0.f);
}

bool hasDielectric(uint materialID)
{
    const float4 h0 = gOnMat[materialID * kOnRows];
    return int(h0.x) == kDielectric || int(h0.y) == kDielectric;
}

float4 clampIndirect(float4 c, bool indirect)
{
    if (!indirect || gClampIndirect <= 0.f) return c;
    const float m = max(c.x, max(c.y, c.z));
    return m > gClampIndirect ? float4(c.xyz * (gClampIndirect / m), c.w) : c; // RGB only (NIR never clamped)
}

/// Direct light from one analytic light picked uniformly (NEE), RGBN.
float4 evalDirectAnalytic(const ShadingData sd, const OnBsdf bsdf, float3 wi, inout SampleGenerator sg)
{
    const uint lightCount = gScene.getLightCount();
    if (lightCount == 0) return float4(0.f);
    const uint lightIndex = min(uint(sampleNext1D(sg) * lightCount), lightCount - 1);
    const LightData light = gScene.getLight(lightIndex);
    AnalyticLightSample ls;
    if (!sampleLight(sd.posW, light, sg, ls)) return float4(0.f);
    const float3 wo = sd.frame.toLocal(ls.dir);
    const float4 f = evalBsdf(bsdf, wi, wo);
    if (!any(f > 0.f)) return float4(0.f);
    const float3 origin = computeRayOrigin(sd.posW, dot(sd.faceN, ls.dir) >= 0.f ? sd.faceN : -sd.faceN);
    if (!traceShadowRay(origin, ls.dir, ls.distance)) return float4(0.f);
    const float nir = lum3(ls.Li) * gLightNir[lightIndex] / max(lum3(light.intensity), 1e-8f);
    return f * float4(ls.Li, nir) * float(lightCount);
}

float4 envRGBN(float3 dirW)
{
    const float3 c = gScene.envMap.eval(dirW);
    return float4(c, gEnvNir * lum3(c));
}

/// Sky NEE, MIS'd with the BSDF sample that may hit it (scatterMiss).
float4 evalDirectEnv(const ShadingData sd, const OnBsdf bsdf, float3 wi, inout SampleGenerator sg)
{
    EnvMapSample s;
    if (!gEnvMapSampler.sample(sampleNext2D(sg), s) || s.pdf <= 0.f) return float4(0.f);
    const float3 wo = sd.frame.toLocal(s.dir);
    const float4 f = evalBsdf(bsdf, wi, wo);
    if (!any(f > 0.f)) return float4(0.f);
    const float3 origin = computeRayOrigin(sd.posW, dot(sd.faceN, s.dir) >= 0.f ? sd.faceN : -sd.faceN);
    if (!traceShadowRay(origin, s.dir, kRayTMax)) return float4(0.f);
    return f * envRGBN(s.dir) * (misPower(s.pdf, pdfBsdf(bsdf, wi, wo)) / s.pdf);
}

/// Emissive-triangle NEE (one power-weighted triangle), MIS'd with the BSDF sample that may hit it (shade).
/// Emission from the material table (RGBN), the lit side the triangle's winding (to_falcor's emitters agree with it).
float4 evalDirectEmissive(const ShadingData sd, const OnBsdf bsdf, float3 wi, inout SampleGenerator sg)
{
    TriangleLightSample ls;
    if (!gEmissiveSampler.sampleLight(sd.posW, sd.frame.N, false, sg, ls) || ls.pdf <= 0.f) return float4(0.f);
    if (dot(ls.normalW, ls.dir) >= 0.f) return float4(0.f);
    const float4 f = evalBsdf(bsdf, wi, sd.frame.toLocal(ls.dir));
    if (!any(f > 0.f)) return float4(0.f);
    const float3 origin = computeRayOrigin(sd.posW, dot(sd.faceN, ls.dir) >= 0.f ? sd.faceN : -sd.faceN);
    if (!traceShadowRay(origin, ls.dir, ls.distance * 0.999f)) return float4(0.f);
    const float4 Le = gOnMat[gScene.lightCollection.getTriangle(ls.triangleIndex).materialID * kOnRows + 8];
    return f * Le * (misPower(ls.pdf, pdfBsdf(bsdf, wi, sd.frame.toLocal(ls.dir))) / ls.pdf);
}

/// Shades a hit: emission, NEE, and the next scatter ray. depth: path vertices before this one (0: camera's hit).
/// Mitsuba bumpmap with a Cycles height program: the height's slope 1 cm along the tangent and bitangent (cyclestex
/// eval_1_grad), the normal tilted by it (n' = n - g_t t - g_b b), a Bump node's Strength as the plugin applies it.
void applyBump(inout ShadingData sd)
{
    const float4 h9 = gOnMat[sd.materialID * kOnRows + 9];
    if (h9.z < 0.f || gDebug == 12) return; // 12: cost study, no bump
    const float strength = gOnMat[sd.materialID * kOnRows + 10].w, dist = gOnMat[sd.materialID * kOnRows + 11].w;
    const float3 N = sd.frame.N, T = sd.frame.T, B = sd.frame.B;
    const float e = 1e-2f;
    const float h0 = ctRunGen(uint(h9.z), sd.posW, N, sd.uv).x;
    float gt = (ctRunGen(uint(h9.z), sd.posW + e * T, N, sd.uv).x - h0) / e * dist;
    float gb = (ctRunGen(uint(h9.z), sd.posW + e * B, N, sd.uv).x - h0) / e * dist;
    if (strength < 1.f)
    {
        const float st = max(strength, 0.f), k = st / ((1.f - st) * sqrt(1.f + gt * gt + gb * gb) + st);
        gt *= k; gb *= k;
    }
    gt *= h9.w; gb *= h9.w; // bumpmap's scale, after the texture's own strength (as Mitsuba applies them)
    const float3 n2 = normalize(N - gt * T - gb * B);
    sd.frame = ShadingFrame(n2, float4(T, 1.f));
}

void shade(ShadingData sd, inout ScatterRayData rd, uint depth, uint lightTri = 0xffffffffu)
{
    if (depth == 0 && (int(gOnMat[sd.materialID * kOnRows + 4].w) & 1) != 0) // hidden from the camera: its ray goes on through
    {
        rd.origin = computeRayOrigin(sd.posW, dot(sd.faceN, -sd.V) >= 0.f ? sd.faceN : -sd.faceN);
        rd.direction = -sd.V;
        rd.pathLength--;
        return;
    }
    // bump where it shows: the camera's hit and what mirrors/glass show (lastPdf 0); after a non-delta bounce the
    // tilt only reshuffles indirect light (3 height-program runs, ~40% of the frame), so it is left out there
    if (rd.lastPdf == 0.f || gDebug == 14) applyBump(sd); // 14: bump on every vertex (as Mitsuba)
    const OnBsdf bsdf = loadBsdf(sd);
    const float3 wi = sd.frame.toLocal(sd.V);
    // Mitsuba area emitters light the side their shading normal faces (Falcor flips a double-sided back face's frame)
    const float3 nEmit = (sd.mtl.isDoubleSided() && !sd.frontFacing) ? -sd.frame.N : sd.frame.N;
    if ((kUseEmissiveLights || depth == 0) && dot(nEmit, sd.V) > 0.f)
    {
        float mis = 1.f; // the camera's hit, after a delta bounce, or a triangle NEE cannot pick: all of it
        if (kUseEmissiveLights && depth > 0 && rd.lastPdf > 0.f && lightTri != 0xffffffffu)
        {
            TriangleLightHit h;
            h.triangleIndex = lightTri; h.posW = sd.posW; h.normalW = sd.frontFacing ? sd.faceN : -sd.faceN;
            mis = misPower(rd.lastPdf, gEmissiveSampler.evalPdf(rd.lastPos, float3(0, 0, 1), false, h));
        }
        rd.radiance += clampIndirect(rd.thp * gOnMat[sd.materialID * kOnRows + 8] * mis, depth > 1);
    }
    if (depth >= kMaxBounces) { rd.terminated = true; return; }
    if (kUseAnalyticLights)
        rd.radiance += clampIndirect(rd.thp * evalDirectAnalytic(sd, bsdf, wi, rd.sg), depth > 0);
    if (kUseEnvLight)
        rd.radiance += clampIndirect(rd.thp * evalDirectEnv(sd, bsdf, wi, rd.sg), depth > 0);
    if (kUseEmissiveLights)
        rd.radiance += clampIndirect(rd.thp * evalDirectEmissive(sd, bsdf, wi, rd.sg), depth > 0);
    float3 wo; float4 weight; bool transmit; float pdf;
    if (!sampleBsdf(bsdf, wi, rd.sg, wo, weight, transmit, pdf)) { rd.terminated = true; return; }
    // through a shadow-pass pane the path stays the strategy it was (NEE's shadow rays pass it): keep its pdf
    if (!(transmit && (int(gOnMat[sd.materialID * kOnRows + 4].w) & 2) != 0)) { rd.lastPdf = pdf; rd.lastPos = sd.posW; }
    const float3 dirW = sd.frame.fromLocal(wo);
    rd.origin = computeRayOrigin(sd.posW, dot(sd.faceN, dirW) >= 0.f ? sd.faceN : -sd.faceN);
    rd.direction = dirW;
    rd.thp *= weight;
    if (!any(rd.thp > 0.f)) rd.terminated = true;
}

void handleHit(const HitInfo hit, inout ScatterRayData rayData)
{
    ShadingData sd = loadShadingData(hit, rayData.origin, rayData.direction);
    rayData.pathLength++;
    uint tri = 0xffffffffu;
    if (kUseEmissiveLights && hit.getType() == HitType::Triangle)
    {
        const TriangleHit th = hit.getTriangleHit();
        tri = gScene.lightCollection.getTriangleIndex(th.instanceID, th.primitiveIndex);
    }
    shade(sd, rayData, rayData.pathLength, tri);
}

float4 tracePath(const uint2 pixel, const uint2 frameDim)
{
    const float3 primaryRayOrigin = gScene.camera.getPosition();
    const float3 primaryRayDir = getPrimaryRayDir(pixel, frameDim, gScene.camera);
    if (!is_valid(gVBuffer)) // own primary ray: the camera's hit is shaded at depth 0 (handleHit's ++ wraps to 0)
    {
        SampleGenerator sg0 = SampleGenerator(pixel, gFrameCount);
        for (uint i = 0; i < gPRNGDimension; i++) sampleNext1D(sg0);
        ScatterRayData rp = ScatterRayData(sg0);
        // a uniform point in the pixel each sample (Mitsuba's box filter): antialiasing without the VBuffer's jitter
        const float2 q = (float2(pixel) + sampleNext2D(rp.sg)) / float2(frameDim);
        const float2 ndc = float2(2.f * q.x - 1.f, 1.f - 2.f * q.y);
        rp.origin = primaryRayOrigin;
        rp.direction = normalize(ndc.x * gScene.camera.data.cameraU + ndc.y * gScene.camera.data.cameraV + gScene.camera.data.cameraW);
        rp.pathLength = 0xffffffffu;
        for (uint depth = 0; depth <= kMaxBounces + 1 && !rp.terminated; depth++)
            traceScatterRay(rp);
        return rp.radiance;
    }
    const HitInfo hit = HitInfo(gVBuffer[pixel]);
    if (!hit.isValid())
        return kUseEnvBackground ? envRGBN(primaryRayDir) : float4(kDefaultBackgroundColor, 0.f);

    SampleGenerator sg = SampleGenerator(pixel, gFrameCount);
    for (uint i = 0; i < gPRNGDimension; i++) sampleNext1D(sg);
    ScatterRayData rd = ScatterRayData(sg);
    ShadingData sd = loadShadingData(hit, primaryRayOrigin, primaryRayDir);
    if (gDebug != 0 && gDebug < 10)
    {
        applyBump(sd);
        const OnBsdf bd = loadBsdf(sd);
        return gDebug == 1 ? bd.l[0].refl : gDebug == 2 ? bd.l[1].refl : gDebug == 3 ? float4(bd.w) : float4(sd.frame.N * .5f + .5f, 0.f);
    }
    shade(sd, rd, 0);
    for (uint depth = 0; depth <= kMaxBounces && !rd.terminated; depth++)
        traceScatterRay(rd);
    return rd.radiance;
}

//
// Shader entry points
//

[shader("miss")]
void scatterMiss(inout ScatterRayData rayData)
{
    rayData.terminated = true;
    if (kUseEnvLight)
    {
        const float mis = rayData.lastPdf > 0.f ? misPower(rayData.lastPdf, gEnvMapSampler.evalPdf(WorldRayDirection())) : 1.f;
        rayData.radiance += clampIndirect(rayData.thp * envRGBN(WorldRayDirection()) * mis, rayData.pathLength > 0 && rayData.pathLength != 0xffffffffu);
    }
}

[shader("miss")]
void shadowMiss(inout ShadowRayData rayData)
{
    rayData.visible = true;
}

[shader("anyhit")]
void scatterTriangleMeshAnyHit(inout ScatterRayData rayData, BuiltInTriangleIntersectionAttributes attribs)
{
    GeometryInstanceID instanceID = getGeometryInstanceID();
    VertexData v = getVertexData(instanceID, PrimitiveIndex(), attribs);
    const uint materialID = gScene.getMaterialID(instanceID);
    if (gScene.materials.alphaTest(v, materialID, 0.f)) IgnoreHit();
}

[shader("closesthit")]
void scatterTriangleMeshClosestHit(inout ScatterRayData rayData, BuiltInTriangleIntersectionAttributes attribs)
{
    TriangleHit triangleHit;
    triangleHit.instanceID = getGeometryInstanceID();
    triangleHit.primitiveIndex = PrimitiveIndex();
    triangleHit.barycentrics = attribs.barycentrics;
    handleHit(HitInfo(triangleHit), rayData);
}

[shader("anyhit")]
void shadowTriangleMeshAnyHit(inout ShadowRayData rayData, BuiltInTriangleIntersectionAttributes attribs)
{
    GeometryInstanceID instanceID = getGeometryInstanceID();
    const uint materialID = gScene.getMaterialID(instanceID);
    // Shadow-pass panes let shadow rays through (the Mitsuba server's glass_shadow; ponytail: no Fresnel loss, as
    // there); other glass blocks them (GLASS_NEE off).
    if ((int(gOnMat[materialID * kOnRows + 4].w) & 2) != 0) { IgnoreHit(); return; }
    VertexData v = getVertexData(instanceID, PrimitiveIndex(), attribs);
    if (gScene.materials.alphaTest(v, materialID, 0.f)) IgnoreHit();
}

[shader("raygeneration")]
void rayGen()
{
    uint2 pixel = DispatchRaysIndex().xy;
    uint2 frameDim = DispatchRaysDimensions().xy;
    gOutputColor[pixel] = tracePath(pixel, frameDim);
}
