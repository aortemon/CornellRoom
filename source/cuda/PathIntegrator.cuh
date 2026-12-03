/**
 * @file PathIntegrator.cuh
 * @brief Monte Carlo unidirectional path-tracing integrator with Next Event Estimation (NEE),
 *        Multiple Importance Sampling (MIS), Beer-Lambert volumetric absorption, and Russian Roulette.
 */
#pragma once

#include "cuda/GpuTypes.hpp"
#include "CudaMath.cuh"
#include "Intersections.cuh"

/**
 * @brief Computes exponential volumetric transmittance inside dielectric media using the Beer-Lambert law.
 * @param albedo Base medium transmission color.
 * @param distance Optical path length traveled inside the medium.
 * @param density Absorption density multiplier.
 * @return RGB transmittance factor in [0, 1]^3.
 */
__device__ inline float3 beerLambert(float3 albedo, float distance, float density = 5.0F) {
    float3 sigma = make_float3(
        -logf(fmaxf(albedo.x, 1e-4F)) * density,
        -logf(fmaxf(albedo.y, 1e-4F)) * density,
        -logf(fmaxf(albedo.z, 1e-4F)) * density
    );
    return make_float3(
        expf(-sigma.x * distance),
        expf(-sigma.y * distance),
        expf(-sigma.z * distance)
    );
}

/**
 * @brief Evaluates colored shadow transmittance between two points, accounting for refractive glass attenuation.
 * @details Marches up to 6 transparent interfaces along the shadow ray, applying Schlick Fresnel transmission and Beer-Lambert absorption.
 * @param from Shadow ray origin (offset along surface normal).
 * @param to Target sample point on the area light.
 * @param prims Device array of scene primitives.
 * @param count Number of primitives.
 * @param mats Device array of scene materials.
 * @param bmin Scene bounding box minimum corner.
 * @param bmax Scene bounding box maximum corner.
 * @return RGB visibility/transmittance multiplier (zero if occluded by an opaque surface).
 */
__device__ float3 evalVisibility(float3 from, float3 to, GpuPrimitive* prims, int count,
                                 GpuMaterial* mats, float3 bmin, float3 bmax) {
    float3 dir = vsub(to, from);
    float dist = sqrtf(vdot(dir, dir));
    dir = vmul(dir, 1.0F / dist);

    float3 attenuation = make_float3(1.0F, 1.0F, 1.0F);
    float3 curOrigin = from;
    float remainingDist = dist;

    for (int step = 0; step < 6; ++step) {
        Hit h;
        if (!trace(prims, count, curOrigin, dir, bmin, bmax, h) || h.t >= remainingDist - 1e-3F) {
            return attenuation;
        }

        GpuMaterial m = mats[h.materialIndex];
        if (m.type == 3) {
            return attenuation;
        }

        if (m.type == 2) {
            bool frontFace = vdot(dir, h.normal) < 0.0F;
            float cosI = fabsf(vdot(dir, h.normal));

            if (!frontFace) {
                attenuation = vmulv(attenuation, beerLambert(m.albedo, h.t));
            }

            float r0 = (1.0F - m.ior) / (1.0F + m.ior);
            r0 = r0 * r0;
            float F = r0 + (1.0F - r0) * powf(1.0F - cosI, 5.0F);
            attenuation = vmul(attenuation, 1.0F - F);

            if (attenuation.x < 1e-3F && attenuation.y < 1e-3F && attenuation.z < 1e-3F) {
                return make_float3(0.0F, 0.0F, 0.0F);
            }

            float advance = h.t + 1e-3F;
            curOrigin = vadd(curOrigin, vmul(dir, advance));
            remainingDist -= advance;
            if (remainingDist <= 1e-3F) return attenuation;
        } else {
            return make_float3(0.0F, 0.0F, 0.0F);
        }
    }

    return make_float3(0.0F, 0.0F, 0.0F);
}

/**
 * @brief Uniformly samples a world-space point on the rectangular area light and computes its area-measure PDF.
 * @param l Area light descriptor.
 * @param seed Per-thread RNG seed state.
 * @param pdf Output probability density function value (1 / area).
 * @return Sampled point on the rectangular emitter.
 */
__device__ float3 sampleLight(GpuAreaLight l, unsigned int& seed, float& pdf) {
    float r1 = randf(seed);
    float r2 = randf(seed);
    float3 p = vadd(l.position, vadd(vmul(l.u, (r1 - 0.5F) * 2.0F), vmul(l.v, (r2 - 0.5F) * 2.0F)));
    float area = 4.0F * sqrtf(vdot(l.u, l.u)) * sqrtf(vdot(l.v, l.v));
    pdf = 1.0F / area;
    return p;
}

/**
 * @brief Traces a single Monte Carlo light transport path from the camera through up to 10 bounces.
 * @details Combines Next Event Estimation (NEE) and BSDF cosine sampling via the balance heuristic (MIS)
 *          on diffuse surfaces, handles ideal mirrors and Fresnel dielectrics with Beer-Lambert absorption,
 *          and terminates paths probabilistically via Russian Roulette starting at bounce 4.
 * @param ro Primary ray origin.
 * @param rd Primary ray normalized direction.
 * @param prims Device primitive array.
 * @param primCount Number of primitives.
 * @param mats Device material array.
 * @param light Rectangular area light descriptor.
 * @param bmin Scene bounding box minimum corner.
 * @param bmax Scene bounding box maximum corner.
 * @param seed Per-thread RNG seed state.
 * @return Linear HDR radiance estimate for the sampled path.
 */
__device__ float3 pathTrace(float3 ro, float3 rd, GpuPrimitive* prims, int primCount,
                             GpuMaterial* mats, GpuAreaLight light,
                             float3 bmin, float3 bmax, unsigned int& seed) {
    float3 throughput = make_float3(1, 1, 1);
    float3 result = make_float3(0, 0, 0);
    bool specularBounce = false;

    for (int bounce = 0; bounce < 10; ++bounce) {
        Hit hit;
        if (!trace(prims, primCount, ro, rd, bmin, bmax, hit)) {
            break;
        }

        GpuMaterial mat = mats[hit.materialIndex];
        float3 hitPos = vadd(ro, vmul(rd, hit.t));

        float3 outwardNormal = hit.normal;
        bool frontFace = vdot(rd, outwardNormal) < 0.0F;
        float3 n = frontFace ? outwardNormal : vmul(outwardNormal, -1.0F);

        if (!frontFace && mat.type == 2) {
            throughput = vmulv(throughput, beerLambert(mat.albedo, hit.t));
        }

        if (mat.type == 3) {
            if (bounce == 0 || specularBounce) {
                result = vadd(result, vmulv(throughput, mat.albedo));
            }
            break;
        }

        if (mat.type == 0) {
            float lightPdf;
            float3 lp = sampleLight(light, seed, lightPdf);
            float3 toL = vsub(lp, hitPos);
            float dist2 = vdot(toL, toL);
            float3 toLdir = vmul(toL, 1.0F / sqrtf(dist2));
            float cosN = vdot(n, toLdir);
            float3 lightNormal = vnorm(vcross(light.u, light.v));
            float cosL = fabsf(vdot(lightNormal, toLdir));

            if (cosN > 0.0F && cosL > 0.0F) {
                float3 vis = evalVisibility(vadd(hitPos, vmul(n, 1e-3F)), lp, prims, primCount, mats, bmin, bmax);
                if (vis.x > 0.0F || vis.y > 0.0F || vis.z > 0.0F) {
                    float pdfBsdf = cosN / 3.14159265F;
                    float weight = lightPdf / (lightPdf + pdfBsdf);

                    float3 brdf = vmul(mat.albedo, 1.0F / 3.14159265F);
                    float3 contrib = vmulv(light.emission, brdf);
                    contrib = vmulv(contrib, vis);
                    contrib = vmul(contrib, (cosN * cosL) / (dist2 * lightPdf));
                    contrib = vmul(contrib, weight);
                    result = vadd(result, vmulv(throughput, contrib));
                }
            }

            float3 newDir = cosineSampleHemisphere(n, seed);
            float pdfBsdf = vdot(n, newDir) / 3.14159265F;

            if (pdfBsdf > 1e-6F) {
                Hit lightHit;
                if (trace(prims, primCount, vadd(hitPos, vmul(n, 1e-3F)), newDir, bmin, bmax, lightHit)) {
                    if (mats[lightHit.materialIndex].type == 3) {
                        float lPdf = 1.0F / (4.0F * sqrtf(vdot(light.u, light.u)) * sqrtf(vdot(light.v, light.v)));
                        float weight = pdfBsdf / (pdfBsdf + lPdf);
                        float3 em = mats[lightHit.materialIndex].albedo;
                        float3 contrib = vmulv(throughput, vmulv(mat.albedo, em));
                        contrib = vmul(contrib, weight / pdfBsdf);
                        result = vadd(result, contrib);
                    }
                }
            }

            throughput = vmulv(throughput, mat.albedo);
            ro = vadd(hitPos, vmul(n, 1e-3F));
            rd = newDir;
            specularBounce = false;

        } else if (mat.type == 1) { // Mirror
            float3 newDir = vreflect(rd, n);
            throughput = vmulv(throughput, mat.albedo);
            ro = vadd(hitPos, vmul(n, 1e-3F));
            rd = newDir;
            specularBounce = true;

        } else if (mat.type == 2) { // Glass
            float eta = frontFace ? (1.0F / mat.ior) : mat.ior;
            float cosI = fminf(-vdot(rd, n), 1.0F);
            float sinT2 = eta * eta * (1.0F - cosI * cosI);

            float r0 = (1.0F - mat.ior) / (1.0F + mat.ior);
            r0 = r0 * r0;
            float F = r0 + (1.0F - r0) * powf(1.0F - cosI, 5.0F);

            float3 newDir;
            if (sinT2 > 1.0F || randf(seed) < F) {
                newDir = vreflect(rd, n);
                ro = vadd(hitPos, vmul(n, 1e-3F));
            } else {
                float cosT = sqrtf(1.0F - sinT2);
                newDir = vadd(vmul(rd, eta), vmul(n, eta * cosI - cosT));
                ro = vsub(hitPos, vmul(n, 1e-3F));
            }
            rd = vnorm(newDir);
            specularBounce = true;
        }

        if (bounce >= 4) {
            float p = fmaxf(throughput.x, fmaxf(throughput.y, throughput.z));
            p = fminf(p, 0.95F);
            if (randf(seed) > p) break;
            throughput = vmul(throughput, 1.0F / p);
        }
    }

    return result;
}
