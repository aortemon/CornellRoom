/**
 * @file Intersections.cuh
 * @brief Analytical ray-primitive intersection routines (Sphere, AABB, Triangle, Plane) and linear scene traversal.
 */
#pragma once
#include "cuda/GpuTypes.hpp"
#include "CudaMath.cuh"

/**
 * @struct Hit
 * @brief Stores closest-hit intersection parameters along a traced ray.
 */
struct Hit {
    /// Parametric ray distance to the intersection point.
    float  t;
    /// Geometric surface normal at the hit point.
    float3 normal;
    /// Material index of the intersected primitive.
    int    materialIndex;
};

/**
 * @brief Analytical ray-sphere intersection test.
 * @param ro Ray origin.
 * @param rd Normalized ray direction.
 * @param p Sphere primitive descriptor.
 * @param t Output nearest positive hit distance (> 1e-4F).
 * @return true if the ray intersects the sphere in front of the origin.
 */
__device__ bool intersectSphere(float3 ro, float3 rd, GpuPrimitive p, float& t) {
    float3 oc = vsub(ro, p.center);
    float b = vdot(oc, rd);
    float c = vdot(oc, oc) - p.radius * p.radius;
    float disc = b * b - c;
    if (disc < 0.0F) return false;
    float sq = sqrtf(disc);
    float t0 = -b - sq;
    float t1 = -b + sq;
    t = (t0 > 1e-4F) ? t0 : t1;
    return t > 1e-4F;
}

/**
 * @brief Slab-method ray-AABB intersection test with outward axis-aligned face normal reconstruction.
 * @param ro Ray origin.
 * @param rd Normalized ray direction.
 * @param p AABB primitive descriptor.
 * @param t Output nearest positive hit distance (> 1e-4F).
 * @param normal Output axis-aligned face normal at the hit point.
 * @return true if the ray intersects the bounding box.
 */
__device__ bool intersectAABB(float3 ro, float3 rd, GpuPrimitive p, float& t, float3& normal) {
    float invx = 1.0F / (fabsf(rd.x) > 1e-8F ? rd.x : (rd.x > 0 ? 1e-8F : -1e-8F));
    float invy = 1.0F / (fabsf(rd.y) > 1e-8F ? rd.y : (rd.y > 0 ? 1e-8F : -1e-8F));
    float invz = 1.0F / (fabsf(rd.z) > 1e-8F ? rd.z : (rd.z > 0 ? 1e-8F : -1e-8F));

    float tx0 = (p.bmin.x - ro.x) * invx, tx1 = (p.bmax.x - ro.x) * invx;
    float ty0 = (p.bmin.y - ro.y) * invy, ty1 = (p.bmax.y - ro.y) * invy;
    float tz0 = (p.bmin.z - ro.z) * invz, tz1 = (p.bmax.z - ro.z) * invz;

    float tmin = fmaxf(fmaxf(fminf(tx0, tx1), fminf(ty0, ty1)), fminf(tz0, tz1));
    float tmax = fminf(fminf(fmaxf(tx0, tx1), fmaxf(ty0, ty1)), fmaxf(tz0, tz1));

    if (tmax < tmin || tmax < 1e-4F) return false;
    
    t = tmin > 1e-4F ? tmin : tmax;
    if (t <= 1e-4F) return false;

    float3 hit = vadd(ro, vmul(rd, t));

    float3 d0 = vsub(hit, p.bmin);
    float3 d1 = vsub(p.bmax, hit);
    
    float minDist = d0.x;
    int axis = 0;
    if (d0.y < minDist) { minDist = d0.y; axis = 1; }
    if (d0.z < minDist) { minDist = d0.z; axis = 2; }
    if (d1.x < minDist) { minDist = d1.x; axis = 0; }
    if (d1.y < minDist) { minDist = d1.y; axis = 1; }
    if (d1.z < minDist) { minDist = d1.z; axis = 2; }

    if (axis == 0) normal = make_float3(d0.x < d1.x ? -1.0F : 1.0F, 0, 0);
    else if (axis == 1) normal = make_float3(0, d0.y < d1.y ? -1.0F : 1.0F, 0);
    else normal = make_float3(0, 0, d0.z < d1.z ? -1.0F : 1.0F);

    return true;
}

/**
 * @brief Moller-Trumbore ray-triangle intersection test.
 * @param ro Ray origin.
 * @param rd Normalized ray direction.
 * @param v0 First triangle vertex.
 * @param v1 Second triangle vertex.
 * @param v2 Third triangle vertex.
 * @param t Output parametric intersection distance (> 1e-4F).
 * @return true if the ray hits the triangle.
 */
__device__ bool intersectTriangle(float3 ro, float3 rd, float3 v0, float3 v1, float3 v2, float& t) {
    float3 e1 = vsub(v1, v0), e2 = vsub(v2, v0);
    float3 p = vcross(rd, e2);
    float det = vdot(e1, p);
    if (fabsf(det) < 1e-8F) return false;
    float invDet = 1.0F / det;
    float3 tv = vsub(ro, v0);
    float u = vdot(tv, p) * invDet;
    if (u < 0.0F || u > 1.0F) return false;
    float3 q = vcross(tv, e1);
    float v = vdot(rd, q) * invDet;
    if (v < 0.0F || u + v > 1.0F) return false;
    t = vdot(e2, q) * invDet;
    return t > 1e-4F;
}

/**
 * @brief Ray-plane intersection clipped to the scene bounding box [bmin, bmax].
 * @param ro Ray origin.
 * @param rd Normalized ray direction.
 * @param p Plane primitive descriptor.
 * @param bmin Scene bounding box minimum corner.
 * @param bmax Scene bounding box maximum corner.
 * @param t Output parametric intersection distance (> 1e-4F).
 * @return true if the ray hits the plane within the bounding volume.
 */
__device__ bool intersectPlane(float3 ro, float3 rd, GpuPrimitive p,
                               float3 bmin, float3 bmax, float& t) {
    float denom = vdot(p.normal, rd);
    if (fabsf(denom) < 1e-8F) return false;
    t = vdot(vsub(p.p0, ro), p.normal) / denom;
    if (t <= 1e-4F) return false;
    float3 hit = vadd(ro, vmul(rd, t));
    if (fabsf(p.normal.x) > 0.5F) {
        if (hit.y < bmin.y || hit.y > bmax.y) return false;
        if (hit.z < bmin.z || hit.z > bmax.z) return false;
    } else if (fabsf(p.normal.y) > 0.5F) {
        if (hit.x < bmin.x || hit.x > bmax.x) return false;
        if (hit.z < bmin.z || hit.z > bmax.z) return false;
    } else {
        if (hit.x < bmin.x || hit.x > bmax.x) return false;
        if (hit.y < bmin.y || hit.y > bmax.y) return false;
    }
    return true;
}

/**
 * @brief Linearly traverses all primitives in the scene to find the nearest ray intersection.
 * @param prims Device array of scene primitives.
 * @param count Total number of primitives.
 * @param ro Ray origin.
 * @param rd Normalized ray direction.
 * @param bmin Scene bounding box minimum corner.
 * @param bmax Scene bounding box maximum corner.
 * @param hit Output Hit record for the closest intersection.
 * @return true if any primitive was intersected.
 */
__device__ bool trace(GpuPrimitive* prims, int count, float3 ro, float3 rd,
                      float3 bmin, float3 bmax, Hit& hit) {
    hit.t = 1e30F;
    bool found = false;
    for (int i = 0; i < count; ++i) {
        float t; 
        bool hf = false;
        float3 tempNormal;
        
        switch (prims[i].type) {
            case 0: 
                hf = intersectSphere(ro, rd, prims[i], t); 
                if (hf) tempNormal = vnorm(vsub(vadd(ro, vmul(rd, t)), prims[i].center));
                break;
            case 1: 
                hf = intersectAABB(ro, rd, prims[i], t, tempNormal); 
                break;
            case 2: 
                hf = intersectPlane(ro, rd, prims[i], bmin, bmax, t); 
                if (hf) {
                    tempNormal = prims[i].normal;
                    if (vdot(tempNormal, rd) > 0.0F) tempNormal = vmul(tempNormal, -1.0F);
                }
                break;
            case 3: 
                hf = intersectTriangle(ro, rd, prims[i].v0, prims[i].v1, prims[i].v2, t); 
                if (hf) {
                    float3 e1 = vsub(prims[i].v1, prims[i].v0);
                    float3 e2 = vsub(prims[i].v2, prims[i].v0);
                    tempNormal = vnorm(vcross(e1, e2));
                    if (vdot(tempNormal, rd) > 0.0F) tempNormal = vmul(tempNormal, -1.0F);
                }
                break;
        }

        if (hf && t < hit.t) {
            hit.t = t;
            hit.materialIndex = prims[i].materialIndex;
            hit.normal = tempNormal;
            found = true;
        }
    }
    return found;
}
