/**
 * @file CudaMath.cuh
 * @brief Device-side 3D vector algebra, Xorshift32 PRNG, cosine-weighted hemisphere sampling, and Reinhard/sRGB tone mapping.
 */
#pragma once
#include <cmath>
#include <vector_functions.h>
#include <vector_types.h>

/** @brief Component-wise addition of two float3 vectors. */
__device__ inline float3 vadd(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }

/** @brief Component-wise subtraction of two float3 vectors. */
__device__ inline float3 vsub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }

/** @brief Multiplies a float3 vector by a scalar. */
__device__ inline float3 vmul(float3 a, float s)  { return make_float3(a.x * s, a.y * s, a.z * s); }

/** @brief Component-wise (Hadamard) product of two float3 vectors. */
__device__ inline float3 vmulv(float3 a, float3 b){ return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }

/** @brief Computes the Euclidean dot product of two float3 vectors. */
__device__ inline float  vdot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

/** @brief Computes the 3D cross product of two float3 vectors. */
__device__ inline float3 vcross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

/**
 * @brief Normalizes a float3 vector.
 * @param a Input vector.
 * @return Unit-length vector, or (0, 1, 0) if the input norm is below 1e-8F.
 */
__device__ inline float3 vnorm(float3 a) {
    float l = sqrtf(vdot(a, a));
    return l > 1e-8F ? vmul(a, 1.0F / l) : make_float3(0, 1, 0);
}

/**
 * @brief Computes the ideal specular reflection vector of incident ray i around surface normal n.
 * @param i Incident ray direction pointing toward the surface.
 * @param n Unit surface normal pointing outward.
 * @return Reflected direction vector.
 */
__device__ inline float3 vreflect(float3 i, float3 n) { return vsub(i, vmul(n, 2.0F * vdot(i, n))); }

/**
 * @brief Advances a 32-bit Xorshift pseudo-random number generator state.
 * @param s Mutable RNG seed state.
 * @return Next 32-bit pseudo-random unsigned integer.
 */
__device__ inline unsigned int xorshift32(unsigned int& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

/**
 * @brief Generates a uniformly distributed pseudo-random float in [0, 1).
 * @param s Mutable RNG seed state.
 * @return Uniform random float in [0, 1).
 */
__device__ inline float randf(unsigned int& s) {
    return (xorshift32(s) & 0x00FFFFFF) / 16777216.0F;
}

/**
 * @brief Generates a cosine-weighted random direction on the hemisphere oriented around normal.
 * @details Uses Malley's method (uniform disk projection lifted to the hemisphere) and builds an orthonormal TBN basis.
 * @param normal Unit surface normal defining the hemisphere pole.
 * @param seed Per-thread RNG seed state.
 * @return Unit-length sampled direction in world space.
 */
__device__ inline float3 cosineSampleHemisphere(float3 normal, unsigned int& seed) {
    float r1 = randf(seed);
    float r2 = randf(seed);
    float phi = 2.0F * 3.14159265F * r1;
    float r = sqrtf(r2);
    float x = r * cosf(phi);
    float y = r * sinf(phi);
    float z = sqrtf(fmaxf(0.0F, 1.0F - r2));

    float3 up = fabsf(normal.y) < 0.999F ? make_float3(0, 1, 0) : make_float3(1, 0, 0);
    float3 tangent = vnorm(vcross(up, normal));
    float3 bitangent = vcross(normal, tangent);

    return vnorm(vadd(vmul(tangent, x), vadd(vmul(bitangent, y), vmul(normal, z))));
}

/**
 * @brief Applies Reinhard tone mapping and linear-to-sRGB gamma transfer, packing the result into BGRA8 format.
 * @param c Linear HDR RGB radiance vector.
 * @return Quantized BGRA8 pixel ready for VK_FORMAT_B8G8R8A8_UNORM interop images.
 */
__device__ inline uchar4 linearToBgra8(float3 c) {
    c.x = c.x / (1.0F + fmaxf(c.x, 0.0F));
    c.y = c.y / (1.0F + fmaxf(c.y, 0.0F));
    c.z = c.z / (1.0F + fmaxf(c.z, 0.0F));

    /// Converts a single linear channel in [0, 1] to gamma-encoded sRGB.
    auto toSrgb = [](float v) {
        v = fminf(fmaxf(v, 0.0F), 1.0F);
        return (v <= 0.0031308F) ? (v * 12.92F) : (1.055F * powf(v, 1.0F / 2.4F) - 0.055F);
    };

    return make_uchar4(
        (unsigned char)(toSrgb(c.z) * 255.0F),
        (unsigned char)(toSrgb(c.y) * 255.0F),
        (unsigned char)(toSrgb(c.x) * 255.0F),
        255
    );
}
