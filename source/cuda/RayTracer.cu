/**
 * @file RayTracer.cu
 * @brief Primary CUDA path-tracing kernel entry point and host-side launch/reset wrappers.
 */
// NOLINTBEGIN

#include "cuda/RayTracer.hpp"
#include "CudaMath.cuh"
#include "Intersections.cuh"
#include "PathIntegrator.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector_functions.h>
#include <vector_types.h>

/**
 * @brief Main CUDA path-tracing kernel executed once per pixel per frame.
 * @details Generates a sub-pixel jittered primary camera ray, integrates incoming radiance via pathTrace(),
 *          accumulates linear HDR samples into state.accum, tone-maps the running average to BGRA8 into out.color,
 *          and on sample 0 populates primary-hit auxiliary AOVs (normals, albedo, depth) for debugging and OptiX denoising.
 * @param out Mapped Vulkan-CUDA interop AOV pointers.
 * @param state Progressive accumulation buffer and current sample index.
 * @param colorPitch Row stride of out.color in bytes.
 * @param normalsPitch Row stride of out.normals in bytes.
 * @param albedoPitch Row stride of out.albedo in bytes.
 * @param depthPitch Row stride of out.depth in bytes.
 * @param camPos World-space camera origin.
 * @param camForward Normalized camera forward direction.
 * @param camRight Normalized camera right direction.
 * @param camUp Normalized camera up direction.
 * @param tanHalfFov Tangent of half the vertical field of view.
 * @param aspect Viewport aspect ratio (width / height).
 * @param prims Device array of scene primitives.
 * @param mats Device array of scene materials.
 * @param primCount Total number of primitives.
 * @param matCount Total number of materials.
 * @param light Rectangular area light descriptor.
 * @param bmin Scene bounding box minimum corner.
 * @param bmax Scene bounding box maximum corner.
 * @param seed Base per-frame PRNG seed.
 */
__global__ void pathTraceKernel(AovOutputs out, PathTracerState state,
                                int colorPitch, int normalsPitch, int albedoPitch, int depthPitch,
                                float3 camPos, float3 camForward, float3 camRight, float3 camUp,
                                float tanHalfFov, float aspect,
                                GpuPrimitive* prims, GpuMaterial* mats,
                                int primCount, int matCount,
                                GpuAreaLight light,
                                float3 bmin, float3 bmax,
                                unsigned int seed) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= state.width || y >= state.height) return;

    unsigned int rng = seed + x * 1973 + y * 9277 + state.sampleCount * 26699;
    float jx = randf(rng);
    float jy = randf(rng);

    float u = (2.0F * (x + jx) / state.width - 1.0F) * aspect * tanHalfFov;
    float v = (1.0F - 2.0F * (y + jy) / state.height) * tanHalfFov;
    float3 dir = vnorm(vadd(camForward, vadd(vmul(camRight, u), vmul(camUp, v))));

    float3 color = pathTrace(camPos, dir, prims, primCount, mats, light, bmin, bmax, rng);

    int idx = y * state.width + x;
    float4 prev = state.accum[idx];
    float4 acc = make_float4(prev.x + color.x, prev.y + color.y, prev.z + color.z, prev.w + 1.0F);
    state.accum[idx] = acc;

    float inv = 1.0F / acc.w;
    uchar4 finalColor = linearToBgra8(make_float3(acc.x * inv, acc.y * inv, acc.z * inv));

    uint8_t* colorBase = reinterpret_cast<uint8_t*>(out.color);
    *reinterpret_cast<uchar4*>(colorBase + (size_t)y * colorPitch + (size_t)x * 4) = finalColor;

    if (state.sampleCount == 0) {
        Hit h;
        if (trace(prims, primCount, camPos, dir, bmin, bmax, h)) {
            float3 nrm = vmul(vadd(h.normal, make_float3(1,1,1)), 0.5F);
            uint8_t* nBase = reinterpret_cast<uint8_t*>(out.normals);
            //  BGRA for VK_FORMAT_B8G8R8A8_UNORM
            *reinterpret_cast<uchar4*>(nBase + (size_t)y * normalsPitch + (size_t)x * 4) =
                make_uchar4((unsigned char)(nrm.z * 255), (unsigned char)(nrm.y * 255), (unsigned char)(nrm.x * 255), 255);

            GpuMaterial m = mats[h.materialIndex];
            uint8_t* aBase = reinterpret_cast<uint8_t*>(out.albedo);
            float ax = fminf(fmaxf(m.albedo.x, 0.0F), 1.0F);
            float ay = fminf(fmaxf(m.albedo.y, 0.0F), 1.0F);
            float az = fminf(fmaxf(m.albedo.z, 0.0F), 1.0F);
            //  BGRA 
            *reinterpret_cast<uchar4*>(aBase + (size_t)y * albedoPitch + (size_t)x * 4) =
                make_uchar4((unsigned char)(az * 255), (unsigned char)(ay * 255), (unsigned char)(ax * 255), 255);

            out.depth[(size_t)y * (depthPitch / 4) + (size_t)x] = h.t;
        } else {
            uint8_t* nBase = reinterpret_cast<uint8_t*>(out.normals);
            *reinterpret_cast<uchar4*>(nBase + (size_t)y * normalsPitch + (size_t)x * 4) = make_uchar4(0,0,0,255);
            uint8_t* aBase = reinterpret_cast<uint8_t*>(out.albedo);
            *reinterpret_cast<uchar4*>(aBase + (size_t)y * albedoPitch + (size_t)x * 4) = make_uchar4(0,0,0,255);
            out.depth[(size_t)y * (depthPitch / 4) + (size_t)x] = 1e30F;
        }
    }
}

/**
 * @brief Configures a 16x16 CUDA thread block grid and launches pathTraceKernel asynchronously.
 */
void launchPathTrace(AovOutputs out, PathTracerState state,
                     int colorPitch, int normalsPitch, int albedoPitch, int depthPitch,
                     float3 camPos, float3 camForward, float3 camRight, float3 camUp,
                     float tanHalfFov, float aspect,
                     GpuPrimitive* dPrimitives, GpuMaterial* dMaterials,
                     int primitiveCount, int materialCount,
                     GpuAreaLight light,
                     float3 boundsMin, float3 boundsMax,
                     unsigned int seed,
                     cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((state.width + block.x - 1) / block.x, (state.height + block.y - 1) / block.y);
    pathTraceKernel<<<grid, block, 0, stream>>>(
        out, state,
        colorPitch, normalsPitch, albedoPitch, depthPitch,
        camPos, camForward, camRight, camUp,
        tanHalfFov, aspect,
        dPrimitives, dMaterials, primitiveCount, materialCount,
        light, boundsMin, boundsMax, seed);
}

/**
 * @brief Asynchronously zeroes the progressive HDR radiance accumulation buffer.
 */
void resetAccumulation(float4* accum, int width, int height, cudaStream_t stream) {
    cudaMemsetAsync(accum, 0, width * height * sizeof(float4), stream);
}

// NOLINTEND
