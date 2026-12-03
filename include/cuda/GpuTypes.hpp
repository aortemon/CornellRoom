/**
 * @file GpuTypes.hpp
 * @brief Device-compatible data structures and vector aliases aligned for CUDA memory access.
 */
#pragma once

#ifdef __CUDACC__
  #include <vector_types.h>
  using GpuVec3 = float3; ///< 3-component floating-point vector type on CUDA device.
  using GpuVec4 = float4; ///< 4-component floating-point vector type on CUDA device.
  #define GPU_INLINE __device__ __forceinline__
#else
  #include <glm/glm.hpp>
  /** @brief Host-side 3-component vector matching CUDA `float3` layout. */
  struct GpuVec3 { float x, y, z; };
  /** @brief Host-side 4-component vector matching CUDA `float4` layout. */
  struct GpuVec4 { float x, y, z, w; };
  #define GPU_INLINE inline
#endif

/**
 * @struct GpuMaterial
 * @brief 16-byte aligned GPU representation of a surface material.
 */
struct GpuMaterial {
    GpuVec3 albedo; ///< Surface reflectance or emission color.
    int     type;   ///< Material interaction type (corresponds to MaterialType).
    float   ior;    ///< Index of refraction for dielectric materials.
    float   _pad0;  ///< Explicit padding for 16-byte structure alignment.
    float   _pad1;  ///< Explicit padding for 16-byte structure alignment.
};

/**
 * @struct GpuPrimitive
 * @brief GPU-aligned representation of a geometric primitive for CUDA ray intersection.
 * @details Explicit padding fields ensure 16-byte alignment across host and device compilers.
 */
struct GpuPrimitive {
    int      type;          ///< Primitive type identifier (corresponds to PrimitiveType).
    int      materialIndex; ///< Index into the GpuScene::materials array.
    float    _pad0;         ///< Padding to align subsequent `float3` members.
    float    _pad1;         ///< Padding to align subsequent `float3` members.
    GpuVec3  center;        ///< Sphere center coordinates.
    float    radius;        ///< Sphere radius.
    GpuVec3  bmin;          ///< Minimum corner of an Axis-Aligned Bounding Box (AABB).
    float    _pad2;         ///< Padding to align `bmax` to 16 bytes.
    GpuVec3  bmax;          ///< Maximum corner of an Axis-Aligned Bounding Box (AABB).
    float    _pad3;         ///< Padding to align `p0` to 16 bytes.
    GpuVec3  p0;            ///< Reference point on an infinite plane.
    float    _pad4;         ///< Padding to align `normal` to 16 bytes.
    GpuVec3  normal;        ///< Surface normal of an infinite plane.
    float    _pad5;         ///< Padding to align `v0` to 16 bytes.
    GpuVec3  v0;            ///< First vertex of a triangle.
    float    _pad6;         ///< Padding to align `v1` to 16 bytes.
    GpuVec3  v1;            ///< Second vertex of a triangle.
    float    _pad7;         ///< Padding to align `v2` to 16 bytes.
    GpuVec3  v2;            ///< Third vertex of a triangle.
    float    _pad8;         ///< Trailing padding for struct size alignment.
};

/**
 * @struct GpuAreaLight
 * @brief GPU-aligned rectangular area light descriptor.
 */
struct GpuAreaLight {
    GpuVec3 position; ///< Origin corner of the rectangular light source.
    float   _pad0;    ///< Padding to align `u` to 16 bytes.
    GpuVec3 u;        ///< First spanning edge vector of the light quad.
    float   _pad1;    ///< Padding to align `v` to 16 bytes.
    GpuVec3 v;        ///< Second spanning edge vector of the light quad.
    float   _pad2;    ///< Padding to align `emission` to 16 bytes.
    GpuVec3 emission; ///< Emitted radiance RGB values.
    float   _pad3;    ///< Trailing padding for 16-byte alignment.
};

/**
 * @struct GpuScene
 * @brief Device-side scene descriptor passed to path-tracing kernels.
 */
struct GpuScene {
    GpuPrimitive* primitives;     ///< Device pointer to the array of scene primitives.
    GpuMaterial*  materials;      ///< Device pointer to the array of scene materials.
    int           primitiveCount; ///< Total number of primitives in `primitives`.
    int           materialCount;  ///< Total number of materials in `materials`.
    GpuAreaLight  light;          ///< Primary rectangular area light source.
    GpuVec3       boundsMin;      ///< Minimum corner of the scene bounding box.
    float         _pad0;          ///< Padding to align `boundsMax` to 16 bytes.
    GpuVec3       boundsMax;      ///< Maximum corner of the scene bounding box.
    float         _pad1;          ///< Trailing padding for struct alignment.
};
