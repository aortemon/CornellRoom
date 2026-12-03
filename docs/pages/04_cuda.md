@page page_cuda CUDA Path Tracing & Kernels

## 1. CUDA Module Decomposition (`source/cuda/`)

To keep device code modular while preserving full cross-function inlining (`__forceinline__`) inside NVIDIA's `nvcc` compiler without incurring Relocatable Device Code (`-rdc=true`) call overhead, the CUDA backend is split into three device headers (`.cuh`) and two compilation units (`.cu`) compiled into the `cornell_cuda` static library:

```mermaid
flowchart TB
    GpuTypes["include/cuda/GpuTypes.hpp<br/>16-Byte Aligned Host/Device Structs"]
    RayTracerHpp["include/cuda/RayTracer.hpp<br/>Host Launch API & AovOutputs"]

    Math["source/cuda/CudaMath.cuh<br/>float3 Algebra, Xorshift32 PRNG,<br/>Cosine Hemisphere Sampling, linearToBgra8"]
    Isect["source/cuda/Intersections.cuh<br/>Hit Struct, Sphere/AABB/Triangle/Plane,<br/>Linear Scene Traversal trace()"]
    Integr["source/cuda/PathIntegrator.cuh<br/>beerLambert(), evalVisibility(),<br/>sampleLight(), pathTrace()"]

    RTCu["source/cuda/RayTracer.cu<br/>pathTraceKernel, launchPathTrace,<br/>resetAccumulation"]
    AovCu["source/cuda/AovKernels.cu<br/>extractAccumKernel, convertToFloat4,<br/>convertToUchar4, convertNormalsToFloat4"]

    GpuTypes --> Isect
    GpuTypes --> Integr
    Math --> Isect
    Math --> Integr
    Math --> AovCu
    Isect --> Integr
    Integr --> RTCu
    RayTracerHpp --> RTCu
    RayTracerHpp --> AovCu
```

---

## 2. Host–Device Memory Layout & 16-Byte Alignment (`GpuTypes.hpp`)

CUDA vector types (`float3` / `float4`) require strict 16-byte alignment in device memory to allow coalesced 128-bit memory transactions (`LDG.E.128`). Standard C++ `glm::vec3` is 12 bytes without padding, which would misalign struct members if copied directly to VRAM.

`GpuTypes.hpp` solves this by defining POD structures (`GpuMaterial`, `GpuPrimitive`, `GpuAreaLight`, `GpuScene`) with explicit `float _padN` fields so every `GpuVec3` starts on a 16-byte boundary:

* **`GpuMaterial` (32 bytes):** `albedo` (`float3`, 12B) + `type` (`int`, 4B) + `ior` (`float`, 4B) + `_pad0`, `_pad1` (8B).
* **`GpuPrimitive` (128 bytes):** Tagged-union layout storing `type` (`0 = Sphere`, `1 = AABB`, `2 = Plane`, `3 = Triangle`), `materialIndex`, sphere parameters (`center`, `radius`), AABB bounds (`bmin`, `bmax`), plane parameters (`p0`, `normal`), and triangle vertices (`v0`, `v1`, `v2`), padded to an exact multiple of 16 bytes.
* **`GpuAreaLight` (64 bytes):** `position`, spanning edge vectors `u` and `v`, and `emission`, each padded to 16 bytes.

---

## 3. Analytical Ray-Primitive Intersections (`Intersections.cuh`)

`trace()` performs a linear scan over `GpuPrimitive* prims` (`0 .. count - 1`), maintaining the nearest valid hit with \f$t > 10^{-4}\f$ (self-intersection epsilon):

1. **Sphere (`intersectSphere`):** Solves the quadratic ray-sphere equation \f$\|\mathbf{o} + t\mathbf{d} - \mathbf{c}\|^2 = R^2\f$. Selects the nearest positive root \f$t_0 > 10^{-4}\f$ (or \f$t_1\f$ when the ray originates inside a dielectric sphere) and computes outward normal \f$\mathbf{n} = \text{normalize}(\mathbf{p} - \mathbf{c})\f$.
2. **Axis-Aligned Bounding Box (`intersectAABB`):** Implements the Kay–Kajiya slab intersection test with guarded inverse ray directions (`1e-8F` clamp against division by zero). Reconstructs the outward axis-aligned face normal by finding the box face with minimum distance to the intersection point.
3. **Triangle (`intersectTriangle`):** Implements the Möller–Trumbore barycentric algorithm (\f$u \ge 0, v \ge 0, u + v \le 1\f$) and computes the geometric normal via \f$\mathbf{e}_1 \times \mathbf{e}_2\f$, flipping it to face against the incoming ray direction.
4. **Bounded Plane (`intersectPlane`):** Computes ray-plane intersection \f$t = \frac{(\mathbf{p}_0 - \mathbf{o}) \cdot \mathbf{n}}{\mathbf{d} \cdot \mathbf{n}}\f$ and clips the hit point against the room bounding box \f$[\mathbf{b}_{\min}, \mathbf{b}_{\max}]\f$ along the two axes orthogonal to the dominant normal axis.

---

## 4. Monte Carlo Path-Tracing Integrator (`PathIntegrator.cuh`)

For every pixel \f$(x, y)\f$, `pathTraceKernel` initializes a fast 32-bit Xorshift PRNG state (`seed + x * 1973 + y * 9277 + sampleCount * 26699`), jitters the primary ray within the pixel footprint for anti-aliasing, and invokes `pathTrace()`.

```mermaid
flowchart TD
    Start["Primary Ray (ro, rd)<br/>throughput = (1, 1, 1), result = (0, 0, 0)"] --> Loop{"bounce < 10?"}
    Loop -- No --> End["Return Linear HDR result"]
    Loop -- Yes --> Trace["trace() Closest Hit"]
    Trace -- Miss --> End
    Trace -- Hit --> Front{"frontFace?<br/>dot(rd, normal) < 0"}

    Front -- "No && Glass" --> Beer["Apply Beer-Lambert Absorption<br/>throughput *= exp(-sigma * hit.t)"]
    Front -- Yes --> MatType{"Material Type?"}
    Beer --> MatType

    MatType -- "3: Emissive" --> EmCheck{"bounce == 0 ||<br/>specularBounce?"}
    EmCheck -- Yes --> AddEm["result += throughput * albedo"]
    EmCheck -- No --> End
    AddEm --> End

    MatType -- "0: Diffuse" --> NEE["1. Next Event Estimation (NEE)<br/>Sample AreaLight -> evalVisibility()<br/>Weight via MIS Balance Heuristic"]
    NEE --> BSDF["2. Cosine Hemisphere Bounce<br/>If ray hits Light -> Add MIS-weighted BSDF contrib"]
    BSDF --> UpdateDiff["throughput *= albedo<br/>specularBounce = false"]

    MatType -- "1: Mirror" --> Refl["rd = reflect(rd, n)<br/>throughput *= albedo<br/>specularBounce = true"]

    MatType -- "2: Glass" --> Fresnel["Schlick Fresnel F & Snell Refraction<br/>TIR or rand < F ? Reflect : Refract<br/>specularBounce = true"]

    UpdateDiff --> RR{"bounce >= 4?"}
    Refl --> RR
    Fresnel --> RR

    RR -- No --> Loop
    RR -- Yes --> RRSurvive{"rand() > clamp(max(T), 0.95)?"}
    RRSurvive -- Yes --> End
    RRSurvive -- No --> RRScale["throughput /= p"] --> Loop
```

### Key Physically Based Mechanisms
* **Multiple Importance Sampling (MIS):** On diffuse surfaces, direct illumination is sampled explicitly on the rectangular area light (`sampleLight`) and weighted against BSDF hemisphere sampling via the balance heuristic \f$w = \frac{p_a}{p_a + p_b}\f$. When an indirect cosine-sampled ray happens to strike the emissive ceiling triangles, its contribution is weighted by \f$\frac{p_{\text{BSDF}}}{p_{\text{BSDF}} + p_{\text{light}}}\f$, preventing double-counting while eliminating fireflies.
* **Colored Glass Shadows (`evalVisibility`):** Shadow rays do not treat glass as opaque occluders. Instead, `evalVisibility()` marches through up to **6** dielectric interfaces along the shadow segment, attenuating light by \f$(1 - F_{\text{Schlick}})\f$ at each boundary and applying exponential Beer-Lambert absorption across interior glass segments.
* **Russian Roulette:** From bounce 4 onward, paths with low throughput terminate probabilistically with survival probability \f$p = \min(\max(T_r, T_g, T_b), 0.95)\f$, dividing surviving throughput by \f$p\f$ to preserve mathematical unbiasedness.

---

## 5. Progressive Accumulation & AOV Conversion Kernels (`RayTracer.cu`, `AovKernels.cu`)

1. **Progressive Accumulation (`pathTraceKernel`):** Adds each frame's linear HDR sample into `state.accum[idx]` (`float4`, where `.w` stores the sample count). Computes the running average `accum.rgb / accum.w`, applies Reinhard tone mapping \f$\frac{c}{1 + c}\f$ and sRGB gamma encoding (`linearToBgra8`), and writes the packed `uchar4` directly to Vulkan's `out.color` at byte offset `(size_t)y * colorPitch + (size_t)x * 4`.
2. **Primary-Hit AOV Capture (`sampleCount == 0`):** On the first sample after startup or camera movement, `pathTraceKernel` also populates:
   * `out.normals`: World-space normal remapped from \f$[-1, 1]\f$ to \f$[0, 255]\f$ in BGRA byte order.
   * `out.albedo`: Primary surface albedo clamped to \f$[0, 1]\f$ and quantized to BGRA8.
   * `out.depth`: Raw floating-point hit distance \f$t\f$ (`1e30F` on sky miss).
3. **OptiX Format Translation (`AovKernels.cu`):**
   * `extractAccumKernel`: Outputs un-tonemapped linear HDR `float4` beauty color (`accum.rgb / accum.w`).
   * `convertToFloat4`: Unpacks pitched BGRA8 `out.albedo` into contiguous RGBA `float4` in \f$[0, 1]\f$.
   * `convertNormalsToFloat4`: Unpacks pitched BGRA8 `out.normals` back into signed \f$[-1, 1]\f$ `float4` vectors.
   * `convertToUchar4`: Tone-maps denoised linear HDR `float4` output from OptiX and writes BGRA8 back into `out.color`.
