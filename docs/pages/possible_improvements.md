@page page_improvements Future Roadmap & Possible Improvements

While **CornellRoom** achieves real-time interactive path tracing with zero-copy Vulkan–CUDA interoperability and NVIDIA OptiX AI denoising, several high-impact architectural and algorithmic upgrades can push rendering performance, geometric complexity, and visual realism significantly further.

---

## 1. Bounding Volume Hierarchy (BVH) Spatial Acceleration

### Current Limitation
`trace()` in `source/cuda/Intersections.cuh` evaluates ray-primitive intersections via a linear `O(N)` loop over every primitive in the scene. While sufficient for analytical Cornell Box scenes (~10–30 primitives), frame rate degrades rapidly when loading high-polygon triangle meshes (`.obj` / `.gltf`).

### Proposed Architecture
* **Host-Side SAH Builder:** Construct a Surface Area Heuristic (SAH) **Bounding Volume Hierarchy (BVH)** on the CPU during `SceneParser::load()`, flattening tree nodes into a cache-friendly 32-byte `GpuBvhNode` array (`bmin`, `bmax`, `leftChild` / `firstPrim`, `primCount`).
* **Stack-Based GPU Traversal:** Replace the linear loop in `trace()` with a fixed-size per-thread traversal stack (`int stack[32]`) using ray-AABB slab culling, reducing intersection complexity from `O(N)` to `O(log N)` and enabling scenes with hundreds of thousands of triangles.

---

## 2. Hardware Ray Tracing via OptiX Raygen / Closest-Hit Pipelines

### Current Limitation
Currently, NVIDIA OptiX is used exclusively as a post-process neural denoiser (`OptixDenoiser`), while all ray traversal and intersection math executes on general-purpose CUDA shading cores.

### Proposed Architecture
* **RT Core Acceleration (`optixTrace`):** Migrate scene traversal to a full **OptiX 8 Ray Tracing Pipeline** (`__raygen__`, `__closesthit__`, `__anyhit__`, `__miss__`) backed by hardware-accelerated **OptixAccel** (GAS/IAS) structures.
* **Impact:** Offloading BVH traversal and triangle intersection to dedicated **RT Cores** on the RTX 3050 GPU eliminates warp divergence during tree traversal and delivers a **3×–10× ray throughput increase** on complex scenes.

---

## 3. Temporal AI Denoising & Screen-Space Motion Vectors

### Current Limitation
`OptixDenoiserWrapper` currently runs in single-frame spatial HDR mode (`OPTIX_DENOISER_MODEL_KIND_HDR`), and any camera movement (`Camera::dirty_`) wipes `accum_` completely—causing visible frame-to-frame shimmer during continuous movement.

### Proposed Architecture
* **Motion Vector AOV (`flowAov_`):** Store the previous frame's view-projection matrix (`prevViewProj`) in `Renderer`. For every primary hit point \f$\mathbf{p}\f$, reproject into previous screen coordinates \f$\mathbf{uv}_{\text{prev}}\f$ and output 2D optical flow \f$\Delta \mathbf{uv} = \mathbf{uv}_{\text{curr}} - \mathbf{uv}_{\text{prev}}\f$.
* **Temporal Denoiser Model:** Switch `optixDenoiserCreate()` to **`OPTIX_DENOISER_MODEL_KIND_TEMPORAL`**, passing `flowAov_` and the previous frame's denoised output (`previousOutput`) into `OptixDenoiserGuideLayer` and `OptixDenoiserLayer` for temporally stable, flicker-free denoising during camera motion.

---

## 4. Microfacet Cook–Torrance GGX BSDF & HDRI Environment Lighting

### Current Limitation
The material system supports ideal Lambertian diffuse, delta mirrors, and smooth dielectric glass, with lighting restricted to a single rectangular area emitter.

### Proposed Architecture
* **Physically Based Metallic-Roughness Workflow:** Add a **Cook–Torrance GGX** microfacet BSDF (`roughness`, `metallic`) with VNDF (Visible Normal Distribution Function) importance sampling (`sampleGGXVNDF`) to render brushed metals, glossy plastics, and frosted glass.
* **Importance-Sampled HDRI Sky Dome:** Load equirectangular `.hdr` / `.exr` environment maps and build a 2D marginal/conditional CDF table on the GPU so miss rays and NEE environment sampling produce realistic outdoor and studio illumination.

---

## 5. Multi-Sample Batching Decoupled from Display VSync

### Current Limitation
Because `Renderer::drawFrame()` dispatches strictly **1 sample per pixel per frame** and synchronizes with X11 VSync (`60 Hz`), convergence on fast scenes is artificially throttled to 60 samples/sec even when the GPU is idle 85% of the frame period.

### Proposed Architecture
* **Adaptive Samples-Per-Frame (`samplesPerFrame`):** Measure GPU kernel execution time via `cudaEventElapsedTime()` and dynamically loop `samplesPerFrame` iterations inside `pathTraceKernel` (or launch multiple kernel batches before signaling `cudaSemaphore_`) to saturate the 16.67 ms frame budget, multiplying convergence speed by **4×–8×** under 60 Hz VSync.

```mermaid
flowchart LR
    subgraph Current["Current Pipeline (v1.0)"]
        C1["Linear O(N) Loop<br/>(CUDA Cores)"] --> C2["1 SPP / Frame<br/>(60 Hz VSync Cap)"]
        C2 --> C3["Spatial OptiX HDR<br/>(Reset on Move)"]
    end

    subgraph Future["Target Next-Gen Pipeline (v2.0)"]
        F1["Hardware RT Cores<br/>(OptiX GAS / SAH BVH)"] --> F2["Adaptive Multi-SPP<br/>(Full 16.6ms Budget)"]
        F2 --> F3["Temporal OptiX<br/>(Motion Vectors + GGX)"]
    end

    Current -. "Evolution Roadmap" .-> Future
```
