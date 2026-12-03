@page page_workarounds Engineering Workarounds & Interop Solutions

Building a zero-copy pipeline across **Vulkan 1.2**, **NVIDIA CUDA 12**, and **NVIDIA OptiX** introduces subtle hardware-alignment, memory-layout, synchronization, and light-transport corner cases. This page documents the architectural and algorithmic workarounds engineered in **CornellRoom** to solve them cleanly.

---

## 1. Linear Image Tiling & Hardware Row-Pitch Padding (`VK_IMAGE_TILING_LINEAR`)

### The Problem
Standard Vulkan render targets use `VK_IMAGE_TILING_OPTIMAL`, where the GPU stores texels in opaque, vendor-specific Z-order / Morton-curve blocks for cache locality. CUDA kernels cannot index `VK_IMAGE_TILING_OPTIMAL` memory using standard 2D array pointers (`uchar4*` or `float*`) without wrapping allocations in `cudaMipmappedArray_t` and `cudaSurfaceObject_t` descriptors—which in turn are incompatible with raw linear pointer interfaces expected by `OptixImage2D`.

### The Workaround
1. `VulkanContext::createAovImage()` creates all four AOV images with **`VK_IMAGE_TILING_LINEAR`** and **`VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`**.
2. Because GPU hardware aligns each scanline of a linear image to a multiple of 64 or 256 bytes (meaning `rowPitch >= width * 4`), `createAovImage()` queries `vkGetImageSubresourceLayout()` immediately after binding memory and stores the exact byte stride in `AovImage::rowPitch`.
3. Every CUDA kernel computes pixel addresses via explicit byte-stride arithmetic rather than `y * width + x`:

```mermaid
flowchart LR
    subgraph VRAM["Device-Local VRAM (VK_IMAGE_TILING_LINEAR)"]
        Row0["Row 0: [Pixel 0 .. Pixel W-1] + [Hardware Padding Bytes]"]
        Row1["Row 1: [Pixel 0 .. Pixel W-1] + [Hardware Padding Bytes]"]
    end

    Pitch["vkGetImageSubresourceLayout()<br/>-> aov.rowPitch (bytes)"] --> Addr["CUDA Byte Offset Calculation:<br/>base + (size_t)y * rowPitch + (size_t)x * 4"]
    Addr --> Row0
    Addr --> Row1
```

---

## 2. BGRA8 vs. RGBA Float4 Channel Swizzling & HDR Extraction

### The Problem
Two format mismatches exist between Vulkan presentation and NVIDIA OptiX AI denoising:
* **Byte Ordering:** Linux X11 swapchains and `VK_FORMAT_B8G8R8A8_UNORM` store pixels in **BGRA** order (`uchar4.x = Blue, .y = Green, .z = Red`), whereas OptiX expects **RGBA** channel order (`float4.x = Red, .y = Green, .z = Blue`).
* **Dynamic Range & Gamma:** `out.color` is already Reinhard tone-mapped and sRGB gamma-encoded for immediate display. Passing tone-mapped sRGB pixels into `OPTIX_DENOISER_MODEL_KIND_HDR` degrades highlight reconstruction and breaks energy conservation.

### The Workaround
* `linearToBgra8()` packs channels in `(B, G, R, 255)` order when writing directly to Vulkan interop buffers.
* When OptiX is active (`Key N`), `AovKernels.cu` bypasses `out.color` as an input: `launchExtractAccum()` reads un-tonemapped linear HDR radiance straight from `accum_.xyz / accum_.w`, while `launchConvertToFloat4()` and `launchConvertNormalsToFloat4()` swizzle `.z` and `.x` to convert pitched `BGRA8` albedo and normal AOVs into contiguous `RGBA` `float4` buffers.

---

## 3. Dual Representation of Rectangular Area Lights (Analytical Quad + Emissive Triangles)

### The Problem
In Monte Carlo path tracing with Next Event Estimation (NEE), direct lighting (`sampleLight()`) samples points uniformly across an analytical parallelogram `(position, u, v)` for low-variance soft shadows. However, primary camera rays (`bounce == 0`) and specular rays reflected off mirrors or refracted through glass only intersect the scene's `GpuPrimitive` list—they would pass right through an analytical-only light source, making the ceiling lamp invisible in direct view and reflections.

### The Workaround
During scene loading, `SceneParser::load()` automatically generates **two `PrimitiveType::Triangle` primitives** with `MaterialType::Emissive` covering the exact quad `[c - u - v, c + u - v, c + u + v, c - u + v]` and appends them to `Scene::primitives`.

```mermaid
flowchart TD
    Parser["SceneParser::load()"] --> Quad["Analytical GpuAreaLight<br/>(Used by NEE sampleLight())"]
    Parser --> Tris["2x Emissive Triangles in GpuPrimitive[]<br/>(Hit by Primary & Bounce Rays)"]

    HitEm["pathTrace() Hits Emissive Triangle"] --> Check{"bounce == 0 || specularBounce?"}
    Check -- Yes --> Full["Add Full Radiance (throughput * emission)<br/>(Direct View or Mirror/Glass Reflection)"]
    Check -- No --> DiffuseHit["Diffuse Indirect Hit:<br/>Already Handled & MIS-Weighted in Diffuse Branch"]
```

To prevent **double-counting** direct illumination on diffuse surfaces (where NEE already sampled the light), `pathTrace()` only adds emissive triangle radiance directly when `bounce == 0 || specularBounce` is true, while diffuse indirect hits on the emitter are weighted via the MIS balance heuristic inside the diffuse bounce handler.

---

## 4. First-Frame External Semaphore Deadlock Prevention (`firstFrame_`)

### The Problem
In steady-state rendering, `Renderer::drawFrame()` calls `interop_->waitForVulkan(stream_)` before launching `pathTraceKernel` so CUDA does not overwrite shared AOV memory while Vulkan's fragment shader is still reading it. However, `cudaSemaphore_` is only signaled by Vulkan at the end of `VulkanContext::drawFrame()`. On the very first frame after startup—or immediately after a swapchain resize—Vulkan has not yet submitted a frame, so waiting on `cudaSemaphore_` would permanently deadlock the CUDA stream.

### The Workaround
`Renderer` maintains a `bool firstFrame_ = true` flag (which is also reset to `true` inside `Renderer::onSwapchainRecreated()`). On frame 0, CUDA skips `waitForVulkan(stream_)`, renders immediately, and signals `cudaSemaphore_` for Vulkan; from frame 1 onward, the full bidirectional semaphore handshake engages.

---

## 5. Forced Primary CUDA Context Initialization Before OptiX Setup

### The Problem
`OptixDenoiserWrapper::initialize()` requires an active CUDA Driver API `CUcontext` (`cuCtxGetCurrent(&cu_ctx)`). Because CUDA Runtime initializes its primary context lazily upon the first device-allocating or synchronizing runtime call, calling `cuCtxGetCurrent()` too early can return `nullptr`, causing `optixDeviceContextCreate()` to fail.

### The Workaround
Both `Renderer::Renderer()` and `Renderer::onSwapchainRecreated()` execute a no-op **`cudaFree(nullptr)`** immediately before calling `cuCtxGetCurrent(&cu_ctx)`, guaranteeing that the primary CUDA context is active and bound to the calling host thread.

---

## 6. Bounded Infinite Planes & Self-Intersection Epsilon Offsets

### The Problem
* **Infinite Planes:** Analytical planes (`dot(p - p0, n) = 0`) extend infinitely in 3D space and would enclose or occlude exterior camera viewpoints if left unclipped.
* **Shadow Acne / Self-Intersection:** Floating-point rounding at ray-surface hit points causes secondary shadow or bounce rays to immediately re-intersect the originating surface at \f$t \approx 10^{-7}\f$.

### The Workaround
* `intersectPlane()` clips every analytical plane intersection against the scene's `roomBounds` (`[bmin, bmax]`) along the two axes perpendicular to the plane's dominant normal component.
* All ray origins for shadow rays (`evalVisibility`), diffuse bounces, reflections, and refractions are offset along the surface normal by `1e-3F` (`vadd(hitPos, vmul(n, 1e-3F))`), and all intersection routines reject hits with `t <= 1e-4F`.

---

## 7. Multi-Interface Glass Shadow Attenuation (`evalVisibility` Step Loop)

### The Problem
A single binary shadow ray (`hit ? 0 : 1`) renders solid black shadows behind transparent glass spheres and prisms, completely missing refractive light transmission and colored caustics.

### The Workaround
`evalVisibility()` marches along the shadow ray in a bounded loop (`for (int step = 0; step < 6; ++step)`), advancing past up to 6 transparent `MaterialType::Glass` boundaries (`curOrigin += dir * (h.t + 1e-3F)`), accumulating Fresnel transmission `(1 - F)` at each surface crossing and Beer–Lambert exponential color absorption across interior segments.
