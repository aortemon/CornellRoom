@page page_bottlenecks Performance Analysis & Bottlenecks

## 1. Per-Frame Time Budget Breakdown

To understand performance scaling on our target hardware (**NVIDIA GeForce RTX 3050 Laptop GPU**, 4 GB GDDR6, `sm_86`, running on **Ubuntu 24.04 + Xorg**), each frame can be divided into four sequential stages:

```mermaid
flowchart LR
    S1["1. Path Tracing Kernel<br/>O(Pixels × Bounces × Primitives)"] --> S2["2. OptiX AI Denoiser (Optional)<br/>O(Pixels) U-Net + 4× AOV Kernels"]
    S2 --> S3["3. Host-Device Sync<br/>cudaStreamSynchronize()"]
    S3 --> S4["4. Vulkan Present & WSI<br/>Fullscreen Quad + X11 VSync"]
```

Depending on screen resolution, denoiser state (`OptiX: ON/OFF`), and scene composition, the active bottleneck shifts dramatically between **display synchronization**, **neural network inference**, and **ray-intersection throughput**.

---

## 2. Bottleneck #1: X11 Display Server 60 FPS VSync Ceiling (`OptiX: OFF`)

### Observation & Measured Benchmarks
When running under Linux **X11 (`Xorg`)** with **OptiX disabled**, frame rate remains locked at **60.0 FPS** from `640×360` all the way up to `1366×768` (`1.05 MP`), even though `pathTraceKernel` finishes in a fraction of the `16.67 ms` frame budget. Only once resolution reaches `1600×900` (`1.44 MP`) does the GPU exceed the `16.67 ms` vblank interval and become compute-bound:

| Resolution | Pixel Count | FPS (`OptiX: OFF`) | Frame Time | Dominant Bottleneck |
| :--- | :--- | :--- | :--- | :--- |
| `640×360` | 0.23 MP | **60.0 FPS** | 16.67 ms | X11 VSync / Swapchain FIFO |
| `960×540` | 0.52 MP | **60.0 FPS** | 16.67 ms | X11 VSync / Swapchain FIFO |
| `1280×720` | 0.92 MP | **60.0 FPS** | 16.67 ms | X11 VSync / Swapchain FIFO |
| `1366×768` | 1.05 MP | **60.0 FPS** | 16.67 ms | X11 VSync / Swapchain FIFO |
| `1600×900` | 1.44 MP | **53.8 FPS** | 18.59 ms | CUDA Ray-Tracing Compute |
| `1920×1080` | 2.07 MP | **43.0 FPS** | 23.26 ms | CUDA Ray-Tracing Compute |

### Root Cause
1. **Compositor & Swapchain Throttling:** Under X11 (`Xorg`), window compositors synchronize presentation to the display's **60 Hz** vertical refresh rate (`VK_PRESENT_MODE_FIFO_KHR` behavior).
2. **1 SPP per Frame Coupling:** Because `Renderer::drawFrame()` traces strictly **1 sample per pixel per frame** and waits on swapchain image acquisition, progressive Monte Carlo accumulation is capped at **60 samples/sec** at resolutions \f$\le 1366\times 768\f$.

---

## 3. Bottleneck #2: Steep FPS Drop with OptiX Enabled at High Resolutions (`OptiX: ON`)

### Observation & Measured Benchmarks
Enabling the **NVIDIA OptiX AI Denoiser (`Key N`)** shifts the bottleneck from display VSync to Tensor Core U-Net inference and VRAM bandwidth as soon as resolution exceeds `640×360`. At `1920×1080`, frame rate drops from `43.0 FPS` (`OptiX: OFF`) to **`13.3 FPS`** (`OptiX: ON`, a ~3.2× frame-time increase):

| Resolution | Pixel Count | FPS (`OptiX: OFF`) | FPS (`OptiX: ON`) | Denoiser Overhead / Frame |
| :--- | :--- | :--- | :--- | :--- |
| `640×360` | 0.23 MP | 60.0 FPS | **60.0 FPS** | Masked by 16.67 ms VSync |
| `960×540` | 0.52 MP | 60.0 FPS | **46.2 FPS** | ~5.0 ms |
| `1280×720` | 0.92 MP | 60.0 FPS | **27.6 FPS** | ~19.6 ms |
| `1366×768` | 1.05 MP | 60.0 FPS | **23.4 FPS** | ~26.1 ms |
| `1600×900` | 1.44 MP | 53.8 FPS | **16.9 FPS** | ~40.6 ms |
| `1920×1080` | 2.07 MP | 43.0 FPS | **13.3 FPS** | ~51.9 ms |

### Root Cause
1. **Multi-Scale U-Net Inference Cost:** `optixDenoiserInvoke()` executes a multi-scale convolutional autoencoder across the entire framebuffer (`width × height`) every frame on the 60W RTX 3050 Laptop GPU.
2. **Additional Pre/Post-Processing Passes:** Every denoised frame runs four extra CUDA conversion kernels (`launchExtractAccum`, `launchConvertToFloat4`, `launchConvertNormalsToFloat4`, `launchConvertToUchar4`) plus `optixDenoiserComputeIntensity()` (a full-screen GPU reduction).
3. **VRAM Bandwidth Saturation:** Reading and writing multiple contiguous `float4` buffers (`16 bytes/pixel` each) alongside row-pitched Vulkan interop textures saturates the RTX 3050's 128-bit GDDR6 memory bus at Full HD (`1920×1080`).
4. **Effective Convergence Trade-Off:** Despite the lower raw FPS (`13.3–27.6 FPS`), OptiX delivers a visually noise-free image in **5–20 samples** (`< 1.5 seconds`) compared to **10,000–50,000 samples** (`3–14 minutes`) without denoising.

---

## 4. Bottleneck #3: Linear Scene Traversal (`O(N)` Primitive Loop)

### Observation
Frame time scales linearly with the number of primitives in `scenes/*.json` (for example, adding complex tessellated triangle meshes such as multi-faceted prisms noticeably lowers FPS compared to analytic spheres and planes).

### Root Cause
`trace()` in `source/cuda/Intersections.cuh` iterates sequentially through the entire `GpuPrimitive* prims` array (`for (int i = 0; i < count; ++i)`) with no spatial acceleration structure (BVH or kd-tree). Furthermore, every diffuse bounce executes **two** full scene traversals:
* One primary/bounce ray traversal in `pathTrace()`.
* One shadow ray traversal in `evalVisibility()` (and up to **6** consecutive traversals if the shadow ray passes through refractive glass objects).

---

## 5. Bottleneck #4: Bounce Depth & Mirror / Dielectric Recursion

### Observation
Scenes containing facing mirrors (`MaterialType::Mirror`) or thick refractive glass objects (`MaterialType::Glass`) exhibit substantially lower FPS than purely diffuse scenes at the same resolution and primitive count.

### Root Cause
* In `PathIntegrator.cuh`, the bounce loop permits up to **10 bounces** (`bounce < 10`) and only activates Russian Roulette termination at `bounce >= 4`.
* On diffuse surfaces (`albedo ≈ 0.75`), path throughput shrinks rapidly (\f$0.75^4 \approx 0.31\f$), so Russian Roulette terminates most rays early.
* Between facing **mirrors** (`albedo ≈ 0.95`, \f$0.95^{10} \approx 0.60\f$) or inside **glass** with Total Internal Reflection, throughput remains close to `1.0`, forcing all 32 threads in a CUDA warp to execute the full 10-bounce loop (`warp divergence` + maximum intersection count).

@image html fps_vs_resolution_combined.png "Combined FPS vs. Image Resolution comparison (OptiX OFF vs. OptiX ON)" width=100%

---

## 6. Bottleneck #5: Synchronous CPU Stall (`cudaStreamSynchronize`)

In `Renderer::drawFrame()`, the host thread calls `cudaStreamSynchronize(stream_)` immediately after `interop_->signalVulkan(stream_)`. While GPU-to-GPU ordering is already guaranteed by `cudaSemaphore_`, this CPU synchronization stalls the host thread until all CUDA and OptiX kernels finish before recording Vulkan's command buffer, preventing CPU input polling and command recording from overlapping with GPU compute.
