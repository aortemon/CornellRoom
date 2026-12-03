@mainpage CornellRoom — Interactive CUDA / Vulkan / OptiX Path Tracer

## Project Overview

**CornellRoom** is an interactive, physically based unidirectional Monte Carlo **Path Tracer** engineered from scratch in **C++17**, **NVIDIA CUDA**, **NVIDIA OptiX**, and **Vulkan 1.2**.

Unlike conventional GPU compute renderers that copy rendered images from CUDA device memory back to system RAM (`cudaMemcpyDeviceToHost`) and re-upload them into a graphics API texture (`vkCmdCopyBufferToImage`), **CornellRoom** implements a **zero-copy, pure-VRAM Vulkan–CUDA interoperability pipeline**:

1. **Vulkan** allocates four Arbitrary Output Variable (AOV) images (`Color`, `Normals`, `Albedo`, `Depth`) using linear memory tiling (`VK_IMAGE_TILING_LINEAR`) backed by exportable device-local VRAM (`VK_KHR_external_memory_fd`).
2. **CUDA** imports those POSIX file descriptors (`cudaImportExternalMemory`) directly into its virtual address space, allowing path-tracing kernels to write pixel data straight into Vulkan-sampled textures without PCIe bus transfers or CPU staging buffers.
3. **Cross-API GPU Synchronization** is achieved via an exported binary semaphore (`VK_KHR_external_semaphore_fd` / `cudaImportExternalSemaphore`), ensuring strict producer-consumer ordering between CUDA compute kernels and Vulkan's fragment shader presentation pass.
4. **NVIDIA OptiX AI Denoiser** is loaded dynamically at runtime directly from the GPU driver (`libnvoptix.so` via OptiX header-only stubs) to reconstruct noise-free HDR images from low-sample Monte Carlo inputs using primary-hit albedo and normal guide buffers.

---

## High-Level Data & Control Flow

```mermaid
flowchart LR
    subgraph InputLayer["1. Host & Scene Layer (C++17 / GLFW)"]
        JSON["scenes/*.json<br/>(Geometry, Materials, Light)"] --> Parser["SceneParser"]
        Parser --> SceneMem["GpuPrimitive[] & GpuMaterial[]<br/>Uploaded to CUDA VRAM"]
        GLFW["GLFW Events<br/>(WASD, Mouse, Hotkeys)"] --> Cam["Camera & Input<br/>(Dirty Flag Tracking)"]
    end

    subgraph ComputeLayer["2. Compute & AI Layer (CUDA 12 / OptiX)"]
        SceneMem --> PT["pathTraceKernel (RayTracer.cu)<br/>1 SPP Monte Carlo + NEE + MIS"]
        Cam --> PT
        PT --> Accum["accum_ (float4 HDR)<br/>Progressive Radiance Sum"]
        PT --> AOVs["Linear Shared AOVs<br/>Normals / Albedo / Depth / Color"]
        Accum --> Optix["OptixDenoiserWrapper<br/>(libnvoptix.so + Guide AOVs)"]
        AOVs --> Optix
        Optix --> FinalColor["Tone-Mapped BGRA8<br/>(colorAov_)"]
    end

    subgraph PresentLayer["3. Presentation Layer (Vulkan 1.2)"]
        FinalColor -. "Zero-Copy VRAM<br/>(OPAQUE_FD)" .-> Quad["Fullscreen Triangle Pass<br/>(fullscreen.vert / .frag)"]
        AOVs -. "Debug Modes 1–4" .-> Quad
        Quad --> Swapchain["Vulkan Swapchain<br/>(X11 Window Surface)"]
    end

    PT <-- "cudaSemaphore_<br/>(GPU-to-GPU Sync)" --> Quad
```

---

## Core Architectural Pillars

* **Physically Based Light Transport (`source/cuda/PathIntegrator.cuh`):**
  * Unidirectional path tracing up to **10 bounces** per primary ray.
  * **Next Event Estimation (NEE)** with uniform area-light sampling combined with cosine-weighted BSDF sampling via **Multiple Importance Sampling (MIS, balance heuristic)**.
  * **Material System:** Lambertian diffuse surfaces, ideal specular mirrors, area light emitters, and refractive dielectrics featuring Schlick Fresnel reflection/refraction, Total Internal Reflection (TIR), and exponential **Beer-Lambert volumetric absorption**.
  * **Unbiased Path Termination:** Russian Roulette starting at bounce depth 4.
* **Zero-Copy External Memory & Semaphores (`VulkanContext`, `CudaInterop`):**
  * Eliminates host-device staging overhead on every frame.
  * Supports runtime swapchain recreation (window resizing) with automatic teardown and re-import of external memory file descriptors and OptiX state buffers.
* **Real-Time AI Denoising (`OptixDenoiserWrapper`, `source/cuda/AovKernels.cu`):**
  * Uses the `OPTIX_DENOISER_MODEL_KIND_HDR` neural model with `guideAlbedo` and `guideNormal` inputs.
  * Dedicated CUDA conversion kernels translate between Vulkan's row-pitched `VK_FORMAT_B8G8R8A8_UNORM` layout and OptiX's tightly packed `OPTIX_PIXEL_FORMAT_FLOAT4` buffers entirely in VRAM.
* **Interactive Inspection & Live Telemetry (`Renderer`, `Input`, `Camera`):**
  * Real-time 6-DOF camera movement with automatic accumulation reset upon movement.
  * Instant switching between `Color` (`1`), `Normals` (`2`), `Albedo` (`3`), and `Depth` (`4`) AOVs, live toggling of OptiX denoising (`N`), camera reset (`M`), and JSON scene hot-reloading (`R`).

---

## Target Hardware & Software Baseline

The reference implementation and performance benchmarks in this documentation were developed and validated on the following configuration:

* **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (Ampere architecture, Compute Capability `sm_86`, 4 GB GDDR6)
* **Operating System:** Ubuntu 24.04.1 LTS (`Linux 6.14.0-37-generic`, `x86_64`, X11 / Xorg)
* **NVIDIA Driver:** `595.84` (providing runtime `libnvoptix.so` and CUDA 13.2 driver interface)
* **CUDA Toolkit:** `12.0` (`nvcc V12.0.140`)
* **Vulkan SDK:** `1.4.363.0` (targeting Vulkan API `1.2` + `glslc` SPIR-V compiler)

---

## Documentation Map

Navigate through the sections below for a complete technical breakdown of the engine:

1. @subpage page_libraries — Detailed overview of CUDA, Vulkan, OptiX driver stubs, and third-party C++ libraries (`GLFW`, `GLM`, `nlohmann/json`).
2. @subpage page_architecture — End-to-end system architecture, class ownership, memory model, and multi-stage Mermaid sequence/flow diagrams.
3. @subpage page_vulkan — Vulkan device selection, swapchain lifecycle, `VK_IMAGE_TILING_LINEAR` AOV allocation, layout barriers, and fullscreen shader pass.
4. @subpage page_cuda — CUDA kernel decomposition (`.cuh`/`.cu`), 16-byte struct alignment, ray-primitive intersections, NEE/MIS integrator, and AOV conversion passes.
5. @subpage page_optix — How OptiX header-only stubs dynamically load `libnvoptix.so` from the GPU driver, guide layer preparation, and HDR intensity estimation.
6. @subpage page_features — Deep dive into rendering algorithms, Beer-Lambert tinted glass shadows, caustics behavior, AOV visualization modes, and HUD telemetry.
7. @subpage page_workarounds — Architectural and algorithmic workarounds (linear tiling pitch handling, BGRA/RGBA channel swizzling, dual area-light representation, first-frame semaphore deadlock prevention).
8. @subpage page_bottlenecks — Performance profiling across resolutions, X11 60 FPS VSync plateau, OptiX inference scaling at high resolutions, `O(N)` traversal, and bounce depth impact.
9. @subpage page_build_and_run — Step-by-step installation of Vulkan SDK, CUDA Toolkit, OptiX SDK, environment setup (`setup-env.sh`), CMake build, and Doxygen generation.
10. @subpage page_usage — Complete user manual: mouse/keyboard controls, hotkeys (`1`–`4`, `N`, `M`, `R`, `Esc`), progressive convergence guide, and JSON scene schema.
11. @subpage page_improvements — Roadmap for SAH BVH acceleration, hardware RT cores (`optixTrace`), temporal denoising with motion vectors, and GGX microfacet materials.
12. @subpage page_gallery — Visual gallery comparing progressive sample convergence (`17`–`9,986` SPP), OptiX AI denoising (`157` SPP), dielectric scenes, and AOV maps.

