@page page_gallery Visual Gallery & Render Comparisons

This page showcases real-time rendering outputs captured directly from **CornellRoom**, demonstrating progressive Monte Carlo path-tracing convergence, NVIDIA OptiX AI denoising, refractive dielectric materials, and Arbitrary Output Variable (AOV) diagnostic buffers.

---

## 1. Progressive Monte Carlo Convergence (`OptiX: OFF`)

Because the path tracer integrates one jittered sample per pixel per frame without spatial filtering, image variance decreases proportionally to \f$1/\sqrt{N}\f$ as sample count \f$N\f$ increases:

### 17 Samples (`OptiX: OFF`)
Heavy high-frequency Monte Carlo noise is visible across diffuse walls, soft shadow penumbras, and indirect color-bleeding regions.
@image html 01_samples_17_optix_off.png "Cornell Room at 17 samples per pixel (OptiX disabled)"

### 1,931 Samples (`OptiX: OFF`)
Global illumination and red/green wall color bleeding become clearly defined, though subtle stochastic grain remains in shadowed corners.
@image html 02_samples_1931_optix_off.png "Cornell Room at 1,931 samples per pixel (OptiX disabled)"

### 5,767 Samples (`OptiX: OFF`)
Smooth diffuse interreflection and clean glass refraction with low residual variance.
@image html 03_samples_5767_optix_off.png "Cornell Room at 5,767 samples per pixel (OptiX disabled)"

### 9,986 Samples (`OptiX: OFF`)
Near-converged reference render (~10,000 SPP) showing smooth soft shadows from the rectangular area light, crisp mirror reflections, and Beer–Lambert colored glass attenuation.
@image html 04_samples_9986_optix_off.png "Cornell Room at 9,986 samples per pixel (OptiX disabled — reference convergence)"

---

## 2. NVIDIA OptiX AI Denoiser (`OptiX: ON`)

### 157 Samples (`OptiX: ON`)
With the NVIDIA OptiX HDR denoiser enabled (`Key N`), guided by primary-hit albedo and world-space normals, the engine reconstructs a virtually noise-free image at just **157 samples**—matching the visual smoothness of ~10,000 raw samples while preserving sharp geometric silhouettes and specular highlights.
@image html 05_samples_157_optix_on.png "Cornell Room at 157 samples per pixel with NVIDIA OptiX AI Denoiser enabled"

---

## 3. Refractive Materials, Caustics & Alternative Viewpoints (`OptiX: OFF`)

Additional captures illustrating dielectric refraction, Schlick Fresnel reflections, colored shadows (`evalVisibility()`), and multi-bounce light transport across different camera angles and scene configurations:

### View 1 (`OptiX: OFF`)
@image html 06_1_optix_off.png "Refractive dielectric and specular light transport — View 1 (OptiX disabled)"

### View 2 (`OptiX: OFF`)
@image html 06_2_optix_off.png "Refractive dielectric and specular light transport — View 2 (OptiX disabled)"

---

## 4. Arbitrary Output Variable (AOV) Diagnostic Buffers

During sample `0` of every camera position, `pathTraceKernel` records primary-ray surface attributes into shared Vulkan–CUDA linear memory. These buffers serve both as interactive debugging views (`Keys 2–3`) and as neural guide layers for `optixDenoiserInvoke()`:

### World-Space Surface Normals (`Key 2` — `DisplayMode::Normals`)
Geometric outward surface normals mapped from \f$[-1, 1]\f$ to RGB \f$[0, 255]\f$. Used by OptiX (`guideNormal`) to prevent blurring across sharp corners and curved sphere boundaries.
@image html 07_normals_map.png "Normals AOV map (Key 2)"

### Primary-Hit Surface Albedo (`Key 3` — `DisplayMode::Albedo`)
Base material reflectance color at the first ray intersection without lighting or shadows. Used by OptiX (`guideAlbedo`) to preserve surface color boundaries.
@image html 08_albedo_map.png "Albedo AOV map (Key 3)"
