@page page_features Features & Rendering Capabilities

## 1. Physically Based Monte Carlo Path Tracing

**CornellRoom** implements an unbiased **unidirectional Monte Carlo path tracer** (`source/cuda/PathIntegrator.cuh`) that solves the Rendering Equation iteratively across up to **10 ray bounces** per pixel:

\f[L_o(\mathbf{x}, \omega_o) = L_e(\mathbf{x}, \omega_o) + \int_{\Omega} f_r(\mathbf{x}, \omega_i, \omega_o) \, L_i(\mathbf{x}, \omega_i) \, (\mathbf{n} \cdot \omega_i) \, d\omega_i\f]

### Key Light-Transport Algorithms
* **Next Event Estimation (NEE):** At every diffuse surface hit, the integrator explicitly samples a uniform random point on the rectangular area light (`sampleLight()`) and evaluates direct visibility (`evalVisibility()`), drastically reducing variance compared to blind hemisphere random walks.
* **Multiple Importance Sampling (MIS — Balance Heuristic):** Direct light sampling (`p_light = 1 / area`) and cosine-weighted hemisphere BSDF sampling (`p_bsdf = cos(theta) / pi`) are combined using Veach's balance heuristic:
  \f[w_{\text{NEE}} = \frac{p_{\text{light}}}{p_{\text{light}} + p_{\text{BSDF}}}, \quad w_{\text{BSDF}} = \frac{p_{\text{BSDF}}}{p_{\text{BSDF}} + p_{\text{light}}}\f]
  This prevents double-counting of light energy while capturing both soft area-light penumbras and sharp specular reflections of the emitter.
* **Global Illumination & Color Bleeding:** Multi-bounce diffuse interreflection naturally reproduces classic Cornell Box color bleeding—light bouncing off the red left wall and green right wall tints adjacent white walls, floor, and objects.
* **Sub-Pixel Jittered Anti-Aliasing:** Each progressive frame offsets primary camera rays by a uniform random sub-pixel jitter `(jx, jy) in [0, 1)^2`, eliminating jagged silhouette edges as samples accumulate.
* **Unbiased Russian Roulette:** Starting at `bounce >= 4`, low-energy paths are probabilistically terminated with survival probability \f\f$p = \min(\max(T_r, T_g, T_b), 0.95)\f\f$ and surviving throughput is divided by \f\f$p\f\f$ so expected radiance remains strictly unbiased.

---

## 2. Supported Geometric Primitives & Material Models

### Geometric Primitives (`PrimitiveType`)
Scenes are composed of four analytical primitive types evaluated without tessellation overhead:
1. **Sphere (`PrimitiveType::Sphere`):** Exact quadratic ray-sphere intersection with smooth analytical normals.
2. **Axis-Aligned Bounding Box (`PrimitiveType::AABB`):** Slab intersection test with axis-aligned face normal reconstruction.
3. **Bounded Plane (`PrimitiveType::Plane`):** Infinite plane equation clipped to the room's `[roomBounds.min, roomBounds.max]` bounding volume (used for Cornell Box walls, floor, and ceiling).
4. **Triangle (`PrimitiveType::Triangle`):** Möller–Trumbore barycentric intersection (used for custom polyhedral meshes such as glass prisms and for the two triangles representing the area light emitter).

### Surface & Volumetric Materials (`MaterialType`)

```mermaid
flowchart LR
    Hit["Ray-Surface Intersection"] --> Type{"MaterialType"}

    Type -- "0: Diffuse" --> Diff["Lambertian BRDF (albedo / pi)<br/>NEE Shadow Ray + Cosine Hemisphere Bounce"]
    Type -- "1: Mirror" --> Mir["Ideal Specular Reflection<br/>rd = reflect(rd, n), specularBounce = true"]
    Type -- "2: Glass" --> Glass["Dielectric Interface (IOR)<br/>Schlick Fresnel + Snell Refraction / TIR"]
    Type -- "3: Emissive" --> Em["Area Light Radiance<br/>Added if bounce == 0 or specularBounce"]

    Glass -- "Exiting Medium<br/>(!frontFace)" --> Beer["Beer-Lambert Volumetric Absorption<br/>throughput *= exp(-sigma * distance)"]
```

1. **Lambertian Diffuse (`MaterialType::Diffuse`):** Perfectly matte surfaces with energy-conserving BRDF \f\f$f_r = \frac{\text{albedo}}{\pi}\f\f$.
2. **Ideal Specular Mirror (`MaterialType::Mirror`):** Pure delta reflection \f\f$\omega_r = \omega_i - 2(\omega_i \cdot \mathbf{n})\mathbf{n}\f\f$ tinted by `albedo`. Sets `specularBounce = true` so reflected views of the area light contribute full radiance.
3. **Refractive Dielectric / Colored Glass (`MaterialType::Glass`):**
   * Evaluates angle-dependent reflectance \f\f$F(\cos\theta_i)\f\f$ via **Schlick's Fresnel approximation** (\f\f$R_0 = \left(\frac{1 - \eta}{1 + \eta}\right)^2\f\f$) and handles **Total Internal Reflection (TIR)** when \f\f$\eta^2(1 - \cos^2\theta_i) > 1\f\f$.
   * Models internal volumetric light attenuation using the **Beer–Lambert Law** (`beerLambert()`): when a ray traverses inside a glass volume (`!frontFace`), throughput decays exponentially with path distance \f\f$d\f\f$:
     \f[T(\lambda) = \exp\left(-\sigma(\lambda) \cdot d\right), \quad \sigma(\lambda) = -\ln(\max(\text{albedo}(\lambda), 10^{-4})) \cdot \text{density}\f]
     Thick glass regions (such as the center of a sphere or prism base) absorb more light and appear deeply saturated, while thin edges remain bright and translucent.
4. **Area Light Emitter (`MaterialType::Emissive`):** Emits constant HDR radiance (`light.emission`).

---

## 3. Caustics & Colored Shadow Behavior

* **Colored Refractive Shadows (Shadow-Ray Attenuation):** Standard NEE shadow rays fail to illuminate areas behind glass spheres because glass blocks direct straight-line visibility to the light. In **CornellRoom**, `evalVisibility()` marches shadow rays through up to **6** transparent dielectric interfaces, attenuating direct light by \f\f$(1 - F_{\text{Schlick}})\f\f$ at each boundary and multiplying by `beerLambert(m.albedo, segmentLength)` inside the glass. This produces realistic colored shadows and bright central transmission spots immediately at 1 SPP.
* **Refractive Caustics (Specular-Diffuse-Emitter Paths):** Because `pathTrace()` allows diffuse bounces to continue into specular/refractive objects (`Diffuse -> Glass -> Emissive`), the unidirectional path tracer naturally converges **true refractive caustics** (focused light patterns cast by glass spheres and prisms onto the floor/walls) as sample count increases, without needing a separate photon-mapping pass.

---

## 4. Arbitrary Output Variable (AOV) Inspection Modes

During sample 0 of every camera position, `pathTraceKernel` records primary-ray geometric and material attributes into shared Vulkan–CUDA buffers. Users can switch the displayed buffer in real time using number keys `1`–`4`:

| Key | `DisplayMode` Enum | Buffer Format | Visual Content & Diagnostic Purpose |
| :--- | :--- | :--- | :--- |
| **`1`** | `DisplayMode::Color` | `BGRA8_UNORM` | Final Reinhard tone-mapped + sRGB gamma-encoded path-traced image (raw or OptiX-denoised). |
| **`2`** | `DisplayMode::Normals` | `BGRA8_UNORM` | World-space geometric surface normals mapped from \f\f$[-1, 1]\f\f$ to RGB \f\f$[0, 255]\f\f$. Verifies face orientation and smooth sphere normals. |
| **`3`** | `DisplayMode::Albedo` | `BGRA8_UNORM` | Primary-hit surface reflectance color without lighting or shadows. Also serves as OptiX `guideAlbedo`. |
| **`4`** | `DisplayMode::Depth` | `R32_SFLOAT` | Linear Euclidean distance \f\f$t\f\f$ from camera to first surface hit (`1e30F` for background). Visualized in `fullscreen.frag`. |

---

## 5. Progressive Convergence & OptiX AI Denoising Comparison

Monte Carlo noise variance decreases at rate \f\f$O(1/\sqrt{N})\f\f$ where \f\f$N\f\f$ is the accumulated sample count:

* **Without OptiX (`OptiX: OFF`):** At `1` sample, indirect lighting and glossy reflections exhibit heavy high-frequency stochastic noise. Visual convergence progresses visibly across `500`, `1,000`, `5,000`, `10,000`, and `50,000` samples.
* **With OptiX (`OptiX: ON`, Key `N`):** The neural denoiser reconstructs smooth, noise-free surfaces already at **`1`–`20` samples** (`1`, `5`, `10`, `20` spp) while preserving sharp geometric boundaries via the `Normals` and `Albedo` guide layers, converging toward the ground-truth reference at `1,000`–`5,000` samples.

---

## 6. Window Title Telemetry (HUD)

`Renderer::updateTitle()` refreshes the GLFW window title bar every **0.5 seconds** with live diagnostic metrics:

```text
CornellRoom — 60.0 FPS | Color | samples=1240 | x=0.00 y=2.50 z=4.20 | OptiX: ON
```

* **`FPS`:** Averaged frame rate over the last 0.5-second window (`titleFrames_ / elapsed`).
* **Active AOV Mode:** `Color`, `Normals`, `Albedo`, or `Depth`.
* **`samples`:** Total progressive samples per pixel accumulated since the last camera movement or scene reload.
* **`x`, `y`, `z`:** Current world-space coordinates of the camera.
* **`OptiX`:** Current AI denoiser toggle state (`ON` or `OFF`).

---

## 7. Interactive Camera & Live Scene Hot-Reload

* **6-DOF First-Person Camera:** Smooth `WASD` movement, `Space` / `Left Shift` vertical elevation, and mouse-look rotation clamped within `[-89°, +89°]` pitch and `roomBounds`. Any movement automatically resets `accum_` and `sampleCount_` to zero.
* **Camera Reset (`Key M`):** Instantly returns the camera to the initial `position`, `yaw`, and `pitch` parsed from the scene file.
* **Scene Hot-Reload (`Key R`):** Re-parses `scenes/cornell_room.json` from disk at runtime, reallocates `dPrimitives_` and `dMaterials_` on the GPU, and resets accumulation—allowing rapid iteration on materials, lights, and object placement without recompiling.
