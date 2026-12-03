@page page_usage User Guide & Scene Format

## 1. Camera Navigation & Controls

**CornellRoom** provides a real-time first-person 6-DOF camera (`Camera` + `Input`). Because progressive Monte Carlo path tracing accumulates samples over time (`accum_`), moving or rotating the camera immediately clears the accumulation buffer and restarts convergence from sample `0`.

| Control | Action |
| :--- | :--- |
| **Left Mouse Click** | Toggle mouse cursor capture (`GLFW_CURSOR_DISABLED` / `GLFW_CURSOR_NORMAL`) for free-look camera rotation. |
| **Mouse Move** | Rotate camera **Yaw** (horizontal) and **Pitch** (vertical, clamped to `[-89°, +89°]`) while cursor is captured. |
| **W / S** | Move camera forward / backward along the current viewing direction. |
| **A / D** | Strafe camera left / right along the horizontal camera axis. |
| **Space** | Elevate camera vertically upward (`+Y`). |
| **Left Shift** | Lower camera vertically downward (`-Y`). |
| **M** | **Reset Camera** (`Camera::reset()`) — returns position, yaw, and pitch to the initial scene spawn point and resets accumulation. |
| **Esc** | Close the application window and exit cleanly. |

---

## 2. Visualization Modes & Runtime Hotkeys

All rendering and diagnostic toggles respond immediately without restarting the application:

| Key | Action | Technical Effect |
| :--- | :--- | :--- |
| **`1`** | **Color AOV** (`DisplayMode::Color`) | Displays the final Reinhard tone-mapped and sRGB-encoded path-traced image (either raw or OptiX-denoised). |
| **`2`** | **Normals AOV** (`DisplayMode::Normals`) | Displays world-space geometric normals from the primary ray hit mapped from `[-1, 1]` to RGB `[0, 255]`. |
| **`3`** | **Albedo AOV** (`DisplayMode::Albedo`) | Displays the base surface reflectance color (`Material::albedo`) at the primary ray intersection. |
| **`4`** | **Depth AOV** (`DisplayMode::Depth`) | Displays primary ray hit distance `t` stored in `VK_FORMAT_R32_SFLOAT`. |
| **`N`** | **Toggle OptiX AI Denoiser** | Switches `denoiseEnabled_` between `ON` and `OFF` (active when viewing `DisplayMode::Color`). |
| **`R`** | **Hot-Reload Scene** | Re-parses `scenes/cornell_room.json` from disk, updates GPU primitive/material buffers, and resets accumulation to `0`. |

---

## 3. Understanding Progressive Convergence & Denoising

When the camera remains stationary, `Renderer` traces **1 new jittered sample per pixel on every frame** and averages it into the linear HDR accumulation buffer:

* **Raw Monte Carlo Mode (`OptiX: OFF`, Key `N`):**
  * **`1` sample:** Heavy high-frequency stochastic noise in indirect illumination and soft shadow penumbras.
  * **`500`–`1,000` samples:** Diffuse surfaces become readable, though subtle color bleeding and glass caustics still retain grain.
  * **`5,000`–`10,000` samples:** Smooth indirect lighting and well-defined refractive caustics.
  * **`50,000` samples:** Near-reference ground truth with negligible Monte Carlo variance.
* **AI-Denoised Mode (`OptiX: ON`, Key `N`):**
  * **`1`–`5` samples:** Immediately eliminates high-frequency noise across walls and spheres while preserving sharp edges using the `Normals` and `Albedo` guide buffers.
  * **`10`–`20` samples:** Clean, stable preview suitable for interactive scene editing and lighting inspection.
  * **`1,000`–`5,000` samples:** Combines physically converged Monte Carlo lighting with neural residual smoothing.

---

## 4. Window Title Telemetry Bar

The window title bar updates every **0.5 seconds** with real-time performance and state diagnostics:

```text
CornellRoom — 60.0 FPS | Color | samples=1540 | x=0.00 y=2.50 z=4.20 | OptiX: ON
```

* **`FPS`:** Measured frames per second averaged over the preceding 0.5-second interval.
* **Mode (`Color` / `Normals` / `Albedo` / `Depth`):** Currently selected AOV bound to the fullscreen Vulkan shader.
* **`samples`:** Total progressive samples per pixel accumulated since the last camera movement or scene reload.
* **`x`, `y`, `z`:** Current world-space camera coordinates.
* **`OptiX`:** Current state of the NVIDIA OptiX AI Denoiser (`ON` or `OFF`).

---

## 5. JSON Scene Specification (`scenes/*.json`)

Scenes are stored as human-readable JSON files in the `scenes/` directory (`scenes/cornell_room.json` is loaded by default) and can be edited live and reloaded with **`Key R`**.

### Complete Scene Schema Example

```json
{
  "roomBounds": {
    "min": [-2.5, 0.0, -2.5],
    "max": [ 2.5, 5.0,  2.5]
  },
  "camera": {
    "position": [0.0, 2.5, 4.2],
    "yaw": 0.0,
    "pitch": 0.0,
    "fov": 45.0
  },
  "materials": {
    "white_wall": { "type": "diffuse", "albedo": [0.75, 0.75, 0.75] },
    "chrome":     { "type": "mirror",  "albedo": [0.95, 0.95, 0.95] },
    "blue_glass": { "type": "glass",   "albedo": [0.25, 0.65, 0.95], "ior": 1.52 }
  },
  "primitives": [
    { "type": "plane",    "p0": [0.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0], "material": "white_wall" },
    { "type": "sphere",   "center": [-0.8, 0.8, -0.4], "radius": 0.8, "material": "chrome" },
    { "type": "sphere",   "center": [ 0.8, 0.8,  0.3], "radius": 0.8, "material": "blue_glass" },
    { "type": "aabb",     "min": [-1.4, 0.0, -1.6], "max": [-0.6, 1.4, -0.8], "material": "white_wall" },
    { "type": "triangle", "v0": [0.0, 1.0, 0.0], "v1": [0.5, 1.0, 0.0], "v2": [0.25, 1.8, 0.0], "material": "blue_glass" }
  ],
  "light": {
    "position": [0.0, 4.98, 0.0],
    "u": [0.65, 0.0, 0.0],
    "v": [0.0, 0.0, 0.65],
    "emission": [18.0, 16.0, 13.0]
  }
}
```

### Section Reference
* **`roomBounds` (`min`, `max`):** Axis-aligned bounding box used to clip infinite `plane` primitives (`intersectPlane`).
* **`camera`:** Initial `position` `[x, y, z]`, `yaw` (degrees), `pitch` (degrees), and vertical `fov` (degrees).
* **`materials`:** Dictionary mapping unique material names to:
  * `type`: `"diffuse"`, `"mirror"`, `"glass"`, or `"emissive"`.
  * `albedo`: RGB reflectance or volumetric absorption base color `[r, g, b]` in `[0.0, 1.0]`.
  * `ior`: Index of refraction (default `1.5`, used when `type == "glass"`).
* **`primitives`:** Array of geometric objects referencing a key in `materials`:
  * `"sphere"`: `center` `[x, y, z]`, `radius` (float).
  * `"aabb"`: `min` `[x, y, z]`, `max` `[x, y, z]`.
  * `"plane"`: `p0` `[x, y, z]`, `normal` `[nx, ny, nz]`.
  * `"triangle"`: `v0`, `v1`, `v2` `[x, y, z]`.
* **`light`:** Rectangular area emitter centered at `position` with half-extent edge vectors `u` and `v` and HDR radiance `emission` `[r, g, b]`.
