/**
 * @file Scene.hpp
 * @brief Core scene data structures, primitives, materials, and camera configuration.
 */
#pragma once
#include <glm/glm.hpp>
#include <vector>

/**
 * @struct AABB
 * @brief Axis-Aligned Bounding Box defined by minimum and maximum 3D coordinates.
 */
struct AABB {
    glm::vec3 min{ -1.0f, 0.0f, -1.0f }; ///< Minimum corner coordinates of the bounding box.
    glm::vec3 max{  1.0f, 2.0f,  1.0f }; ///< Maximum corner coordinates of the bounding box.
};

/**
 * @enum PrimitiveType
 * @brief Supported geometric primitive types in the scene.
 */
enum class PrimitiveType : int {
    Sphere   = 0, ///< Analytical sphere defined by center and radius.
    AABB     = 1, ///< Axis-aligned box defined by min and max bounds.
    Plane    = 2, ///< Infinite plane defined by a point and a surface normal.
    Triangle = 3  ///< Triangle defined by three vertices (v0, v1, v2).
};

/**
 * @enum MaterialType
 * @brief Supported BSDF/material surface interaction models.
 */
enum class MaterialType : int {
    Diffuse  = 0, ///< Lambertian diffuse reflection.
    Mirror   = 1, ///< Ideal specular reflection.
    Glass    = 2, ///< Dielectric refractive/reflective material (Fresnel + Snell's law).
    Emissive = 3  ///< Area light emitter.
};

/**
 * @struct Material
 * @brief Host-side representation of a surface material.
 */
struct Material {
    glm::vec3 albedo{ 0.8f };                  ///< Base surface reflectance or emission color.
    MaterialType type = MaterialType::Diffuse; ///< Material interaction type.
    float ior = 1.5f;                          ///< Index of refraction (used for Glass materials).
};

/**
 * @struct Primitive
 * @brief Host-side representation of a geometric primitive in the scene.
 * @details Uses a tagged-union style layout where only fields relevant to `type` are active.
 */
struct Primitive {
    PrimitiveType type = PrimitiveType::Sphere; ///< Geometry type of the primitive.
    int materialIndex = 0;                      ///< Index into the Scene::materials array.

    glm::vec3 center{ 0.0f };                   ///< Center position (Sphere).
    float radius = 1.0f;                        ///< Sphere radius (Sphere).

    glm::vec3 bmin{ -1.0f };                    ///< Minimum corner (AABB).
    glm::vec3 bmax{  1.0f };                    ///< Maximum corner (AABB).

    glm::vec3 p0{ 0.0f };                       ///< Reference point on the plane (Plane).
    glm::vec3 normal{ 0.0f, 1.0f, 0.0f };       ///< Surface normal vector (Plane).

    glm::vec3 v0{ 0.0f };                       ///< First vertex (Triangle).
    glm::vec3 v1{ 0.0f };                       ///< Second vertex (Triangle).
    glm::vec3 v2{ 0.0f };                       ///< Third vertex (Triangle).
};

/**
 * @struct AreaLight
 * @brief Rectangular area light source defined by a corner and two spanning edge vectors.
 */
struct AreaLight {
    glm::vec3 position{ 0.0f, 2.5f, 0.0f }; ///< Corner origin of the rectangular light.
    glm::vec3 u{ 1.0f, 0.0f, 0.0f };        ///< First edge vector spanning the light quad.
    glm::vec3 v{ 0.0f, 0.0f, 1.0f };        ///< Second edge vector spanning the light quad.
    glm::vec3 emission{ 10.0f };            ///< Radiance emitted by the light surface.
};

/**
 * @struct CameraConfig
 * @brief Initial camera parameters parsed from a scene description file.
 */
struct CameraConfig {
    glm::vec3 position{ 0.0f, 1.0f, 4.0f }; ///< Initial world-space camera position.
    float yaw = 0.0f;                       ///< Initial horizontal rotation angle in degrees.
    float pitch = 0.0f;                     ///< Initial vertical rotation angle in degrees.
    float fov = 45.0f;                      ///< Vertical field of view in degrees.
};

/**
 * @struct Scene
 * @brief Complete host-side scene description containing geometry, materials, lighting, and camera setup.
 */
struct Scene {
    AABB roomBounds;                     ///< Bounding volume restricting camera movement inside the room.
    CameraConfig camera;                 ///< Initial camera configuration.
    std::vector<Material> materials;     ///< List of materials referenced by primitives.
    std::vector<Primitive> primitives;   ///< List of all geometric primitives in the scene.
    AreaLight light;                     ///< Primary rectangular area light source.
};
