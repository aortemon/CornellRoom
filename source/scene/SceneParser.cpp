/**
 * @file SceneParser.cpp
 * @brief JSON scene deserialization into host-side Scene structures.
 */
#include "scene/SceneParser.hpp"

#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_map>

using Json = nlohmann::json;

/**
 * @brief Parses a 3-element JSON array into a glm::vec3.
 * @param j JSON array node containing 3 numeric values.
 * @return Parsed 3D vector.
 * @throws std::runtime_error If j is not an array of size 3.
 */
static glm::vec3 ReadVec3(const Json& j) {
  if (!j.is_array() || j.size() != 3) {
    throw std::runtime_error("expected vec3 array of size 3");
  }
  return {j[0].get<float>(), j[1].get<float>(), j[2].get<float>()};
}

/**
 * @brief Converts a string material type identifier into the corresponding MaterialType enum value.
 * @param s Material type string ("diffuse", "mirror", "glass", or "emissive").
 * @return Matching MaterialType enumerator.
 * @throws std::runtime_error If the material type string is unrecognized.
 */
static MaterialType ParseMaterialType(const std::string& s) {
  if (s == "diffuse") {
    return MaterialType::Diffuse;
  }
  if (s == "mirror") {
    return MaterialType::Mirror;
  }
  if (s == "glass") {
    return MaterialType::Glass;
  }
  if (s == "emissive") {
    return MaterialType::Emissive;
  }
  throw std::runtime_error("unknown material type: " + s);
}

Scene SceneParser::load(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) {
      throw std::runtime_error("failed to open scene file: " + path);
    }

    Json j;
    f >> j;

    Scene scene;

    if (j.contains("roomBounds")) {
        const auto& rb = j["roomBounds"];
        scene.roomBounds.min = ReadVec3(rb["min"]);
        scene.roomBounds.max = ReadVec3(rb["max"]);
    }
    if (j.contains("camera")) {
        const auto& cam = j["camera"];
        scene.camera.position = ReadVec3(cam["position"]);
        scene.camera.yaw = cam.value("yaw", 0.0F);
        scene.camera.pitch = cam.value("pitch", 0.0F);
        scene.camera.fov = cam.value("fov", 45.0F);
    }

    std::unordered_map<std::string, int> mat_index;
    if (j.contains("materials")) {
        for (auto it = j["materials"].begin(); it != j["materials"].end(); ++it) {
            const std::string& name = it.key();
            const Json& m = it.value();

            Material mat;
            mat.type = ParseMaterialType(m.value("type", "diffuse"));
            if (m.contains("albedo")) {
              mat.albedo = ReadVec3(m["albedo"]);
            } else {
              mat.albedo = glm::vec3(0.8F);
            }
            mat.ior = m.value("ior", 1.5F);

            mat_index[name] = static_cast<int>(scene.materials.size());
            scene.materials.push_back(mat);
        }
    }

    if (j.contains("primitives")) {
        for (const auto& p : j["primitives"]) {
            std::string type = p.value("type", "");
            std::string mat_name = p.value("material", "");
            if (!mat_index.count(mat_name)) {
              throw std::runtime_error("unknown material: " + mat_name);
            }

            int mat_idx = mat_index[mat_name];

            if (type == "sphere") {
                Primitive prim;
                prim.type = PrimitiveType::Sphere;
                prim.center = ReadVec3(p["center"]);
                prim.radius = p["radius"].get<float>();
                prim.materialIndex = mat_idx;
                scene.primitives.push_back(prim);
            } else if (type == "aabb") {
                Primitive prim;
                prim.type = PrimitiveType::AABB;
                prim.bmin = ReadVec3(p["min"]);
                prim.bmax = ReadVec3(p["max"]);
                prim.materialIndex = mat_idx;
                scene.primitives.push_back(prim);
            } else if (type == "plane") {
                Primitive prim;
                prim.type = PrimitiveType::Plane;
                prim.p0 = ReadVec3(p["p0"]);
                prim.normal = glm::normalize(ReadVec3(p["normal"]));
                prim.materialIndex = mat_idx;
                scene.primitives.push_back(prim);
            } else if (type == "triangle") {
                Primitive prim;
                prim.type = PrimitiveType::Triangle;
                prim.v0 = ReadVec3(p["v0"]);
                prim.v1 = ReadVec3(p["v1"]);
                prim.v2 = ReadVec3(p["v2"]);
                prim.materialIndex = mat_idx;
                scene.primitives.push_back(prim);
            } else {
                throw std::runtime_error("unknown primitive type: " + type);
            }
        }
    }

    if (j.contains("light")) {
        const auto& l = j["light"];
        scene.light.position = ReadVec3(l["position"]);
        scene.light.u = ReadVec3(l["u"]);
        scene.light.v = ReadVec3(l["v"]);
        scene.light.emission = ReadVec3(l["emission"]);

        if (!mat_index.count("emissive_light")) {
          Material em;
          em.type = MaterialType::Emissive;
          em.albedo = scene.light.emission;
          mat_index["emissive_light"] = static_cast<int>(scene.materials.size());
          scene.materials.push_back(em);
        }
        int em_idx = mat_index["emissive_light"];

        glm::vec3 c = scene.light.position;
        glm::vec3 u = scene.light.u;
        glm::vec3 v = scene.light.v;
        
        glm::vec3 p0 = c - u - v;
        glm::vec3 p1 = c + u - v;
        glm::vec3 p2 = c + u + v;
        glm::vec3 p3 = c - u + v;

        Primitive t1;
        t1.type = PrimitiveType::Triangle;
        t1.v0 = p0; t1.v1 = p1; t1.v2 = p2;
        t1.materialIndex = em_idx;
        scene.primitives.push_back(t1);

        Primitive t2;
        t2.type = PrimitiveType::Triangle;
        t2.v0 = p0; t2.v1 = p2; t2.v2 = p3;
        t2.materialIndex = em_idx;
        scene.primitives.push_back(t2);
    }

    return scene;
}
