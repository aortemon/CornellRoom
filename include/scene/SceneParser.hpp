/**
 * @file SceneParser.hpp
 * @brief JSON scene loader and parser.
 */
#pragma once
#include <string>
#include "core/Scene.hpp"

/**
 * @class SceneParser
 * @brief Utility class for deserializing Scene objects from JSON files.
 */
class SceneParser {
public:
    /**
     * @brief Loads and parses a scene configuration from a JSON file.
     * @param path Filesystem path to the `.json` scene file.
     * @return Populated Scene structure.
     * @throws std::runtime_error If the file cannot be opened or contains invalid JSON structure.
     */
    static Scene load(const std::string& path);
};
