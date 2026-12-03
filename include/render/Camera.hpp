/**
 * @file Camera.hpp
 * @brief First-person 3D camera with Euler angles, movement clamping, and dirty-state tracking.
 */
#pragma once
#include <glm/glm.hpp>

/**
 * @class Camera
 * @brief Represents a perspective pinhole camera with position, orientation, and accumulation reset tracking.
 */
class Camera {
public:
    /**
     * @brief Constructs a camera at the specified position and orientation.
     * @param position Initial world-space position.
     * @param yawDeg Initial yaw angle in degrees.
     * @param pitchDeg Initial pitch angle in degrees.
     */
    Camera(const glm::vec3& position, float yawDeg, float pitchDeg);

    /**
     * @brief Resets the camera to its initial position and orientation, marking it dirty.
     */
    void reset();

    /**
     * @brief Per-frame update hook for camera state.
     * @param dt Frame delta time in seconds.
     */
    void update(float dt);

    /**
     * @brief Adjusts yaw and pitch based on relative mouse cursor displacement.
     * @param dx Horizontal cursor delta in pixels.
     * @param dy Vertical cursor delta in pixels.
     */
    void onMouseMove(float dx, float dy);

    /**
     * @brief Sets axis-aligned world-space bounds to restrict camera movement.
     * @param min Minimum allowed coordinates.
     * @param max Maximum allowed coordinates.
     */
    void setBounds(const glm::vec3& min, const glm::vec3& max);

    /** @brief Returns the current world-space position. */
    glm::vec3 position() const { return position_; }

    /** @brief Computes the normalized forward viewing direction vector. */
    glm::vec3 forward() const;

    /** @brief Computes the normalized right-hand basis vector. */
    glm::vec3 right() const;

    /** @brief Computes the normalized local up basis vector. */
    glm::vec3 up() const;

    /**
     * @brief Translates the camera by a world-space offset clamped to `boundsMin_`/`boundsMax_`.
     * @param delta Translation vector.
     */
    void move(const glm::vec3& delta);

    /** @brief Returns the current yaw angle in degrees. */
    float yaw() const { return yaw_; }

    /** @brief Returns the current pitch angle in degrees. */
    float pitch() const { return pitch_; }

    /** @brief Returns the vertical field of view in degrees. */
    float fovDeg() const { return fovDeg_; }

    /**
     * @brief Checks whether the camera moved or rotated since the last frame.
     * @return `true` if path-tracing sample accumulation must be reset.
     */
    bool isDirty() const { return dirty_; }

    /** @brief Clears the dirty flag after resetting path-tracing accumulation. */
    void clearDirty() { dirty_ = false; }

private:
    glm::vec3 position_;              ///< Current world-space position.
    float yaw_ = 0.0f;                ///< Current yaw angle in degrees.
    float pitch_ = 0.0f;              ///< Current pitch angle in degrees (clamped to avoid gimbal lock).
    float fovDeg_ = 45.0f;            ///< Vertical field of view in degrees.
    float speed_ = 3.0f;              ///< Movement speed in world units per second.
    float sensitivity_ = 0.1f;        ///< Mouse look sensitivity multiplier.

    glm::vec3 start_position_;        ///< Saved initial position for reset().
    float start_yaw_;                 ///< Saved initial yaw angle for reset().
    float start_pitch_;               ///< Saved initial pitch angle for reset().

    glm::vec3 boundsMin_{ -1e9f };    ///< Minimum allowed camera position coordinates.
    glm::vec3 boundsMax_{  1e9f };    ///< Maximum allowed camera position coordinates.

    bool dirty_ = true;               ///< Dirty flag signaling that camera parameters changed.
};
