/**
 * @file Camera.cpp
 * @brief Implementation of first-person perspective camera basis vectors, clamping, and rotation.
 */
#include "render/Camera.hpp"

#include <GL/gl.h>

#include <algorithm>
#include <cmath>
#include <glm/gtc/matrix_transform.hpp>

Camera::Camera(const glm::vec3& position, float yaw_deg, float pitch_deg)
    : position_(position),
      yaw_(yaw_deg),
      pitch_(pitch_deg),
      start_position_(position),
      start_yaw_(yaw_deg),
      start_pitch_(pitch_deg) {}

void Camera::reset() {
    position_ = start_position_;
    yaw_ = start_yaw_;
    pitch_ = start_pitch_;
}

glm::vec3 Camera::forward() const {
    float cy = std::cos(glm::radians(yaw_));
    float sy = std::sin(glm::radians(yaw_));
    float cp = std::cos(glm::radians(pitch_));
    float sp = std::sin(glm::radians(pitch_));
    return glm::normalize(glm::vec3(cp * sy, sp, -cp * cy));
}

glm::vec3 Camera::right() const {
  glm::vec3 global_up(0.0F, 1.0F, 0.0F);
  return glm::normalize(glm::cross(forward(), global_up));
}

glm::vec3 Camera::up() const {
    return glm::normalize(glm::cross(right(), forward()));
}

void Camera::update(float dt) {
}

void Camera::move(const glm::vec3& delta) {
  glm::vec3 new_pos = position_ + delta;
  new_pos = glm::clamp(new_pos, boundsMin_, boundsMax_);
  if (new_pos != position_) {
    position_ = new_pos;
    dirty_ = true;
  }
}

void Camera::onMouseMove(float dx, float dy) {
    yaw_   += dx * sensitivity_;
    pitch_ -= dy * sensitivity_;
    pitch_ = std::clamp(pitch_, -89.0F, 89.0F);
    dirty_ = true;
}

void Camera::setBounds(const glm::vec3& min, const glm::vec3& max) {
    boundsMin_ = min;
    boundsMax_ = max;
}
