/**
 * @file Input.cpp
 * @brief Implementation of GLFW input callbacks and continuous keyboard camera polling.
 */
#include "core/Input.hpp"

#include <cstring>
#include <glm/glm.hpp>

#include "render/Camera.hpp"

Input::Input(GLFWwindow* window, Camera& camera)
    : window_(window), camera_(camera)
{
    glfwSetWindowUserPointer(window_, this);
    glfwSetKeyCallback(window_, keyCallback);
    glfwSetCursorPosCallback(window_, cursorCallback);
    glfwSetMouseButtonCallback(window_, mouseButtonCallback);
}

Input::~Input() {
    glfwSetWindowUserPointer(window_, nullptr);
}

void Input::keyCallback(GLFWwindow* w, int key, int /*unused*/, int action, int /*unused*/) {
    auto* self = static_cast<Input*>(glfwGetWindowUserPointer(w));
    if (!self) {
      return;
    }
    if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
        glfwSetWindowShouldClose(w, GLFW_TRUE);
    }
    if (key >= 0 && key < 1024) {
        self->keys_[key] = (action != GLFW_RELEASE); // NOLINT
    }
}

void Input::cursorCallback(GLFWwindow* w, double xpos, double ypos) {
    auto* self = static_cast<Input*>(glfwGetWindowUserPointer(w));
    if (!self) {
      return;
    }
    if (!self->mouseCaptured_) {
      return;
    }

    if (self->firstMouse_) {
        self->lastMouseX_ = xpos;
        self->lastMouseY_ = ypos;
        self->firstMouse_ = false;
        return;
    }

    auto dx = static_cast<float>(xpos - self->lastMouseX_);
    auto dy = static_cast<float>(ypos - self->lastMouseY_);
    self->lastMouseX_ = xpos;
    self->lastMouseY_ = ypos;

    self->camera_.onMouseMove(dx, dy);
}

void Input::mouseButtonCallback(GLFWwindow* w, int button, int action, int) { // NOLINT
    auto* self = static_cast<Input*>(glfwGetWindowUserPointer(w));
    if (!self) {
      return;
    }
    if (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_PRESS) {
        self->mouseCaptured_ = !self->mouseCaptured_;
        glfwSetInputMode(w, GLFW_CURSOR,
            self->mouseCaptured_ ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
        self->firstMouse_ = true;
    }
}

void Input::poll(float dt) {
  glm::vec3 delta(0.0F);
  float speed = 3.0F;
  if (keys_[GLFW_KEY_W]) {
    delta += camera_.forward();
  }
  if (keys_[GLFW_KEY_S]) {
    delta -= camera_.forward();
  }
  if (keys_[GLFW_KEY_A]) {
    delta -= camera_.right();
  }
  if (keys_[GLFW_KEY_D]) {
    delta += camera_.right();
  }
  if (keys_[GLFW_KEY_SPACE]) {
    delta += glm::vec3(0, 1, 0);
  }
  if (keys_[GLFW_KEY_LEFT_SHIFT]) {
    delta -= glm::vec3(0, 1, 0);
  }

  if (glm::length(delta) > 0.0F) {
    camera_.move(glm::normalize(delta) * speed * dt);
  }
}
