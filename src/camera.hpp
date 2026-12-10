#pragma once

#include "math.hpp"

namespace mc {

// Simple free-fly camera: yaw/pitch from the mouse, WASD + Space/Ctrl to move.
class Camera {
public:
    void setPose(Vec3 position, Vec3 target) {
        position_ = position;
        const Vec3 direction = normalize(target - position);
        yaw_ = std::atan2(direction.x, -direction.z);
        pitch_ = std::asin(clampf(direction.y, -1.0f, 1.0f));
    }

    Vec3 position() const { return position_; }

    Vec3 forward() const {
        const float cosPitch = std::cos(pitch_);
        return {cosPitch * std::sin(yaw_), std::sin(pitch_), -cosPitch * std::cos(yaw_)};
    }

    Mat4 view() const {
        return Mat4::lookAt(position_, position_ + forward(), Vec3(0.0f, 1.0f, 0.0f));
    }

    void look(float deltaXPixels, float deltaYPixels) {
        yaw_ += deltaXPixels * kMouseSensitivity;
        pitch_ -= deltaYPixels * kMouseSensitivity;
        pitch_ = clampf(pitch_, -kMaxPitch, kMaxPitch);
    }

    void move(float forwardAmount, float strafeAmount, float verticalAmount,
              float dtSeconds, float speed) {
        const Vec3 look = forward();
        Vec3 direction = look * forwardAmount;
        direction = direction + normalize(cross(look, Vec3(0.0f, 1.0f, 0.0f))) * strafeAmount +
                    Vec3(0.0f, 1.0f, 0.0f) * verticalAmount;
        position_ = position_ + direction * (speed * dtSeconds);
    }

private:
    static constexpr float kMouseSensitivity = 0.0025f; // radians per pixel
    static constexpr float kMaxPitch = 1.55f;           // ~89 degrees

    Vec3 position_{0.0f, 0.0f, 0.0f};
    float yaw_ = 0.0f;   // rotation around the Y axis, radians
    float pitch_ = 0.0f; // rotation around the X axis, radians
};

} // namespace mc
