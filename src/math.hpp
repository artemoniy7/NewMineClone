#pragma once

#include <cmath>

namespace mc {

constexpr float kPi = 3.14159265358979323846f;

constexpr float radians(float degrees) { return degrees * (kPi / 180.0f); }

constexpr float clampf(float value, float minValue, float maxValue) {
    return value < minValue ? minValue : (value > maxValue ? maxValue : value);
}

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    Vec3() = default;
    Vec3(float x, float y, float z) : x(x), y(y), z(z) {}
};

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator-(Vec3 v) { return {-v.x, -v.y, -v.z}; }
inline Vec3 operator*(Vec3 v, float s) { return {v.x * s, v.y * s, v.z * s}; }
inline Vec3 operator*(float s, Vec3 v) { return v * s; }

inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline float length(Vec3 v) { return std::sqrt(dot(v, v)); }

inline Vec3 normalize(Vec3 v) {
    const float len = length(v);
    return len > 0.0f ? v * (1.0f / len) : v;
}

static_assert(sizeof(Vec3) == 3 * sizeof(float), "Vec3 must stay tightly packed");

// Column-major 4x4 matrix, ready for glUniformMatrix4fv(..., GL_FALSE, ...).
// Element (row, column) lives at m[column * 4 + row].
struct Mat4 {
    float m[16] = {1.0f, 0.0f, 0.0f, 0.0f,
                   0.0f, 1.0f, 0.0f, 0.0f,
                   0.0f, 0.0f, 1.0f, 0.0f,
                   0.0f, 0.0f, 0.0f, 1.0f};

    const float* data() const { return m; }

    static Mat4 identity() { return {}; }

    static Mat4 translation(Vec3 t) {
        Mat4 result;
        result.m[12] = t.x;
        result.m[13] = t.y;
        result.m[14] = t.z;
        return result;
    }

    static Mat4 scale(Vec3 s) {
        Mat4 result;
        result.m[0] = s.x;
        result.m[5] = s.y;
        result.m[10] = s.z;
        return result;
    }

    static Mat4 perspective(float fovyRadians, float aspect, float zNear, float zFar) {
        const float f = 1.0f / std::tan(fovyRadians * 0.5f);
        Mat4 result;
        result.m[0] = f / aspect;
        result.m[5] = f;
        result.m[10] = (zFar + zNear) / (zNear - zFar);
        result.m[11] = -1.0f;
        result.m[14] = (2.0f * zFar * zNear) / (zNear - zFar);
        result.m[15] = 0.0f;
        return result;
    }

    static Mat4 orthographic(float left, float right, float bottom, float top, float nearPlane,
                             float farPlane) {
        Mat4 result;
        result.m[0] = 2.0f / (right - left);
        result.m[5] = 2.0f / (top - bottom);
        result.m[10] = -2.0f / (farPlane - nearPlane);
        result.m[12] = -(right + left) / (right - left);
        result.m[13] = -(top + bottom) / (top - bottom);
        result.m[14] = -(farPlane + nearPlane) / (farPlane - nearPlane);
        return result;
    }

    static Mat4 lookAt(Vec3 eye, Vec3 target, Vec3 up) {
        const Vec3 f = normalize(target - eye);
        Vec3 s = cross(f, up);
        // Guard against a degenerate basis (camera looking straight up/down).
        s = length(s) > 0.0f ? normalize(s) : Vec3(1.0f, 0.0f, 0.0f);
        const Vec3 u = cross(s, f);

        Mat4 result;
        result.m[0] = s.x;  result.m[4] = s.y;  result.m[8] = s.z;   result.m[12] = -dot(s, eye);
        result.m[1] = u.x;  result.m[5] = u.y;  result.m[9] = u.z;   result.m[13] = -dot(u, eye);
        result.m[2] = -f.x; result.m[6] = -f.y; result.m[10] = -f.z; result.m[14] = dot(f, eye);
        result.m[3] = 0.0f; result.m[7] = 0.0f; result.m[11] = 0.0f; result.m[15] = 1.0f;
        return result;
    }

    // Builds a matrix from three basis vectors and an origin (column-major).
    static Mat4 basis(Vec3 xAxis, Vec3 yAxis, Vec3 zAxis, Vec3 origin) {
        Mat4 result;
        result.m[0] = xAxis.x;  result.m[1] = xAxis.y;  result.m[2] = xAxis.z;  result.m[3] = 0.0f;
        result.m[4] = yAxis.x;  result.m[5] = yAxis.y;  result.m[6] = yAxis.z;  result.m[7] = 0.0f;
        result.m[8] = zAxis.x;  result.m[9] = zAxis.y;  result.m[10] = zAxis.z; result.m[11] = 0.0f;
        result.m[12] = origin.x; result.m[13] = origin.y; result.m[14] = origin.z;
        result.m[15] = 1.0f;
        return result;
    }
};

inline Mat4 operator*(const Mat4& a, const Mat4& b) {
    Mat4 result;
    for (int column = 0; column < 4; ++column) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a.m[k * 4 + row] * b.m[column * 4 + k];
            }
            result.m[column * 4 + row] = sum;
        }
    }
    return result;
}

} // namespace mc
