#pragma once

#include <array>
#include <cmath>

#include "math.hpp"

namespace mc {

// Axis-aligned bounding box in world space.
struct Aabb {
    Vec3 min;
    Vec3 max;
};

struct Plane {
    Vec3 normal;
    float distance = 0.0f;
};

// View frustum extracted from a view-projection matrix (Gribb-Hartmann).
class Frustum {
public:
    explicit Frustum(const Mat4& viewProjection) {
        std::array<float, 4> row0;
        std::array<float, 4> row1;
        std::array<float, 4> row2;
        std::array<float, 4> row3;
        for (int column = 0; column < 4; ++column) {
            row0[static_cast<std::size_t>(column)] = viewProjection.m[column * 4 + 0];
            row1[static_cast<std::size_t>(column)] = viewProjection.m[column * 4 + 1];
            row2[static_cast<std::size_t>(column)] = viewProjection.m[column * 4 + 2];
            row3[static_cast<std::size_t>(column)] = viewProjection.m[column * 4 + 3];
        }

        // Plane n is "inside" when dot(n, position) + d >= 0.
        planes_[0] = makePlane(row3[0] + row0[0], row3[1] + row0[1], row3[2] + row0[2],
                               row3[3] + row0[3]); // left
        planes_[1] = makePlane(row3[0] - row0[0], row3[1] - row0[1], row3[2] - row0[2],
                               row3[3] - row0[3]); // right
        planes_[2] = makePlane(row3[0] + row1[0], row3[1] + row1[1], row3[2] + row1[2],
                               row3[3] + row1[3]); // bottom
        planes_[3] = makePlane(row3[0] - row1[0], row3[1] - row1[1], row3[2] - row1[2],
                               row3[3] - row1[3]); // top
        planes_[4] = makePlane(row3[0] + row2[0], row3[1] + row2[1], row3[2] + row2[2],
                               row3[3] + row2[3]); // near
        planes_[5] = makePlane(row3[0] - row2[0], row3[1] - row2[1], row3[2] - row2[2],
                               row3[3] - row2[3]); // far
    }

    // Conservative test: returns false only when the box lies fully outside.
    bool intersects(const Aabb& box) const {
        for (const Plane& plane : planes_) {
            // Corner of the box that is the most positive along the plane normal.
            const Vec3 positive{
                plane.normal.x >= 0.0f ? box.max.x : box.min.x,
                plane.normal.y >= 0.0f ? box.max.y : box.min.y,
                plane.normal.z >= 0.0f ? box.max.z : box.min.z,
            };
            if (dot(plane.normal, positive) + plane.distance < 0.0f) {
                return false;
            }
        }
        return true;
    }

private:
    static Plane makePlane(float a, float b, float c, float d) {
        const float length = std::sqrt(a * a + b * b + c * c);
        const float inverse = length > 0.0f ? 1.0f / length : 0.0f;
        return {Vec3(a * inverse, b * inverse, c * inverse), d * inverse};
    }

    std::array<Plane, 6> planes_;
};

} // namespace mc
