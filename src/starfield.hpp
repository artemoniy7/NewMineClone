#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "mesh.hpp"

namespace mc {

// Deterministic random star field: unit directions on a sphere with varied
// colours, brightness and sizes (mostly dim small stars, a few bright ones)
// plus a twinkle phase per star. Drawn as GL_POINTS by the star shader.
inline Mesh makeStarFieldMesh(int starCount = 900, std::uint32_t seed = 2026) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);

    std::vector<Vertex> vertices;
    vertices.reserve(static_cast<std::size_t>(starCount));
    for (int i = 0; i < starCount; ++i) {
        // Uniform direction on the unit sphere.
        const float z = unit(rng) * 2.0f - 1.0f;
        const float phi = unit(rng) * 2.0f * kPi;
        const float ring = std::sqrt(std::max(0.0f, 1.0f - z * z));
        const Vec3 direction(ring * std::cos(phi), ring * std::sin(phi), z);

        // Real-sky-like distribution: many faint stars, a few bright ones.
        const float brightness = std::pow(unit(rng), 1.7f);
        const float size = 2.0f + 2.0f * brightness; // pixels

        // Slight colour variation from blue-white to warm white.
        const float warmth = unit(rng);
        const Vec3 tint(0.75f + 0.25f * warmth, 0.80f + 0.20f * warmth,
                        1.00f - 0.15f * warmth);

        vertices.push_back(
            {direction, tint * (0.55f + 0.45f * brightness), {unit(rng), size, 0.0f}});
    }
    return Mesh(vertices, {}, GL_POINTS);
}

} // namespace mc
