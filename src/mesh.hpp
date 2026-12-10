#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <epoxy/gl.h>

#include "blocks.hpp"
#include "math.hpp"

namespace mc {

struct Vertex {
    Vec3 position;
    Vec3 normal;
    Vec3 uvLayer; // texture coordinates in x/y, atlas layer index in z
};

static_assert(sizeof(Vertex) == 9 * sizeof(float), "Vertex must stay tightly packed");

// One VBO plus an optional index buffer: enough for the demo geometry.
class Mesh {
public:
    Mesh(const std::vector<Vertex>& vertices,
         const std::vector<std::uint32_t>& indices = {},
         GLenum primitive = GL_TRIANGLES)
        : primitive_(primitive), indexed_(!indices.empty()) {
        count_ = static_cast<GLsizei>(indexed_ ? indices.size() : vertices.size());

        glGenVertexArrays(1, &vao_);
        glBindVertexArray(vao_);

        glGenBuffers(1, &vbo_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glBufferData(GL_ARRAY_BUFFER,
                     static_cast<GLsizeiptr>(vertices.size() * sizeof(Vertex)),
                     vertices.data(), GL_STATIC_DRAW);

        if (indexed_) {
            glGenBuffers(1, &ebo_);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo_);
            glBufferData(GL_ELEMENT_ARRAY_BUFFER,
                         static_cast<GLsizeiptr>(indices.size() * sizeof(std::uint32_t)),
                         indices.data(), GL_STATIC_DRAW);
        }

        const auto stride = static_cast<GLsizei>(sizeof(Vertex));
        glEnableVertexAttribArray(0); // position
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride,
                              reinterpret_cast<const void*>(offsetof(Vertex, position)));
        glEnableVertexAttribArray(1); // normal
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride,
                              reinterpret_cast<const void*>(offsetof(Vertex, normal)));
        glEnableVertexAttribArray(2); // uv + atlas layer
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride,
                              reinterpret_cast<const void*>(offsetof(Vertex, uvLayer)));

        glBindVertexArray(0);
    }

    ~Mesh() { release(); }

    Mesh(const Mesh&) = delete;
    Mesh& operator=(const Mesh&) = delete;

    // Move-only: keeps chunk meshes storable in std::vector without indirection.
    Mesh(Mesh&& other) noexcept { moveFrom(other); }
    Mesh& operator=(Mesh&& other) noexcept {
        if (this != &other) {
            release();
            moveFrom(other);
        }
        return *this;
    }

    void draw() const {
        glBindVertexArray(vao_);
        if (indexed_) {
            glDrawElements(primitive_, count_, GL_UNSIGNED_INT, nullptr);
        } else {
            glDrawArrays(primitive_, 0, count_);
        }
        glBindVertexArray(0);
    }

    // Number of vertex indices (or vertices for non-indexed meshes).
    GLsizei elementCount() const { return count_; }

private:
    void release() {
        if (ebo_ != 0) {
            glDeleteBuffers(1, &ebo_);
        }
        if (vbo_ != 0) {
            glDeleteBuffers(1, &vbo_);
        }
        if (vao_ != 0) {
            glDeleteVertexArrays(1, &vao_);
        }
        vao_ = 0;
        vbo_ = 0;
        ebo_ = 0;
        count_ = 0;
    }

    void moveFrom(Mesh& other) noexcept {
        vao_ = other.vao_;
        vbo_ = other.vbo_;
        ebo_ = other.ebo_;
        count_ = other.count_;
        primitive_ = other.primitive_;
        indexed_ = other.indexed_;
        other.vao_ = 0;
        other.vbo_ = 0;
        other.ebo_ = 0;
        other.count_ = 0;
    }

    GLuint vao_ = 0;
    GLuint vbo_ = 0;
    GLuint ebo_ = 0;
    GLsizei count_ = 0;
    GLenum primitive_ = GL_TRIANGLES;
    bool indexed_ = false;
};

inline void addQuad(std::vector<Vertex>& vertices, std::vector<std::uint32_t>& indices,
                    Vec3 a, Vec3 b, Vec3 c, Vec3 d, Vec3 normal, float layer) {
    const auto base = static_cast<std::uint32_t>(vertices.size());
    vertices.push_back({a, normal, {0.0f, 0.0f, layer}});
    vertices.push_back({b, normal, {1.0f, 0.0f, layer}});
    vertices.push_back({c, normal, {1.0f, 1.0f, layer}});
    vertices.push_back({d, normal, {0.0f, 1.0f, layer}});
    indices.insert(indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
}

// Unit quad in clip space for 2D overlays such as the crosshair; the overlay
// shader scales it with uniforms, so normal/uv are unused.
inline Mesh makeOverlayQuadMesh() {
    std::vector<Vertex> vertices = {
        {{-1.0f, -1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}},
        {{1.0f, -1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}},
        {{1.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}},
        {{-1.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}},
    };
    std::vector<std::uint32_t> indices = {0, 1, 2, 0, 2, 3};
    return Mesh(vertices, indices);
}

// Textured unit quad in the XY plane (uv in [0, 1]) for sky billboards.
inline Mesh makeUnitQuadMesh() {
    std::vector<Vertex> vertices = {
        {{-1.0f, -1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}},
        {{1.0f, -1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}},
        {{1.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 0.0f}},
        {{-1.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}},
    };
    std::vector<std::uint32_t> indices = {0, 1, 2, 0, 2, 3};
    return Mesh(vertices, indices);
}

// Appends the faces of one block that border empty space, plus the optional
// side overlay quads (e.g. the grass fringe drawn over dirt). isSolid() speaks
// the same coordinate space as (x, y, z) - grid cells or world blocks.
template <typename IsSolid>
inline void appendBlockFaces(std::vector<Vertex>& vertices, std::vector<std::uint32_t>& indices,
                             std::vector<Vertex>& overlayVertices,
                             std::vector<std::uint32_t>& overlayIndices, int x, int y, int z,
                             float blockSize, const BlockFaceLayers& layers,
                             const IsSolid& isSolid) {
    const float x0 = static_cast<float>(x) * blockSize;
    const float y0 = static_cast<float>(y) * blockSize;
    const float z0 = static_cast<float>(z) * blockSize;
    const float x1 = x0 + blockSize;
    const float y1 = y0 + blockSize;
    const float z1 = z0 + blockSize;
    const bool hasOverlay = layers.sideOverlay >= 0.0f;

    if (!isSolid(x + 1, y, z)) {
        addQuad(vertices, indices, {x1, y0, z1}, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1},
                {1.0f, 0.0f, 0.0f}, layers.side);
        if (hasOverlay) {
            addQuad(overlayVertices, overlayIndices, {x1, y0, z1}, {x1, y0, z0}, {x1, y1, z0},
                    {x1, y1, z1}, {1.0f, 0.0f, 0.0f}, layers.sideOverlay);
        }
    }
    if (!isSolid(x - 1, y, z)) {
        addQuad(vertices, indices, {x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, {x0, y1, z0},
                {-1.0f, 0.0f, 0.0f}, layers.side);
        if (hasOverlay) {
            addQuad(overlayVertices, overlayIndices, {x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1},
                    {x0, y1, z0}, {-1.0f, 0.0f, 0.0f}, layers.sideOverlay);
        }
    }
    if (!isSolid(x, y + 1, z)) {
        addQuad(vertices, indices, {x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}, {x0, y1, z0},
                {0.0f, 1.0f, 0.0f}, layers.top);
    }
    if (!isSolid(x, y - 1, z)) {
        addQuad(vertices, indices, {x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1},
                {0.0f, -1.0f, 0.0f}, layers.bottom);
    }
    if (!isSolid(x, y, z + 1)) {
        addQuad(vertices, indices, {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1},
                {0.0f, 0.0f, 1.0f}, layers.side);
        if (hasOverlay) {
            addQuad(overlayVertices, overlayIndices, {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1},
                    {x0, y1, z1}, {0.0f, 0.0f, 1.0f}, layers.sideOverlay);
        }
    }
    if (!isSolid(x, y, z - 1)) {
        addQuad(vertices, indices, {x1, y0, z0}, {x0, y0, z0}, {x0, y1, z0}, {x1, y1, z0},
                {0.0f, 0.0f, -1.0f}, layers.side);
        if (hasOverlay) {
            addQuad(overlayVertices, overlayIndices, {x1, y0, z0}, {x0, y0, z0}, {x0, y1, z0},
                    {x1, y1, z0}, {0.0f, 0.0f, -1.0f}, layers.sideOverlay);
        }
    }
}

} // namespace mc
