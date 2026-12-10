#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "block_library.hpp"
#include "chunk.hpp"
#include "frustum.hpp"
#include "math.hpp"
#include "mesh.hpp"

namespace mc {

// Streamed infinite world: chunks are generated on demand around the camera
// and dropped again when they leave the view radius. Nothing is persisted -
// the generator is deterministic, so revisited areas come back identical.
class World {
public:
    static constexpr int kViewRadius = 8; // chunks kept in every direction
    static constexpr int kSeaLevel = 63;  // Minecraft 1.12.2-style sea level
    static constexpr float kBlockSize = 1.0f;

    // Recentres the chunk window on the camera position. Loads the missing
    // chunks of the window and unloads the ones that fell out of range.
    void update(const Vec3& cameraPosition);

    // Generates up to maxChunks queued chunks; returns how many were made.
    // Spread over frames so a border crossing never stalls the game.
    int generatePendingChunks(int maxChunks);

    // Builds meshes for up to maxChunksPerCall dirty chunks and returns how
    // many were built. Streaming the meshes in small steps keeps chunk
    // borders appearing without hitches.
    int buildPendingMeshes(int maxChunksPerCall);

    // Draws only the chunks that intersect the view frustum and returns the
    // number of chunks actually submitted. Set shader uniforms first.
    int draw(const Frustum& frustum) const;

    // Debug helper: draws every meshed chunk, ignoring the frustum.
    int draw() const;

    // Second pass: alpha-blended overlays (grass fringe over dirt sides).
    // Must run after the solid pass with blending enabled.
    int drawOverlay(const Frustum& frustum) const;
    int drawOverlay() const;

    // Depth-only pass for the shadow map (base faces only, no overlays).
    int drawShadow(const Frustum& lightFrustum) const;
    int drawShadow() const;

    // Textures used to pick atlas layers while meshing chunks.
    void setBlockLibrary(const BlockLibrary* library) { blockLibrary_ = library; }

    // Number of chunks that would pass the frustum test right now.
    int countVisible(const Frustum& frustum) const;

    // Result of a block ray: the solid block that was hit plus the empty cell
    // in front of it (where a new block would be placed).
    struct BlockHit {
        bool hit = false;
        int blockX = 0;
        int blockY = 0;
        int blockZ = 0;
        int placeX = 0;
        int placeY = 0;
        int placeZ = 0;
    };

    // Casts a ray from origin along direction and stops at the first solid
    // block within maxDistance (DDA traversal, one step per block boundary).
    BlockHit raycast(const Vec3& origin, const Vec3& direction, float maxDistance) const;

    // Edits one block; the touched chunk and border neighbours are remeshed
    // over the following frames. Returns false if the chunk is not loaded.
    bool setBlock(int wx, int wy, int wz, std::uint8_t id);

    int loadedChunkCount() const { return static_cast<int>(chunks_.size()); }
    int meshedChunkCount() const { return static_cast<int>(meshes_.size()); }
    int centerChunkX() const { return centerChunkX_; }
    int centerChunkZ() const { return centerChunkZ_; }

    // Block lookup in world coordinates. Below the world counts as solid so
    // the bottom of the world is never meshed; unloaded space counts as air.
    std::uint8_t block(int wx, int wy, int wz) const;
    bool filled(int wx, int wy, int wz) const { return block(wx, wy, wz) != 0; }

    // Terrain height (world coordinates), Minecraft-like scale.
    static int terrainHeight(int wx, int wz);

private:
    // One drawable chunk: its surface mesh plus its world-space bounds.
    struct ChunkMeshData {
        Mesh mesh;    // opaque base faces
        Mesh overlay; // alpha-blended side overlays (may be empty)
        Aabb bounds;
    };

    void generateChunk(int chunkX, int chunkZ);
    Chunk* findChunk(int chunkX, int chunkZ);
    const Chunk* findChunk(int chunkX, int chunkZ) const;
    void markChunkDirty(int chunkX, int chunkZ);
    void markNeighborsDirty(int chunkX, int chunkZ);
    ChunkMeshData buildChunkMesh(const Chunk& chunk) const;

    std::unordered_map<std::int64_t, std::unique_ptr<Chunk>> chunks_;
    std::unordered_map<std::int64_t, ChunkMeshData> meshes_;
    std::unordered_set<std::int64_t> dirty_;
    std::vector<std::pair<int, int>> pendingChunks_;
    std::unordered_set<std::int64_t> pendingSet_;
    const BlockLibrary* blockLibrary_ = nullptr;
    int centerChunkX_ = std::numeric_limits<int>::min();
    int centerChunkZ_ = std::numeric_limits<int>::min();
};

// Packed (chunkX, chunkZ) key: works for negative coordinates as well.
inline std::int64_t chunkKey(int chunkX, int chunkZ) {
    return static_cast<std::int64_t>(chunkX) * 0x100000000LL +
           (static_cast<std::int64_t>(chunkZ) & 0xffffffffLL);
}

// Floor division (C++ integer division truncates towards zero).
inline int floorDiv(int value, int divisor) {
    const int quotient = value / divisor;
    return (value % divisor != 0 && ((value < 0) != (divisor < 0))) ? quotient - 1 : quotient;
}

inline void World::update(const Vec3& cameraPosition) {
    const float chunkSpan = static_cast<float>(Chunk::kSizeX) * kBlockSize;
    const int centerX = static_cast<int>(std::floor(cameraPosition.x / chunkSpan));
    const int centerZ = static_cast<int>(std::floor(cameraPosition.z / chunkSpan));
    if (centerX == centerChunkX_ && centerZ == centerChunkZ_) {
        return; // the window did not move
    }
    centerChunkX_ = centerX;
    centerChunkZ_ = centerZ;

    // Unload chunks that left the window; their meshes are freed with them.
    // In-window neighbours are not remeshed on purpose: the exposed border is
    // at the outer edge of the window, far beyond the fog, so it is invisible.
    for (auto it = chunks_.begin(); it != chunks_.end();) {
        const Chunk& chunk = *it->second;
        const int dx = chunk.chunkX() - centerX;
        const int dz = chunk.chunkZ() - centerZ;
        if (dx < -kViewRadius || dx > kViewRadius || dz < -kViewRadius || dz > kViewRadius) {
            dirty_.erase(it->first);
            meshes_.erase(it->first);
            it = chunks_.erase(it);
        } else {
            ++it;
        }
    }

    // Queue the missing chunks; generatePendingChunks() makes them a few at a
    // time on following frames, so crossing a border never causes a hitch.
    for (int dz = -kViewRadius; dz <= kViewRadius; ++dz) {
        for (int dx = -kViewRadius; dx <= kViewRadius; ++dx) {
            const int chunkX = centerX + dx;
            const int chunkZ = centerZ + dz;
            const std::int64_t key = chunkKey(chunkX, chunkZ);
            if (chunks_.find(key) == chunks_.end() && pendingSet_.insert(key).second) {
                pendingChunks_.emplace_back(chunkX, chunkZ);
            }
        }
    }
}

inline int World::generatePendingChunks(int maxChunks) {
    int generated = 0;
    while (generated < maxChunks && !pendingChunks_.empty()) {
        const auto [chunkX, chunkZ] = pendingChunks_.back();
        pendingChunks_.pop_back();
        pendingSet_.erase(chunkKey(chunkX, chunkZ));
        if (findChunk(chunkX, chunkZ) != nullptr) {
            continue; // already streamed in
        }
        generateChunk(chunkX, chunkZ);
        ++generated;
    }
    return generated;
}

inline void World::generateChunk(int chunkX, int chunkZ) {
    auto chunk = std::make_unique<Chunk>(chunkX, chunkZ);
    for (int z = 0; z < Chunk::kSizeZ; ++z) {
        for (int x = 0; x < Chunk::kSizeX; ++x) {
            const int wx = chunkX * Chunk::kSizeX + x;
            const int wz = chunkZ * Chunk::kSizeZ + z;
            chunk->fillTerrainColumn(x, z, terrainHeight(wx, wz),
                                     static_cast<std::uint8_t>(BlockId::Grass),
                                     static_cast<std::uint8_t>(BlockId::Dirt), 3,
                                     static_cast<std::uint8_t>(BlockId::Stone));
        }
    }

    const std::int64_t key = chunkKey(chunkX, chunkZ);
    chunks_.emplace(key, std::move(chunk));
    dirty_.insert(key);
    // Borders of already loaded neighbours changed: schedule their remesh so
    // no hidden walls remain where the new chunk touches them.
    markNeighborsDirty(chunkX, chunkZ);
}

inline Chunk* World::findChunk(int chunkX, int chunkZ) {
    const auto it = chunks_.find(chunkKey(chunkX, chunkZ));
    return it != chunks_.end() ? it->second.get() : nullptr;
}

inline const Chunk* World::findChunk(int chunkX, int chunkZ) const {
    const auto it = chunks_.find(chunkKey(chunkX, chunkZ));
    return it != chunks_.end() ? it->second.get() : nullptr;
}

inline void World::markChunkDirty(int chunkX, int chunkZ) {
    const std::int64_t key = chunkKey(chunkX, chunkZ);
    if (chunks_.find(key) != chunks_.end()) {
        dirty_.insert(key);
    }
}

inline void World::markNeighborsDirty(int chunkX, int chunkZ) {
    const int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    for (const auto& offset : offsets) {
        markChunkDirty(chunkX + offset[0], chunkZ + offset[1]);
    }
}

// Deterministic 2D value noise used by the terrain generator.
inline float hash2D(int x, int z, int seed) {
    std::uint32_t h = static_cast<std::uint32_t>(x) * 374761393u +
                      static_cast<std::uint32_t>(z) * 668265263u +
                      static_cast<std::uint32_t>(seed) * 2246822519u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return static_cast<float>(h & 0xffffffu) / 16777216.0f; // [0, 1)
}

inline float smoothStep01(float t) { return t * t * (3.0f - 2.0f * t); }

inline float valueNoise2D(float x, float z, int seed) {
    const int xi = static_cast<int>(std::floor(x));
    const int zi = static_cast<int>(std::floor(z));
    const float u = smoothStep01(x - static_cast<float>(xi));
    const float v = smoothStep01(z - static_cast<float>(zi));
    const float a = hash2D(xi, zi, seed);
    const float b = hash2D(xi + 1, zi, seed);
    const float c = hash2D(xi, zi + 1, seed);
    const float d = hash2D(xi + 1, zi + 1, seed);
    const float top = a + (b - a) * u;
    const float bottom = c + (d - c) * u;
    return top + (bottom - top) * v;
}

// Fractal Brownian motion: several octaves of value noise, each half the
// amplitude and double the frequency of the previous one.
inline float fbmNoise(float x, float z, int seed, int octaves) {
    float sum = 0.0f;
    float amplitude = 1.0f;
    float total = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += valueNoise2D(x, z, seed + i * 131) * amplitude;
        total += amplitude;
        amplitude *= 0.5f;
        x *= 2.0f;
        z *= 2.0f;
    }
    return sum / total; // [0, 1]
}

inline int World::terrainHeight(int wx, int wz) {
    // Minecraft-like landscape built from layered value noise: broad
    // continents, plains around sea level, hills and occasional mountains.
    const float x = static_cast<float>(wx);
    const float z = static_cast<float>(wz);

    const float continent = fbmNoise(x * 0.0035f, z * 0.0035f, 7, 3);
    const float hills = fbmNoise(x * 0.011f, z * 0.011f, 13, 3);
    const float mountainMask = fbmNoise(x * 0.0040f + 91.0f, z * 0.0040f - 37.0f, 23, 2);
    const float roughness = fbmNoise(x * 0.030f, z * 0.030f, 41, 3);

    // Plains and lowlands sit around sea level (63).
    float height = static_cast<float>(kSeaLevel) - 8.0f + 24.0f * continent;
    // Medium hills add relief to the plains (+/- 14 blocks).
    height += 28.0f * (hills - 0.5f);
    // Mountains rise where the mask peaks (~11% of the area, peaks near y=130);
    // the quadratic ramp makes steep slopes.
    const float mountain = clampf((mountainMask - 0.57f) * 4.5f, 0.0f, 1.0f);
    height += 60.0f * mountain * mountain;
    // Small-scale roughness, damped on mountain slopes so peaks stay readable.
    height += 5.0f * (roughness - 0.5f) * (1.0f - 0.6f * mountain);

    int result = static_cast<int>(height + 0.5f);
    if (result < 6) {
        result = 6;
    }
    if (result > 140) {
        result = 140;
    }
    return result;
}

inline std::uint8_t World::block(int wx, int wy, int wz) const {
    if (wy < 0 || wy >= Chunk::kSizeY) {
        return 0; // air above the sky and below the world bottom
    }
    const int chunkX = floorDiv(wx, Chunk::kSizeX);
    const int chunkZ = floorDiv(wz, Chunk::kSizeZ);
    const Chunk* chunk = findChunk(chunkX, chunkZ);
    if (chunk == nullptr) {
        return 0; // not streamed in
    }
    return chunk->block(wx - chunkX * Chunk::kSizeX, wy, wz - chunkZ * Chunk::kSizeZ);
}

// Casts a ray and walks cells with the Amanatides & Woo DDA algorithm.
inline World::BlockHit World::raycast(const Vec3& origin, const Vec3& direction,
                                      float maxDistance) const {
    BlockHit hit;
    const Vec3 dir = normalize(direction);
    if (length(dir) == 0.0f) {
        return hit;
    }

    int x = static_cast<int>(std::floor(origin.x / kBlockSize));
    int y = static_cast<int>(std::floor(origin.y / kBlockSize));
    int z = static_cast<int>(std::floor(origin.z / kBlockSize));

    const int stepX = dir.x > 0.0f ? 1 : (dir.x < 0.0f ? -1 : 0);
    const int stepY = dir.y > 0.0f ? 1 : (dir.y < 0.0f ? -1 : 0);
    const int stepZ = dir.z > 0.0f ? 1 : (dir.z < 0.0f ? -1 : 0);

    const float inf = std::numeric_limits<float>::infinity();
    // Distance along the ray to the first cell boundary on each axis.
    const auto firstBoundary = [&](float position, int cell, int step, float component) {
        if (step == 0) {
            return inf;
        }
        const float boundary = static_cast<float>(step > 0 ? cell + 1 : cell) * kBlockSize;
        return (boundary - position) / component;
    };

    float tMaxX = firstBoundary(origin.x, x, stepX, dir.x);
    float tMaxY = firstBoundary(origin.y, y, stepY, dir.y);
    float tMaxZ = firstBoundary(origin.z, z, stepZ, dir.z);
    const float tDeltaX = stepX != 0 ? std::abs(kBlockSize / dir.x) : inf;
    const float tDeltaY = stepY != 0 ? std::abs(kBlockSize / dir.y) : inf;
    const float tDeltaZ = stepZ != 0 ? std::abs(kBlockSize / dir.z) : inf;

    int previousX = x;
    int previousY = y;
    int previousZ = z;
    float traveled = 0.0f;

    while (traveled <= maxDistance) {
        if (filled(x, y, z)) {
            hit.hit = true;
            hit.blockX = x;
            hit.blockY = y;
            hit.blockZ = z;
            hit.placeX = previousX;
            hit.placeY = previousY;
            hit.placeZ = previousZ;
            return hit;
        }

        previousX = x;
        previousY = y;
        previousZ = z;

        if (tMaxX <= tMaxY && tMaxX <= tMaxZ) {
            x += stepX;
            traveled = tMaxX;
            tMaxX += tDeltaX;
        } else if (tMaxY <= tMaxZ) {
            y += stepY;
            traveled = tMaxY;
            tMaxY += tDeltaY;
        } else {
            z += stepZ;
            traveled = tMaxZ;
            tMaxZ += tDeltaZ;
        }
    }
    return hit;
}

inline bool World::setBlock(int wx, int wy, int wz, std::uint8_t id) {
    if (wy < 0 || wy >= Chunk::kSizeY) {
        return false;
    }
    const int chunkX = floorDiv(wx, Chunk::kSizeX);
    const int chunkZ = floorDiv(wz, Chunk::kSizeZ);
    Chunk* chunk = findChunk(chunkX, chunkZ);
    if (chunk == nullptr) {
        return false;
    }

    const int localX = wx - chunkX * Chunk::kSizeX;
    const int localZ = wz - chunkZ * Chunk::kSizeZ;
    chunk->setBlock(localX, wy, localZ, id);
    markChunkDirty(chunkX, chunkZ);

    // Editing a border block also changes the neighbour's border faces.
    if (localX == 0) {
        markChunkDirty(chunkX - 1, chunkZ);
    }
    if (localX == Chunk::kSizeX - 1) {
        markChunkDirty(chunkX + 1, chunkZ);
    }
    if (localZ == 0) {
        markChunkDirty(chunkX, chunkZ - 1);
    }
    if (localZ == Chunk::kSizeZ - 1) {
        markChunkDirty(chunkX, chunkZ + 1);
    }
    return true;
}

inline World::ChunkMeshData World::buildChunkMesh(const Chunk& chunk) const {
    std::vector<Vertex> vertices;
    std::vector<std::uint32_t> indices;
    std::vector<Vertex> overlayVertices;
    std::vector<std::uint32_t> overlayIndices;
    const BlockFaceLayers kDefaultLayers; // used only before a library is set

    const int baseX = chunk.chunkX() * Chunk::kSizeX;
    const int baseZ = chunk.chunkZ() * Chunk::kSizeZ;

    // Cache the four neighbours once. Border faces then use direct array
    // access instead of a hashed world lookup for every neighbour voxel,
    // which is what made chunk meshing slow and hitchy.
    const Chunk* chunkXMinus = findChunk(chunk.chunkX() - 1, chunk.chunkZ());
    const Chunk* chunkXPlus = findChunk(chunk.chunkX() + 1, chunk.chunkZ());
    const Chunk* chunkZMinus = findChunk(chunk.chunkX(), chunk.chunkZ() - 1);
    const Chunk* chunkZPlus = findChunk(chunk.chunkX(), chunk.chunkZ() + 1);

    const auto solidLocal = [&](int x, int y, int z) {
        if (y < 0 || y >= Chunk::kSizeY) {
            return false; // air: the bottom faces of the world stay visible
        }
        if (x >= 0 && x < Chunk::kSizeX && z >= 0 && z < Chunk::kSizeZ) {
            return chunk.block(x, y, z) != 0;
        }
        if (x == -1 && chunkXMinus != nullptr && z >= 0 && z < Chunk::kSizeZ) {
            return chunkXMinus->block(Chunk::kSizeX - 1, y, z) != 0;
        }
        if (x == Chunk::kSizeX && chunkXPlus != nullptr && z >= 0 && z < Chunk::kSizeZ) {
            return chunkXPlus->block(0, y, z) != 0;
        }
        if (z == -1 && chunkZMinus != nullptr && x >= 0 && x < Chunk::kSizeX) {
            return chunkZMinus->block(x, y, Chunk::kSizeZ - 1) != 0;
        }
        if (z == Chunk::kSizeZ && chunkZPlus != nullptr && x >= 0 && x < Chunk::kSizeX) {
            return chunkZPlus->block(x, y, 0) != 0;
        }
        return false; // chunk not streamed in: treat as air
    };
    const auto isSolid = [&](int wx, int wy, int wz) {
        return solidLocal(wx - baseX, wy, wz - baseZ);
    };

    // The height map lets us skip the empty sky: no need to walk all 256 levels.
    const int highestBlock = chunk.highestY();
    vertices.reserve(Chunk::kSizeX * Chunk::kSizeZ * 8);
    indices.reserve(Chunk::kSizeX * Chunk::kSizeZ * 12);

    for (int y = 0; y <= highestBlock; ++y) {
        for (int z = 0; z < Chunk::kSizeZ; ++z) {
            for (int x = 0; x < Chunk::kSizeX; ++x) {
                const std::uint8_t id = chunk.block(x, y, z);
                if (id == 0) {
                    continue;
                }
                const BlockFaceLayers& layers =
                    blockLibrary_ != nullptr ? blockLibrary_->faces(id) : kDefaultLayers;
                appendBlockFaces(vertices, indices, overlayVertices, overlayIndices, baseX + x, y,
                                 baseZ + z, kBlockSize, layers, isSolid);
            }
        }
    }

    // Tight bounds: full chunk footprint, height up to the tallest block.
    Aabb bounds;
    bounds.min = Vec3(static_cast<float>(baseX) * kBlockSize, 0.0f,
                      static_cast<float>(baseZ) * kBlockSize);
    bounds.max = Vec3(static_cast<float>(baseX + Chunk::kSizeX) * kBlockSize,
                      static_cast<float>(highestBlock + 1) * kBlockSize,
                      static_cast<float>(baseZ + Chunk::kSizeZ) * kBlockSize);

    return ChunkMeshData{Mesh(vertices, indices), Mesh(overlayVertices, overlayIndices), bounds};
}

inline int World::buildPendingMeshes(int maxChunksPerCall) {
    int built = 0;
    for (auto it = dirty_.begin(); it != dirty_.end() && built < maxChunksPerCall;) {
        const std::int64_t key = *it;
        it = dirty_.erase(it);

        const auto chunkIt = chunks_.find(key);
        if (chunkIt == chunks_.end()) {
            continue; // unloaded before its turn came
        }
        ChunkMeshData chunkMesh = buildChunkMesh(*chunkIt->second);
        meshes_.insert_or_assign(key, std::move(chunkMesh));
        ++built;
    }
    return built;
}

inline int World::draw(const Frustum& frustum) const {
    int drawn = 0;
    for (const auto& entry : meshes_) {
        if (!frustum.intersects(entry.second.bounds)) {
            continue;
        }
        entry.second.mesh.draw();
        ++drawn;
    }
    return drawn;
}

inline int World::draw() const {
    int drawn = 0;
    for (const auto& entry : meshes_) {
        entry.second.mesh.draw();
        ++drawn;
    }
    return drawn;
}

inline int World::drawOverlay(const Frustum& frustum) const {
    int drawn = 0;
    for (const auto& entry : meshes_) {
        if (!frustum.intersects(entry.second.bounds)) {
            continue;
        }
        entry.second.overlay.draw();
        ++drawn;
    }
    return drawn;
}

inline int World::drawOverlay() const {
    int drawn = 0;
    for (const auto& entry : meshes_) {
        entry.second.overlay.draw();
        ++drawn;
    }
    return drawn;
}

inline int World::drawShadow(const Frustum& lightFrustum) const {
    int drawn = 0;
    for (const auto& entry : meshes_) {
        if (!lightFrustum.intersects(entry.second.bounds)) {
            continue;
        }
        entry.second.mesh.draw();
        ++drawn;
    }
    return drawn;
}

inline int World::drawShadow() const {
    int drawn = 0;
    for (const auto& entry : meshes_) {
        entry.second.mesh.draw();
        ++drawn;
    }
    return drawn;
}

inline int World::countVisible(const Frustum& frustum) const {
    int visible = 0;
    for (const auto& entry : meshes_) {
        if (frustum.intersects(entry.second.bounds)) {
            ++visible;
        }
    }
    return visible;
}

} // namespace mc
