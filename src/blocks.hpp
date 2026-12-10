#pragma once

#include <cstddef>
#include <cstdint>

#include "math.hpp"

namespace mc {

// Maximum number of atlas layers supported by the shader's tint array.
constexpr std::size_t kMaxAtlasLayers = 32;

// Block ids stored in chunks. Air must stay 0: zeroed chunk memory means air.
enum class BlockId : std::uint8_t {
    Air = 0,
    Grass = 1,
    Dirt = 2,
    Stone = 3,
};

constexpr std::size_t kBlockTypeCount = 4;

// Texture names per face, without the ".png" suffix. sideOverlay is drawn on
// top of the side face with alpha blending (e.g. the grass fringe over dirt).
struct BlockFaceNames {
    const char* top = nullptr;
    const char* side = nullptr;
    const char* bottom = nullptr;
    const char* sideOverlay = nullptr;
};

// Colour multiplied into the texture. Vanilla grass textures are greyscale;
// the game applies a biome tint, we keep one fixed grass colour per face.
struct BlockTints {
    Vec3 top{1.0f, 1.0f, 1.0f};
    Vec3 side{1.0f, 1.0f, 1.0f};
    Vec3 bottom{1.0f, 1.0f, 1.0f};
    Vec3 sideOverlay{1.0f, 1.0f, 1.0f};
};

// Data-driven description of one block type: the single place where block
// information lives. The terrain generator, the atlas and the mesher all read
// it from here instead of scattering magic numbers around.
struct BlockDefinition {
    const char* name = "air";
    BlockFaceNames faces;
    BlockTints tints;
};

inline const BlockDefinition& blockDefinition(std::uint8_t id) {
    static const BlockDefinition kDefinitions[kBlockTypeCount] = {
        {"air", {}, {}},
        {"grass",
         {"grass_top", "dirt", "dirt", "grass_side_overlay"},
         {{0.56f, 0.74f, 0.35f}, {1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f},
          {0.56f, 0.74f, 0.35f}}},
        {"dirt", {"dirt", "dirt", "dirt", nullptr}, {}},
        {"stone", {"stone", "stone", "stone", nullptr}, {}},
    };
    return id < kBlockTypeCount ? kDefinitions[id] : kDefinitions[0];
}

inline const BlockDefinition& blockDefinition(BlockId id) {
    return blockDefinition(static_cast<std::uint8_t>(id));
}

// Atlas layer per face, resolved by BlockLibrary from the definitions above.
struct BlockFaceLayers {
    float top = 0.0f;
    float side = 0.0f;
    float bottom = 0.0f;
    float sideOverlay = -1.0f; // < 0 means the block has no side overlay
};

} // namespace mc
