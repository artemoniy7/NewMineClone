#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mc {

// A voxel chunk: 17 x 17 blocks wide and 256 blocks tall, Minecraft-like.
// Block ids: 0 = air, anything else = solid.
class Chunk {
public:
    static constexpr int kSizeX = 17;
    static constexpr int kSizeZ = 17;
    static constexpr int kSizeY = 256;

    Chunk(int chunkX, int chunkZ);

    int chunkX() const { return chunkX_; }
    int chunkZ() const { return chunkZ_; }

    bool contains(int x, int y, int z) const {
        return x >= 0 && y >= 0 && z >= 0 && x < kSizeX && y < kSizeY && z < kSizeZ;
    }

    std::uint8_t block(int x, int y, int z) const {
        return contains(x, y, z) ? cells_[index(x, y, z)] : 0;
    }

    void setBlock(int x, int y, int z, std::uint8_t id) {
        if (!contains(x, y, z)) {
            return;
        }
        cells_[index(x, y, z)] = id;

        // Keep the per-column height map in sync so meshing can stop early.
        std::int16_t& top =
            heights_[static_cast<std::size_t>(z) * kSizeX + static_cast<std::size_t>(x)];
        if (id != 0) {
            if (y > top) {
                top = static_cast<std::int16_t>(y);
            }
        } else if (y == top) {
            std::int16_t next = -1;
            for (int below = y - 1; below >= 0; --below) {
                if (cells_[index(x, below, z)] != 0) {
                    next = static_cast<std::int16_t>(below);
                    break;
                }
            }
            top = next;
        }
    }

    // Highest solid block of one column (local x/z), -1 when the column is empty.
    int topY(int x, int z) const {
        if (x < 0 || z < 0 || x >= kSizeX || z >= kSizeZ) {
            return -1;
        }
        return heights_[static_cast<std::size_t>(z) * kSizeX + static_cast<std::size_t>(x)];
    }

    // Highest solid block in the whole chunk, -1 when the chunk is empty.
    int highestY() const {
        std::int16_t highest = -1;
        for (const std::int16_t top : heights_) {
            if (top > highest) {
                highest = top;
            }
        }
        return highest;
    }

    // Fills one generated column: `topId` on the surface, `middleDepth` blocks
    // of `middleId` below it and `baseId` underneath. Writes cells directly
    // and refreshes the height map once, so chunk generation stays cheap.
    void fillTerrainColumn(int x, int z, int height, std::uint8_t topId, std::uint8_t middleId,
                           int middleDepth, std::uint8_t baseId);

    std::size_t blockCount() const {
        std::size_t count = 0;
        for (const auto cell : cells_) {
            if (cell != 0) {
                ++count;
            }
        }
        return count;
    }

private:
    static std::size_t index(int x, int y, int z) {
        return (static_cast<std::size_t>(y) * kSizeZ + static_cast<std::size_t>(z)) * kSizeX +
               static_cast<std::size_t>(x);
    }

    int chunkX_ = 0;
    int chunkZ_ = 0;
    std::vector<std::uint8_t> cells_;
    std::vector<std::int16_t> heights_;
};

inline Chunk::Chunk(int chunkX, int chunkZ)
    : chunkX_(chunkX), chunkZ_(chunkZ),
      cells_(static_cast<std::size_t>(kSizeX) * kSizeY * kSizeZ, 0),
      heights_(static_cast<std::size_t>(kSizeX) * kSizeZ, -1) {}

inline void Chunk::fillTerrainColumn(int x, int z, int height, std::uint8_t topId,
                                     std::uint8_t middleId, int middleDepth,
                                     std::uint8_t baseId) {
    const int clamped = height < 0 ? 0 : (height > kSizeY ? kSizeY : height);
    const int middleStart = clamped - 1 - middleDepth; // first y of the middle band
    for (int y = 0; y < clamped; ++y) {
        std::uint8_t id = baseId;
        if (y == clamped - 1) {
            id = topId;
        } else if (y >= middleStart) {
            id = middleId;
        }
        cells_[index(x, y, z)] = id;
    }
    heights_[static_cast<std::size_t>(z) * kSizeX + static_cast<std::size_t>(x)] =
        static_cast<std::int16_t>(clamped > 0 ? clamped - 1 : -1);
}

} // namespace mc
