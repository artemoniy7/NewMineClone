#pragma once

#include <array>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "atlas.hpp"
#include "blocks.hpp"

namespace mc {

// Resolves the block registry onto an atlas: collects every texture the
// definitions reference, loads them into a texture array and hands out the
// per-face layer indices used by the mesher.
class BlockLibrary {
public:
    explicit BlockLibrary(const std::string& textureDirectory) {
        // 1. Collect unique texture names from the registry.
        std::vector<std::string> names;
        std::unordered_map<std::string, int> layerByName;
        const auto addName = [&](const char* name) {
            if (name == nullptr || layerByName.count(name) != 0) {
                return;
            }
            layerByName.emplace(name, static_cast<int>(names.size()));
            names.emplace_back(name);
        };
        for (std::size_t id = 1; id < kBlockTypeCount; ++id) {
            const BlockFaceNames& faces = blockDefinition(static_cast<std::uint8_t>(id)).faces;
            addName(faces.top);
            addName(faces.side);
            addName(faces.bottom);
            addName(faces.sideOverlay);
        }

        // 2. Verify files and build the path list (fail fast with a clear error).
        std::vector<std::string> paths;
        paths.reserve(names.size());
        for (const std::string& name : names) {
            const std::filesystem::path path =
                std::filesystem::path(textureDirectory) / (name + ".png");
            if (!std::filesystem::exists(path)) {
                throw std::runtime_error("block texture not found: " + path.string());
            }
            paths.push_back(path.string());
        }

        // 3. Load the atlas and resolve layers per face for every block id.
        array_.load(paths);
        if (static_cast<std::size_t>(array_.layerCount()) > kMaxAtlasLayers) {
            throw std::runtime_error("block library: more textures than kMaxAtlasLayers");
        }
        const auto layer = [&layerByName](const char* name) {
            return static_cast<float>(layerByName.at(name));
        };

        // Per-layer tint: vanilla grass textures are greyscale and rely on it.
        layerTints_.assign(static_cast<std::size_t>(array_.layerCount()),
                           Vec3(1.0f, 1.0f, 1.0f));
        for (std::size_t id = 1; id < kBlockTypeCount; ++id) {
            const BlockDefinition& def = blockDefinition(static_cast<std::uint8_t>(id));
            BlockFaceLayers& layers = faces_[id];
            layers.top = layer(def.faces.top);
            layers.side = layer(def.faces.side);
            layers.bottom = layer(def.faces.bottom);
            layers.sideOverlay =
                def.faces.sideOverlay != nullptr ? layer(def.faces.sideOverlay) : -1.0f;

            const auto setTint = [this, &layerByName](const char* name, const Vec3& tint) {
                if (name != nullptr) {
                    layerTints_[static_cast<std::size_t>(layerByName.at(name))] = tint;
                }
            };
            setTint(def.faces.top, def.tints.top);
            setTint(def.faces.side, def.tints.side);
            setTint(def.faces.bottom, def.tints.bottom);
            setTint(def.faces.sideOverlay, def.tints.sideOverlay);
        }
    }

    // Face layers for a block id; unknown ids fall back to air (all layer 0).
    const BlockFaceLayers& faces(std::uint8_t blockId) const {
        return blockId < kBlockTypeCount ? faces_[blockId] : faces_[0];
    }

    void bind(int unit = 0) const { array_.bind(unit); }
    int layerCount() const { return array_.layerCount(); }

    // Colour multiplied into each atlas layer (greyscale grass → green).
    const std::vector<Vec3>& layerTints() const { return layerTints_; }

private:
    TextureArray array_;
    std::array<BlockFaceLayers, kBlockTypeCount> faces_{};
    std::vector<Vec3> layerTints_;
};

} // namespace mc
