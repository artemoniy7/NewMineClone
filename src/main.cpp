#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <epoxy/gl.h>
#include <X11/keysym.h>
#include <stb_image_write.h>

#include "block_library.hpp"
#include "blocks.hpp"
#include "camera.hpp"
#include "frustum.hpp"
#include "math.hpp"
#include "mesh.hpp"
#include "shader.hpp"
#include "shadow_map.hpp"
#include "starfield.hpp"
#include "texture.hpp"
#include "window.hpp"
#include "world.hpp"

namespace {

// Per-frame time budget (ms) for chunk generation + meshing, and a hard cap
// on how many generate/mesh steps one frame may take.
constexpr double kStreamBudgetMs = 3.0;
constexpr int kMaxStreamStepsPerFrame = 24;

// Day / night sky colours (Minecraft-like clear blue) and the day length.
const mc::Vec3 kDaySkyColor(0.47f, 0.66f, 1.0f);
const mc::Vec3 kNightSkyColor(0.02f, 0.03f, 0.07f);
constexpr float kDayLengthSeconds = 120.0f;

// Sun and moon billboards placed far away in the sky. The vanilla textures
// keep the disc in the central 8x8 texels of a 32x32 cell, hence the size.
constexpr float kSkyDistance = 200.0f;
constexpr float kStarDistance = 250.0f;
constexpr int kStarCount = 900;
constexpr float kSunHalfSize = 16.0f;
constexpr float kMoonHalfSize = 16.0f;

// Shadow volume: orthographic box around the player and the light's distance.
constexpr float kShadowRange = 96.0f;
constexpr float kShadowLightDistance = 220.0f;

// The fog has to hide the streaming window edge, which is always at least
// kViewRadius * chunk size away from the camera, and it should not swallow the
// whole loaded radius: near the edge it fades into the sky colour.
constexpr float kFogEnd = static_cast<float>(mc::World::kViewRadius) * mc::Chunk::kSizeX - 1.0f;
constexpr float kFogStart = kFogEnd * 0.85f;

// Block interaction range (blocks) and half-size of the centre crosshair dot.
constexpr float kReachDistance = 10.0f;
constexpr float kCrosshairHalfPixels = 4.0f;

const char* kBlockVertexSource = R"(
#version 330 core
layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aUvLayer;

uniform mat4 uMvp;
uniform mat4 uView;

out vec3 vNormal;
out vec3 vUvLayer;
out vec3 vWorldPos;
out float vViewDepth;

void main() {
    gl_Position = uMvp * vec4(aPosition, 1.0);
    vNormal = aNormal;
    vUvLayer = aUvLayer;
    vWorldPos = aPosition;
    vViewDepth = length((uView * vec4(aPosition, 1.0)).xyz);
}
)";

const char* kBlockFragmentSource = R"(
#version 330 core
in vec3 vNormal;
in vec3 vUvLayer;
in vec3 vWorldPos;
in float vViewDepth;

uniform sampler2DArray uBlockTextures;
uniform sampler2D uShadowMap;
uniform vec3 uLayerTint[32];
uniform mat4 uLightVp;
uniform vec3 uLightDir;
uniform vec3 uLightColor;
uniform vec3 uAmbientColor;
uniform vec2 uShadowTexel;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;

out vec4 FragColor;

// 3x3 PCF with manual comparison against the raw depth map.
float shadowFactor(vec3 worldPos, vec3 normal) {
    vec4 lightClip = uLightVp * vec4(worldPos + normal * 0.01, 1.0);
    vec3 proj = lightClip.xyz / lightClip.w * 0.5 + 0.5;
    if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z > 1.0) {
        return 1.0;
    }
    // Acne is handled by the polygon offset in the shadow pass, so only a tiny
    // receiver bias is needed here: the contact gap stays within ~1-4 cm.
    float ndotl = max(dot(normal, normalize(uLightDir)), 0.0);
    float bias = 0.00002 + 0.00010 * (1.0 - ndotl);
    float lit = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float depth = texture(uShadowMap, proj.xy + vec2(x, y) * uShadowTexel).r;
            lit += (proj.z - bias <= depth) ? 1.0 : 0.0;
        }
    }
    return lit / 9.0;
}

void main() {
    vec4 texel = texture(uBlockTextures, vUvLayer);
    vec3 normal = normalize(vNormal);
    float diffuse = max(dot(normal, normalize(uLightDir)), 0.0);
    float shadow = shadowFactor(vWorldPos, normal);
    vec3 lighting = uAmbientColor + uLightColor * (diffuse * shadow);
    vec3 color = texel.rgb * uLayerTint[int(vUvLayer.z + 0.5)] * lighting;
    float fog = clamp((vViewDepth - uFogStart) / (uFogEnd - uFogStart), 0.0, 1.0);
    FragColor = vec4(mix(color, uFogColor, fog), texel.a);
}
)";

// Alpha-blended second pass: the grass fringe drawn over the dirt side faces.
const char* kBlockOverlayFragmentSource = R"(
#version 330 core
in vec3 vNormal;
in vec3 vUvLayer;
in vec3 vWorldPos;
in float vViewDepth;

uniform sampler2DArray uBlockTextures;
uniform sampler2D uShadowMap;
uniform vec3 uLayerTint[32];
uniform mat4 uLightVp;
uniform vec3 uLightDir;
uniform vec3 uLightColor;
uniform vec3 uAmbientColor;
uniform vec2 uShadowTexel;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;

out vec4 FragColor;

float shadowFactor(vec3 worldPos, vec3 normal) {
    vec4 lightClip = uLightVp * vec4(worldPos + normal * 0.01, 1.0);
    vec3 proj = lightClip.xyz / lightClip.w * 0.5 + 0.5;
    if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z > 1.0) {
        return 1.0;
    }
    // Same tiny receiver bias as the base pass.
    float ndotl = max(dot(normal, normalize(uLightDir)), 0.0);
    float bias = 0.00002 + 0.00010 * (1.0 - ndotl);
    float lit = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float depth = texture(uShadowMap, proj.xy + vec2(x, y) * uShadowTexel).r;
            lit += (proj.z - bias <= depth) ? 1.0 : 0.0;
        }
    }
    return lit / 9.0;
}

void main() {
    vec4 texel = texture(uBlockTextures, vUvLayer);
    if (texel.a <= 0.0) {
        discard;
    }
    vec3 normal = normalize(vNormal);
    float diffuse = max(dot(normal, normalize(uLightDir)), 0.0);
    float shadow = shadowFactor(vWorldPos, normal);
    vec3 lighting = uAmbientColor + uLightColor * (diffuse * shadow);
    vec3 color = texel.rgb * uLayerTint[int(vUvLayer.z + 0.5)] * lighting;
    float fog = clamp((vViewDepth - uFogStart) / (uFogEnd - uFogStart), 0.0, 1.0);
    FragColor = vec4(mix(color, uFogColor, fog), texel.a * (1.0 - fog));
}
)";

// Depth-only pass from the light's point of view (shadow map).
const char* kDepthVertexSource = R"(
#version 330 core
layout(location = 0) in vec3 aPosition;

uniform mat4 uMvp;

void main() {
    gl_Position = uMvp * vec4(aPosition, 1.0);
}
)";

const char* kDepthFragmentSource = R"(
#version 330 core
void main() {
}
)";

// Sky billboards (sun, moon): unlit textured quads with additive blending.
const char* kSkyVertexSource = R"(
#version 330 core
layout(location = 0) in vec3 aPosition;
layout(location = 2) in vec3 aUvLayer;

uniform mat4 uMvp;
uniform vec2 uUvOffset;
uniform vec2 uUvScale;

out vec2 vUv;

void main() {
    gl_Position = uMvp * vec4(aPosition, 1.0);
    vUv = uUvOffset + aUvLayer.xy * uUvScale;
}
)";

const char* kSkyFragmentSource = R"(
#version 330 core
in vec2 vUv;

uniform sampler2D uTexture;
uniform vec3 uTint;

out vec4 FragColor;

void main() {
    FragColor = vec4(texture(uTexture, vUv).rgb * uTint, 1.0);
}
)";

// Stars: GL_POINTS on the celestial sphere, additive blending and twinkling.
const char* kStarVertexSource = R"(
#version 330 core
layout(location = 0) in vec3 aPosition; // unit direction on the sphere
layout(location = 1) in vec3 aColor;
layout(location = 2) in vec3 aParams;   // x = twinkle phase [0,1), y = point size

uniform mat4 uMvp;
uniform float uSkyAngle;
uniform float uStarDistance;
uniform float uTime;
uniform float uNightFactor;

out vec3 vColor;
out float vIntensity;

void main() {
    float c = cos(uSkyAngle);
    float s = sin(uSkyAngle);
    vec3 direction = vec3(aPosition.x * c - aPosition.y * s,
                          aPosition.x * s + aPosition.y * c,
                          aPosition.z);
    gl_Position = uMvp * vec4(direction * uStarDistance, 1.0);
    gl_PointSize = aParams.y;
    float twinkle = 0.60 + 0.40 * sin(uTime * 2.6 + aParams.x * 6.2831853);
    vColor = aColor;
    vIntensity = twinkle * uNightFactor;
}
)";

const char* kStarFragmentSource = R"(
#version 330 core
in vec3 vColor;
in float vIntensity;

out vec4 FragColor;

void main() {
    vec2 offset = gl_PointCoord - vec2(0.5);
    float radius = length(offset) * 2.0;
    if (radius > 1.0) {
        discard;
    }
    float glow = smoothstep(1.0, 0.15, radius);
    FragColor = vec4(vColor * vIntensity * glow, 1.0);
}
)";

// Unlit shader for 2D overlays drawn directly in clip space (crosshair).
const char* kOverlayVertexSource = R"(
#version 330 core
layout(location = 0) in vec3 aPosition;

uniform vec2 uOffset;
uniform vec2 uHalfSize;

void main() {
    gl_Position = vec4(aPosition.xy * uHalfSize + uOffset, 0.0, 1.0);
}
)";

const char* kOverlayFragmentSource = R"(
#version 330 core
uniform vec4 uColor;
out vec4 FragColor;

void main() {
    FragColor = uColor;
}
)";

void printEnvironment() {
    const auto* version = reinterpret_cast<const char*>(glGetString(GL_VERSION));
    const auto* renderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    std::printf("OpenGL version: %s\n", version != nullptr ? version : "unknown");
    std::printf("Renderer:       %s\n", renderer != nullptr ? renderer : "unknown");
    std::printf("Controls: WASD - move, Space/Ctrl - up/down, Shift - sprint, mouse - look,\n"
                "          LMB - break block, RMB - place block (screen centre), reach %.0f blocks,\n"
                "          Esc - quit\n",
                static_cast<double>(kReachDistance));
}

// Saves the current back buffer as a binary PPM file (used for automated checks).
bool saveScreenshot(const std::string& path, int width, int height) {
    std::vector<unsigned char> pixels(static_cast<std::size_t>(width) *
                                      static_cast<std::size_t>(height) * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());

    std::ofstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }
    file << "P6\n" << width << ' ' << height << "\n255\n";
    // OpenGL rows are bottom-up, PPM expects top-down.
    const auto rowBytes = static_cast<std::streamsize>(width) * 3;
    for (int row = height - 1; row >= 0; --row) {
        const auto* rowStart =
            pixels.data() + static_cast<std::size_t>(row) * static_cast<std::size_t>(width) * 3;
        file.write(reinterpret_cast<const char*>(rowStart), rowBytes);
    }
    return file.good();
}
} // namespace

int main(int argc, char** argv) {
    std::string screenshotPath;
    bool streamTest = false;
    bool noCull = false;
    bool bench = false;
    bool textureTest = false;
    bool noShadow = false;
    float initialDayFraction = 0.15f;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--screenshot" && i + 1 < argc) {
            screenshotPath = argv[++i];
        } else if (argument == "--stream-test") {
            streamTest = true;
        } else if (argument == "--no-cull") {
            noCull = true;
        } else if (argument == "--no-shadow") {
            noShadow = true;
        } else if (argument == "--bench") {
            bench = true;
        } else if (argument == "--texture-test") {
            textureTest = true;
        } else if (argument == "--time" && i + 1 < argc) {
            initialDayFraction = std::stof(argv[++i]);
        }
    }

    try {
        mc::Window window(1920, 1080, "MineClone - basic OpenGL engine", true);
        printEnvironment();
        std::printf("Window: %dx%d\n", window.size().first, window.size().second);

        const mc::ShaderProgram blockShader(kBlockVertexSource, kBlockFragmentSource);
        const mc::ShaderProgram blockOverlayShader(kBlockVertexSource,
                                                   kBlockOverlayFragmentSource);
        const mc::ShaderProgram uiShader(kOverlayVertexSource, kOverlayFragmentSource);
        const mc::Mesh crosshair = mc::makeOverlayQuadMesh();

        if (textureTest) {
            // Verify the stb_image wiring end-to-end: write a PNG, load it as a
            // GL texture and check the pixel round-trip (with vertical flip).
            constexpr int kTexSize = 4;
            std::vector<unsigned char> source(static_cast<std::size_t>(kTexSize) * kTexSize * 4);
            for (int y = 0; y < kTexSize; ++y) {
                for (int x = 0; x < kTexSize; ++x) {
                    unsigned char* pixel =
                        &source[(static_cast<std::size_t>(y) * kTexSize + x) * 4];
                    pixel[0] = static_cast<unsigned char>(x * 60);
                    pixel[1] = static_cast<unsigned char>(y * 60);
                    pixel[2] = 128;
                    pixel[3] = 255;
                }
            }

            const std::string path = "/tmp/mineclone_texture_test.png";
            if (stbi_write_png(path.c_str(), kTexSize, kTexSize, 4, source.data(),
                               kTexSize * 4) == 0) {
                throw std::runtime_error("stb_image_write failed to write " + path);
            }

            const mc::Texture texture(path);
            std::vector<unsigned char> uploaded(
                static_cast<std::size_t>(kTexSize) * kTexSize * 4, 0);
            glBindTexture(GL_TEXTURE_2D, texture.handle());
            glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, uploaded.data());
            glBindTexture(GL_TEXTURE_2D, 0);

            // stb was told to flip on load, so the GL bottom-left texel must be
            // the PNG's bottom-left one: (r=0, g=3*60, b=128, a=255).
            const unsigned char expected[4] = {0, 180, 128, 255};
            const bool flipOk = uploaded[0] == expected[0] && uploaded[1] == expected[1] &&
                                uploaded[2] == expected[2] && uploaded[3] == expected[3];
            const auto error = static_cast<int>(glGetError());
            std::printf("texture test: %s loaded %dx%d, flip %s, glError %d\n", path.c_str(),
                        texture.width(), texture.height(), flipOk ? "ok" : "MISMATCH", error);
            return (flipOk && error == 0) ? 0 : 1;
        }

        // Sky textures and the billboard shader (sun + 8-phase moon atlas).
        const mc::Texture sunTexture("assets/textures/environment/sun.png");
        const mc::Texture moonTexture("assets/textures/environment/moon_phases.png");
        const mc::ShaderProgram skyShader(kSkyVertexSource, kSkyFragmentSource);
        const mc::Mesh skyQuad = mc::makeUnitQuadMesh();
        const mc::ShaderProgram starShader(kStarVertexSource, kStarFragmentSource);
        const mc::Mesh starField = mc::makeStarFieldMesh(kStarCount);
        const mc::ShadowMap shadowMap;
        const mc::ShaderProgram depthShader(kDepthVertexSource, kDepthFragmentSource);

        // Block registry + texture atlas: reads every texture the registry uses.
        const mc::BlockLibrary blockLibrary("assets/textures/blocks");
        std::printf("Block textures: %d layers\n", blockLibrary.layerCount());

        // Infinite streamed world: 17 x 17 x 256 chunks around the camera,
        // generated on demand and dropped when they leave the view radius.
        // Nothing is saved to disk - the terrain is deterministic, so chunks
        // come back identical when the camera returns.
        mc::World world;
        world.setBlockLibrary(&blockLibrary);
        std::printf("World: chunk %dx%dx%d, view radius %d chunks (%dx%d), sea level %d\n",
                    mc::Chunk::kSizeX, mc::Chunk::kSizeZ, mc::Chunk::kSizeY,
                    mc::World::kViewRadius, mc::World::kViewRadius * 2 + 1,
                    mc::World::kViewRadius * 2 + 1, mc::World::kSeaLevel);

        if (streamTest) {
            // Deterministic check of the streaming logic (no user input): jump
            // the camera across chunk borders, fully build the window and
            // report loaded/meshed/visible chunk counts after every move.
            for (int step = 0; step < 4; ++step) {
                const mc::Vec3 eye(static_cast<float>(step) * 34.0f, 200.0f, 0.0f);
                world.update(eye);
                while (world.generatePendingChunks(1000) > 0) {
                }
                world.buildPendingMeshes(1000000);

                // Look down and towards -Z from high above the window centre.
                const mc::Mat4 view =
                    mc::Mat4::lookAt(eye, eye + mc::Vec3(0.0f, -1.0f, -1.0f),
                                     mc::Vec3(0.0f, 1.0f, 0.0f));
                const mc::Mat4 projection =
                    mc::Mat4::perspective(mc::radians(60.0f), 16.0f / 9.0f, 0.1f, 400.0f);
                const mc::Frustum frustum(projection * view);
                std::printf(
                    "stream step %d: x=%.0f, loaded %d chunks, meshed %d, visible %d\n", step,
                    static_cast<double>(step) * 34.0, world.loadedChunkCount(),
                    world.meshedChunkCount(), world.countVisible(frustum));
            }

            // Deterministic block-editing check: cast straight down onto the
            // terrain top block, break it, then place a block back.
            const int groundHeight = mc::World::terrainHeight(102, 0);
            const mc::Vec3 rayOrigin(102.0f, static_cast<float>(groundHeight) + 1.5f, 0.0f);
            const mc::World::BlockHit hit =
                world.raycast(rayOrigin, mc::Vec3(0.0f, -1.0f, 0.0f), kReachDistance);
            std::printf("edit: raycast down hit=%d block=(%d,%d,%d) place=(%d,%d,%d)\n",
                        static_cast<int>(hit.hit), hit.blockX, hit.blockY, hit.blockZ,
                        hit.placeX, hit.placeY, hit.placeZ);
            if (hit.hit) {
                world.setBlock(hit.blockX, hit.blockY, hit.blockZ, 0);
                std::printf("edit: after break filled=%d (expected 0)\n",
                            static_cast<int>(world.filled(hit.blockX, hit.blockY, hit.blockZ)));
                world.setBlock(hit.placeX, hit.placeY, hit.placeZ,
                               static_cast<std::uint8_t>(mc::BlockId::Stone));
                world.buildPendingMeshes(1000000);
                std::printf("edit: after place filled=%d (expected 1)\n",
                            static_cast<int>(world.filled(hit.placeX, hit.placeY, hit.placeZ)));
            }
            // Reach limit: a top block 20+ blocks down must not be reachable.
            const mc::Vec3 farOrigin(102.0f, static_cast<float>(groundHeight) + 20.0f, 0.0f);
            const mc::World::BlockHit tooFar =
                world.raycast(farOrigin, mc::Vec3(0.0f, -1.0f, 0.0f), kReachDistance);
            std::printf("edit: reach limit respected (far ray hit=%d, expected 0)\n",
                        static_cast<int>(tooFar.hit));

            // The world bottom at y = 0 is solid and now has visible faces: a
            // ray from below must hit the ground layer.
            const mc::World::BlockHit fromBelow = world.raycast(
                mc::Vec3(102.0f, -3.0f, 0.5f), mc::Vec3(0.0f, 1.0f, 0.0f), kReachDistance);
            std::printf("edit: ray from below hit=%d block=(%d,%d,%d), expected y=0\n",
                        static_cast<int>(fromBelow.hit), fromBelow.blockX, fromBelow.blockY,
                        fromBelow.blockZ);
            // Terrain layering: grass on the surface, 3 dirt blocks below it
            // and stone deeper. Ids: 1 = grass, 2 = dirt, 3 = stone.
            // Column x = 103: it is untouched by the editing test above.
            const int columnTop = mc::World::terrainHeight(103, 0) - 1;
            std::printf("layers at (103, 0): grass=%d dirt=%d,%d,%d stone=%d deep=%d\n",
                        static_cast<int>(world.block(103, columnTop, 0)),
                        static_cast<int>(world.block(103, columnTop - 1, 0)),
                        static_cast<int>(world.block(103, columnTop - 2, 0)),
                        static_cast<int>(world.block(103, columnTop - 3, 0)),
                        static_cast<int>(world.block(103, columnTop - 4, 0)),
                        static_cast<int>(world.block(103, 0, 0)));
            return 0;
        }

        mc::Camera camera;
        camera.setPose(mc::Vec3(-50.0f, 108.0f, -50.0f), mc::Vec3(-115.0f, 90.0f, -115.0f));

        glEnable(GL_DEPTH_TEST);
        glEnable(GL_CULL_FACE);
        glCullFace(GL_BACK);

        using Clock = std::chrono::steady_clock;
        const auto frameBudget = std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(1.0 / 144.0));
        auto previousTime = Clock::now();
        std::uint64_t frame = 0;
        int lastCenterChunkX = 0;
        int lastCenterChunkZ = 0;
        int lastDrawnChunks = -1;
        double lastDrawnPrint = 0.0;

        constexpr double kBenchSeconds = 5.0;
        std::vector<double> benchFrameMs;
        const auto benchStart = Clock::now();
        int benchWarmupFrames = 30; // skip shader-compile / first-upload frames

        // Day/night cycle state. The moon phase advances every time the moon
        // finishes its pass under the world (at sunrise).
        float worldTime = initialDayFraction * kDayLengthSeconds;
        float elapsedTime = 0.0f;
        int moonPhase = 0;

        while (window.processEvents()) {
            const auto frameStart = Clock::now();
            float dt = std::chrono::duration<float>(frameStart - previousTime).count();
            previousTime = frameStart;
            dt = mc::clampf(dt, 0.0f, 0.05f);
            elapsedTime += dt;

            // Advance the day/night cycle and derive the sky state from the
            // sun elevation: blue day sky fades into the dark night sky.
            worldTime += dt;
            while (worldTime >= kDayLengthSeconds) {
                worldTime -= kDayLengthSeconds;
                moonPhase = (moonPhase + 1) % 8;
            }
            const float dayFraction = worldTime / kDayLengthSeconds;
            const float sunAngle = dayFraction * 2.0f * mc::kPi;
            // The celestial bodies travel a great circle through the zenith, so
            // at noon and midnight they sit exactly in the middle of the sky.
            const mc::Vec3 sunDirection(std::cos(sunAngle), std::sin(sunAngle), 0.0f);
            const float dayFactor = mc::clampf((sunDirection.y + 0.12f) / 0.35f, 0.0f, 1.0f);
            const float nightFactor = 1.0f - dayFactor;
            const mc::Vec3 skyColor =
                kNightSkyColor + (kDaySkyColor - kNightSkyColor) * dayFactor;

            double mouseX = 0.0;
            double mouseY = 0.0;
            window.mouseDelta(mouseX, mouseY);
            camera.look(static_cast<float>(mouseX), static_cast<float>(mouseY));

            float forwardInput = static_cast<float>(window.keyDown(XK_w)) -
                                 static_cast<float>(window.keyDown(XK_s));
            float strafeInput = static_cast<float>(window.keyDown(XK_d)) -
                                static_cast<float>(window.keyDown(XK_a));
            float verticalInput = static_cast<float>(window.keyDown(XK_space)) -
                                  static_cast<float>(window.keyDown(XK_Control_L));
            bool sprint = window.keyDown(XK_Shift_L) || window.keyDown(XK_Shift_R);
            if (bench) {
                // Scripted sprint flight across chunk borders for the benchmark.
                forwardInput = 1.0f;
                strafeInput = 0.0f;
                verticalInput = 0.0f;
                sprint = true;
            }
            camera.move(forwardInput, strafeInput, verticalInput, dt, sprint ? 16.0f : 7.0f);

            // Stream the chunk window around the camera. Generation and meshing
            // share a small per-frame time budget, so crossing a border never
            // causes a hitch: the work simply spreads over a few frames.
            world.update(camera.position());
            if (world.centerChunkX() != lastCenterChunkX ||
                world.centerChunkZ() != lastCenterChunkZ) {
                std::printf("Chunks: center (%d, %d), loaded %d, meshed %d\n",
                            world.centerChunkX(), world.centerChunkZ(),
                            world.loadedChunkCount(), world.meshedChunkCount());
                lastCenterChunkX = world.centerChunkX();
                lastCenterChunkZ = world.centerChunkZ();
            }

            const auto streamStart = Clock::now();
            for (int step = 0; step < kMaxStreamStepsPerFrame; ++step) {
                const bool generated = world.generatePendingChunks(1) > 0;
                const bool meshed = world.buildPendingMeshes(1) > 0;
                if (!generated && !meshed) {
                    break;
                }
                const double spentMs =
                    std::chrono::duration<double, std::milli>(Clock::now() - streamStart).count();
                if (spentMs >= kStreamBudgetMs) {
                    break;
                }
            }

            if (!screenshotPath.empty() && frame == 2) {
                while (world.generatePendingChunks(1000) > 0) {
                }
                world.buildPendingMeshes(1000000); // complete the world for the test shot
            }

            // Block interaction at the centre of the screen: the crosshair ray.
            const bool breakClick = window.consumeLeftClick();
            const bool placeClick = window.consumeRightClick();
            if (breakClick || placeClick) {
                const mc::World::BlockHit hit =
                    world.raycast(camera.position(), camera.forward(), kReachDistance);
                if (hit.hit) {
                    if (breakClick) {
                        world.setBlock(hit.blockX, hit.blockY, hit.blockZ, 0);
                    } else if (!world.filled(hit.placeX, hit.placeY, hit.placeZ)) {
                        world.setBlock(hit.placeX, hit.placeY, hit.placeZ,
                                       static_cast<std::uint8_t>(mc::BlockId::Stone));
                    }
                }
            }

            const auto [width, height] = window.size();
            if (width <= 0 || height <= 0) {
                continue; // window is minimised
            }
            glViewport(0, 0, width, height);

            glClearColor(skyColor.x, skyColor.y, skyColor.z, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

            const mc::Mat4 projection =
                mc::Mat4::perspective(mc::radians(60.0f),
                                      static_cast<float>(width) / static_cast<float>(height), 0.1f,
                                      400.0f);
            const mc::Mat4 view = camera.view();

            // Sun and moon: additive billboards far away, no depth interaction.
            // They are drawn before the world, so terrain naturally covers them.
            const mc::Vec3 cameraForward = camera.forward();
            const mc::Vec3 cameraRight =
                mc::normalize(mc::cross(cameraForward, mc::Vec3(0.0f, 1.0f, 0.0f)));
            const mc::Vec3 cameraUp = mc::cross(cameraRight, cameraForward);

            const auto drawSkyBillboard = [&](const mc::Texture& texture,
                                              const mc::Vec3& direction, float halfSize,
                                              float uvOffsetX, float uvOffsetY, float uvScaleX,
                                              float uvScaleY, const mc::Vec3& tint) {
                const mc::Vec3 center = camera.position() + direction * kSkyDistance;
                const mc::Mat4 model = mc::Mat4::basis(cameraRight * halfSize,
                                                       cameraUp * halfSize, direction, center);
                skyShader.setMat4("uMvp", projection * view * model);
                skyShader.setVec2("uUvOffset", uvOffsetX, uvOffsetY);
                skyShader.setVec2("uUvScale", uvScaleX, uvScaleY);
                skyShader.setVec3("uTint", tint);
                texture.bind(0);
                skyShader.setInt("uTexture", 0);
                skyQuad.draw();
            };

            skyShader.use();
            glEnable(GL_BLEND);
            glBlendFunc(GL_ONE, GL_ONE); // additive: the black texture background vanishes
            glDepthMask(GL_FALSE);
            glDisable(GL_DEPTH_TEST);
            if (dayFactor > 0.01f) {
                drawSkyBillboard(sunTexture, sunDirection, kSunHalfSize, 0.0f, 0.0f, 1.0f, 1.0f,
                                 mc::Vec3(dayFactor, dayFactor, dayFactor));
            }
            if (nightFactor > 0.01f) {
                // 4x2 atlas: column = phase % 4, row = phase / 4 (V is flipped).
                const int moonColumn = moonPhase % 4;
                const int moonRow = moonPhase / 4;
                drawSkyBillboard(moonTexture, -sunDirection, kMoonHalfSize,
                                 static_cast<float>(moonColumn) * 0.25f,
                                 moonRow == 0 ? 0.5f : 0.0f, 0.25f, 0.5f,
                                 mc::Vec3(nightFactor * 0.92f, nightFactor * 0.95f, nightFactor));
            }
            if (nightFactor > 0.01f) {
                // Twinkling stars on the rotating celestial sphere. They turn
                // in the same direction as the sun and the moon.
                starShader.use();
                starShader.setMat4("uMvp", projection * view);
                starShader.setFloat("uSkyAngle", sunAngle);
                starShader.setFloat("uStarDistance", kStarDistance);
                starShader.setFloat("uTime", elapsedTime);
                starShader.setFloat("uNightFactor", nightFactor);
                glEnable(GL_PROGRAM_POINT_SIZE);
                starField.draw();
                glDisable(GL_PROGRAM_POINT_SIZE);
            }
            glEnable(GL_DEPTH_TEST);
            glDepthMask(GL_TRUE);
            glDisable(GL_BLEND);

            // Frustum culling: chunks outside the camera view are not drawn.
            const mc::Mat4 viewProjection = projection * view;
            const mc::Frustum frustum(viewProjection);

            // --- Lighting: the sun by day, the moon by night. ---
            const bool sunUp = sunDirection.y > -0.05f;
            const mc::Vec3 lightDir = sunUp ? sunDirection : -sunDirection;
            mc::Vec3 lightColor;
            if (sunUp) {
                const float warmth = mc::clampf(1.0f - lightDir.y * 2.0f, 0.0f, 1.0f);
                lightColor = mc::Vec3(1.0f, 0.72f, 0.48f) * warmth +
                             mc::Vec3(1.0f, 1.0f, 0.96f) * (1.0f - warmth);
                lightColor =
                    lightColor * (0.85f * mc::clampf((lightDir.y + 0.05f) / 0.3f, 0.0f, 1.0f));
            } else {
                lightColor = mc::Vec3(0.45f, 0.55f, 0.85f) * (0.30f * nightFactor);
            }
            const mc::Vec3 ambientColor = mc::Vec3(0.05f, 0.06f, 0.10f) +
                                          (mc::Vec3(0.24f, 0.26f, 0.30f) -
                                           mc::Vec3(0.05f, 0.06f, 0.10f)) *
                                              dayFactor;

            // Orthographic shadow camera centred on the player, snapped to whole
            // shadow texels in light space: the depth grid then stays fixed in
            // the world instead of sliding under the camera (no trembling).
            // The light direction changes continuously with the day cycle. Quantize
            // only the shadow-camera orientation (not the lighting direction), so
            // sub-texel angular changes cannot make the entire shadow grid shimmer.
            constexpr float kShadowDirectionSteps = 4096.0f;
            const mc::Vec3 shadowLightDir = mc::normalize(mc::Vec3(
                std::round(lightDir.x * kShadowDirectionSteps) / kShadowDirectionSteps,
                std::round(lightDir.y * kShadowDirectionSteps) / kShadowDirectionSteps,
                std::round(lightDir.z * kShadowDirectionSteps) / kShadowDirectionSteps));

            // The sun path is in the XY plane, so world Z is a stable up axis.
            // Switching between world Y and X near a vertical light direction
            // caused a sudden 90-degree roll of the shadow camera.
            const mc::Vec3 shadowUp(0.0f, 0.0f, 1.0f);
            const mc::Vec3 lightForward = -shadowLightDir; // eye -> centre
            const mc::Vec3 lightRight = mc::normalize(mc::cross(lightForward, shadowUp));
            const mc::Vec3 lightUp = mc::cross(lightRight, lightForward);
            const float texelWorld =
                (2.0f * kShadowRange) / static_cast<float>(mc::ShadowMap::kSize);

            mc::Vec3 shadowCenter = camera.position();
            const float centerRight = mc::dot(shadowCenter, lightRight);
            const float centerUp = mc::dot(shadowCenter, lightUp);
            shadowCenter = shadowCenter + lightRight * (std::round(centerRight / texelWorld) *
                                                            texelWorld -
                                                        centerRight) +
                           lightUp *
                               (std::round(centerUp / texelWorld) * texelWorld - centerUp);

            const mc::Vec3 shadowEye = shadowCenter + lightDir * kShadowLightDistance;
            const mc::Mat4 lightView = mc::Mat4::lookAt(shadowEye, shadowCenter, shadowUp);
            const mc::Mat4 lightProjection = mc::Mat4::orthographic(
                -kShadowRange, kShadowRange, -kShadowRange, kShadowRange, 1.0f,
                2.0f * kShadowLightDistance);
            const mc::Mat4 lightVp = lightProjection * lightView;

            // Debug switch for A/B checks: a light matrix that puts every point
            // outside the shadow volume, so the shader always reports "lit".
            mc::Mat4 shadowDisabled;
            shadowDisabled.m[12] = 0.5f;
            shadowDisabled.m[13] = 0.5f;
            shadowDisabled.m[14] = 2.0f;
            shadowDisabled.m[15] = 1.0f;
            const mc::Mat4& shadingLightVp = noShadow ? shadowDisabled : lightVp;

            // Shadow pass: depth only. Front faces are culled so the light sees
            // the far side of the closed voxel terrain, which kills most acne.
            if (!noShadow) {
                shadowMap.begin();
                depthShader.use();
                depthShader.setMat4("uMvp", lightVp);
                // Acne control lives on the caster side: polygon offset pushes
                // the recorded depth away from the light, so the receiver bias
                // in the shaders can stay tiny (no peter-panning gap).
                glEnable(GL_POLYGON_OFFSET_FILL);
                glPolygonOffset(2.0f, 4.0f);
                glCullFace(GL_FRONT);
                if (noCull) {
                    world.drawShadow();
                } else {
                    const mc::Frustum lightFrustum(lightVp);
                    world.drawShadow(lightFrustum);
                }
                glCullFace(GL_BACK);
                glDisable(GL_POLYGON_OFFSET_FILL);
                shadowMap.end();
                glViewport(0, 0, width, height);
            }

            blockLibrary.bind(0);
            shadowMap.bind(1);
            // Debug switch for A/B checks: a light matrix that puts every point
            // outside the shadow volume, so the shader always reports "lit".
            blockShader.use();
            blockShader.setInt("uBlockTextures", 0);
            blockShader.setInt("uShadowMap", 1);
            blockShader.setVec3Array("uLayerTint", blockLibrary.layerTints().data(),
                                     blockLibrary.layerCount());
            blockShader.setMat4("uView", view);
            blockShader.setMat4("uMvp", viewProjection);
            blockShader.setMat4("uLightVp", shadingLightVp);
            blockShader.setVec3("uLightDir", lightDir);
            blockShader.setVec3("uLightColor", lightColor);
            blockShader.setVec3("uAmbientColor", ambientColor);
            const float shadowTexel = 1.0f / static_cast<float>(mc::ShadowMap::kSize);
            blockShader.setVec2("uShadowTexel", shadowTexel, shadowTexel);
            blockShader.setVec3("uFogColor", skyColor);
            blockShader.setFloat("uFogStart", kFogStart);
            blockShader.setFloat("uFogEnd", kFogEnd);
            const int drawnChunks = noCull ? world.draw() : world.draw(frustum);

            // Second pass: alpha-blended overlays (grass fringe over dirt sides).
            blockOverlayShader.use();
            blockOverlayShader.setInt("uBlockTextures", 0);
            blockOverlayShader.setInt("uShadowMap", 1);
            blockOverlayShader.setVec3Array("uLayerTint", blockLibrary.layerTints().data(),
                                            blockLibrary.layerCount());
            blockOverlayShader.setMat4("uView", view);
            blockOverlayShader.setMat4("uMvp", viewProjection);
            blockOverlayShader.setMat4("uLightVp", shadingLightVp);
            blockOverlayShader.setVec3("uLightDir", lightDir);
            blockOverlayShader.setVec3("uLightColor", lightColor);
            blockOverlayShader.setVec3("uAmbientColor", ambientColor);
            blockOverlayShader.setVec2("uShadowTexel", shadowTexel, shadowTexel);
            blockOverlayShader.setVec3("uFogColor", skyColor);
            blockOverlayShader.setFloat("uFogStart", kFogStart);
            blockOverlayShader.setFloat("uFogEnd", kFogEnd);
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glDepthFunc(GL_LEQUAL);
            glDepthMask(GL_FALSE);
            if (noCull) {
                world.drawOverlay();
            } else {
                world.drawOverlay(frustum);
            }
            glDepthMask(GL_TRUE);
            glDepthFunc(GL_LESS);
            glDisable(GL_BLEND);

            const double nowSeconds =
                std::chrono::duration<double>(frameStart.time_since_epoch()).count();
            if (drawnChunks != lastDrawnChunks && nowSeconds - lastDrawnPrint > 1.0) {
                std::printf("Chunks drawn: %d of %d%s\n", drawnChunks, world.meshedChunkCount(),
                            noCull ? " (culling disabled)" : " (rest culled by frustum)");
                lastDrawnChunks = drawnChunks;
                lastDrawnPrint = nowSeconds;
            }

            // Crosshair dot at the centre of the screen.
            glDisable(GL_DEPTH_TEST);
            uiShader.use();
            uiShader.setVec2("uOffset", 0.0f, 0.0f);
            uiShader.setVec2("uHalfSize", kCrosshairHalfPixels / static_cast<float>(width),
                             kCrosshairHalfPixels / static_cast<float>(height));
            uiShader.setVec4("uColor", 0.95f, 0.95f, 0.95f, 1.0f);
            crosshair.draw();
            glEnable(GL_DEPTH_TEST);

            if (!screenshotPath.empty() && frame == 2) {
                const bool saved = saveScreenshot(screenshotPath, width, height);
                std::printf("Screenshot %dx%d %s %s\n", width, height,
                            saved ? "saved to" : "FAILED to save", screenshotPath.c_str());
                window.swapBuffers();
                break;
            }

            window.swapBuffers();
            ++frame;

            if (bench) {
                const auto workEnd = Clock::now();
                if (benchWarmupFrames > 0) {
                    --benchWarmupFrames;
                } else {
                    benchFrameMs.push_back(
                        std::chrono::duration<double, std::milli>(workEnd - frameStart).count());
                }
                if (std::chrono::duration<double>(workEnd - benchStart).count() >= kBenchSeconds) {
                    break;
                }
            }

            const auto spent = Clock::now() - frameStart;
            if (spent < frameBudget) {
                std::this_thread::sleep_for(frameBudget - spent);
            }
        }

        if (bench && !benchFrameMs.empty()) {
            std::sort(benchFrameMs.begin(), benchFrameMs.end());
            const auto percentile = [&benchFrameMs](double fraction) {
                const auto index = static_cast<std::size_t>(
                    fraction * static_cast<double>(benchFrameMs.size() - 1));
                return benchFrameMs[index];
            };
            double total = 0.0;
            for (const double ms : benchFrameMs) {
                total += ms;
            }
            std::printf("bench: %zu frames, avg %.2f ms, p50 %.2f ms, p95 %.2f ms, "
                        "p99 %.2f ms, max %.2f ms\n",
                        benchFrameMs.size(), total / static_cast<double>(benchFrameMs.size()),
                        percentile(0.50), percentile(0.95), percentile(0.99),
                        benchFrameMs.back());
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "fatal error: %s\n", error.what());
        return 1;
    }

    std::printf("done\n");
    return 0;
}
