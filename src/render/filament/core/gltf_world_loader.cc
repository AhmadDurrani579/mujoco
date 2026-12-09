
#include "render/filament/core/gltf_world_loader.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <vector>

#include <filament/Engine.h>
#include <filament/Scene.h>
#include <filament/TransformManager.h>

#include <gltfio/AssetLoader.h>
#include <gltfio/FilamentAsset.h>
#include <gltfio/MaterialProvider.h>
#include <gltfio/ResourceLoader.h>
#include <gltfio/TextureProvider.h>

#include <math/mat4.h>
#include <math/vec3.h>


namespace mujoco {

namespace gltfio = filament::gltfio;


// ============================================
// Construction
// ============================================

GLTFWorldLoader::GLTFWorldLoader(
    filament::Engine* engine)
    : engine_(engine) {}


GLTFWorldLoader::~GLTFWorldLoader() {

  Unload();
}


// ============================================
// Error handling
// ============================================

bool GLTFWorldLoader::Fail(
    const std::string& message) {

  Unload();

  last_error_ = message;

  std::fprintf(
      stderr,
      "[F1 GLTF] Error: %s\n",
      last_error_.c_str());

  return false;
}


// ============================================
// Load GLB
// ============================================

bool GLTFWorldLoader::Load(
    const std::string& path) {

  Unload();

  last_error_.clear();

  if (!engine_) {

    return Fail("Filament engine unavailable");
  }

  std::printf(
      "[F1 GLTF] Loading: %s\n",
      path.c_str());

  // Read the complete binary GLB file.

  std::ifstream file(
      path,
      std::ios::binary | std::ios::ate);

  if (!file.is_open()) {

    return Fail("Cannot open GLB file: " + path);
  }

  const std::streamoff size = file.tellg();

  if (size < 12 ||
      static_cast<std::uint64_t>(size) >
          std::numeric_limits<std::uint32_t>::max()) {

    return Fail("Invalid GLB file size");
  }

  std::vector<std::uint8_t> bytes(
      static_cast<std::size_t>(size));

  file.seekg(0, std::ios::beg);

  if (!file.read(
          reinterpret_cast<char*>(bytes.data()),
          static_cast<std::streamsize>(size))) {

    return Fail("Failed to read GLB file");
  }

  // Validate the GLB magic bytes.

  if (bytes[0] != 'g' ||
      bytes[1] != 'l' ||
      bytes[2] != 'T' ||
      bytes[3] != 'F') {

    return Fail("Invalid GLB signature");
  }

  std::printf(
      "[F1 GLTF] File size: %.2f MB\n",
      bytes.size() / (1024.0 * 1024.0));


  // Create native glTF material provider.

  material_provider_.reset(
      gltfio::createJitShaderProvider(engine_));

  if (!material_provider_) {

    return Fail("Material provider creation failed");
  }


  // Create the asset loader.

  gltfio::AssetConfiguration asset_config{};

  asset_config.engine = engine_;

  asset_config.materials =
      material_provider_.get();

  asset_loader_ =
      gltfio::AssetLoader::create(asset_config);

  if (!asset_loader_) {

    return Fail("Asset loader creation failed");
  }


  // Parse the original GLB.

  asset_ = asset_loader_->createAsset(
      bytes.data(),
      static_cast<std::uint32_t>(bytes.size()));

  if (!asset_) {

    return Fail("GLB parsing failed");
  }


  // Create PNG/JPEG texture decoder.

  texture_provider_.reset(
      gltfio::createStbProvider(engine_));

  if (!texture_provider_) {

    return Fail("Texture provider creation failed");
  }


  // Configure GPU resource loading.

  gltfio::ResourceConfiguration resource_config{};

  resource_config.engine = engine_;

  resource_config.gltfPath = path.c_str();

  resource_config.normalizeSkinningWeights = true;

  resource_loader_ =
      std::make_unique<gltfio::ResourceLoader>(
          resource_config);

  resource_loader_->addTextureProvider(
      "image/png",
      texture_provider_.get());

  resource_loader_->addTextureProvider(
      "image/jpeg",
      texture_provider_.get());


  std::printf(
      "[F1 GLTF] Loading GPU resources...\n");

  if (!resource_loader_->loadResources(asset_)) {

    return Fail("GLB resource loading failed");
  }


  // Convert the scene into MuJoCo coordinates.

  ApplyCoordinateTransform();

  // Free the original glTF source hierarchy.
  // Native Filament rendering resources remain.

  asset_->releaseSourceData();

  std::printf(
      "[F1 GLTF] Asset loaded successfully\n");

  std::printf(
      "[F1 GLTF] Entities: %zu\n",
      GetEntityCount());

  return true;
}


// ============================================
// Coordinate system transformation
// ============================================

void GLTFWorldLoader::ApplyCoordinateTransform() {

  if (!engine_ || !asset_) {

    return;
  }

  auto& transforms =
      engine_->getTransformManager();

  const auto instance =
      transforms.getInstance(asset_->getRoot());

  if (!instance) {

    return;
  }

  constexpr float half_pi =
      1.5707963267948966f;

  // Three.js / GLB:
  // X right, Y up, Z horizontal.
  //
  // MuJoCo:
  // X -> X
  // Y -> Z
  // Z -> -Y

  const auto rotation =
      filament::math::mat4f::rotation(
          half_pi,
          filament::math::float3{1, 0, 0});

  const auto original =
      transforms.getTransform(instance);

  transforms.setTransform(
      instance,
      rotation * original);
}


// ============================================
// Attach to existing Filament scene
// ============================================

bool GLTFWorldLoader::Attach(
    filament::Scene* scene) {

  if (!asset_ || !scene) {

    last_error_ = "Asset or scene unavailable";

    return false;
  }

  if (scene_ == scene) {

    return true;
  }

  Detach();

  scene_ = scene;

  scene_->addEntities(
      asset_->getEntities(),
      asset_->getEntityCount());

  std::printf(
      "[F1 GLTF] Attached %zu entities\n",
      GetEntityCount());

  return true;
}


// ============================================
// Detach from scene
// ============================================

void GLTFWorldLoader::Detach() {

  if (scene_ && asset_) {

    scene_->removeEntities(
        asset_->getEntities(),
        asset_->getEntityCount());
  }

  scene_ = nullptr;
}


// ============================================
// Resource cleanup
// ============================================

void GLTFWorldLoader::Unload() {

  Detach();

  if (!engine_) {

    return;
  }

  // Ensure previously submitted GPU work has
  // completed before destroying resources.

  if (asset_ || resource_loader_) {

    engine_->flushAndWait();
  }

  // Destroy resource loader before its decoder.

  resource_loader_.reset();

  if (asset_loader_ && asset_) {

    asset_loader_->destroyAsset(asset_);

    asset_ = nullptr;
  }

  if (asset_loader_) {

    gltfio::AssetLoader::destroy(&asset_loader_);
  }

  if (material_provider_) {

    material_provider_->destroyMaterials();

    material_provider_.reset();
  }

  texture_provider_.reset();

  engine_->flushAndWait();
}


// ============================================
// Status accessors
// ============================================

bool GLTFWorldLoader::IsLoaded() const {

  return asset_ != nullptr;
}


std::size_t GLTFWorldLoader::GetEntityCount() const {

  return asset_
      ? asset_->getEntityCount()
      : 0;
}


const std::string&
GLTFWorldLoader::GetLastError() const {

  return last_error_;
}

}  // namespace mujoco
