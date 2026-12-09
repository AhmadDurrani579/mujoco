
#ifndef MUJOCO_SRC_RENDER_FILAMENT_CORE_GLTF_WORLD_LOADER_H_
#define MUJOCO_SRC_RENDER_FILAMENT_CORE_GLTF_WORLD_LOADER_H_

#include <cstddef>
#include <memory>
#include <string>

namespace filament {

class Engine;
class Scene;

namespace gltfio {

class AssetLoader;
class FilamentAsset;
class MaterialProvider;
class ResourceLoader;
class TextureProvider;

}  // namespace gltfio
}  // namespace filament


namespace mujoco {

class GLTFWorldLoader {
 public:

  explicit GLTFWorldLoader(filament::Engine* engine);

  ~GLTFWorldLoader();

  GLTFWorldLoader(const GLTFWorldLoader&) = delete;

  GLTFWorldLoader& operator=(
      const GLTFWorldLoader&) = delete;

  bool Load(const std::string& path);

  bool Attach(filament::Scene* scene);

  void Detach();

  void Unload();

  bool IsLoaded() const;

  std::size_t GetEntityCount() const;

  const std::string& GetLastError() const;

 private:

  void ApplyCoordinateTransform();

  bool Fail(const std::string& message);

  filament::Engine* engine_ = nullptr;

  filament::Scene* scene_ = nullptr;

  filament::gltfio::AssetLoader*
      asset_loader_ = nullptr;

  filament::gltfio::FilamentAsset*
      asset_ = nullptr;

  std::unique_ptr<filament::gltfio::MaterialProvider>
      material_provider_;

  std::unique_ptr<filament::gltfio::TextureProvider>
      texture_provider_;

  std::unique_ptr<filament::gltfio::ResourceLoader>
      resource_loader_;

  std::string last_error_;
};

}  // namespace mujoco

#endif
