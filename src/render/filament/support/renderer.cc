// Copyright 2026 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "render/filament/support/renderer.h"
#include "render/filament/core/render_target.h"
#include "render/filament/core/texture.h" 

#include <algorithm>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>
#include <limits>
#include <mujoco/mjrfilament.h>
#include <mujoco/mujoco.h>
#include "render/filament/support/mjrf_ptr.h"

namespace mujoco {

Renderer::Renderer(const mjrfContextConfig& config)
    : ctx_(CreateContext(config)) {}

Renderer::~Renderer() {
  targets_.clear();
  scenes_.clear();
  ctx_.reset();
}

mjrfScene* Renderer::GetScene(std::string_view name) {
  SceneHandle handle = GetSceneHandle(name);
  if (handle != kInvalidScene) {
    return GetScene(handle);
  }

  const SceneHandle hnd{static_cast<int>(scenes_.size())};
  mjrfSceneParams params;
  mjrf_defaultSceneParams(&params);
  scenes_.push_back(CreateScene(ctx_.get(), params));
  scene_lookup_.emplace(name, hnd);
  return scenes_.back().get();
}

mjrfScene* Renderer::GetScene(SceneHandle handle) {
  if (handle.id < 0 || handle.id >= static_cast<int>(scenes_.size())) {
    return nullptr;
  }
  return scenes_[handle.id].get();
}

Renderer::SceneHandle Renderer::GetSceneHandle(std::string_view name) const {
  auto it = scene_lookup_.find(std::string(name));
  if (it != scene_lookup_.end()) {
    return it->second;
  }
  return kInvalidScene;
}

Renderer::RenderTargetHandle Renderer::CreateRenderTarget(
    std::string_view name, const mjrfRenderTargetConfig& config) {
  auto it = render_target_lookup_.find(std::string(name));
  if (it != render_target_lookup_.end()) {
    mju_error("Render target '%.*s' already exists.",
              static_cast<int>(name.size()), name.data());
    return kInvalidRenderTarget;
  }

  const RenderTargetHandle hnd({static_cast<int>(targets_.size())});
  targets_.push_back(mujoco::CreateRenderTarget(ctx_.get(), config));
  target_configs_.push_back(config);
  target_pixels_.emplace_back();
  render_target_lookup_.emplace(name, hnd);
  if (config.width > 0 && config.height > 0) {
    ResizeRenderTarget(hnd, config.width, config.height);
  }
  return hnd;
}

void Renderer::ResizeRenderTarget(RenderTargetHandle handle, int width,
                                  int height) {
  if (handle == kWindowRenderTarget) {
    window_width_ = width;
    window_height_ = height;
    return;
  }

  if (handle.id < 0 || handle.id >= static_cast<int>(targets_.size())) {
    return;
  }

  mjrf_resizeRenderTarget(targets_[handle.id].get(), width, height);

  mjrfRenderTargetConfig& config = target_configs_[handle.id];
  config.width = width;
  config.height = height;
  int bpp = -1;
  switch (config.color_format) {
    case mjPIXEL_FORMAT_R8:
        bpp = 1;
        break;
    case mjPIXEL_FORMAT_RGB8:
        bpp = 3;
        break;
    case mjPIXEL_FORMAT_RGBA8:
        bpp = 4;
        break;
    case mjPIXEL_FORMAT_R32F:
        bpp = 4;
        break;
    case mjPIXEL_FORMAT_DEPTH32F:
        bpp = 4;
        break;
    default:
      mju_error("Unsupported render target color format: %d",
                config.color_format);
  }
  target_pixels_[handle.id].resize(std::max(0, width * height * bpp));
}

std::span<const std::byte> Renderer::GetPixels(RenderTargetHandle handle) {
  if (handle.id < 0 || handle.id >= static_cast<int>(target_pixels_.size())) {
    return {};
  }
  return target_pixels_[handle.id];
}

Renderer::RenderTargetHandle Renderer::GetRenderTargetHandle(
    std::string_view name) const {
  auto it = render_target_lookup_.find(std::string(name));
  if (it == render_target_lookup_.end()) {
    return kInvalidRenderTarget;
  }
  return it->second;
}

mjrfTexture* Renderer::GetRenderTargetColorTexture(
    RenderTargetHandle handle) {

  if (handle.id < 0 ||
      handle.id >= static_cast<int>(targets_.size())) {
    return nullptr;
  }

  auto* target = RenderTarget::downcast(
      targets_[handle.id].get()
  );

  return target ? target->GetColorTexture() : nullptr;
}


void Renderer::Render(std::span<const View> views) {

    std::unordered_set<int> targets;

    std::vector<mjrfReadRequest> read_requests;

    std::vector<mjrfRenderRequest> render_requests;

    std::optional<mjrfReadRequest> async_request;

    render_requests.reserve(views.size());

    // ========================================================
    // Initialize asynchronous submission status
    // ========================================================

    for (const View& view : views) {

        if (view.asyncReadback.has_value()) {

            const auto& async = *view.asyncReadback;

            if (async.submitted != nullptr) {

                *async.submitted = 0;
            }
        }
    }

    // ========================================================
    // Build rendering requests
    // ========================================================

    for (const View& view : views) {

        mjrfRenderRequest request;

        RenderTargetHandle target =
            UpdateRenderRequest(request, view);

        if (target == kInvalidRenderTarget) {

            continue;
        }

        render_requests.push_back(request);

        // ====================================================
        // Asynchronous GPU readback
        // ====================================================

        if (view.asyncReadback.has_value()) {

            const auto& async = *view.asyncReadback;

            // Only one native readback request is supported.

            if (async_request.has_value()) {

                continue;
            }

            // Validate offscreen target and destination buffer.

            if (target.id < 0 ||
                request.target == nullptr ||
                async.output == nullptr ||
                async.numBytes == 0 ||
                async.completionCallback == nullptr ||
                async.numBytes >
                    static_cast<std::size_t>(
                        std::numeric_limits<mjtSize>::max()
                    )) {

                continue;
            }

            mjrfReadRequest read_request;

            mjrf_defaultReadRequest(&read_request);

            read_request.target = request.target;

            read_request.output = async.output;

            read_request.num_bytes =
                static_cast<mjtSize>(
                    async.numBytes
                );

            read_request.completion_callback =
                async.completionCallback;

            read_request.user_data =
                async.userData;

            read_request.submitted =
                async.submitted;

            // Do not invoke the legacy callback.

            read_request.read_completed = nullptr;

            async_request = read_request;

        } else if (view.readback) {

            // Existing synchronous readback path.

            targets.insert(target.id);
        }
    }

    // ========================================================
    // Build existing synchronous readback requests
    // ========================================================

    for (int target_id : targets) {

        if (target_id >= 0 &&
            target_id <
                static_cast<int>(target_pixels_.size())) {

            read_requests.emplace_back();

            UpdateReadRequest(
                read_requests.back(),
                RenderTargetHandle{target_id}
            );
        }
    }

    // ========================================================
    // Attach asynchronous readback request
    // ========================================================

    // Preserve existing synchronous readback priority.
    //
    // If a synchronous request already exists, the camera
    // submission remains zero and its reservation can be
    // cancelled safely by the caller.

    if (async_request.has_value() &&
        read_requests.empty()) {

        read_requests.push_back(*async_request);
    }

    // ========================================================
    // Submit unified rendering frame
    // ========================================================

    mjrfFrameHandle frame = mjrf_render(
        ctx_.get(),
        render_requests.data(),
        render_requests.size(),
        read_requests.data(),
        read_requests.size()
    );

    // Preserve the existing renderer synchronization.

    mjrf_waitForFrame(ctx_.get(), frame);

    // ========================================================
    // Existing GPU performance telemetry
    // ========================================================

    mjrfFrameStats stats;

    mjrf_defaultFrameStats(&stats);

    mjrf_getFrameStats(
        ctx_.get(),
        frame,
        &stats
    );

    gpu_frame_ms_ =
        stats.frame_rate > 0
            ? 1000.0 / stats.frame_rate
            : 0;
}

Renderer::RenderTargetHandle Renderer::UpdateRenderRequest(
    mjrfRenderRequest& request, const View& view) {
  mjrf_defaultRenderRequest(&request);
  mjrRect target_viewport = {0, 0, window_width_, window_height_};
  if (view.render_target.id >= 0 &&
      view.render_target.id < static_cast<int>(targets_.size())) {
    request.target = targets_[view.render_target.id].get();
    target_viewport.width = target_configs_[view.render_target.id].width;
    target_viewport.height = target_configs_[view.render_target.id].height;
  } else if (view.render_target == kWindowRenderTarget) {
    request.target = nullptr;
  } else {
    return kInvalidRenderTarget;
  }

  request.scene = GetScene(view.scene);
  if (request.scene == nullptr) {
    return kInvalidRenderTarget;
  }

  request.camera = view.camera;
  request.viewport.left =
      static_cast<int>(view.rel_viewport[0] * target_viewport.width);
  request.viewport.bottom =
      static_cast<int>(view.rel_viewport[1] * target_viewport.height);
  request.viewport.width =
      static_cast<int>(view.rel_viewport[2] * target_viewport.width);
  request.viewport.height =
      static_cast<int>(view.rel_viewport[3] * target_viewport.height);
  request.draw_mode = view.draw_mode;
  request.post_processing = view.post_processing;
  request.reflections = view.reflections;
  request.shadows = view.shadows;
  request.skybox = view.skybox;
  request.haze = view.haze;
  if (view.headlight.has_value()) {
    request.headlight = true;
    request.headlight_color[0] = view.headlight->color[0];
    request.headlight_color[1] = view.headlight->color[1];
    request.headlight_color[2] = view.headlight->color[2];
    request.headlight_intensity = view.headlight->intensity;
  } else {
    request.headlight = false;
  }

  return view.render_target;
}

void Renderer::UpdateReadRequest(mjrfReadRequest& request,
                                 RenderTargetHandle target) {
  mjrf_defaultReadRequest(&request);
  if (target.id < 0 || target.id >= static_cast<int>(targets_.size())) {
    return;
  }

  request.target = targets_[target.id].get();
  request.output = target_pixels_[target.id].data();
  request.num_bytes = target_pixels_[target.id].size();
}

}  // namespace mujoco
