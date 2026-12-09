#include "studio/ux/plugin.h"
#include "controllers/PurePursuit.h"
#include <algorithm>
#include <cmath>
#include <memory>

#include <mujoco/mujoco.h>
#include <cstdio>

namespace {

struct F1RacingPlugin {
    int chassisId = -1;
    bool modelReady = false;
    int chassisDofAdr = -1;
    int steeringFL = -1;
    int steeringFR = -1;
    int motorRL = -1;
    int motorRR = -1;
    std::unique_ptr<PurePursuit> controller;

    void OnModelLoaded(const mjModel* model) {
        chassisId = mj_name2id(
            model, mjOBJ_BODY, "chassis"
        );

        modelReady = false;
        controller.reset();

        chassisDofAdr = -1;
        steeringFL = -1;
        steeringFR = -1;

        if (chassisId < 0) return;

        const int jointAdr = model->body_jntadr[chassisId];

        if (model->body_jntnum[chassisId] < 1 ||
            model->jnt_type[jointAdr] != mjJNT_FREE) return;

        chassisDofAdr = model->jnt_dofadr[jointAdr];

        steeringFL = mj_name2id(
            model, mjOBJ_ACTUATOR, "steering_FL"
        );
        steeringFR = mj_name2id(
            model, mjOBJ_ACTUATOR, "steering_FR"
        );

        motorRL = mj_name2id(
            model, mjOBJ_ACTUATOR, "rear_drive_RL"
        );
        motorRR = mj_name2id(
            model, mjOBJ_ACTUATOR, "rear_drive_RR"
        );

        if (steeringFL < 0 || steeringFR < 0 ||
            motorRL < 0 || motorRR < 0) return;

        controller = std::make_unique<PurePursuit>(
            "/Users/ahmad/projects/F1-MuJoCo/tracks/custom_waypoints.csv"
        );

        modelReady = true;

        if (modelReady) {
            std::printf(
                "[F1 Racing] Vehicle detected. "
                "Studio integration initialized.\n"
            );
        } else {
            std::printf(
                "[F1 Racing] No F1 chassis found. "
                "Controller disabled.\n"
            );
        }
    }

    void PreStep(const mjModel* model, mjData* data) {
        if (!modelReady) return;

        if (!controller) return;

        VehicleState state;

        const mjtNum* pos = data->xpos + 3 * chassisId;
        const mjtNum* rotation = data->xmat + 9 * chassisId;
        const mjtNum* velocity = data->qvel + chassisDofAdr;

        state.x = pos[0];
        state.y = pos[1];
        state.heading = std::atan2(rotation[3], rotation[0]);
        state.speed = std::hypot(velocity[0], velocity[1]);

        const double steering = controller->computeSteering(state);

        data->ctrl[steeringFL] = steering;
        data->ctrl[steeringFR] = steering;

        const double targetSpeed =
            controller->computeTargetSpeed(state, 3.0);

        const double speedError = targetSpeed - state.speed;
        const double rearTorque =
            std::clamp(150.0 * speedError, -100.0, 250.0);

        data->ctrl[motorRL] = rearTorque;
        data->ctrl[motorRR] = rearTorque;
    }

    void PostStep(const mjModel* model, mjData* data) {
        if (!modelReady) return;

        // Next: connect existing LapTracker and telemetry.
    }
};

}  // namespace

mjPLUGIN_LIB_INIT(f1_racing) {
    static F1RacingPlugin controller;

    mujoco::studio::ModelPlugin plugin;
    plugin.name = "F1 Racing";
    plugin.data = &controller;

    plugin.post_model_loaded =
        [](mujoco::studio::ModelPlugin* self,
           const mjModel* model,
           const char* model_path) {
            auto* controller =
                static_cast<F1RacingPlugin*>(self->data);
            controller->OnModelLoaded(model);
        };

    plugin.pre_step =
        [](mujoco::studio::ModelPlugin* self,
           const mjModel* model,
           mjData* data) {
            auto* controller =
                static_cast<F1RacingPlugin*>(self->data);
            controller->PreStep(model, data);
        };

    plugin.post_step =
        [](mujoco::studio::ModelPlugin* self,
           const mjModel* model,
           mjData* data) {
            auto* controller =
                static_cast<F1RacingPlugin*>(self->data);
            controller->PostStep(model, data);
        };

    mujoco::studio::RegisterPlugin(plugin);
}
