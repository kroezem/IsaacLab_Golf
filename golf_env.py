from __future__ import annotations
import torch
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.assets import RigidObject
from isaaclab.sim.spawners.from_files import spawn_from_usd, UsdFileCfg
import isaaclab.sim as sim_utils
import matplotlib.cm as cm
import matplotlib.colors as mcolors

import omni.physx as _physx
import omni.kit.actions.core

action_registry = omni.kit.actions.core.get_action_registry()

from .config import *


class GolfEnv(DirectRLEnv):
    cfg: GolfEnvCfg

    def __init__(self, cfg: GolfEnvCfg, **kw):
        super().__init__(cfg, **kw)
        self._setup_complete = False
        self._tee_pos = torch.zeros(3, device=self.device)
        self._hole_pos = torch.zeros(3, device=self.device)
        self._closest_dist = torch.full((self.num_envs,), float('inf'), device=self.device)
        self._closest_vel = torch.full((self.num_envs,), float('inf'), device=self.device)
        self._ball_sunk = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)

        self._cmap = cm.get_cmap("plasma")

    def _setup_scene(self):
        spawn_from_usd(
            "/World/Flag",
            UsdFileCfg(
                usd_path="source/isaaclab_tasks/isaaclab_tasks/direct/golf_v1/flag.usd"
            ),
            translation=self.cfg.hole_pos,
            orientation=(0.7071, 0.0, 0.0, -0.7071)
        )
        self.ball = RigidObject(self.cfg.ball)
        self.scene.rigid_objects["ball"] = self.ball
        self.scene.clone_environments(copy_from_source=False)
        action_registry.get_action("omni.kit.viewport.menubar.lighting", "set_lighting_mode_camera").execute()

    def _reset_idx(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        if not self._setup_complete:
            physx = _physx.acquire_physx_scene_query_interface()

            origin = [self.cfg.hole_pos[0] - self.cfg.distance, 0, 50.0]
            hit = physx.raycast_closest(origin, [0.0, 0.0, -1.0], 100.0)

            if hit["hit"]:
                self._tee_pos[:] = torch.tensor(hit["position"], device=self.device)
                self._tee_pos[2] += 0.04
                print(f"Shared tee position set to: {self._tee_pos}")
            else:
                assert "Ground not found"

            self._setup_complete = True

        self._hole_pos = torch.tensor(self.cfg.hole_pos, device=self.device, dtype=torch.float32)

        self._closest_dist[env_ids] = float("inf")
        self._closest_vel[env_ids] = float("inf")
        self._ball_sunk[env_ids] = False

        num_resets = len(env_ids)
        positions = self._tee_pos.expand(num_resets, 3)
        orientations = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=self.device).expand(num_resets, 4)
        root_state = torch.cat([positions, orientations, torch.zeros(num_resets, 6, device=self.device)], dim=1)
        self.ball.write_root_state_to_sim(root_state, env_ids)

        super()._reset_idx(env_ids)

    def step(self, actions: torch.Tensor):
        """
        One full “swing”: apply the XY-velocity in `actions`, roll the physics
        for 500 sub-steps, then return reward/obs/done buffers.
        """
        # ------------------------------------------------------------------ apply
        v = torch.zeros(self.num_envs, 6, device=self.device)
        v[:, :3] = actions.to(self.device)  # XY impulse only
        self.ball.write_root_velocity_to_sim(v)

        # ---------------------------------------------------------------- physics
        for step_idx in range(500):
            self.scene.write_data_to_sim()
            self.sim.step()
            self.scene.update(self.physics_dt)

            # planar distance & speed
            xy_ball = self.ball.data.root_pos_w[:, :2]
            xy_hole = self._hole_pos[:2]
            dist = torch.linalg.norm(xy_ball - xy_hole, dim=1)
            speed = torch.norm(self.ball.data.root_lin_vel_w, dim=1)

            # update closest-ever metrics **only for unsunk envs**
            unsunk = ~self._ball_sunk
            closer = (dist < self._closest_dist) & unsunk
            self._closest_dist[closer] = dist[closer]
            self._closest_vel[closer] = speed[closer]

            # check sink (close *and* slow)
            sunk_now = (dist < self.cfg.hole_radius) & (speed < self.cfg.max_sink_vel)
            self._ball_sunk |= sunk_now

            sunk_idx = sunk_now.nonzero(as_tuple=False).squeeze(-1)
            if len(sunk_idx) > 0:
                pose = self.ball.data.root_state_w[sunk_idx, :7].clone()
                pose[:, :3] = torch.tensor([-20.0, 0.0, -1.0], device=self.device)
                self.ball.write_root_pose_to_sim(pose, sunk_idx)
                self.ball.write_root_velocity_to_sim(torch.zeros(len(sunk_idx), 6,
                                                                 device=self.device), sunk_idx)

            if self.cfg.demo:
                total = self.num_envs - 1
                if step_idx % 5 == 0:
                    for i in range(self.num_envs):
                        t = i / total

                        rgba = self._cmap(t)
                        r, g, b, _ = rgba

                        marker = sim_utils.SphereCfg(
                            radius=0.021335,
                            visual_material=sim_utils.PreviewSurfaceCfg(
                                diffuse_color=(r, g, b)
                            ),
                        )
                        marker.func(
                            f"/World/marker_{i}_{step_idx}",
                            marker,
                            translation=self.ball.data.root_pos_w[i, :3],
                        )

        if self.cfg.demo:
            input()

        self.rew_buf = self._get_rewards()

        self.reset_buf[:] = 1
        self.episode_length_buf[:] = 0

        # returning dummy obs
        self.obs_buf = {
            "policy": torch.zeros(self.num_envs, self.cfg.observation_space,
                                  device=self.device)
        }

        return self.obs_buf, self.rew_buf, self.reset_buf, self.reset_buf, self.extras

    def _get_rewards(self):
        eps = 1e-6

        # ------------------------------------------------ current planar dist & speed
        xy_ball = self.ball.data.root_pos_w[:, :2]
        xy_hole = self._hole_pos[:2]
        final_dist = torch.linalg.norm(xy_ball - xy_hole, dim=1)  # (N,)
        speed_now = torch.norm(self.ball.data.root_lin_vel_w, dim=1)  # (N,)

        # Distance shaping: 1000 when dist ≤ hole_radius, then falls off as 1/r.
        reward = 1000.0 * torch.clamp(self.cfg.hole_radius / (final_dist + eps), max=1.0)

        if self._ball_sunk.any():
            v_entry = self._closest_vel[self._ball_sunk].clamp_min(0.5)
            reward[self._ball_sunk] = 1000.0 / (v_entry / self.cfg.max_sink_vel)

        return reward

    def _pre_physics_step(self, actions):
        pass

    def _apply_action(self):
        pass

    def _get_observations(self):
        pass

    def _get_dones(self):
        pass
