import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialCfg
from isaaclab.terrains import HfRandomUniformTerrainCfg, TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from typing import Tuple

TERRAIN_CFG = TerrainImporterCfg(
    prim_path="/World/ground",
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
        size=(30, 20),
        horizontal_scale=0.5,
        vertical_scale=0.0005,
        num_rows=1,
        num_cols=1,
        sub_terrains={"green": HfRandomUniformTerrainCfg(
            horizontal_scale=0.5,
            vertical_scale=0.0005,
            noise_range=(0.0, 0.5),
            noise_step=0.2,
            downsampled_scale=2.0,
        )},
        use_cache=False,
    ),
    visual_material=sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.05, 0.5, 0.05)
    ),
    physics_material=RigidBodyMaterialCfg(
        static_friction=1.0,
        dynamic_friction=1.0,
        restitution=0.0
    )
)

BALL_CFG = RigidObjectCfg(
    prim_path="/World/envs/env_.*/Ball",

    spawn=sim_utils.SphereCfg(
        radius=0.021335,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            linear_damping=0.5,  # Simulates rolling friction/drag
            angular_damping=0.5  # Simulates rotational friction
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.04593),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 1.0)),
        physics_material=RigidBodyMaterialCfg(
            static_friction=0.7,
            dynamic_friction=0.65,
            restitution=0.0,
        )
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
)


@configclass
class GolfSceneCfg(InteractiveSceneCfg):
    terrain: TerrainImporterCfg = TERRAIN_CFG


@configclass
class GolfEnvCfg(DirectRLEnvCfg):
    scene: InteractiveSceneCfg = GolfSceneCfg(num_envs=1000, env_spacing=0)
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(dt=1 / 100)
    viewer: ViewerCfg = ViewerCfg(eye=(20, 0, 5), lookat=(0.0, 0.0, 0.0))

    ball: RigidObjectCfg = BALL_CFG

    decimation: int = 2
    episode_length_s: float = 10.0
    action_space: int = 3
    observation_space: int = 1
    action_scale: float = 5.0

    # GA Search and Reproducibility Parameters
    demo: bool = False
    seed: int | None = None
    distance: float = 15.0
    hole_pos: Tuple[float, float, float] = (10.0, 0.0, 0.0)
    hole_radius: float = 0.054
    # hole_radius: float = 0.1
    max_sink_vel: float = 10
