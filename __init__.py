import gymnasium as gym

from . import agents


gym.register(
    id="Isaac-Golf-Direct-v1",
    entry_point=f"{__name__}.golf_env:GolfEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.golf_env:GolfEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)