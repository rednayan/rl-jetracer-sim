from collections.abc import Callable
from typing import Optional

import gymnasium 
import gym

from gymnasium.envs.registration import register, register_envs

from rl_zoo3.wrappers import MaskVelocityWrapper

import shimmy
from shimmy.openai_gym_compatibility import GymV21CompatibilityV0

try:
    import pybullet_envs_gymnasium
except ImportError:
    pass

try:
    import ale_py

    # no-op
    gym.register_envs(ale_py)
except ImportError:
    pass

try:
    import highway_env
except ImportError:
    pass
else:
    # hotfix for highway_env
    import numpy as np

    np.float = np.float32  # type: ignore[attr-defined]

try:
    import custom_envs
except ImportError:
    pass

try:
    import gym_donkeycar
except ImportError:
    pass

try:
    import panda_gym
except ImportError:
    pass

try:
    import rocket_lander_gym
except ImportError:
    pass

try:
    import minigrid
except ImportError:
    pass


# Register no vel envs
def create_no_vel_env(env_id: str) -> Callable[[str | None], gym.Env]:
    def make_env(render_mode: str | None = None) -> gym.Env:
        env = gym.make(env_id, render_mode=render_mode)
        env = MaskVelocityWrapper(env)
        return env

    return make_env


for env_id in MaskVelocityWrapper.velocity_indices.keys():
    name, version = env_id.split("-v")
    register(
        id=f"{name}NoVel-v{version}",
        entry_point=create_no_vel_env(env_id),  # type: ignore[arg-type]
    )

for env_id in gym.envs.registry.keys():
    if 'donkey' in env_id and env_id not in gymnasium.envs.registry:
        gymnasium.register(
            id=env_id,
            entry_point=lambda **kwargs: GymV21CompatibilityV0(env_id=env_id, **kwargs),
        )
print(f"Registered {len([e for e in gymnasium.envs.registry if 'donkey' in e])} donkey envs in Gymnasium.")
