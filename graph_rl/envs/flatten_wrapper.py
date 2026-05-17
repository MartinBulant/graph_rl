from gymnasium import Wrapper

from graph_rl.spaces import space_from_gym_space


class FlattenWrapper(Wrapper):
    """Flattens observation and action space."""

    def __init__(self, env):
        super().__init__(env)
        self._action_space = space_from_gym_space(env.action_space)
        self._observation_space = space_from_gym_space(env.observation_space)

        self.action_space = self._action_space.get_flat_space().get_gym_space()
        self.observation_space = (
            self._observation_space.get_flat_space().get_gym_space()
        )

    def step(self, action):
        orig_action = self._action_space.unflatten_value(action)
        orig_obs, reward, terminated, truncated, info = self.env.step(orig_action)
        obs = self._observation_space.flatten_value(orig_obs)
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        orig_obs, info = self.env.reset(**kwargs)
        obs = self._observation_space.flatten_value(orig_obs)
        return obs, info
