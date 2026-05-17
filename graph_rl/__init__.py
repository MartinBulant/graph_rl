from gymnasium import register

from .session.session import Session

# register test envs with gym
register(id="Obstacle-v1", entry_point="graph_rl.envs:ObstacleEnv")
