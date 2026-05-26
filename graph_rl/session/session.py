import os
import time
import json
import torch
import logging
import gymnasium as gym
import numpy as np

from datetime import datetime
from graph_rl.envs.goal_env import GoalEnv
from tianshou.data.utils.converter import to_numpy
from torch.utils.tensorboard import SummaryWriter


from graph_rl.graphs.hits_graph import HiTSGraph
from graph_rl.graphs.hac_graph import HACGraph

from graph_rl.data import EnvInfo, SessInfo
from graph_rl.logging import CSVLogger, read_csv_log
from graph_rl.logging.logger import Logger


LOG = logging.getLogger(__name__)


class Session:
    def __init__(self, graph: HiTSGraph | HACGraph, env: gym.Env):
        self.graph: HiTSGraph | HACGraph = graph
        self.env: gym.Env = env
        self._goal_based_env: bool = False

        # detect whether environment is goal-based
        if isinstance(env, GoalEnv):
            self._goal_based_env = True

        LOG.info(f"{self.__class__.__name__} was initialized.")

    def _process_env_observation(self, obs):
        # convert lists and tuples into numpy arrays
        return to_numpy(obs)

    def step_env_and_graph(
        self,
        env_info,
        sess_info,
        total_step_multiplier=1.0,
    ):
        # get atomic action from forward pass through graph
        action = self.graph.get_atomic_action(
            env_info.new_obs, sess_info, testing=sess_info.testing
        )

        # step environment
        new_raw_obs, env_rew, terminated, truncated, info = self.env.step(action)
        env_done = terminated | truncated
        new_env_obs = self._process_env_observation(new_raw_obs)
        new_env_info = EnvInfo(
            new_obs=new_env_obs, reward=env_rew, done=env_done, info=info
        )

        sess_info.total_step += 1 * total_step_multiplier
        sess_info.ep_step += 1

        # register experience in two backward passes through graph
        graph_done = self.graph.register_experience(new_env_info, sess_info)

        return new_env_info, graph_done

    def run(
        self,
        n_steps=None,
        n_episodes=None,
        max_runtime=None,
        learn=True,
        test=False,
        test_frequency=10,
        test_episodes=1,
        verbose=1,
        tensorboard_logdir=None,
        csv_logdir=None,
        run_name=None,
        append_run_name_to_log_paths=True,
        torch_num_threads=None,
        cb_after_train_episode=None,
        total_step_init=0,
        append_to_logfiles=False,
        success_reward=None,
        train=True,
    ):
        """Run reinforcement learning session with policy induced by graph in env.
        Args:
            n_steps (int or None): Number of training timesteps to take. Can be None if
                n_episodes is not None. In this case the argument is ignored.
                One of the arguments n_steps and n_episodes has to be an int
                and one None.
            n_episodes (int or None): Number of training episodes to run. Can be None if
                n_steps is not None. In this case the argument is ignored.
                One of the arguments n_steps and n_episodes has to be an int
                and one None.
            success_reward (float or None): If this reward is encountered
                during an episode, it is counted as a successful episode."""

        assert {type(n_steps), type(n_episodes)} == {int, type(None)}, (
            "Please provide either a number of time steps to take or \
                a number of episodes to run (in n_steps or n_episodes)."
        )

        if torch_num_threads is not None:
            torch.set_num_threads(torch_num_threads)
            LOG.info(f"Using {torch_num_threads} threads in pytorch.")

        if verbose >= 1:
            LOG.info("-------------------------")
            LOG.info("Running session with")
            LOG.info(f"Env class: {type(self.env).__name__}")
            LOG.info(f"Graph class: {type(self.graph).__name__}")
            if n_steps is not None:
                LOG.info(f"Number of timesteps: {n_steps}")
            if n_episodes is not None:
                LOG.info(f"Number of episodes: {n_episodes}")
            LOG.info(f"Learn: {learn}")
            LOG.info("-------------------------")

        if run_name is None:
            current_time = datetime.now()
            run_name = current_time.strftime("%Y_%m_%d_%H_%M")

        if tensorboard_logdir is not None:
            if append_run_name_to_log_paths:
                tb_logdir = os.path.join(tensorboard_logdir, run_name, "tensorboard")
            else:
                tb_logdir = tensorboard_logdir
            writer = SummaryWriter(tb_logdir)
            self.graph.set_tensorboard_writer(writer)
        else:
            writer = None

        logger = Logger("excavator-project", "HITS", run_name)
        self.graph.set_wandb_writer(logger)

        if csv_logdir is not None:
            if append_run_name_to_log_paths:
                csv_logdir_run = os.path.join(csv_logdir, run_name, "log")
            else:
                csv_logdir_run = csv_logdir
            os.makedirs(csv_logdir_run, exist_ok=True)
            self.graph.create_logfiles(csv_logdir_run, append=append_to_logfiles)
            fieldnames_train = ["return", "length", "time"]
            fieldnames_test = ["return", "length", "step", "time"]
            if success_reward is not None:
                fieldnames_train.append("success")
                fieldnames_test.append("success")
                fieldnames_test.append("return_success")

            logger_train = CSVLogger(
                os.path.join(csv_logdir_run, "session_train.csv"),
                fieldnames_train,
                append=append_to_logfiles,
            )
            logger_test = CSVLogger(
                os.path.join(csv_logdir_run, "session_test.csv"),
                fieldnames_test,
                append=append_to_logfiles,
            )
        else:
            logger_train = None
            logger_test = None

        ep_return = 0.0
        episode = 0
        success = False

        obs, _ = self.env.reset()

        env_info = EnvInfo(
            new_obs=self._process_env_observation(obs), info=None, done=True
        )
        sess_info = SessInfo(
            ep_step=0, total_step=total_step_init, learn=learn, testing=False
        )
        self.graph.reset()

        t_start = time.process_time()
        graph_done = False
        while (
            (n_steps is None or sess_info.total_step < n_steps)
            and (n_episodes is None or episode < n_episodes)
            and (max_runtime is None or time.process_time() - t_start < max_runtime)
        ):
            if verbose >= 1 and (env_info.done or graph_done):
                LOG.info(f"Episode {episode}:")

            if verbose >= 2:
                LOG.info(f"Step {sess_info.total_step}:")

            if train:
                env_info, graph_done = self.step_env_and_graph(env_info, sess_info)
                if success_reward is not None and env_info.reward == success_reward:
                    success = True
                    LOG.info("Successful episode!")
                ep_return += env_info.reward
            else:
                env_info = EnvInfo()
                graph_done = False

            # end of a training episode
            if not train or env_info.done or graph_done:
                if verbose >= 1:
                    LOG.info(
                        f"Return: {ep_return}, env_done: {env_info.done}, graph_done: {graph_done}"
                    )

                logger.add_scalar(
                    "env/return/train", ep_return, int(sess_info.total_step)
                )
                logger.add_scalar(
                    "env/ep_length/train", sess_info.ep_step, int(sess_info.total_step)
                )
                logger.add_scalar(
                    "env/success/train", int(success), int(sess_info.total_step)
                )

                if writer is not None:
                    writer.add_scalar(
                        "env/return/train", ep_return, int(sess_info.total_step)
                    )
                    writer.add_scalar(
                        "env/ep_length/train",
                        sess_info.ep_step,
                        int(sess_info.total_step),
                    )
                    if success_reward is not None:
                        writer.add_scalar(
                            "env/success/train", int(success), int(sess_info.total_step)
                        )
                if logger_train is not None:
                    row_dict = {
                        "return": ep_return,
                        "length": sess_info.ep_step,
                        "time": logger_train.time_passed(),
                    }
                    if success_reward is not None:
                        row_dict["success"] = int(success)
                    logger_train.log(row_dict)

                if cb_after_train_episode is not None:
                    cb_after_train_episode(self.graph, sess_info, ep_return, graph_done)

                # learn
                if sess_info.learn:
                    self.graph.learn(sess_info)

                episode += 1
                success = False
                ep_return = 0

                # testing
                if test and episode % test_frequency == 0:
                    if verbose >= 1:
                        LOG.info(f"Testing, episode: {episode}")
                    cumulative_env_return_test = 0
                    # return of successful episodes
                    cumulative_env_return_test_success = 0
                    cumulative_env_length_test = 0
                    cumulative_success_test = 0
                    sess_info_test = SessInfo(
                        ep_step=0,
                        total_step=sess_info.total_step,
                        learn=False,
                        testing=True,
                    )
                    for _ in range(test_episodes):
                        obs, _ = self.env.reset(options={"test": True})
                        env_info = EnvInfo(
                            new_obs=self._process_env_observation(obs),
                            done=False,
                        )
                        self.graph.reset()
                        env_return_test = 0
                        success_test = False
                        sess_info_test.ep_step = 0
                        frames = []
                        while True:
                            env_info, graph_done = self.step_env_and_graph(
                                env_info,
                                sess_info_test,
                                1.0 / test_episodes,
                            )

                            frames.append(self.env.render())

                            if (
                                success_reward is not None
                                and env_info.reward == success_reward
                            ):
                                success_test = True
                            env_return_test += env_info.reward

                            if env_info.done or graph_done:
                                if verbose >= 1:
                                    LOG.info(f"Return: {env_return_test}")
                                    LOG.info(f"env_done: {env_info.done}")
                                    LOG.info(f"graph_done: {graph_done}")
                                cumulative_env_return_test += env_return_test
                                cumulative_env_length_test += sess_info_test.ep_step
                                if success_test:
                                    cumulative_env_return_test_success += (
                                        env_return_test
                                    )
                                cumulative_success_test += float(success_test)
                                break

                    avg_return_test = cumulative_env_return_test / test_episodes
                    avg_length_test = cumulative_env_length_test / test_episodes
                    avg_success_test = cumulative_success_test / test_episodes
                    if cumulative_success_test > 0.0:
                        avg_return_test_success = (
                            cumulative_env_return_test_success / cumulative_success_test
                        )
                    else:
                        avg_return_test_success = np.nan

                    logger.add_video(np.stack(frames), step=int(sess_info.total_step))

                    logger.add_scalar(
                        "env/return/test", avg_return_test, int(sess_info.total_step)
                    )
                    logger.add_scalar(
                        "env/ep_length/test", avg_length_test, int(sess_info.total_step)
                    )
                    logger.add_scalar(
                        "env/success/test",
                        avg_success_test,
                        int(sess_info.total_step),
                    )

                    if writer is not None:
                        # fractional steps for testing to keep logging consistent
                        writer.add_scalar(
                            "env/return/test",
                            avg_return_test,
                            int(sess_info.total_step),
                        )
                        writer.add_scalar(
                            "env/ep_length/test",
                            avg_length_test,
                            int(sess_info.total_step),
                        )
                        if success_reward is not None:
                            writer.add_scalar(
                                "env/success/test",
                                avg_success_test,
                                int(sess_info.total_step),
                            )
                    if logger_test is not None:
                        row_dict = {
                            "return": avg_return_test,
                            "length": avg_length_test,
                            "step": int(sess_info.total_step),
                            "time": logger_test.time_passed(),
                        }
                        if success_reward is not None:
                            row_dict["success"] = avg_success_test
                            row_dict["return_success"] = avg_return_test_success
                        logger_test.log(row_dict)

                # reset env_info and graph for next training episode
                obs, _ = self.env.reset()
                env_info = EnvInfo(
                    new_obs=self._process_env_observation(obs), done=True
                )
                sess_info.ep_step = 0
                self.graph.reset()

        logger.finish()

        t_elapsed = time.process_time() - t_start

        session_props = {}
        for arg_name in self.run.__code__.co_varnames[: self.run.__code__.co_argcount]:
            if arg_name != "self" and type(locals()[arg_name]) in [
                str,
                bool,
                int,
                float,
            ]:
                session_props[arg_name] = locals()[arg_name]
        session_props["t_elapsed"] = t_elapsed
        session_props["timed_out"] = (
            max_runtime is not None and t_elapsed >= max_runtime
        )
        session_props["total_step"] = sess_info.total_step
        # log session properties (all arguments to run, elapsed time)
        if csv_logdir is not None:
            session_file = open(os.path.join(csv_logdir_run, "session.json"), "w")
            json.dump(session_props, session_file, indent=4)

        return session_props

    @classmethod
    def read_logfiles(cls, log_path):
        data = {
            "train": read_csv_log(os.path.join(log_path, "session_train.csv")),
            "test": read_csv_log(os.path.join(log_path, "session_test.csv")),
        }
        # reconstruct step at end of training episode from episode length
        current_step = 0
        steps = []
        for l in data["train"]["length"]:
            current_step += l
            steps.append(current_step)
        data["train"]["step"] = steps
        return data
