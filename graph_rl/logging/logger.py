import wandb
import logging
import numpy as np
from wandb.sdk.wandb_run import Run

LOG = logging.getLogger(__name__)


class Logger:
    def __init__(
        self,
        entity: str,
        project_name: str,
        run_name: str,
    ):

        wandb.init(
            entity=entity,
            project=project_name,
            name=run_name,
        )
        LOG.info(f"{self.__class__.__name__} was initialized.")

    @property
    def wandb_run(self) -> Run:
        return wandb.run

    def add_scalar(self, key, value, step=None):
        assert isinstance(key, str), f"{type(key)}"
        assert isinstance(value, (int, float)), f"{type(value)}"
        assert step is None or isinstance(step, int), f"{type(step)}"
        self.wandb_run.log(data={key: value}, step=step)

    def add_video(
        self,
        imgs: np.ndarray,
        step: int | None = None,
        format: str = "mp4",
        fps: int = 30,
    ):
        assert isinstance(imgs, np.ndarray)
        assert step is None or isinstance(step, int)
        self.wandb_run.log(
            {"video": wandb.Video(imgs, fps=fps, format=format)}, step=step
        )

    def finish(self, exit_code: int = None):
        wandb.finish(exit_code=exit_code)
