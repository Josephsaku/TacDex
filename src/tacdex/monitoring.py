"""Optional TensorBoard scalars, flushed during training and at epoch boundaries."""
from pathlib import Path


class TrainingMonitor:
    def __init__(self, out, config):
        self.every = int(config.get("log_every_steps", 10))
        if self.every < 1:
            raise ValueError("log_every_steps must be positive")
        self.steps = {}
        self.writers = {}
        if config.get("tensorboard", False):
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as error:
                raise RuntimeError("TensorBoard requested; install tacdex13[monitor] in this Python environment") from error
            for split in ("align_train", "align_val"):
                self.writers[split] = SummaryWriter(str(Path(out) / "tensorboard" / split), flush_secs=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for writer in self.writers.values():
            writer.close()

    def _scalars(self, writer, prefix, values, step):
        for key, value in values.items():
            tag = f"{prefix}/{key}"
            if isinstance(value, dict):
                self._scalars(writer, tag, value, step)
            else:
                if hasattr(value, "detach"):
                    value = value.detach().item()
                writer.add_scalar(tag, float(value), step)

    def batch(self, split, metrics):
        step = self.steps.get(split, 0) + 1
        self.steps[split] = step
        if split in self.writers and (step == 1 or step % self.every == 0):
            self._scalars(self.writers[split], "batch", metrics, step)

    def epoch(self, split, metrics, epoch):
        if split in self.writers:
            writer = self.writers[split]
            self._scalars(writer, "epoch", metrics, epoch)
            writer.flush()
