import os
import threading
from datetime import datetime
from typing import Optional

import torch


class DebugFileLogger:
    """Lightweight text logger for tensor shapes/statistics during model forward."""

    def __init__(
        self,
        enabled: bool = False,
        log_path: Optional[str] = None,
        max_steps: int = 10,
        include_values: bool = True,
        sample_size: int = 4,
    ):
        self.enabled = bool(enabled)
        self.log_path = log_path
        self.max_steps = int(max_steps)
        self.include_values = bool(include_values)
        self.sample_size = int(sample_size)
        self._lock = threading.Lock()

        if not self.enabled:
            return

        if not self.log_path:
            raise ValueError("debug is enabled but no debug log path was provided")

        log_dir = os.path.dirname(self.log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        self._write_line("=" * 96)
        self._write_line(f"Debug session started at {datetime.now().isoformat()}")
        self._write_line(f"max_steps={self.max_steps} include_values={self.include_values} sample_size={self.sample_size}")
        self._write_line("=" * 96)

    def should_log(self, step: int) -> bool:
        return self.enabled and (step < self.max_steps)

    def log_message(self, step: int, message: str) -> None:
        if not self.should_log(step):
            return
        self._write_line(f"[step {step:06d}] {message}")

    def log_tensor(self, step: int, name: str, tensor: Optional[torch.Tensor]) -> None:
        if not self.should_log(step):
            return

        if tensor is None:
            self._write_line(f"[step {step:06d}] {name}: None")
            return

        if not isinstance(tensor, torch.Tensor):
            self._write_line(f"[step {step:06d}] {name}: non-tensor type={type(tensor)}")
            return

        shape = tuple(tensor.shape)
        dtype = str(tensor.dtype)
        device = str(tensor.device)
        numel = int(tensor.numel())
        line = f"[step {step:06d}] {name}: shape={shape} dtype={dtype} device={device} numel={numel}"

        if self.include_values and numel > 0:
            with torch.no_grad():
                t = tensor.detach()
                if t.dtype == torch.bool:
                    t = t.to(dtype=torch.float32)
                elif not torch.is_floating_point(t):
                    t = t.to(dtype=torch.float32)

                t = t.flatten()
                min_v = float(t.min().item())
                max_v = float(t.max().item())
                mean_v = float(t.mean().item())
                sample = t[: self.sample_size].tolist()

            line += (
                f" min={min_v:.6f} max={max_v:.6f} mean={mean_v:.6f}"
                f" sample={sample}"
            )

        self._write_line(line)

    def _write_line(self, text: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(text + "\n")

    def __getstate__(self):
        """Support for pickling by excluding the threading lock."""
        state = self.__dict__.copy()
        # Replace the lock with None to allow pickling
        state['_lock'] = None
        return state

    def __setstate__(self, state):
        """Support for unpickling by recreating the threading lock."""
        self.__dict__.update(state)
        # Recreate the lock after unpickling
        self._lock = threading.Lock()
