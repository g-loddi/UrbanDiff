import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


_TS_COL_PATTERN = re.compile(r"t(\d+)$")


def _ts_columns(df: pd.DataFrame) -> List[str]:
    cols = [c for c in df.columns if isinstance(c, str) and _TS_COL_PATTERN.match(c)]
    cols.sort(key=lambda c: int(_TS_COL_PATTERN.match(c).group(1)))
    if not cols:
        raise ValueError("No timestep columns found (expected columns like 't00').")
    return cols


def _prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.map(str).str.strip()
    rename_map = {}
    if "position_0" in df.columns and "row" not in df.columns:
        rename_map["position_0"] = "row"
    if "position_1" in df.columns and "col" not in df.columns:
        rename_map["position_1"] = "col"
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def _sample_rows(df: pd.DataFrame, n: Optional[int], rng: np.random.Generator) -> pd.DataFrame:
    """
    Sample up to n rows from df.

    If n is None, return all rows (no sampling).
    """
    if n is None:
        return df.reset_index(drop=True)
    n = int(n)
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    if len(df) <= n:
        return df.reset_index(drop=True)
    idx = rng.choice(len(df), size=n, replace=False)
    return df.iloc[idx].reset_index(drop=True)


class _SeriesForecastDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)[:, :, None]  # (N, in_len, 1)
        self.y = torch.tensor(y, dtype=torch.float32)  # (N, out_len)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


class _Seq2SeqGRU(nn.Module):
    def __init__(
        self,
        *,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 1,
        out_len: int = 16,
    ):
        super().__init__()
        self.encoder = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.decoder = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.proj = nn.Linear(hidden_size, 1)
        self.out_len = int(out_len)

    def forward(
        self,
        x: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> torch.Tensor:
        """
        x: (B, in_len, 1)
        y: (B, out_len) ground truth future (optional, used for teacher forcing in training)
        returns: (B, out_len)
        """
        _, h = self.encoder(x)  # h: (num_layers, B, hidden)
        dec_h = h

        # first decoder input: last observed value
        dec_in = x[:, -1:, :]  # (B, 1, 1)

        preds: List[torch.Tensor] = []
        use_teacher = y is not None and float(teacher_forcing_ratio) > 0.0 and self.training

        for t in range(self.out_len):
            dec_out, dec_h = self.decoder(dec_in, dec_h)  # dec_out: (B, 1, hidden)
            pred_t = self.proj(dec_out[:, -1, :])  # (B, 1)
            preds.append(pred_t.squeeze(-1))  # (B,)

            if use_teacher and torch.rand((), device=x.device) < float(teacher_forcing_ratio):
                dec_in = y[:, t : t + 1].unsqueeze(-1)  # (B, 1, 1)
            else:
                dec_in = pred_t.unsqueeze(1)  # (B, 1, 1)

        return torch.stack(preds, dim=1)  # (B, out_len)


@dataclass(frozen=True)
class TSTRConfig:
    in_len: int = 48
    out_len: int = 16
    hidden_size: int = 64
    num_layers: int = 1
    teacher_forcing_ratio: float = 0.5  # used during training
    lr: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 10
    patience: int = 2
    min_delta: float = 0.0
    train_samples: Optional[int] = 20000
    test_samples: Optional[int] = 20000
    val_fraction: float = 0.1


@torch.no_grad()
def _eval_mse(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    mse_sum = 0.0
    n = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        pred = model(xb, None, teacher_forcing_ratio=0.0)
        loss = torch.mean((pred - yb) ** 2)
        bs = int(xb.shape[0])
        mse_sum += float(loss.detach().cpu().item()) * bs
        n += bs
    return float(mse_sum / n) if n > 0 else float("nan")


def _train_with_early_stopping(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    *,
    lr: float,
    max_epochs: int,
    patience: int,
    min_delta: float,
    progress: bool,
) -> Tuple[nn.Module, Dict[str, float]]:
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    bad_epochs = 0

    iterator = range(max_epochs)
    if progress:
        iterator = tqdm(iterator, desc="TSTR seq2seq epochs", leave=False)

    for epoch in iterator:
        model.train()
        batch_iter = train_loader
        if progress:
            batch_iter = tqdm(
                train_loader,
                desc=f"TSTR batches {epoch+1}/{max_epochs}",
                leave=False,
            )
        for xb, yb in batch_iter:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb, yb, teacher_forcing_ratio=float(getattr(model, "_teacher_forcing_ratio", 0.0)))
            loss = torch.mean((pred - yb) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()

        val_mse = _eval_mse(model, val_loader, device)
        improved = bool(np.isfinite(val_mse) and (best_val - val_mse) > min_delta)
        if improved:
            best_val = float(val_mse)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = int(epoch)
            bad_epochs = 0
        else:
            bad_epochs += 1

        print(
            f"[TSTR] epoch={epoch + 1}/{max_epochs} "
            f"val_mse={float(val_mse):.8g} "
            f"best_val_mse={float(best_val):.8g} "
            f"best_epoch={best_epoch + 1 if best_epoch >= 0 else 'none'} "
            f"bad_epochs={bad_epochs}/{patience} "
            f"improved={int(improved)}",
            flush=True,
        )

        if not improved and bad_epochs >= patience:
            print(
                f"[TSTR] early_stopping epoch={epoch + 1}/{max_epochs} "
                f"best_epoch={best_epoch + 1 if best_epoch >= 0 else 'none'} "
                f"best_val_mse={float(best_val):.8g}",
                flush=True,
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, {"best_val_mse": float(best_val), "best_epoch": float(best_epoch)}


def seq2seq_forecast_from_dataframes(
    df_train_source: pd.DataFrame,
    df_test_source: pd.DataFrame,
    *,
    service: str,
    config: TSTRConfig,
    random_state: int = 52,
    device: Optional[torch.device] = None,
    progress: bool = False,
    train_label: str = "train",
    test_label: str = "test",
) -> Dict[str, float]:
    """
    Train a GRU seq2seq encoder-decoder on one source and evaluate on another source.
    One model is trained per service.
    """
    df_train_source = _prepare_dataframe(df_train_source)
    df_test_source = _prepare_dataframe(df_test_source)
    ts_cols = _ts_columns(df_test_source)

    print(f"Len training dataset for seq2seq ({train_label}):", len(df_train_source))
    print(f"Len test dataset for seq2seq ({test_label}):", len(df_test_source))

    needed = config.in_len + config.out_len
    if len(ts_cols) < needed:
        raise ValueError(f"Not enough timesteps: need {needed}, found {len(ts_cols)}")

    df_train_s = df_train_source[df_train_source["service"] == service]
    df_test_s = df_test_source[df_test_source["service"] == service]
    if df_train_s.empty or df_test_s.empty:
        raise ValueError(
            f"Empty data for service={service} "
            f"({train_label}={len(df_train_s)}, {test_label}={len(df_test_s)})"
        )

    rng = np.random.default_rng(int(random_state))
    torch.manual_seed(int(random_state))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(random_state))
    df_train_s = _sample_rows(df_train_s, config.train_samples, rng)
    df_test_s = _sample_rows(df_test_s, config.test_samples, rng)

    arr_train = df_train_s[ts_cols[:needed]].to_numpy()
    arr_test = df_test_s[ts_cols[:needed]].to_numpy()

    x_train_source = arr_train[:, : config.in_len].astype(np.float32, copy=False)
    y_train_source = arr_train[:, config.in_len : needed].astype(np.float32, copy=False)
    x_test = arr_test[:, : config.in_len].astype(np.float32, copy=False)
    y_test = arr_test[:, config.in_len : needed].astype(np.float32, copy=False)

    # Split training source into train/val for early stopping.
    n_total = x_train_source.shape[0]
    n_val = max(1, int(round(config.val_fraction * n_total)))
    n_train = max(1, n_total - n_val)
    perm = rng.permutation(n_total)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]

    ds_train = _SeriesForecastDataset(x_train_source[train_idx], y_train_source[train_idx])
    ds_val = _SeriesForecastDataset(x_train_source[val_idx], y_train_source[val_idx])
    ds_test = _SeriesForecastDataset(x_test, y_test)

    train_loader = DataLoader(ds_train, batch_size=config.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(ds_val, batch_size=config.batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(ds_test, batch_size=config.batch_size, shuffle=False, drop_last=False)

    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"[TSTR] Using device: {device}")

    model: nn.Module = _Seq2SeqGRU(
        input_size=1,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        out_len=config.out_len,
    )
    model._teacher_forcing_ratio = float(config.teacher_forcing_ratio)  # type: ignore[attr-defined]

    model, train_meta = _train_with_early_stopping(
        model,
        train_loader,
        val_loader,
        device,
        lr=config.lr,
        max_epochs=config.max_epochs,
        patience=config.patience,
        min_delta=config.min_delta,
        progress=progress,
    )

    test_mse = _eval_mse(model, test_loader, device)
    test_rmse = float(np.sqrt(test_mse)) if np.isfinite(test_mse) else float("nan")

    return {
        "test_mse": float(test_mse),
        "test_rmse": float(test_rmse),
        "n_train": float(len(ds_train)),
        "n_val": float(len(ds_val)),
        "n_test": float(len(ds_test)),
        **train_meta,
    }


def tstr_seq2seq_from_dataframes(
    df_generated: pd.DataFrame,
    df_real: pd.DataFrame,
    *,
    service: str,
    config: TSTRConfig,
    random_state: int = 52,
    device: Optional[torch.device] = None,
    progress: bool = False,
) -> Dict[str, float]:
    """
    Train a GRU seq2seq encoder-decoder on synthetic series and evaluate on real series (TSTR).
    One model is trained per service.
    """
    return seq2seq_forecast_from_dataframes(
        df_train_source=df_generated,
        df_test_source=df_real,
        service=service,
        config=config,
        random_state=random_state,
        device=device,
        progress=progress,
        train_label="generated",
        test_label="real",
    )

def tstr_seq2seq_from_files(
    real_parquet: str,
    generated_parquets: Sequence[str],
    *,
    city: str,
    service: str,
    config: TSTRConfig,
    random_state: int = 52,
    device: Optional[torch.device] = None,
    progress: bool = False,
) -> Dict[str, float]:
    if not os.path.exists(real_parquet):
        raise FileNotFoundError(f"Real data parquet not found: {real_parquet}")
    df_real = pd.read_parquet(real_parquet)
    if "city" not in df_real.columns:
        raise ValueError("Expected 'city' column in real parquet.")
    df_real = df_real[df_real["city"] == city]

    gen_dfs = []
    for path in generated_parquets:
        if not os.path.exists(path):
            continue
        gen_dfs.append(pd.read_parquet(path))
    if not gen_dfs:
        raise FileNotFoundError("No generated parquet files were found for TSTR computation.")
    df_gen = pd.concat(gen_dfs, ignore_index=True)
    if "city" not in df_gen.columns:
        raise ValueError("Expected 'city' column in generated parquet(s).")
    df_gen = df_gen[df_gen["city"] == city]

    return tstr_seq2seq_from_dataframes(
        df_gen,
        df_real,
        service=service,
        config=config,
        random_state=random_state,
        device=device,
        progress=progress,
    )


__all__ = [
    "TSTRConfig",
    "seq2seq_forecast_from_dataframes",
    "tstr_seq2seq_from_files",
    "tstr_seq2seq_from_dataframes",
]
