import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from models.urbandiff_3d1d import UrbanDiff3D1D
from utils import (
    aggregate_parquets_by_service,
    build_blend_mask,
    close_generation_parquet_writers,
    init_generation_parquet_writers,
    write_generated_batch_to_parquet,
)


SUPPORTED_DIFFUSION_MODEL = "urbandiff_3d1d"


class Diffusion(nn.Module):
    """
    Diffusion wrapper for the UrbanDiff denoiser.

    See Paper Methodology: denoising architecture, and Appendix A:
    Background on Conditional Diffusion Models.
    """

    def __init__(
        self,
        model_name,
        timesteps,
        image_size,
        in_channels,
        sequence_length,
        residual_channels,
        residual_layers,
        dilation_cycle_length,
        device,
        condition_dropout=0.0,
        cond_dims=None,
        debug=False,
        debug_log_path=None,
        debug_max_steps=10,
        debug_log_values=True,
        prediction_type="epsilon",
        min_snr_gamma=0.0,
        cond_projection_variant="no_bottleneck",
        disable_side_conditioning=True,
    ):
        super().__init__()
        if model_name != SUPPORTED_DIFFUSION_MODEL:
            raise ValueError(f"Unsupported model_name: {model_name}. Use {SUPPORTED_DIFFUSION_MODEL!r}.")

        self.timesteps = int(timesteps)
        self.in_channels = int(in_channels)
        self.sequence_length = int(sequence_length)
        self.image_size = int(image_size)
        self.model_name = model_name
        self.prediction_type = str(prediction_type)
        if self.prediction_type not in {"epsilon", "v_prediction"}:
            raise ValueError(f"prediction_type must be 'epsilon' or 'v_prediction', got {prediction_type}")
        self.min_snr_gamma = float(min_snr_gamma)
        if self.min_snr_gamma < 0.0:
            raise ValueError(f"min_snr_gamma must be >= 0, got {min_snr_gamma}")

        # Paper Methodology uses a cosine variance schedule for all diffusion models.
        betas = self._cosine_variance_schedule(self.timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=-1)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        self.model = UrbanDiff3D1D(
            input_channels=self.in_channels,
            sequence_length=self.sequence_length,
            residual_layers=int(residual_layers),
            residual_channels=int(residual_channels),
            dilation_cycle_length=int(dilation_cycle_length),
            noise_schedule=np.linspace(1e-4, 0.05, self.timesteps).tolist(),
            block_type=model_name,
            device=device,
            condition_dropout=float(condition_dropout),
            cond_dims=cond_dims if cond_dims is not None else 1508,
            cond_projection_variant=cond_projection_variant,
            disable_side_conditioning=bool(disable_side_conditioning),
        )

    def _denoise(self, x_t, t, condition, side, condition_graph=None, dynamic_graph=None):
        return self.model(x=x_t, diffusion_step=t, condition=condition, side=side)

    def forward(self, x, noise, condition, side, condition_graph=None, dynamic_graph=None, return_target=False):
        t = torch.randint(0, self.timesteps, (x.shape[0],), device=x.device)
        x_t = self._forward_diffusion(x, t, noise)
        pred = self._denoise(x_t, t, condition=condition, side=side)
        if return_target:
            return pred, self.training_target(x, noise, t), t
        return pred

    @torch.no_grad()
    def evaluate(self, x, noise, t, condition, side, condition_graph=None, dynamic_graph=None, return_target=False):
        x_t = self._forward_diffusion(x, t, noise)
        pred = self._denoise(x_t, t, condition=condition, side=side)
        if return_target:
            return pred, self.training_target(x, noise, t), t
        return pred

    def _cosine_variance_schedule(self, timesteps, epsilon=0.008):
        steps = torch.linspace(0, timesteps, steps=timesteps + 1, dtype=torch.float32)
        f_t = torch.cos(((steps / timesteps + epsilon) / (1.0 + epsilon)) * math.pi * 0.5) ** 2
        betas = torch.clip(1.0 - f_t[1:] / f_t[:timesteps], 0.0, 0.999)
        return betas

    def _forward_diffusion(self, x_0, t, noise):
        """Apply the forward noising equation from Appendix A."""
        if x_0.shape != noise.shape:
            raise ValueError(f"x_0 shape {tuple(x_0.shape)} must match noise shape {tuple(noise.shape)}")
        buf_shape = (x_0.shape[0], 1, 1, 1, 1)
        return (
            self.sqrt_alphas_cumprod.gather(-1, t).reshape(buf_shape) * x_0
            + self.sqrt_one_minus_alphas_cumprod.gather(-1, t).reshape(buf_shape) * noise
        )

    def _alpha_cumprod_for(self, t, reference):
        buf_shape = (reference.shape[0],) + (1,) * (reference.ndim - 1)
        return self.alphas_cumprod.gather(-1, t).reshape(buf_shape)

    def training_target(self, x_0, noise, t):
        """Return epsilon or v target; v-prediction is the selected variant in Appendix C."""
        if self.prediction_type == "epsilon":
            return noise
        alpha_cumprod = self._alpha_cumprod_for(t, x_0)
        return torch.sqrt(alpha_cumprod) * noise - torch.sqrt(1.0 - alpha_cumprod) * x_0

    def _prediction_to_epsilon_from_alpha_cumprod(self, x_t, alpha_cumprod, pred):
        """Convert the denoiser output to epsilon for reverse diffusion; see Appendix A."""
        if self.prediction_type == "epsilon":
            return pred
        return torch.sqrt(1.0 - alpha_cumprod) * x_t + torch.sqrt(alpha_cumprod) * pred

    def _prediction_to_x0_from_alpha_cumprod(self, x_t, alpha_cumprod, pred):
        """Recover x0 estimates used for clipped sampling (standard DDPM posterior with x0 clipping)."""
        if self.prediction_type == "epsilon":
            return torch.sqrt(1.0 / alpha_cumprod) * x_t - torch.sqrt((1.0 - alpha_cumprod) / alpha_cumprod) * pred
        return torch.sqrt(alpha_cumprod) * x_t - torch.sqrt(1.0 - alpha_cumprod) * pred

    def _prediction_to_epsilon(self, x_t, t, pred):
        return self._prediction_to_epsilon_from_alpha_cumprod(x_t, self._alpha_cumprod_for(t, x_t), pred)

    def _prediction_to_x0(self, x_t, t, pred):
        return self._prediction_to_x0_from_alpha_cumprod(x_t, self._alpha_cumprod_for(t, x_t), pred)

    def _loss_weights(self, t, reference):
        """Min-SNR weighting variant from Appendix C; disabled when gamma is zero."""
        if self.min_snr_gamma <= 0.0:
            return None
        alpha_cumprod = self._alpha_cumprod_for(t, reference)
        snr = alpha_cumprod / torch.clamp(1.0 - alpha_cumprod, min=1e-8)
        clipped_snr = torch.minimum(snr, torch.full_like(snr, self.min_snr_gamma))
        if self.prediction_type == "epsilon":
            return clipped_snr / torch.clamp(snr, min=1e-8)
        return clipped_snr / (snr + 1.0)

    def prediction_loss(self, pred, target, t):
        loss = (pred - target) ** 2
        weights = self._loss_weights(t, pred)
        if weights is not None:
            loss = loss * weights
        return loss.mean()

    def denoising_loss(self, x, noise, condition, side, condition_graph=None, dynamic_graph=None):
        pred, target, t = self(x, noise, condition=condition, side=side, return_target=True)
        return self.prediction_loss(pred, target, t)

    @torch.no_grad()
    def _reverse_diffusion(self, x_t, t, noise, condition, side):
        pred = self._prediction_to_epsilon(x_t, t, self._denoise(x_t, t, condition=condition, side=side))

        buf_shape = (x_t.shape[0], 1, 1, 1, 1)
        alpha_t = self.alphas.gather(-1, t).reshape(buf_shape)
        alpha_t_cumprod = self.alphas_cumprod.gather(-1, t).reshape(buf_shape)
        beta_t = self.betas.gather(-1, t).reshape(buf_shape)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod.gather(-1, t).reshape(buf_shape)

        mean = (1.0 / torch.sqrt(alpha_t)) * (x_t - ((1.0 - alpha_t) / sqrt_one_minus_alpha_cumprod_t) * pred)
        if t.min() > 0:
            alpha_t_cumprod_prev = self.alphas_cumprod.gather(-1, t - 1).reshape(buf_shape)
            std = torch.sqrt(beta_t * (1.0 - alpha_t_cumprod_prev) / (1.0 - alpha_t_cumprod))
        else:
            std = 0.0
        return mean + std * noise

    @torch.no_grad()
    def _reverse_diffusion_with_clip(self, x_t, t, noise, condition, side):
        pred = self._denoise(x_t, t, condition=condition, side=side)
        return self._reverse_diffusion_with_clip_from_pred(x_t, t, noise, pred)

    @torch.no_grad()
    def _reverse_diffusion_with_clip_from_pred(self, x_t, t, noise, pred):
        buf_shape = (x_t.shape[0], 1, 1, 1, 1)
        alpha_t = self.alphas.gather(-1, t).reshape(buf_shape)
        alpha_t_cumprod = self.alphas_cumprod.gather(-1, t).reshape(buf_shape)
        beta_t = self.betas.gather(-1, t).reshape(buf_shape)

        x_0_pred = self._prediction_to_x0(x_t, t, pred)
        x_0_pred.clamp_(-1.0, 1.0)

        if t.min() > 0:
            alpha_t_cumprod_prev = self.alphas_cumprod.gather(-1, t - 1).reshape(buf_shape)
            mean = (
                torch.sqrt(alpha_t_cumprod_prev) * beta_t * x_0_pred
                + torch.sqrt(alpha_t) * (1.0 - alpha_t_cumprod_prev) * x_t
            ) / (1.0 - alpha_t_cumprod)
            std = torch.sqrt(beta_t * (1.0 - alpha_t_cumprod_prev) / (1.0 - alpha_t_cumprod))
        else:
            mean = x_0_pred
            std = 0.0
        return mean + std * noise

    def _build_fast_sampling_schedule(self, device):
        indices = torch.tensor([0, 1, 2, 7, 15, 33, 49], dtype=torch.long, device=device)
        if int(self.timesteps) <= int(indices[-1]):
            raise ValueError(
                f"hardcoded fast sampling indices require at least {int(indices[-1]) + 1} timesteps, got {self.timesteps}"
            )

        alpha_cumprod = self.alphas_cumprod.to(device)[indices]
        alphas = torch.empty_like(alpha_cumprod)
        alphas[0] = alpha_cumprod[0]
        alphas[1:] = alpha_cumprod[1:] / alpha_cumprod[:-1]
        betas = 1.0 - alphas
        return {"model_timesteps": indices, "alphas": alphas, "betas": betas, "alphas_cumprod": alpha_cumprod}

    @torch.no_grad()
    def _reverse_diffusion_with_clip_schedule(self, x_t, schedule_index, model_t, noise, schedule, condition, side):
        pred = self._denoise(x_t, model_t, condition=condition, side=side)

        buf_shape = (x_t.shape[0], 1, 1, 1, 1)
        alpha_t = schedule["alphas"][schedule_index].reshape(1, 1, 1, 1, 1).expand(buf_shape)
        alpha_t_cumprod = schedule["alphas_cumprod"][schedule_index].reshape(1, 1, 1, 1, 1).expand(buf_shape)
        beta_t = schedule["betas"][schedule_index].reshape(1, 1, 1, 1, 1).expand(buf_shape)

        x_0_pred = self._prediction_to_x0_from_alpha_cumprod(x_t, alpha_t_cumprod, pred)
        x_0_pred.clamp_(-1.0, 1.0)

        if schedule_index > 0:
            alpha_t_cumprod_prev = schedule["alphas_cumprod"][schedule_index - 1].reshape(1, 1, 1, 1, 1).expand(buf_shape)
            mean = (
                torch.sqrt(alpha_t_cumprod_prev) * beta_t * x_0_pred
                + torch.sqrt(alpha_t) * (1.0 - alpha_t_cumprod_prev) * x_t
            ) / (1.0 - alpha_t_cumprod)
            std = torch.sqrt(beta_t * (1.0 - alpha_t_cumprod_prev) / (1.0 - alpha_t_cumprod))
        else:
            mean = x_0_pred
            std = 0.0
        return mean + std * noise

    @torch.no_grad()
    def sample_batch(self, x_like, *, condition=None, side=None, condition_graph=None, dynamic_graph=None, fast_sampling=False):
        """Sample one generated patch by reversing the diffusion process from Gaussian noise."""
        x_t = torch.randn_like(x_like, device=x_like.device)
        if fast_sampling:
            schedule = self._build_fast_sampling_schedule(x_like.device)
            for schedule_index in range(len(schedule["betas"]) - 1, -1, -1):
                noise = torch.randn_like(x_t)
                model_t = schedule["model_timesteps"][schedule_index].expand(x_like.shape[0])
                x_t = self._reverse_diffusion_with_clip_schedule(
                    x_t, schedule_index, model_t, noise, schedule, condition=condition, side=side
                )
            return x_t

        for t_step in range(self.timesteps - 1, -1, -1):
            noise = torch.randn_like(x_t)
            t_tensor = torch.full((x_like.shape[0],), t_step, dtype=torch.long, device=x_like.device)
            x_t = self._reverse_diffusion_with_clip(x_t, t_tensor, noise, condition=condition, side=side)
        return x_t

    @torch.no_grad()
    def generate(
        self,
        model_name,
        dataloader,
        seed,
        cpu=False,
        run_name="run",
        output_dir="results",
        patch_size=None,
        stride=None,
        use_side_conditioning=False,
        n_date_shifts=4,
        fast_sampling=False,
    ):
        """Generate patch samples and write the city-wide parquet format used by the paper metrics."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        device = torch.device("cpu") if cpu else next(self.parameters()).device
        sample_metadata = dataloader.dataset[0]["metadata"]
        service_names = sample_metadata["services"]
        city_label = sample_metadata.get("city", "unknown")
        output_city_label = city_label
        stride = sample_metadata.get("stride", stride)
        if patch_size is None:
            raise ValueError("patch_size must be provided to generate blending weights.")
        if stride is None:
            raise ValueError("stride must be provided to generate blending weights.")
        # See Appendix B: Patch Blending Details.
        base_mask = build_blend_mask(int(patch_size), int(stride))

        full_output_dir, writers = init_generation_parquet_writers(output_dir, run_name, service_names, city_label, seed)

        for batch in tqdm(dataloader, desc="Sampling"):
            metadata = batch["metadata"]
            x = batch["x"].to(device).permute(0, 2, 1, 3, 4)
            context = batch.get("context", batch.get("insee", None))
            condition = context.to(device) if context is not None else None
            dates = metadata["date"]
            n_date_shifts = int(n_date_shifts)
            if n_date_shifts <= 0:
                raise ValueError(f"n_date_shifts must be >= 1, got {n_date_shifts}")

            batch_cities = metadata["city"]
            if city_label != "mixed":
                unique_cities = set(batch_cities)
                if len(unique_cities) > 1 or (len(unique_cities) == 1 and next(iter(unique_cities)) != city_label):
                    city_label = "mixed"

            for shift in tuple(i * 364 for i in range(n_date_shifts)):
                # Date shifts give multiple generated realizations for the same spatial context.
                shifted_dates = [(pd.Timestamp(d) + pd.Timedelta(days=shift)).strftime("%Y%m%d") for d in dates]
                side = None
                if use_side_conditioning:
                    side = {"date": [1 if pd.Timestamp(d).dayofweek >= 5 else 0 for d in shifted_dates]}
                x_t = self.sample_batch(x, condition=condition, side=side, fast_sampling=fast_sampling)
                write_generated_batch_to_parquet(x_t, metadata, service_names, shifted_dates, writers, base_mask, patch_size)
                del x_t

            del x, condition

        out_files = close_generation_parquet_writers(writers)
        agg_paths = aggregate_parquets_by_service(full_output_dir, output_city_label, seed)
        if agg_paths:
            print(f"Aggregated parquet files: {len(agg_paths)}")
            out_files = agg_paths
        return out_files
