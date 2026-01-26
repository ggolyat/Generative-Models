import os
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm, trange
import wandb
import numpy as np

# 引入 metrics
from src.metric import cal_2_wasserstein_dist, cal_energy_distance
import matplotlib.pyplot as plt

class SinusoidalPositionEmbeddings(nn.Module):
    """
    實作 Sinusoidal Positional Embeddings (Transformer Paper Sec 3.5)
    用於將時間 t 轉換為向量
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class Denoiser(nn.Module):
    def __init__(self, hidden_dim: int = 128, input_dim: int = 2):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        self.net = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)
        
        x_emb = self.input_proj(x)
        
        h = torch.cat([x_emb, t_emb], dim=1) 
        
        return self.net(h)


class DDPMScheduler:
    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: str = "cuda",
    ):
        self.T = num_timesteps
        self.device = device

        self.betas = torch.linspace(beta_start, beta_end, num_timesteps).to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def forward(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        s_alpha = self.sqrt_alphas_cumprod[t].reshape(-1, 1)
        s_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1)
        
        return s_alpha * x0 + s_one_minus_alpha * noise

    def reverse(self, sample: torch.Tensor, t: int, eps: torch.Tensor) -> torch.Tensor:
        beta_t = self.betas[t]
        alpha_t = self.alphas[t]
        alpha_bar_t = self.alphas_cumprod[t]
        
        coef_eps = beta_t / torch.sqrt(1 - alpha_bar_t)
        pred_mean = (1 / torch.sqrt(alpha_t)) * (sample - coef_eps * eps)
        
        if t == 0:
            return pred_mean
        else:
            posterior_variance = beta_t * (1. - self.alphas_cumprod[t-1]) / (1. - alpha_bar_t)
            noise = torch.randn_like(sample)
            sigma_t = torch.sqrt(beta_t) 
            return pred_mean + sigma_t * noise


class DDIMScheduler(DDPMScheduler):
    def __init__(
        self,
        *args,
        eta: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.eta = eta

    def reverse(
        self,
        sample: torch.Tensor,
        t: int,
        t_prev: int,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        alpha_prod_t = self.alphas_cumprod[t]
        alpha_prod_t_prev = self.alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0).to(self.device)
        
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        
        pred_original_sample = (sample - torch.sqrt(beta_prod_t) * eps) / torch.sqrt(alpha_prod_t)
        
        variance = (self.eta ** 2) * beta_prod_t_prev / beta_prod_t * (1 - alpha_prod_t / alpha_prod_t_prev)
        sigma_t = torch.sqrt(variance)
        
        pred_sample_direction = torch.sqrt(beta_prod_t_prev - variance) * eps

        noise = torch.randn_like(sample) if self.eta > 0 else torch.tensor(0.0).to(self.device)
        prev_sample = torch.sqrt(alpha_prod_t_prev) * pred_original_sample + pred_sample_direction + sigma_t * noise
        
        return prev_sample


class DDPMPipeline:
    def __init__(
        self,
        model: nn.Module,
        scheduler: DDPMScheduler,
        device: str = "cuda",
    ):
        self.model = model
        self.scheduler = scheduler
        self.device = device

    @torch.no_grad()
    def sample(self, sample_size: int = 5000) -> torch.Tensor:
        self.model.eval()
        x = torch.randn(sample_size, 2).to(self.device)
        
        for t in trange(self.scheduler.T - 1, -1, -1, desc="DDPM Sampling"):
            t_tensor = torch.full((sample_size,), t, device=self.device, dtype=torch.long)
            
            eps = self.model(x, t_tensor)
            
            x = self.scheduler.reverse(sample=x, t=t, eps=eps)
            
        return x


class DDIMPipeline:
    def __init__(self, model: nn.Module, scheduler: DDIMScheduler, num_inference_step: int = 50, device="cuda"):
        self.model = model
        self.scheduler = scheduler
        self.num_inference_steps = num_inference_step
        self.device = device

    @torch.no_grad()
    def sample(self, sample_size: int = 5000) -> torch.Tensor:
        self.model.eval()
        x = torch.randn(sample_size, 2).to(self.device)
        
        step_ratio = self.scheduler.T // self.num_inference_steps
        timesteps = (np.arange(0, self.num_inference_steps) * step_ratio).round()[::-1].copy().astype(int)
        
        for i, t in enumerate(tqdm(timesteps, desc="DDIM Sampling")):
            prev_t = timesteps[i+1] if i < len(timesteps) - 1 else -1
            
            t_tensor = torch.full((sample_size,), t, device=self.device, dtype=torch.long)
            
            eps = self.model(x, t_tensor)
            
            x = self.scheduler.reverse(sample=x, t=t, t_prev=prev_t, eps=eps)
            
        return x


class DiffusionTrainer:
    def __init__(
        self,
        model: nn.Module,
        pipe: DDPMPipeline,
        scheduler: DDPMScheduler,
        lr: float = 1e-3,
        device: str = "cuda",
    ):
        self.model = model
        self.pipe = pipe
        self.scheduler = scheduler
        self.optimizer = Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.device = device
        
        try:
            self.target_data = np.load(Path("data", "checkerboard.npy")).astype(np.float32)
        except:
            print("Warning: Could not load target data for metrics in Trainer init")
            self.target_data = None

    def fit(self, dataloader: DataLoader, epochs: int = 5000, log_every: int = 100):
        self.model.train()
        
        global_step = 0
        pbar = trange(epochs, desc="Diffusion Training")
        
        os.makedirs(Path("results", "frames"), exist_ok=True)
        
        for epoch in pbar:
            total_loss = 0
            
            for x0, in dataloader:
                x0 = x0.to(self.device)
                batch_size = x0.shape[0]
                
                t = torch.randint(0, self.scheduler.T, (batch_size,), device=self.device).long()
                
                noise = torch.randn_like(x0)
                
                x_t = self.scheduler.forward(x0, t, noise)
                
                noise_pred = self.model(x_t, t)
                
                loss = self.criterion(noise_pred, noise)
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                global_step += 1
                
                wandb.log({"train/loss": loss.item()}, step=global_step)
            
            avg_loss = total_loss / len(dataloader)
            pbar.set_postfix({"Loss": avg_loss})
            
            # ========================
            # Evaluation & Logging
            # ========================
            if (epoch + 1) % log_every == 0:
                samples = self.pipe.sample(sample_size=2000).cpu().numpy()
                self.model.train() 
                
                metrics = {}
                if self.target_data is not None:
                    idx = np.random.choice(len(self.target_data), 2000, replace=False)
                    real_samples = self.target_data[idx]
                    
                    wd = cal_2_wasserstein_dist(samples, real_samples)
                    ed = cal_energy_distance(samples, real_samples)
                    metrics = {
                        "metric/wasserstein_dist": wd,
                        "metric/energy_dist": ed,
                        "epoch": epoch + 1
                    }
                
                plt.figure(figsize=(6, 6), dpi=100)
                plt.scatter(samples[:, 0], samples[:, 1], s=5, alpha=0.6, marker='.')
                plt.xlim(-4.5, 4.5)
                plt.ylim(-4.5, 4.5)
                plt.title(f"Epoch {epoch+1}")
                plt.grid(alpha=0.3)
                
                frame_path = Path("results", "frames", f"epoch_{epoch+1:05d}.png")
                plt.savefig(frame_path)
                plt.close()
                
                wandb_log_dict = metrics.copy()
                wandb_log_dict["generated_samples"] = wandb.Image(str(frame_path))
                wandb.log(wandb_log_dict)

                os.makedirs("checkpoints", exist_ok=True)
                torch.save(self.model.state_dict(), Path("checkpoints", "diffusion.pth"))