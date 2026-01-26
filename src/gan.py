import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import trange
import wandb
import numpy as np
import matplotlib.pyplot as plt

from src.metric import cal_2_wasserstein_dist, cal_energy_distance

class GANGenerator(nn.Module):
    def __init__(self, z_dim: int = 2, hidden_dim: int = 256, output_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class GANDiscriminator(nn.Module):
    def __init__(self, input_dim: int = 2, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GANPipeline:
    def __init__(self, generator: nn.Module, device: str = "cpu", z_dim: int = 2):
        self.generator = generator
        self.device = device
        self.z_dim = z_dim

    @torch.no_grad()
    def sample(self, sample_size: int = 5000) -> torch.Tensor:
        self.generator.eval()
        z = torch.randn(sample_size, self.z_dim, device=self.device)
        return self.generator(z)


class GANTrainer:
    def __init__(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        lr: float = 1e-4,
        z_dim: int = 2,
        device: str = "cpu",
    ):
        self.G = generator.to(device)
        self.D = discriminator.to(device)
        self.opt_G = Adam(self.G.parameters(), lr=lr, betas=(0.5, 0.999))
        self.opt_D = Adam(self.D.parameters(), lr=lr, betas=(0.5, 0.999))
        self.criterion = nn.BCEWithLogitsLoss()
        self.device = device
        self.z_dim = z_dim
        self.target_data_cpu = None 

    def fit(self, dataloader: DataLoader, epochs: int, log_every: int, target_data=None) -> None:
        self.G.train()
        self.D.train()
        self.target_data_cpu = target_data

        if wandb.run is None:
            wandb.init(project="ML_HW4_GAN", name="GAN_Training")

        step = 0
        pbar = trange(epochs, desc="GAN Training")
        
        os.makedirs(Path("results", "frames_gan"), exist_ok=True)
        
        for epoch in pbar:
            total_d_loss = 0
            total_g_loss = 0
            
            for real_batch in dataloader:
                real_data = real_batch[0].to(self.device)
                batch_size = real_data.size(0)

                # ========================
                # 1. Train Discriminator
                # ========================
                self.opt_D.zero_grad()
                real_labels = torch.ones(batch_size, 1, device=self.device) 
                real_logits = self.D(real_data)
                d_loss_real = self.criterion(real_logits, real_labels)

                z = torch.randn(batch_size, self.z_dim, device=self.device)
                fake_data = self.G(z)
                fake_labels = torch.zeros(batch_size, 1, device=self.device)
                fake_logits = self.D(fake_data.detach()) 
                d_loss_fake = self.criterion(fake_logits, fake_labels)

                d_loss = d_loss_real + d_loss_fake
                d_loss.backward()
                self.opt_D.step()

                # ========================
                # 2. Train Generator
                # ========================
                self.opt_G.zero_grad()
                output = self.D(fake_data) 
                g_loss = self.criterion(output, real_labels)
                g_loss.backward()
                self.opt_G.step()

                total_d_loss += d_loss.item()
                total_g_loss += g_loss.item()
                step += 1
                
                wandb.log({"train/d_loss": d_loss.item(), "train/g_loss": g_loss.item()}, step=step)

            # ========================
            # Logging & Visualization
            # ========================
            if (epoch + 1) % log_every == 0 or epoch == 0:
                pipeline = GANPipeline(self.G, self.device, self.z_dim)
                fake_samples = pipeline.sample(sample_size=2000).cpu().numpy()
                
                metrics = {}
                if self.target_data_cpu is not None:
                     real_samples = self.target_data_cpu
                     if len(real_samples) > 2000:
                         idx = np.random.choice(len(real_samples), 2000, replace=False)
                         real_samples = real_samples[idx]

                     wd = cal_2_wasserstein_dist(fake_samples, real_samples)
                     ed = cal_energy_distance(fake_samples, real_samples)
                     metrics = {
                        "metric/wasserstein_dist": wd,
                        "metric/energy_dist": ed,
                        "epoch": epoch + 1
                     }
                plt.figure(figsize=(6, 6), dpi=100)
                plt.scatter(fake_samples[:, 0], fake_samples[:, 1], s=5, alpha=0.6, marker='.')
                plt.xlim(-4.5, 4.5)
                plt.ylim(-4.5, 4.5)
                plt.title(f"GAN Epoch {epoch+1}")
                plt.grid(alpha=0.3)
                
                frame_path = Path("results", "frames_gan", f"epoch_{epoch+1:05d}.png")
                plt.savefig(frame_path)
                plt.close()

                wandb_log_dict = metrics.copy()
                wandb_log_dict["generated_samples"] = wandb.Image(str(frame_path))
                wandb.log(wandb_log_dict)
                
                pbar.set_postfix({"D Loss": total_d_loss, "G Loss": total_g_loss, "WD": metrics.get("metric/wasserstein_dist", 0)})

                os.makedirs("checkpoints", exist_ok=True)
                torch.save(
                    {
                        "generator": self.G.state_dict(),
                        "discriminator": self.D.state_dict(),
                    },
                    Path("checkpoints", "gan.pth")
                )