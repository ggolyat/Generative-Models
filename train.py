from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset
import wandb

from src.gan import GANGenerator, GANDiscriminator, GANPipeline, GANTrainer
from src.diffusion import DDPMScheduler, DDPMPipeline, Denoiser, DiffusionTrainer
from src.utils import set_random_seed, get_device


def parse_arguments() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument(
        "-m",
        "--method",
        type=str,
        default="ddpm",
        choices=["ddpm", "gan"],
    )
    return parser.parse_args()


if __name__ == "__main__":
    set_random_seed()
    args = parse_arguments()
    config = OmegaConf.load(Path("configs", f"{args.method}.yaml"))
    
    # 初始化 WandB
    wandb.init(project="ML_HW4_2025", name=f"{args.method}_run", config=OmegaConf.to_container(config))

    target_dist = np.load(Path("data", "checkerboard.npy")).astype(np.float32)
    dataset = TensorDataset(torch.from_numpy(target_dist))
    dataloader = DataLoader(dataset, **config.dataloader)
    device = get_device()
    print(f"Training {args.method} on {device}")

    if args.method == "ddpm":
        # 1. 初始化模型 (Denoiser)
        model = Denoiser(hidden_dim=config.model.hidden_dim).to(device)
        
        # 2. 初始化 Scheduler
        scheduler = DDPMScheduler(
            num_timesteps=config.scheduler.num_timesteps,
            beta_start=config.scheduler.beta_start,
            beta_end=config.scheduler.beta_end,
            device=device
        )
        
        # 3. 初始化 Pipeline (用於採樣)
        pipe = DDPMPipeline(model, scheduler, device=device)
        
        # 4. 初始化 Trainer
        trainer = DiffusionTrainer(
            model=model,
            pipe=pipe,
            scheduler=scheduler, # 傳入 scheduler 方便 trainer 呼叫 forward 加噪
            lr=config.trainer.lr,
            device=device
        )
        
        trainer.fit(dataloader, epochs=config.trainer.epochs, log_every=config.trainer.log_every)

    elif args.method == "gan":
        # 修正：根據 YAML 結構讀取 hidden_dim
        generator = GANGenerator(hidden_dim=config.generator.hidden_dim).to(device)
        discriminator = GANDiscriminator(hidden_dim=config.discriminator.hidden_dim).to(device)
        
        trainer = GANTrainer(
            generator=generator,
            discriminator=discriminator,
            lr=config.trainer.lr,
            device=device
        )
        
        # 傳入 target_dist 用於計算 metrics
        trainer.fit(dataloader, epochs=config.trainer.epochs, log_every=config.trainer.log_every, target_data=target_dist)
        
    else:
        raise ValueError(f"Unknown method: {args.method}")

    wandb.finish()