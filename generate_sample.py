import os
from argparse import ArgumentParser, Namespace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.diffusion import DDPMScheduler, DDIMScheduler, DDPMPipeline, Denoiser, DDIMPipeline
from src.gan import GANGenerator, GANPipeline
from src.metric import cal_2_wasserstein_dist, cal_energy_distance
from src.utils import set_random_seed, get_device


def parse_arguments() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument(
        "-m",
        "--method",
        type=str,
        default="ddpm",
        choices=["ddpm", "ddim", "gan"],
    )
    parser.add_argument("--eta", type=float, default=0.0, help="DDIM eta parameter")
    parser.add_argument("--steps", type=int, default=50, help="DDIM inference steps")
    return parser.parse_args()


if __name__ == "__main__":
    set_random_seed()
    args = parse_arguments()
    config_path = Path("configs", f"{args.method}.yaml")
    
    if args.method == "ddim" and not config_path.exists():
        config_path = Path("configs", "ddpm.yaml")
        
    config = OmegaConf.load(config_path)
    device = get_device()

    target = np.load(Path("data", "checkerboard.npy")).astype(np.float32)

    print(f"Generating samples using {args.method.upper()}...")

    if args.method in ["ddpm", "ddim"]:
        model = Denoiser(hidden_dim=config.model.hidden_dim).to(device)
        ckpt_path = Path("checkpoints", "diffusion.pth")
        
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}. Please train DDPM first.")
            
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        
        if args.method == "ddpm":
            scheduler = DDPMScheduler(
                num_timesteps=config.scheduler.num_timesteps,
                beta_start=config.scheduler.beta_start,
                beta_end=config.scheduler.beta_end,
                device=device
            )
            pipe = DDPMPipeline(model, scheduler, device=device)
            
        elif args.method == "ddim":
            scheduler = DDIMScheduler(
                num_timesteps=config.scheduler.num_timesteps,
                beta_start=config.scheduler.beta_start,
                beta_end=config.scheduler.beta_end,
                eta=args.eta,
                device=device
            )
            pipe = DDIMPipeline(model, scheduler, num_inference_step=args.steps, device=device)

    elif args.method == "gan":
        generator = GANGenerator(hidden_dim=config.generator.hidden_dim).to(device)
        ckpt_path = Path("checkpoints", "gan.pth")
        
        if not ckpt_path.exists():
             raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}. Please train GAN first.")
             
        checkpoint = torch.load(ckpt_path, map_location=device)
        generator.load_state_dict(checkpoint["generator"])
        
        pipe = GANPipeline(generator, device=device)

    else:
        raise ValueError(f"Unknown method: {args.method}")

    sample_size = 5000
    samples = pipe.sample(sample_size=sample_size).cpu().numpy()

    idx = np.random.choice(len(target), sample_size, replace=False)
    target_subset = target[idx]
    
    wasserstein_dist = cal_2_wasserstein_dist(samples, target_subset)
    energy_dist = cal_energy_distance(samples, target_subset)
    
    print(f"2-Wasserstein Distance ({args.method.upper()}): {wasserstein_dist:.4f}")
    print(f"Energy Distance ({args.method.upper()}): {energy_dist:.4f}")

    os.makedirs("results", exist_ok=True)

    save_name = f"{args.method}_generated_sample.npy"
    if args.method == "ddim":
        save_name = f"{args.method}_steps{args.steps}_eta{args.eta}_generated_sample.npy"
        
    np.save(Path("results", save_name), samples)
    print(f"Samples saved to results/{save_name}")


    plt.figure(figsize=(8, 8), dpi=150)
    plt.title(f"{args.method.upper()} Generated Samples (ED: {energy_dist:.4f}, WD: {wasserstein_dist:.4f})")
    

    plt.scatter(target[:, 0], target[:, 1], s=5, alpha=0.3, label="Ground Truth", color='gray', marker='.')
    

    plt.scatter(samples[:, 0], samples[:, 1], s=5, alpha=0.6, label="Generated", color='#3b82f6', marker='.')
    
    plt.xlim(-4.5, 4.5)
    plt.ylim(-4.5, 4.5)
    plt.grid(alpha=0.3)
    plt.legend()
    
    img_save_name = save_name.replace(".npy", ".png")
    plt.savefig(Path("results", img_save_name), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Visualization saved to results/{img_save_name}")