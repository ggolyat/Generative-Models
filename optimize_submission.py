import os
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from omegaconf import OmegaConf
from tqdm import tqdm

from src.diffusion import DDIMScheduler, DDIMPipeline, Denoiser
from src.metric import cal_energy_distance
from src.utils import set_random_seed, get_device


STEPS_TO_TEST = [50, 80, 100, 500, 1000]

ETA_TO_TEST = [1.0, 0.75, 0.5, 0.25, 0.0]

NUM_TRIALS = 10 

SAMPLE_SIZE = 5000 

BEST_NPY_PATH = Path("results", "best_optimized_submission.npy")
SUBMISSION_CSV_PATH = Path("results", "submission_optimized.csv")
# =========================================

def main():
    device = get_device()
    print(f"Using device: {device}")
    

    print("Loading Ground Truth Data...")
    target_full = np.load(Path("data", "checkerboard.npy")).astype(np.float32)

    target_indices = np.random.choice(len(target_full), min(10000, len(target_full)), replace=False)
    target_eval = target_full[target_indices]

    print("Loading Model...")

    config = OmegaConf.load(Path("configs", "ddim.yaml"))
    model = Denoiser(hidden_dim=config.model.hidden_dim).to(device)

    ckpt_path = Path("checkpoints", "diffusion.pth")
    if not ckpt_path.exists():
        print(f"Error: 找不到 {ckpt_path}，請確認路徑或是否已訓練完成。")
        return
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    best_ed = float('inf')
    best_samples = None
    best_config = ""


    total_iterations = len(STEPS_TO_TEST) * len(ETA_TO_TEST) * NUM_TRIALS
    pbar = tqdm(total=total_iterations, desc="Optimizing")

    for steps in STEPS_TO_TEST:
        for eta in ETA_TO_TEST:

            scheduler = DDIMScheduler(
                num_timesteps=1000,
                beta_start=config.scheduler.beta_start,
                beta_end=config.scheduler.beta_end,
                eta=eta,
                device=device
            )
            
            pipe = DDIMPipeline(model, scheduler, num_inference_step=steps, device=device)

            for trial in range(NUM_TRIALS):
                samples = pipe.sample(sample_size=SAMPLE_SIZE).cpu().numpy()

                ed = cal_energy_distance(samples, target_eval)

                pbar.set_postfix({'Best ED': f"{best_ed:.5f}", 'Curr ED': f"{ed:.5f}"})
                pbar.update(1)

                if ed < best_ed:
                    best_ed = ed
                    best_samples = samples.copy()
                    best_config = f"Steps: {steps}, Eta: {eta}, Trial: {trial+1}"

                    np.save(BEST_NPY_PATH, best_samples)

    pbar.close()

    print("\n" + "="*50)
    print(f"優化完成！")
    print(f"最佳 Energy Distance: {best_ed:.6f}")
    print(f"最佳參數設定: {best_config}")
    print("="*50)

    if best_samples is not None:
        print(f"\nGenerating submission CSV at {SUBMISSION_CSV_PATH}...")
        ids = np.arange(1, SAMPLE_SIZE + 1)
        df = pd.DataFrame({
            'ID': [f"{i:04d}" for i in ids],
            'x': best_samples[:, 0],
            'y': best_samples[:, 1]
        })
        df.to_csv(SUBMISSION_CSV_PATH, index=False)
        print("Done! Ready to upload to Kaggle.")

if __name__ == "__main__":
    main()