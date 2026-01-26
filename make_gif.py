import imageio
import os
from pathlib import Path
from tqdm import tqdm

def create_gif(input_folder, output_name, duration=100):
    images = []
    folder_path = Path(input_folder)
    
    if not folder_path.exists():
        print(f"Folder {input_folder} not found, skipping...")
        return

    # 讀取所有 png 檔並排序
    filenames = sorted([f for f in os.listdir(folder_path) if f.endswith('.png')])
    
    if not filenames:
        print(f"No images found in {input_folder}")
        return

    print(f"Creating {output_name} from {len(filenames)} images in {input_folder}...")
    
    for filename in tqdm(filenames):
        images.append(imageio.imread(folder_path / filename))
        
    # 儲存 GIF
    # duration 是每張圖停留的毫秒數
    # loop=0 代表無限循環
    imageio.mimsave(output_name, images, duration=duration, loop=0)
    print(f"Saved to {output_name}")

if __name__ == "__main__":
    # 製作 GAN 的 GIF
    create_gif("results/frames_gan", "results/gan_training.gif", duration=100)
    
    # 製作 DDPM 的 GIF
    create_gif("results/frames", "results/ddpm_training.gif", duration=100)