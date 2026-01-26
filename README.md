# ML practice: Generative Models

This is an assignment practice.  
In this assignment, we study generative modeling on 2D synthetic datasets by implementing and comparing three representative model families: GAN, DDPM, and DDIM. The primary objective is to train these models on the checkerboard dataset and evaluate their ability to learn and reproduce the target distribution. Implementing MeanFlow is optional and will be counted as extra credit.


## 🧩 Setup
To install all required dependencies, simply run:
```
uv sync
```
> [!TIP]
> Ensure that uv is installed beforehand: `pip install uv`
If you need additional packages, please obtain approval from the TA in advance.


## 🏋️ Training
To start training:
```
uv run train.py
```


## 📦 Generating Submission
To generate predictions for submission:
```
bash script/run_problem_{1, 2a, 2b, adv}.sh
```


## 🧪 Experiment Results

### Main Results
<table>
  <tr>
    <td>Methods</td>
    <td>#Step</td>
    <td>ED</td>
    <td>WD</td>
  </tr>
  <tr>
    <td>GAN</td>
    <td>1</td>
    <td>0.01834</td>
    <td>0.45923</td>
  </tr>
  <tr>
    <td>DDPM</td>
    <td>1000</td>
    <td>0.0132</td>
    <td>0.4559</td>
  </tr>
  <tr>
    <td>DDIM</td>
    <td>1000</td>
    <td>0.0182</td>
    <td>0.5209</td>
  </tr>
  <tr>
    <td>DDIM</td>
    <td>500</td>
    <td>0.0182</td>
    <td>0.5204</td>
  </tr>
  <tr>
    <td>DDIM</td>
    <td>100</td>
    <td>0.0182</td>
    <td>0.5195</td>
  </tr>
  <tr>
    <td>DDIM</td>
    <td>10</td>
    <td>0.0348</td>
    <td>0.6695</td>
  </tr>
  <tr>
    <td>DDIM</td>
    <td>1</td>
    <td>1.0561</td>
    <td>2.8515</td>
  </tr>
  <tr>
    <td>(MeanFlow)</td>
    <td>1</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
</table>

> Observation / Insight: 
1. DDPM performs the best: DDPM (1000 steps) achieves the best scores overall, beating both GAN and DDIM. It captures the checkerboard details perfectly.

2. DDIM 10x Speedup: Reducing inference from 1000 steps to 100 steps barely changes the quality (scores stay flat). We get 10x faster generation with almost no downsides.

3. The Limit: Quality starts to drop noticeably at 10 steps. At 1 step, the model completely breaks (ED > 1.0).


### Ablation Study

#### DDPM
Steps are set to 1000.
<table>
  <tr>
    <td>Time Embedding</td>
    <td>ED</td>
    <td>WD</td>
  </tr>
  <tr>
    <td>Learned Embedding</td>
    <td>0.0178</td>
    <td>0.5157</td>
  </tr>
  <tr>
    <td>Sinusoidal Positional Embedding</td>
    <td>0.0132</td>
    <td>0.4559</td>
  </tr>
</table>

> Observation / Insight:
1. Sinusoidal performs the best: The fixed Sinusoidal Positional Embeddings performed better than Learned Embeddings, achieving lower Energy Distance (0.0132 vs. 0.0178) and Wasserstein Distance.   
This suggests that giving the model a mathematically structured sense of time helps it navigate the denoising process more accurately than forcing it to learn time representations from scratch.

#### DDIM
Steps are set to 50.
<table>
  <tr>
    <td>eta</td>
    <td>ED</td>
    <td>WD</td>
  </tr>
  <tr>
    <td>0</td>
    <td>0.0184</td>
    <td>0.5212</td>
  </tr>
  <tr>
    <td>0.25</td>
    <td>0.0151</td>
    <td>0.4864</td>
  </tr>
  <tr>
    <td>0.5</td>
    <td>0.0107</td>
    <td>0.4346</td>
  </tr>
  <tr>
    <td>0.75</td>
    <td>0.0070</td>
    <td>0.3650</td>
  </tr>
  <tr>
    <td>1</td>
    <td>0.0049</td>
    <td>0.3304</td>
  </tr>
</table>

> Observation / Insight:
1. Increasing eta from 0 (deterministic) to 1 (fully stochastic) significantly improves the results. The Energy Distance drops from 0.0184 to 0.0049 (nearly 4x better).  
 This suggests that injecting random noise during the reverse process helps the model correct trajectory errors and better captures the data distribution when limited to 50 steps.


### Learning Curve Analysis

In this section, you need to plot line charts for key metrics over time.

#### Training steps vs Training Loss:
- GAN: ![GAN Loss](results/gan_gloss.png)
      ![GAN Loss](results/gan_dloss.png)
- DDPM: ![dif Loss](results/dif_loss.png)

> Observation / Insight:
1. GAN reached perfect balance: The Discriminator loss stabilized around 1.38 and the Generator loss around 0.69. This is the theoretical Nash Equilibrium, proving the Generator is successfully fooling the Discriminator.

2. DDPM is stable: The MSE loss converged quickly and stayed flat around 0.35-0.45. The fluctuations are normal, but the steady trend shows the model learned the denoising task effectively without overfitting.

#### Per 100 epochs vs Energy Distance:
- GAN: ![GAN ed](results/gan_ed.png)
- DDPM: ![dif ed](results/dif_ed.png)

> Observation / Insight:
1. GAN Rapid Convergence: The GAN shows a sharp, dramatic drop in Energy Distance at the very beginning, indicating it learned the general distribution structure almost immediately before stabilizing.

2. DDPM High Precision: Don't be fooled by the jagged line! Note the Y-axis scale (0.00 - 0.04). DDPM maintains an extremely low Energy Distance throughout the entire training, consistently staying very close to the ground truth despite minor fluctuations from sampling noise.

#### Per 100 epochs vs 2-Wasserstein Distance:
- GAN: ![GAN wd](results/gan_wd.png)
  
- DDPM: ![dif wd](results/gan_wd.png)

> Observation / Insight:
1. Rapid Convergence: Both GAN and DDPM show a massive, immediate drop in Wasserstein Distance (from >3.5 down to <1.0) right at the start. This confirms that both models quickly learn the overall geometry of the checkerboard distribution.

2. Consistent Quality: After the initial plunge, the distance metric remains low and relatively stable for both models. This indicates that they successfully maintain a distribution that is geometrically close to the ground truth throughout the training process.


### Visualization

In this section, you will visualize the learned distributions through GIF animations and figures.

### GIF of training progression (learned distribution over epochs)
- GAN:   
![GAN Training GIF](results/gan_training.gif)
  
- DDPM:   
![DDPM Training GIF](results/ddpm_training.gif)

> Observation / Insight:
1. GAN: The learning process looks like a "struggle." The generator tries to push points into the correct regions, but you can see them oscillating or forming "bridges" between the squares (artifacts). It takes a long time to clean up the empty spaces, reflecting the unstable adversarial nature of the training.

2. DDPM: The process looks like a blurry image slowly coming into focus. The noise smoothly transforms into structured clusters. Unlike the GAN, it evenly fills every square (mode coverage) very early on and gradually sharpens the boundaries without the chaotic jumping around.

### Figure of final learned distribution
- GAN: ![GAN Final Distribution](results/gan_generated_sample.png)
  
- DDPM: ![DDPM Final Distribution](results/ddpm_generated_sample.png)
  
- DDIM: ![DDIM Final Distribution](results/ddim_steps50_eta0.0_generated_sample.png)

> Observation / Insight:
1. GAN: It learns the general checkerboard pattern but looks a bit "messy." The points are clustered unevenly, and there is visible noise in the empty white squares, showing it struggles to define sharp boundaries.

2. DDPM: Visual quality is excellent. The squares are uniformly filled with points, and the edges are crisp and clean. It almost perfectly replicates the ground truth distribution.

3. DDIM: Produces a high-quality result that is visually comparable to DDPM. It successfully maintains the complex multi-modal structure (the separate squares) even with the accelerated sampling process.


📚 Notes
- Ensure your results are reproducible by fixing random seeds and clearly specifying configurations.
- All figures, tables, and experiment descriptions should be self-contained and interpretable without referring to external materials.
- Please maintain clarity and organization throughout your report and code structure.
