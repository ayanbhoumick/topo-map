# Unstructured Offroad Semantic Segmentation
**Hackaccino Hackathon Submission**

![Accuracy](https://img.shields.io/badge/Pixel_Accuracy-80.3%25-brightgreen)
![IoU](https://img.shields.io/badge/Mean_IoU-0.520-blue)
![Model](https://img.shields.io/badge/Architecture-U--Net%2B%2B%20(EfficientNet)-orange)

## 📌 Project Overview
This repository contains our comprehensive deep learning pipeline for mapping unstructured offroad geographic topography. Unlike "cityscape" datasets that provide rigid geometric structures (e.g., straight roads and painted lanes), wild environments blur the visual boundaries between classes like *Dirt*, *Dry Grass*, and *Lush Bushes*. 

To tackle this ambiguity, we architecturally iterated through State-of-the-Art Deep Learning models, eventually producing a highly optimized **U-Net++** capable of intelligently mapping unstructured offroad environments with **80.3% pixel-perfect accuracy**.

### 🔗 Official Dataset
This project was trained using the proprietary Hackaccino Desert Segmentation dataset:
[Falcon Duality Dataset Link](https://falcon.duality.ai/secure/documentation/hackathon-segmentation-desert?utm_source=hackathon&utm_medium=instructions&utm_campaign=Hackachino)

---

## 🧠 Architectural Methodology (A/B Testing)
We refused to randomly guess an architecture. We mathematically A/B tested two completely distinct paradigms of Computer Vision:

1. **SegFormer (mit_b4) Vision Transformer:**
   - Designed to leverage **Global Self-Attention** to map entire geographic contexts (e.g., matching a shadow to a physical tree trunk based on distance).
   - *Result:* Reached `0.513` IoU. Exceptionally powerful, but mathematically heavy.
2. **U-Net++ (EfficientNet-b4) Convolutional Network [WINNING MODEL]:**
   - Designed utilizing dense skip connections to maximize local texture extraction (e.g., identifying the physical grain of rocks vs dirt).
   - *Result:* Eclipsed the Transformer, maximizing our score at `0.5201` IoU and **80.3% Accuracy**.

---

## ⚙️ Optimization & "Secret Sauce"
Bypassing hardware limits was a key objective of our technical engineering layer:

- **Gradient Accumulation (Effective Batching):** To stabilize math on massive models within standard laptop VRAM limits, we instituted `accumulation_steps=4`. This allowed us to natively simulate enterprise-grade batch sizes of 16 without triggering CUDA Memory failures.
- **Hybrid Topography Loss:** We mathematically combined standard **CrossEntropy Loss** (for base texture classification) with **Multi-Class Dice Loss** (to strictly force the model to respect the physical boundary overlap of trees and logs). 
- **Cosine Annealing (Learning Rate):** We utilized a cosine-wave curve to violently drop our learning rate at the exact optimal epoch, allowing the physical weights to gently lock into the lowest loss valley without bouncing out.

---

## 🚀 How to Run the Code

### 1. Environment Setup
We utilize standard native Python `venv` architectures to effortlessly sandbox our packages. Or, if you use Anaconda, we have provided batch scripts for zero-click setup.
```bash
# Navigate to ENV_SETUP
# Run the batch scripts or manually install:
pip install -r requirements.txt
```

### 2. Run Inference (Testing)
To generate the visual matrix overlaps mapping the predicted masks against the colored environment images:
```bash
python test_unetplusplus.py
```
*(This will automatically load our saved 84MB `best_unet_plusplus00.pth` weights and aggressively drop output images into `./predictions/comparisons/`)*

### 3. Reviewing Our Training Graphs
The full statistical logging breakdown of our multi-stage training (loss convergence, accuracy climb, IoU smoothing) is securely logged in Python scripts.
To generate pristine visualization graphs proving our accuracy:
```bash
python generate_competition_graphs.py
```
*(Graphs will drop into the `Hackathon_Final_Graphs/` directory).*
