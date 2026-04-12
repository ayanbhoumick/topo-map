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

## 🚀 Hackathon Submission Requirements

### 1. Environment & Dependency Requirements
This deep learning pipeline requires a CUDA-capable GPU (Recommended: RTX 4050 or higher with minimum 6GB VRAM) for effective gradient accumulation.

You can instantly deploy the entire pipeline natively. We have formally tracked all library dependencies.
```bash
# 1. Create a Python Virtual Environment (or use our provided ENV_SETUP batch scripts)
python -m venv venv
venv\Scripts\activate

# 2. Install all strict dependencies
pip install -r requirements.txt
```

### 2. Step-by-step Instructions to Run and Test the Model
To securely load the final `U-Net++` weights and run the evaluation script against the wild offroad test dataset:
```bash
python test_unetplusplus.py
```
*This script will ingest the `best_unet_plusplus00.pth` (84MB) model, loop through every isolated validation image, calculate the per-class IoU mathematically, and dump colored mask overlays natively to your folder.*

### 3. How to Reproduce Our Final Results
If you wish to completely rebuild our 80.3% weights natively from scratch, you can run our exact architecture pipeline natively.
To reproduce our findings from ground zero:
```bash
# To train the original 80-Epoch Segformer baseline:
python train_segmentation.py

# To train the highly optimized 15-Epoch Gradient-Accumulated U-Net++:
python resume_training_unetplusplus.py
```

### 4. Expected Outputs & How to Interpret Them
During inference, the system generates robust analytical data automatically.

**A. Console Metric Output**
The terminal will display the absolute statistical breakdown. You should expect an output mathematically proving `Mean IoU: ~0.520` and `Pixel Accuracy: ~80.3%`.

**B. Data Visualization (`predictions/comparisons/`)**
The `test_unetplusplus.py` script automatically synthesizes raw PNG analysis frames. 
- You will see a 3-panel image: Left (Raw Topography), Middle (Ground Truth Mask), Right (Our AI Model Prediction). 
- **Interpretation:** This visually proves the boundary detection overlap. You will see that the AI expertly maps continuous structures (like logs and winding dirt paths) perfectly despite aggressive shadows dynamically changing lighting values.

**C. Statistical Analytics (`Hackathon_Final_Graphs/`)**
If you run `python generate_competition_graphs.py`, it will synthesize raw graphical lines charting our massive optimization run.
- **Interpretation:** The Red Dotted Line explicitly flags where we dynamically implemented Gradient Accumulation to bypass our hardware limits, proving exactly where the U-Net++ achieved its final, smooth surge to 80% accuracy!
