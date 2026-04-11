# TrailMind: Offroad Semantic Scene Segmentation

## Project Overview
TrailMind is a state-of-the-art AI system designed to solve the challenge of semantic understanding in unstructured off-road environments. While modern autonomous vehicles excel on structured roads, differentiating between traversable ground clutter and dangerous rocks in off-road scenarios requires precise pixel-level understanding. 

This project trains a robust semantic segmentation model using a U-Net architecture augmented by a Mix Vision Transformer (SegFormer mit_b4) encoder to map off-road environments pixel-by-pixel. The model is trained on Duality AI’s synthetic digital twin desert datasets to classify 10 distinct off-road categories. 

## Tech Stack & Dependencies
To run this project, you will need the following tools and frameworks:
* **Languages:** Python
* **Deep Learning Frameworks:** PyTorch & segmentation_models_pytorch (SMP)
* **Vision Processing:** OpenCV, PIL, and torchvision.transforms

## Environment Setup
Please follow these steps to prepare the environment and dependencies required to test the model:
1. Download the provided dataset to your local machine.
2. Ensure you have Miniconda or Anaconda installed, and open an Anaconda Prompt window (or Terminal for Mac/Linux).
3. Navigate to the `ENV_SETUP` subfolder in your project directory.
4. Run the setup script to create the **"EDU"** environment:
   * **Windows:** Run the `setup_env.bat` file.
   * **Mac/Linux:** Create and run an equivalent `setup_env.sh` script.

## How to Run and Reproduce Results
To train the model and test it against unseen images, follow these step-by-step instructions:

1. Open your Anaconda command prompt or terminal.
2. Navigate to the directory containing the training and test scripts (`train.py` and `test.py`).
3. Activate the environment by running:
   ```bash
   conda activate EDU
   ```
   *(Note: This matches the environment created in the setup phase.)*
4. **To Train the Model:** Run the training command:
   ```bash
   python train.py
   ```
   *This script will train the model using the train and val images. All logs and model checkpoints will be saved locally to the `runs/` directory.*
5. **To Test the Model:** Run the testing command:
   ```bash
   python test.py
   ```
   *This script will evaluate the model against novel test images from a separate desert location that the model hasn't seen during training.*

## Expected Outputs & Interpretation
When running the scripts, you can expect the following outputs:
* **Performance Metrics:** The test script will output predictions, loss metrics, and an **IoU (Intersection over Union) score** to evaluate how accurately the model classified the pixels. 
* **Loss Interpretation:** A lower training loss indicates better training, while a plateauing high loss indicates underfitting, and increasing loss indicates overfitting. 
* **Inference Speed:** Expected inference speed should ideally be benchmarked at **< 50ms per image**.
* **Visualizations:** You can view screenshots of correct versus misclassified objects in the output folders to evaluate failure cases. 

## Reviewer Access
As per the Duality AI hackathon requirements, the following reviewers have been added as collaborators to this private GitHub repository:
* Syed Muhammad Maaz (`Maazsyedm`)
* Rebekah Bogdanoff (`rebekah-bogdanoff`)
* Evan Goldman (`egold010`)
