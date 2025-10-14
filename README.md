# Real-Time Facial Emotion Recognition (FER-2013)

This project implements a realtime facial emotion recognition system using a lightweight CNN trained on the FER 2013 dataset. The model runs live on webcam input using OpenCV for face detection and PyTorch for emotion classification.

## Overview
- Dataset: FER 2013 (48x48 grayscale facial images)
- Model: 3 layer CNN with fully connected classifier
- Classes: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise
- Accuracy: 57% on the test set
- Realtime inference using webcam and Haar Cascade

## Tech Stack
- Python 3.11
- PyTorch, torchvision
- OpenCV
- Matplotlib, scikitlearn
- Jupyter Notebook

## Structure
data/            - training and test images  
models/          - saved model weights  
notebooks/       - notebooks for data exploration, training, evaluation, and realtime inference  
requirements.txt - dependencies

## How to Run
1. Create and activate a conda environment (Python 3.11).
2. Install dependencies using `pip install -r requirements.txt`.
3. Run the notebooks in order:
   - 01_data_exploration.ipynb
   - 02_model_training.ipynb
   - 03_evaluation.ipynb
   - 04_realtime_inference.ipynb

## Notes
- Class imbalance handled using weighted loss.
- Haar Cascade used for face detection.

## Author
Harditya Ghuman
