# NiSNN-A: A Non-iterative Spiking Neural Network With Attention

This repository contains a corrected implementation of the NiSNN-A model from the paper "NiSNN-A: A Non-iterative Spiking Neural Network With Attention" for EEG motor imagery classification. The implementation fixes gradient flow issues in the original code to properly reproduce the paper's results.

## Repository Structure

- `models/`: Contains the core NiSNN-A model components
  - `nisnn_a.py`: Main NiSNN-A model implementation
  - `nilif.py`: NiLIF (Non-iterative Leaky Integrate-and-Fire) neuron layer
  - `attention.py`: Convolutional sequence attention mechanism
- `data/`: Data loading and preprocessing scripts
  - `download_and_preprocess.py`: Handles BCIC IV 2a dataset loading and preprocessing
- `train.py`: Training script for subject-independent cross-validation
- `final_corrected_model.py`: Standalone corrected implementation with proper gradient flow

## Model Architecture

The NiSNN-A model consists of:
1. **Encoder Section**: Processes input EEG signals with convolution and NiLIF neurons
2. **Classifier Section**: Further processes features with convolution and NiLIF neurons
3. **Attention Mechanism**: Applies convolutional sequence attention
4. **Classification Head**: Fully connected layers for final classification

## Key Corrections

- **Fixed Attention Mechanism**: Corrected matrix dimensions in attention computation to prevent RuntimeError
- **Proper Gradient Flow**: Implemented surrogate gradients to enable backpropagation through spiking operations
- **Consistent Architecture**: Ensured all components follow the paper's equations (5), (8), (11), (12), and (14-16)

## Usage

To train the model on the BCI Competition IV 2a dataset:
```bash
python train.py
```

To test the corrected implementation:
```bash
python final_corrected_model.py
```

## Dependencies

- Python 3.7+
- PyTorch
- MNE (for EEG data processing)
- NumPy

## Paper Reference

The implementation is based on the paper "NiSNN-A: A Non-iterative Spiking Neural Network With Attention" which presents a novel approach for EEG-based motor imagery classification using non-iterative spiking neural networks with attention mechanisms.

## Expected Results

The corrected implementation should achieve classification accuracy comparable to the results reported in the original paper when trained on the BCI Competition IV 2a dataset using subject-independent cross-validation.

## Notes

- The model is designed for the BCIC IV 2a dataset with 22 EEG channels
- Input shape: (batch_size, channels=22, sequence_length=20, time_steps=20)
- The implementation properly handles gradient flow through spiking layers using surrogate gradients