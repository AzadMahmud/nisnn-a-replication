"""
Simple training script to test the NiSNN-A implementation.
"""

import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, ConcatDataset
import numpy as np

# Import our model components
from models.nisnn_a import NiSNN_A
from data.download_and_preprocess import load_and_preprocess_subject

# --- Hyperparameters ---
LEARNING_RATE = 0.001
BATCH_SIZE = 16
EPOCHS = 50
NUM_CLASSES = 2 # Left vs Right hand
NUM_SUBJECTS = 9

# --- PyTorch Dataset Class ---
class BCIDataset(Dataset):
    def __init__(self, data, labels):
        self.data = torch.from_numpy(data).float()
        self.labels = torch.from_numpy(labels).long()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def run_experiment():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    all_subject_accuracies = []

    # --- Subject-Independent Cross-Validation Loop ---
    for test_subject_id in range(1, NUM_SUBJECTS + 1):
        print(f"\n--- Testing on Subject {test_subject_id} ---")

        # --- 1. Prepare Data for this Fold ---
        train_datasets = []
        for train_subject_id in range(1, NUM_SUBJECTS + 1):
            if train_subject_id == test_subject_id: continue
            data, labels = load_and_preprocess_subject(train_subject_id, data_path='./data')
            train_datasets.append(BCIDataset(data, labels))

        # Concatenate all training subjects' data
        train_dataset = ConcatDataset(train_datasets)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

        # Prepare test data
        test_data, test_labels = load_and_preprocess_subject(test_subject_id, data_path='./data')
        test_dataset = BCIDataset(test_data, test_labels)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

        # --- 2. Initialize Model for this Fold ---
        # C=22 EEG channels, S=20, T=20
        model = NiSNN_A(num_classes=NUM_CLASSES, C=22, S=20, T=20, threshold=1.0).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

        # --- 3. Training Loop for this Fold ---
        best_accuracy = 0.0
        for epoch in range(EPOCHS):
            model.train()
            running_loss = 0.0
            for i, (data, labels) in enumerate(train_loader):
                data, labels = data.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(data)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

            # --- 4. Evaluation for this Fold ---
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for data, labels in test_loader:
                    data, labels = data.to(device), labels.to(device)
                    outputs = model(data)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()

            accuracy = 100 * correct / total
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{EPOCHS}], Loss: {running_loss/len(train_loader):.4f}')
                print(f'Validation Accuracy after epoch {epoch+1}: {accuracy:.2f} %')

        # --- 5. Final Evaluation for this Fold ---
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, labels in test_loader:
                data, labels = data.to(device), labels.to(device)
                outputs = model(data)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        all_subject_accuracies.append(accuracy)
        print(f'Final Accuracy for subject {test_subject_id}: {accuracy:.2f} %')
        print(f'Best validation accuracy during training: {best_accuracy:.2f} %')

    # --- 6. Final Results ---
    mean_accuracy = np.mean(all_subject_accuracies)
    std_accuracy = np.std(all_subject_accuracies)
    print(f"\n--- Overall Results ---")
    print(f"Mean Classification Accuracy: {mean_accuracy:.2f} %")
    print(f"Standard Deviation: {std_accuracy:.2f} %")
    
    return mean_accuracy

if __name__ == "__main__":
    accuracy = run_experiment()
    print(f"\nExperiment completed with mean accuracy: {accuracy:.2f}%")