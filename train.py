import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, recall_score
import os
import time

from src.models.pneumonia_cnn import PneumoniaCNN
from src.optimizers.dynamic_nesterov import DynamicNesterov
from src.data.data_loader import get_data_loaders

def train_model(model, optimizer, train_loader, val_loader, num_epochs=50, device='cuda'):
    """
    Train the model and return training history.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()

    train_losses = []
    val_losses = []
    val_recalls = []

    best_recall = 0.0
    patience = 10
    patience_counter = 0

    for epoch in range(num_epochs):
        # Training
        model.train()
        epoch_train_loss = 0.0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_train_loss += loss.item()

        epoch_train_loss /= len(train_loader)
        train_losses.append(epoch_train_loss)

        # Validation
        model.eval()
        epoch_val_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                epoch_val_loss += loss.item()

                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        epoch_val_loss /= len(val_loader)
        val_losses.append(epoch_val_loss)

        recall = recall_score(all_labels, all_preds, average='macro')
        val_recalls.append(recall)

        print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Val Recall: {recall:.4f}")

        # Early stopping
        if recall > best_recall:
            best_recall = recall
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered")
                break

    return train_losses, val_losses, val_recalls

def compare_optimizers(data_dir, num_epochs=50):
    """
    Compare different optimizers on the pneumonia detection task.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load data
    train_loader, val_loader, test_loader = get_data_loaders(data_dir)

    optimizers = {
        'DynamicNesterov': lambda params: DynamicNesterov(params, lr=1e-3),
        'SGD': lambda params: optim.SGD(params, lr=1e-3, momentum=0.9),
        'Adam': lambda params: optim.Adam(params, lr=1e-3),
        'HeavyBall': lambda params: optim.SGD(params, lr=1e-3, momentum=0.9, nesterov=True)
    }

    results = {}

    for name, opt_func in optimizers.items():
        print(f"\nTraining with {name} optimizer...")

        model = PneumoniaCNN()
        optimizer = opt_func(model.parameters())

        start_time = time.time()
        train_losses, val_losses, val_recalls = train_model(model, optimizer, train_loader, val_loader, num_epochs, device)
        training_time = time.time() - start_time

        # Load best model for testing
        model.load_state_dict(torch.load('best_model.pth'))

        # Test evaluation
        model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        test_recall = recall_score(all_labels, all_preds, average='macro')

        results[name] = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_recalls': val_recalls,
            'test_recall': test_recall,
            'training_time': training_time,
            'epochs': len(train_losses)
        }

        print(f"{name} - Test Recall: {test_recall:.4f}, Training Time: {training_time:.2f}s, Epochs: {len(train_losses)}")

    return results

def plot_results(results):
    """
    Plot comparison results.
    """
    plt.figure(figsize=(15, 10))

    # Plot training losses
    plt.subplot(2, 2, 1)
    for name, result in results.items():
        plt.plot(result['train_losses'], label=name)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    # Plot validation recalls
    plt.subplot(2, 2, 2)
    for name, result in results.items():
        plt.plot(result['val_recalls'], label=name)
    plt.title('Validation Recall')
    plt.xlabel('Epoch')
    plt.ylabel('Recall')
    plt.legend()

    # Bar plot of test recalls
    plt.subplot(2, 2, 3)
    names = list(results.keys())
    recalls = [result['test_recall'] for result in results.values()]
    plt.bar(names, recalls)
    plt.title('Test Recall Comparison')
    plt.ylabel('Recall')

    # Bar plot of training epochs
    plt.subplot(2, 2, 4)
    epochs = [result['epochs'] for result in results.values()]
    plt.bar(names, epochs)
    plt.title('Training Epochs')
    plt.ylabel('Epochs')

    plt.tight_layout()
    plt.savefig('optimizer_comparison.png')
    plt.show()

if __name__ == "__main__":
    data_dir = 'data/chest_xray'
    if not os.path.exists(data_dir):
        print("Dataset not found. Please run download_data.py first.")
        exit()

    results = compare_optimizers(data_dir)
    plot_results(results)

    # Print summary
    print("\nSummary:")
    for name, result in results.items():
        print(f"{name}: Test Recall = {result['test_recall']:.4f}, Epochs = {result['epochs']}, Time = {result['training_time']:.2f}s")