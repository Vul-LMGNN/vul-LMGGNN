import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from utils.figure.plot import plot_confusion_matrix, plot_roc_curve
import os
import numpy as np  

def train(model, device, train_loader, optimizer, epoch):
    train_loss = 0.0

    model.train()
    progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Training Epoch {epoch}")
    for batch_idx, batch in progress_bar:
        batch.to(device)

        y_pred = model(batch)
        optimizer.zero_grad()
        batch.y = batch.y.view(-1).float()  # Always 1D, works for batch_size=1
        loss = F.binary_cross_entropy_with_logits(y_pred.view(-1), batch.y)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        progress_bar.set_postfix({"loss": f"{train_loss:.6f}"})

    train_loss /= len(train_loader)
    print(f"Training Epoch {epoch} finished. Loss: {train_loss:.6f}")


def validate(model, device, data_loader, epoch, label, figure_save_path="workspace/"):
    model.eval()
    test_loss = 0.0
    y_true = []
    y_pred = []

    progress_bar = tqdm(enumerate(data_loader), total=len(data_loader), desc=f"{label} Epoch {epoch}")
    for batch_idx, batch in progress_bar:
        batch.to(device)
        with torch.no_grad():
            y_logits = model(batch)                # batch.func is a list of strings, not a tensor

        batch.y = batch.y.view(-1).float()  # Always 1D, works for batch_size=1
        # BCE with logits
        y_logits_flat = y_logits.view(-1)  # Always 1D
        test_loss += F.binary_cross_entropy_with_logits(y_logits_flat, batch.y).item()
        y_probs = torch.sigmoid(y_logits_flat)
        pred = (y_probs > 0.5).long()
        y_true.extend(batch.y.cpu().numpy())
        y_pred.extend(pred.cpu().numpy())
        progress_bar.set_postfix({"loss": f"{test_loss:.4f}"})
    test_loss /= len(data_loader)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    if label == 'Test':
        plot_confusion_matrix(y_true, y_pred, save_path=os.path.join(figure_save_path, 'confusion_matrix.png'), labels=['benign', 'malware'])
        plot_roc_curve(y_true, y_probs, save_path=os.path.join(figure_save_path, 'roc_curve.png'))

    print(f'{label} Epoch {epoch} results')
    print('Average loss: {:.4f}, Accuracy: {:.2f}%, Precision: {:.2f}%, Recall: {:.2f}%, F1: {:.2f}%'.format(
        test_loss, accuracy * 100, precision * 100, recall * 100, f1 * 100))

    return test_loss, accuracy, precision, recall, f1