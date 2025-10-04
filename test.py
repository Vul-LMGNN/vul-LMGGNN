import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import seaborn as sns
from tqdm import tqdm
import torch
import torch.nn.functional as F
from models.LMGNN import BertGGCN
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
from utils.figure.plot import plot_confusion_matrix, plot_roc_curve


def test(model, device, test_loader, figure_save_path = '', threshold: float = 0.5): 
    """
    Tests the model using the provided test data loader.

    :param model: The model to be tested.
    :param device: The device to perform testing on (e.g., 'cpu' or 'cuda').
    :param test_loader: The data loader containing the test data.
    :return: Tuple containing accuracy, precision, recall, and F1 score.
    """
    model.eval()
    test_loss = 0.0
    y_true = []
    y_pred = []
    y_probs = []

    progress_bar = tqdm(enumerate(test_loader), total=len(test_loader), desc=f"Test Epoch")
    for batch_idx, batch in progress_bar:
        batch = batch.to(device)
        with torch.no_grad():
            y_logits = model(batch)

        batch.y = batch.y.view(-1).float()
        # BCE with logits
        y_logits_flat = y_logits.view(-1)
        test_loss += F.binary_cross_entropy_with_logits(y_logits_flat, batch.y).item()

        probs = torch.sigmoid(y_logits_flat)
        pred = (probs > 0.5).long()
        y_true.extend(batch.y.cpu().numpy())
        y_pred.extend(pred.cpu().numpy())
        y_probs.extend(probs.cpu().numpy())

    test_loss /= len(test_loader)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    # Plots moved to utils.figure.plot
    plot_confusion_matrix(y_true, y_pred, save_path=os.path.join(figure_save_path, 'confusion_matrix.png'), labels=['benign', 'malware'])
    plot_roc_curve(y_true, y_probs, save_path=os.path.join(figure_save_path, 'roc_curve.png'))

    # Threshold-agnostic metrics
    try:
        roc_auc = roc_auc_score(y_true, y_probs)
    except Exception:
        roc_auc = float('nan')
    try:
        ap = average_precision_score(y_true, y_probs)
    except Exception:
        ap = float('nan')

    results_array = np.column_stack((y_true, y_pred, y_probs))
    header_text = "True label, Predicted label, Predicted Probability"
    np.savetxt(os.path.join(figure_save_path, 'results.txt'), results_array, fmt='%1.6f', delimiter='\t', header=header_text)

    print('Test set: Average loss: {:.4f}, Accuracy: {:.2f}%, Precision: {:.2f}%, Recall: {:.2f}%, F1: {:.2f}%, thr={:.2f}, ROC-AUC: {:.4f}, PR-AUC: {:.4f}'.format(
        test_loss, accuracy * 100, precision * 100, recall * 100, f1 * 100, threshold, roc_auc, ap))

    return accuracy, precision, recall, f1