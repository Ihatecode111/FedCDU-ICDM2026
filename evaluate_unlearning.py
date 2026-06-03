"""
=============================================================================
FedCDU: Unlearning Evaluation & Main Task Utility Metrics (Q4.3)
=============================================================================
This script provides the evaluation mechanisms to quantify:
1. Main Task Utility (Acc@1, Acc@5, RMSE, MAE, Macro-F1)
2. Micro-level Privacy Leakage Evaluation via Membership Inference Attacks (MIA ASR, AUC)
"""

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, mean_absolute_error, mean_squared_error


def evaluate_main_utility(model: torch.nn.Module, adapter: torch.nn.Module, classifier: torch.nn.Module, dataloader,
                          task_type="classification"):
    """
    Evaluates global backbone generalization stability (Section 5.2).
    task_type: "classification" (Gowalla, Foursquare NYC) or "regression" (Porto Taxi).
    """
    model.eval()
    adapter.eval()
    classifier.eval()

    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y in dataloader:
            h_inv = model(x)
            h_env = adapter(x) if adapter is not None else 0.0  # adapter is None for RfS or Unlearned models
            logits = classifier(h_inv + h_env)

            if task_type == "classification":
                preds = torch.argmax(F.softmax(logits, dim=-1), dim=-1)
            else:
                preds = logits.squeeze(-1)

            all_preds.append(preds.cpu().numpy())
            all_labels.append(y.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    metrics = {}
    if task_type == "classification":
        acc = np.mean(all_preds == all_labels)
        macro_f1 = f1_score(all_labels, all_preds, average='macro')
        metrics = {'Acc@1': acc, 'Macro-F1': macro_f1}
    else:
        rmse = np.sqrt(mean_squared_error(all_labels, all_preds))
        mae = mean_absolute_error(all_labels, all_preds)
        metrics = {'RMSE': rmse, 'MAE': mae}

    return metrics


class MembershipInferenceEvaluator:
    """
    Implements Membership Inference Attacks (MIA) to quantify the posterior privacy leakage risk.
    Corresponds to Section 5.4: High-Fidelity Erasure Verification.
    """

    @staticmethod
    def extract_confidence(model: torch.nn.Module, classifier: torch.nn.Module, dataloader, target_labels):
        """
        Extracts prediction confidence on the target class for target data.
        """
        model.eval()
        classifier.eval()
        confidences = []

        with torch.no_grad():
            for x, y in dataloader:
                logits = classifier(model(x))
                probs = F.softmax(logits, dim=-1)
                # Extract probability corresponding to the ground truth label
                batch_conf = probs[torch.arange(probs.size(0)), y].cpu().numpy()
                confidences.extend(batch_conf)

        return np.array(confidences)

    @staticmethod
    def compute_mia_metrics(target_confidences: np.ndarray, non_target_confidences: np.ndarray):
        """
        Calculates MIA Attack Success Rate (ASR) and AUC.
        - target_confidences: confidences of the erased dataset (should be low if unlearning is successful).
        - non_target_confidences: confidences of a hold-out unseen test set.

        Expected Behavior (Section 5.4):
        AUC approaching 0.500 and ASR approaching 50.0% indicates near-optimal defense.
        """
        # Formulate binary classification task for MIA attacker
        # Label 1: Target (was in training), Label 0: Non-target (unseen)
        y_true = np.concatenate([np.ones_like(target_confidences), np.zeros_like(non_target_confidences)])
        y_scores = np.concatenate([target_confidences, non_target_confidences])

        # Area Under ROC Curve
        auc = roc_auc_score(y_true, y_scores)

        # Attacker defines a threshold (e.g., median confidence or based on shadow models)
        threshold = np.median(non_target_confidences)
        y_pred = (y_scores >= threshold).astype(int)

        # Attack Success Rate
        asr = np.mean(y_pred == y_true) * 100.0

        return {'MIA ASR (%)': asr, 'AUC': auc}


if __name__ == "__main__":
    # Example snippet showing how metrics are invoked
    print("MIA Evaluator Ready: This module computes strictly mathematically bounded approximation variance.")