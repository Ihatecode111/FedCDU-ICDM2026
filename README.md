# Zero-Wakeup Federated Unlearning: Pre-emptive Architectural Decoupling for Spatiotemporal Data

*Anonymous Repository for ICDM 2026 Triple-Blind Review*

This repository provides the core algorithmic implementation and structural framework for the proposed **FedCDU**, accompanying our submission to ICDM 2026.

## 📌 Reproducibility and Privacy Compliance Statement
To strictly adhere to ethical data analytics guidelines, the General Data Protection Regulation (GDPR), and the triple-blind review policies, **we do not distribute the raw or pre-processed spatiotemporal datasets (Gowalla, Porto Taxi, Foursquare NYC) within this repository.** Real-world spatiotemporal trajectories contain highly sensitive mobility manifolds; distributing localized tensor slices poses severe privacy risks. 

Instead, this repository focuses on providing the complete architectural implementation to facilitate the structural verification of our mathematical formulations and algorithmic designs.

## 📂 Repository Structure & Checklist Mapping
This repository is organized to explicitly address the **Reproducibility Checklist (Q4)**:

### 1. Specification of Dependencies (Q4.1)
All necessary environment dependencies are documented in `requirements.txt`. A standard PyTorch 2.0+ environment is required.

### 2. Training Code (Q4.2)
- **`fedcdu_core.py`**: Contains the core mathematical modules, including:
  - `VariationalDecouplingLoss`: Implements the architecture-aware variational mutual information upper bound (Eq. 2).
  - `ZeroWakeupCalibrator`: Implements the decoupling-induced block-diagonal Hessian proxy and closed-form calibration (Eq. 4 & 5).
  - `MaximumEntropyAuditor`: Implements the adversarial maximum-entropy trapdoor synthesis (Eq. 6).
- **`train_federated.py`**: Orchestrates the representation-decoupled federated training phase, integrating the unified local optimization objective (Eq. 3).

### 3. Evaluation Code (Q4.3)
- **`evaluate_unlearning.py`**: Provides the evaluation metrics utilized in the manuscript, including main task utility (Acc, RMSE, Macro-F1) and the micro-level Membership Inference Attack (MIA) evaluation (MIA ASR, AUC).

### 4. Pre-trained Models (Q4.4: N/A)
**Not Applicable.** Distributing pre-trained checkpoints of localized spatiotemporal models inherently risks exposing target data distributions via reverse engineering (e.g., Deep Leakage from Gradients), which contradicts the fundamental privacy-preserving objective of this research.

### 5. Precise Execution Commands (Q4.5: No / NA)
**Checklist Answer: No.**

**Justification:** While we provide the complete algorithmic implementation and the exact hyperparameter configurations used in our experiments, we are unable to provide a single-click command to reproduce the exact quantitative results reported in our tables (e.g., Table II, Table III). 

Reproducing these exact numerical results requires the full, pre-processed real-world spatiotemporal tensors (Gowalla, Porto Taxi, Foursquare NYC). As stated in our Privacy Compliance Statement, distributing these localized mobility manifolds poses severe privacy risks and directly conflicts with GDPR guidelines. While we deeply value end-to-end numerical reproducibility, maintaining strict privacy compliance in this public repository is a mandatory legal and ethical constraint. 

To bridge this gap and facilitate the verification of our algorithmic design, reviewers can initialize the core training and calibration phases using our provided structural templates:

```bash
# This command executes the structural pipeline (Architectural Decoupling & Proxy Calibration) 
# using the configurations reported in our ablation study (Section 5.7).
# Note: It requires user-configured local dataloaders to process actual data.

python train_federated.py \
    --num_clients 100 \
    --global_rounds 100 \
    --local_epochs 3 \
    --r 4 \
    --lam 0.1 \
    --gamma 0.05
