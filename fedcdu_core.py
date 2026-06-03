import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


# =============================================================================
# Module 1: Structured Representation-Decoupled Architecture
# =============================================================================

class SpatiotemporalBackbone(nn.Module):
    """
    Globally shared domain-invariant backbone W.
    Implementation corresponds to Section 5.1: LSTM supplemented with a self-attention mechanism.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super(SpatiotemporalBackbone, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.attention_weights = nn.Parameter(torch.Tensor(hidden_dim, 1))
        nn.init.xavier_uniform_(self.attention_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len, input_dim)
        lstm_out, _ = self.lstm(x)
        # Self-attention mechanism
        attn_scores = torch.matmul(lstm_out, self.attention_weights).squeeze(-1)
        attn_dist = F.softmax(attn_scores, dim=-1).unsqueeze(-1)
        h_inv = torch.sum(lstm_out * attn_dist, dim=1)
        return h_inv


class LowRankAdapter(nn.Module):
    """
    Client-exclusive low-rank adapter \Delta W_i = A_i B_i.
    Confines heterogeneous privacy features into low-rank subspaces.
    """

    def __init__(self, input_dim: int, seq_len: int, hidden_dim: int = 64, r: int = 4):
        super(LowRankAdapter, self).__init__()
        self.flatten_dim = input_dim * seq_len
        # Down-projection matrix A and Up-projection matrix B
        self.A = nn.Linear(self.flatten_dim, r, bias=False)
        self.B = nn.Linear(r, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.view(x.size(0), -1)
        h_env = self.B(self.A(x_flat))
        return h_env


class VariationalDecouplingLoss(nn.Module):
    """
    Architecture-Aware Variational Mutual Information Upper Bound (VCLUB).
    Corresponds to Eq. (2) in the paper: L_{dec}^{(i)}.
    """

    def __init__(self, hidden_dim: int = 64):
        super(VariationalDecouplingLoss, self).__init__()
        # Variational approximation network q_\phi
        self.mu_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.logvar_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, h_inv: torch.Tensor, h_env: torch.Tensor) -> torch.Tensor:
        # Conditional distribution q_\phi(h_{inv} | h_{env})
        mu = self.mu_net(h_env)
        logvar = self.logvar_net(h_env)

        # log q_\phi(h_{inv} | h_{env}) -> Positive pairs
        log_q_pos = -0.5 * (((h_inv - mu) ** 2) / torch.exp(logvar) + logvar).sum(dim=-1)

        # Negative sampling: shuffle h_env within the same client's manifold (batch)
        batch_size = h_env.size(0)
        shuffle_idx = torch.randperm(batch_size, device=h_env.device)
        h_env_prime = h_env[shuffle_idx]

        mu_prime = self.mu_net(h_env_prime)
        logvar_prime = self.logvar_net(h_env_prime)

        # log q_\phi(h_{inv} | h'_{env}) -> Negative pairs
        log_q_neg = -0.5 * (((h_inv - mu_prime) ** 2) / torch.exp(logvar_prime) + logvar_prime).sum(dim=-1)

        # Eq. 2: Upper bound minimization
        l_dec = (log_q_pos - log_q_neg).mean()
        return l_dec


# =============================================================================
# Module 2: Communication-Efficient Active Auditing (Trapdoor)
# =============================================================================

class MaximumEntropyAuditor:
    """
    Active auditing mechanisms including adversarial trapdoor synthesis
    and stop-gradient constraint (Eq. 6, Eq. 7).
    """

    @staticmethod
    def synthesize_trapdoor(backbone: nn.Module, classifier: nn.Module, input_shape: Tuple, steps: int = 50,
                            lr: float = 0.05) -> torch.Tensor:
        """
        Adversarial Maximum-Entropy Anchoring (Eq. 6).
        Synthesizes v_trap by maximizing the predictive Shannon entropy of the frozen backbone.
        """
        backbone.eval()
        classifier.eval()

        # Initialize v_trap in the null-knowledge space
        v_trap = torch.randn(input_shape, requires_grad=True)
        optimizer_v = torch.optim.Adam([v_trap], lr=lr)

        for _ in range(steps):
            optimizer_v.zero_grad()
            h_inv = backbone(v_trap)
            logits = classifier(h_inv)
            probs = F.softmax(logits, dim=-1)

            # Shannon Entropy H_{ent} = - \sum p * \log(p)
            # Maximize entropy -> Minimize negative entropy
            entropy = -(probs * torch.log(probs + 1e-9)).sum(dim=-1).mean()
            loss = -entropy
            loss.backward()
            optimizer_v.step()

        backbone.train()
        classifier.train()
        return v_trap.detach()

    @staticmethod
    def compute_auditing_loss(backbone: nn.Module, adapter: nn.Module, classifier: nn.Module,
                              v_trap: torch.Tensor, y_trap: torch.Tensor) -> torch.Tensor:
        """
        Auditing Loss with Stop-Gradient Operator (Eq. 7).
        sg(W) explicitly encodes the associative memory into the distinct subspace A_k B_k.
        """
        # Stop-gradient on backbone: sg(W)
        with torch.no_grad():
            h_inv_sg = backbone(v_trap)

        h_env_trap = adapter(v_trap)
        logits_audit = classifier(h_inv_sg + h_env_trap)

        l_audit = F.cross_entropy(logits_audit, y_trap)
        return l_audit


# =============================================================================
# Module 3: Analytical Scrubbing & Zero-Wakeup Proxy Calibration (Server-Side)
# =============================================================================

class ZeroWakeupCalibrator:
    """
    Server-side operations for O(1) federated unlearning.
    Handles the Decoupling-Induced Block-Diagonal Hessian and closed-form proxy calibration (Eq. 4, Eq. 5).
    """

    def __init__(self, global_backbone: nn.Module):
        self.backbone = global_backbone
        self.hessian_proxy_inv: Dict[str, torch.Tensor] = {}

    def cache_block_diagonal_hessian_inverse(self, dataloader, classifier: nn.Module, damping: float = 1e-3):
        """
        Approximates \tilde{\mathcal{H}}_W^{-1} using the Empirical Fisher Information Matrix (EFIM).
        Strictly limits inversion to the backbone subspace W due to structural decoupling (Eq. 4).
        """
        self.backbone.eval()
        fisher_diag = {n: torch.zeros_like(p) for n, p in self.backbone.named_parameters()}
        num_samples = 0

        for x, y in dataloader:  # Dataloader uses server's small global proxy dataset
            self.backbone.zero_grad()
            h_inv = self.backbone(x)
            logits = classifier(h_inv)
            loss = F.cross_entropy(logits, y)
            loss.backward()

            with torch.no_grad():
                for n, p in self.backbone.named_parameters():
                    if p.grad is not None:
                        fisher_diag[n] += p.grad.data ** 2
            num_samples += 1

        # Invert the diagonal elements with Tikhonov damping for numerical stability
        for n in fisher_diag.keys():
            self.hessian_proxy_inv[n] = 1.0 / ((fisher_diag[n] / num_samples) + damping)

        self.backbone.train()

    def calibrate_backbone(self, target_grad: Dict[str, torch.Tensor], p_k: float):
        """
        Closed-form proxy calibration rule (Eq. 5).
        Transforms W^* -> W^u without arousing offline clients.

        Args:
            target_grad: \nabla_W \mathcal{L}_k(W^* \oplus A_k^* B_k^*) provided by the leaving client.
            p_k: Data weight of the target client (|D_k| / |D|).
        """
        if not self.hessian_proxy_inv:
            raise ValueError("Hessian proxy inverse must be cached before calibration.")

        scaling_factor = p_k / (1.0 - p_k)

        with torch.no_grad():
            for n, p in self.backbone.named_parameters():
                if n in target_grad and n in self.hessian_proxy_inv:
                    # Eq. 5 implementation: W^u = W^* + (p_k / 1 - p_k) * H_W^{-1} * \nabla_W
                    calibration_step = scaling_factor * self.hessian_proxy_inv[n] * target_grad[n]
                    p.add_(calibration_step)