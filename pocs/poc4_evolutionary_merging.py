#!/usr/bin/env python3
"""
PoC 4: Evolutionary Model Merging (0 Gradientes)
Pega dois especialistas parciais derivados da mesma base W0 (Especialista A e B)
e evolui coeficientes por camada usando apenas forward pass (0 gradientes),
superando ambos os modelos pais na tarefa conjunta.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed=101):
    np.random.seed(seed)
    torch.manual_seed(seed)


class MultiLayerMLP(nn.Module):
    def __init__(self, d=32, n_layers=4, n_classes=4):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d, d) for _ in range(n_layers)])
        self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        for layer in self.layers:
            x = x + F.gelu(layer(x))
        return self.head(x)


def make_dataset(seed, n=400):
    rng = torch.Generator().manual_seed(seed)
    # Tarefa A: classes 0, 1 determinadas por features 0..15
    X_A = torch.randn(n, 32, generator=rng)
    y_A = (X_A[:, 0] + 0.8 * X_A[:, 1] - 0.5 * X_A[:, 2] > 0).long()  # {0, 1}
    # Tarefa B: classes 2, 3 determinadas por features 16..31
    X_B = torch.randn(n, 32, generator=rng)
    y_B = 2 + (X_B[:, 16] - 0.7 * X_B[:, 17] + 0.6 * X_B[:, 18] > 0).long()  # {2, 3}
    return (X_A, y_A), (X_B, y_B)


def train_specialist(base_state, X, y, steps=120, lr=0.05):
    model = MultiLayerMLP()
    model.load_state_dict({k: v.clone() for k, v in base_state.items()})
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = F.cross_entropy(model(X), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def eval_joint(state, data_A, data_B):
    model = MultiLayerMLP()
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        acc_A = (model(data_A[0]).argmax(dim=-1) == data_A[1]).float().mean().item()
        acc_B = (model(data_B[0]).argmax(dim=-1) == data_B[1]).float().mean().item()
    return acc_A, acc_B, 0.5 * (acc_A + acc_B)


def merge_by_layer_coeffs(base_state, state_A, state_B, alphas, betas):
    """
    Funde os deltas (tau_A = W_A - W_0, tau_B = W_B - W_0) por grupo de camada:
      W_merged[l] = W_0[l] + alpha_l * tau_A[l] + beta_l * tau_B[l]
    """
    keys = list(base_state.keys())
    # Agrupa por bloco (layers.0..3 + head = 5 grupos)
    groups = ["layers.0", "layers.1", "layers.2", "layers.3", "head"]
    merged = {}
    for k in keys:
        g_idx = next(i for i, g in enumerate(groups) if k.startswith(g))
        tau_a = state_A[k] - base_state[k]
        tau_b = state_B[k] - base_state[k]
        merged[k] = base_state[k] + alphas[g_idx] * tau_a + betas[g_idx] * tau_b
    return merged


def main():
    set_seed(101)
    base_model = MultiLayerMLP()
    base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    (X_A_tr, y_A_tr), (X_B_tr, y_B_tr) = make_dataset(1, n=500)
    (X_A_val, y_A_val), (X_B_val, y_B_val) = make_dataset(2, n=400)

    # Especialistas parciais: 90% tarefa propria + 10% tarefa complementar
    X_specA = torch.cat([X_A_tr, X_B_tr[:50]], dim=0)
    y_specA = torch.cat([y_A_tr, y_B_tr[:50]], dim=0)
    X_specB = torch.cat([X_B_tr, X_A_tr[:50]], dim=0)
    y_specB = torch.cat([y_B_tr, y_A_tr[:50]], dim=0)

    state_A = train_specialist(base_state, X_specA, y_specA, steps=150, lr=0.02)
    state_B = train_specialist(base_state, X_specB, y_specB, steps=150, lr=0.02)

    acc_base = eval_joint(base_state, (X_A_val, y_A_val), (X_B_val, y_B_val))
    acc_A = eval_joint(state_A, (X_A_val, y_A_val), (X_B_val, y_B_val))
    acc_B = eval_joint(state_B, (X_A_val, y_A_val), (X_B_val, y_B_val))

    # Media simples 50/50
    naive_state = merge_by_layer_coeffs(base_state, state_A, state_B, np.ones(5) * 0.5, np.ones(5) * 0.5)
    acc_naive = eval_joint(naive_state, (X_A_val, y_A_val), (X_B_val, y_B_val))

    # Evolutionary Search (1+8)-ES com 0 gradientes (apenas forward pass!)
    rng = np.random.default_rng(7)
    n_groups = 5
    best_coeffs = np.ones(2 * n_groups) * 0.5  # [alphas(5), betas(5)]
    best_score = acc_naive[2]
    best_metrics = acc_naive

    t0 = time.perf_counter()
    generations = 40
    pop_size = 10
    sigma = 0.25
    forward_evals = 0

    for gen in range(generations):
        candidates = [best_coeffs + rng.normal(0, sigma, size=2 * n_groups) for _ in range(pop_size)]
        for c in candidates:
            c_clip = np.clip(c, 0.0, 2.0)
            st = merge_by_layer_coeffs(base_state, state_A, state_B, c_clip[:n_groups], c_clip[n_groups:])
            a, b, joint = eval_joint(st, (X_A_val, y_A_val), (X_B_val, y_B_val))
            forward_evals += 1
            if joint > best_score:
                best_score = joint
                best_coeffs = c_clip
                best_metrics = (a, b, joint)
        sigma *= 0.96
    t_evo_ms = (time.perf_counter() - t0) * 1000.0

    print("=== PoC 4: Evolutionary Model Merging (0 Gradientes) ===")
    print(f"Base W0:                 Acc(A)={acc_base[0]*100:.1f}%, Acc(B)={acc_base[1]*100:.1f}%, Conjunta={acc_base[2]*100:.1f}%")
    print(f"Especialista A (pai):    Acc(A)={acc_A[0]*100:.1f}%, Acc(B)={acc_A[1]*100:.1f}%, Conjunta={acc_A[2]*100:.1f}%")
    print(f"Especialista B (pai):    Acc(A)={acc_B[0]*100:.1f}%, Acc(B)={acc_B[1]*100:.1f}%, Conjunta={acc_B[2]*100:.1f}%")
    print(f"Media Ingenua (0.5/0.5): Acc(A)={acc_naive[0]*100:.1f}%, Acc(B)={acc_naive[1]*100:.1f}%, Conjunta={acc_naive[2]*100:.1f}%")
    print(f"Evolutivo (0 grad, {forward_evals} fwd): Acc(A)={best_metrics[0]*100:.1f}%, Acc(B)={best_metrics[1]*100:.1f}%, Conjunta={best_metrics[2]*100:.1f}%")
    print(f"Tempo de evolucao:       {t_evo_ms:.1f} ms")
    print(f"Alphas evoluidos:        {np.round(best_coeffs[:n_groups], 3).tolist()}")
    print(f"Betas evoluidos:         {np.round(best_coeffs[n_groups:], 3).tolist()}")

    assert best_metrics[2] > acc_A[2] and best_metrics[2] > acc_B[2], "Modelo evoluido deve superar ambos os pais!"
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
