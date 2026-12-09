#!/usr/bin/env python3
"""
PoC 3: Micro-Hypernetwork + Cirurgia Algebrica (Task Arithmetic & SVD)
1) Prova sintese de adaptadores LoRA (Delta-W = B @ A) em 1 forward pass vs. SGD tradicional.
2) Demonstra Task Arithmetic (fusao, negacao) e ablacao ortogonal via SVD
   zerando um subespaco de uma tarefa sem degradar a outra tarefa.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)


class MicroHypernetwork(nn.Module):
    """
    Recebe um embedding de tarefa (task_desc) e sintetiza diretamente
    os fatores LoRA (A in R^{r x d_in}, B in R^{d_out x r}) em 1 forward pass.
    """

    def __init__(self, task_dim=16, d_in=32, d_out=32, rank=4):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.net = nn.Sequential(
            nn.Linear(task_dim, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.head_A = nn.Linear(128, rank * d_in)
        self.head_B = nn.Linear(128, d_out * rank)

    def forward(self, task_emb):
        h = self.net(task_emb)
        A = self.head_A(h).view(-1, self.rank, self.d_in)
        B = self.head_B(h).view(-1, self.d_out, self.rank)
        return torch.bmm(B, A)  # Delta-W: (batch, d_out, d_in)


def part1_hypernet_vs_sgd():
    set_seed(42)
    d_in, d_out, rank, task_dim = 32, 32, 4, 16
    W0 = torch.randn(d_out, d_in) * 0.2

    # Familia de tarefas parametrizada por vetor z -> alvo LoRA Delta-W*(z)
    proj_A = torch.randn(task_dim, rank * d_in) * 0.15
    proj_B = torch.randn(task_dim, d_out * rank) * 0.15

    def sample_task(z):
        A_true = (z @ proj_A).view(rank, d_in)
        B_true = (z @ proj_B).view(d_out, rank)
        return B_true @ A_true

    hypernet = MicroHypernetwork(task_dim, d_in, d_out, rank)
    opt = torch.optim.Adam(hypernet.parameters(), lr=3e-3)

    # Meta-treino rapido da micro-hypernetwork em tarefas sinteticas
    for _ in range(900):
        z = torch.randn(64, task_dim)
        dw_gt = torch.stack([sample_task(zi) for zi in z])
        dw_pred = hypernet(z)
        loss = F.mse_loss(dw_pred, dw_gt)
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Teste em tarefa inedita: Hypernet (1 forward pass) vs SGD tradicional (200 passos)
    z_test = torch.randn(1, task_dim)
    dw_true = sample_task(z_test[0])
    W_target = W0 + dw_true

    X_eval = torch.randn(128, d_in)
    Y_eval = X_eval @ W_target.T

    # 1) Hypernetwork: 1 forward pass (0 passos de gradiente no teste!)
    t0 = time.perf_counter()
    with torch.no_grad():
        dw_hyper = hypernet(z_test)[0]
        Y_hyper = X_eval @ (W0 + dw_hyper).T
        mse_hyper = F.mse_loss(Y_hyper, Y_eval).item()
    t_hyper_ms = (time.perf_counter() - t0) * 1000.0

    # 2) SGD tradicional para adaptar LoRA (A, B) na mesma tarefa
    X_train = torch.randn(64, d_in)
    Y_train = X_train @ W_target.T
    A_sgd = nn.Parameter(torch.randn(rank, d_in) * 0.01)
    B_sgd = nn.Parameter(torch.zeros(d_out, rank))
    opt_sgd = torch.optim.SGD([A_sgd, B_sgd], lr=0.05, momentum=0.9)

    t0 = time.perf_counter()
    sgd_steps = 200
    for _ in range(sgd_steps):
        dw_sgd = B_sgd @ A_sgd
        loss = F.mse_loss(X_train @ (W0 + dw_sgd).T, Y_train)
        opt_sgd.zero_grad()
        loss.backward()
        opt_sgd.step()
    t_sgd_ms = (time.perf_counter() - t0) * 1000.0
    with torch.no_grad():
        mse_sgd = F.mse_loss(X_eval @ (W0 + B_sgd @ A_sgd).T, Y_eval).item()

    return mse_hyper, t_hyper_ms, mse_sgd, t_sgd_ms, sgd_steps


def part2_task_arithmetic_and_svd_ablation():
    """
    Duas tarefas vivendo em subespacos distintos (A nos dims 0..15, B nos dims 16..31)
    com base W0 compartilhada. Testamos:
      - Fusao (W0 + tau_A + tau_B)
      - Negacao (W0 + tau_A + tau_B - tau_A = W0 + tau_B)
      - Ablacao ortogonal via SVD: removemos o subespaco dominante de tau_A da matriz fundida
        sem degradar a tarefa B!
    """
    set_seed(7)
    d = 32
    W0 = torch.eye(d) * 0.5

    # Subespacos ortogonais para Tarefa A e Tarefa B
    # Tarefa A atua no subespaco S_A (primeiras 16 dims), Tarefa B em S_B (ultimas 16 dims)
    U_rand, _ = torch.linalg.qr(torch.randn(d, d))
    S_A = U_rand[:, :8]   # 8 direcoes ortonormais para Tarefa A
    S_B = U_rand[:, 8:16] # 8 direcoes ortonormais para Tarefa B

    # Vetores de tarefa (task vectors) LoRA rank-4
    tau_A = S_A @ (torch.randn(8, 8) * 1.2) @ S_A.T
    tau_B = S_B @ (torch.randn(8, 8) * 1.2) @ S_B.T

    # Dados de avaliacao
    X_A = torch.randn(256, d) @ S_A @ S_A.T
    Y_A = X_A @ (W0 + tau_A).T
    X_B = torch.randn(256, d) @ S_B @ S_B.T
    Y_B = X_B @ (W0 + tau_B).T

    def eval_mse(W):
        with torch.no_grad():
            err_a = F.mse_loss(X_A @ W.T, Y_A).item()
            err_b = F.mse_loss(X_B @ W.T, Y_B).item()
        return err_a, err_b

    err_base_a, err_base_b = eval_mse(W0)
    W_fused = W0 + tau_A + tau_B
    err_fused_a, err_fused_b = eval_mse(W_fused)

    # Negacao algebrica: -tau_A
    W_neg = W_fused - tau_A
    err_neg_a, err_neg_b = eval_mse(W_neg)

    # Cirurgia SVD: calcula SVD do delta fundido (W_fused - W0) e projeta/zera
    # o subespaco associado a tarefa A (identificado via alinhamento com S_A)
    delta = W_fused - W0
    U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
    # Mede energia de cada vetor singular no subespaco de A
    proj_energy_A = torch.sum((U.T @ S_A) ** 2, dim=1)
    # Zera valores singulares cujo subespaco pertence majoritariamente a tarefa A
    S_ablated = S.clone()
    ablated_count = 0
    for idx in range(len(S)):
        if proj_energy_A[idx] > 0.5:
            S_ablated[idx] = 0.0
            ablated_count += 1
    delta_ablated = U @ torch.diag(S_ablated) @ Vh
    W_svd_ablated = W0 + delta_ablated
    err_svd_a, err_svd_b = eval_mse(W_svd_ablated)

    return {
        "base": (err_base_a, err_base_b),
        "fused": (err_fused_a, err_fused_b),
        "negated": (err_neg_a, err_neg_b),
        "svd_ablated": (err_svd_a, err_svd_b),
        "ablated_singular_values": ablated_count,
    }


def main():
    mse_hyper, t_hyper_ms, mse_sgd, t_sgd_ms, sgd_steps = part1_hypernet_vs_sgd()
    res = part2_task_arithmetic_and_svd_ablation()

    print("=== PoC 3: Micro-Hypernetwork + Cirurgia Algebrica (Task Arithmetic & SVD) ===")
    print("[Parte 1: Sintese LoRA 1-Forward-Pass vs SGD Tradicional]")
    print(f"  Hypernetwork (1 forward, 0 grad): MSE = {mse_hyper:.6f} | Tempo = {t_hyper_ms:.3f} ms")
    print(f"  SGD Tradicional ({sgd_steps} passos):    MSE = {mse_sgd:.6f} | Tempo = {t_sgd_ms:.3f} ms")
    print(f"  Speedup na adaptacao:             {t_sgd_ms / max(t_hyper_ms, 1e-6):.1f}x")

    print("\n[Parte 2: Task Arithmetic & Ablacao Ortogonal via SVD]")
    print(f"  Base W0:                 MSE(A)={res['base'][0]:.6f}, MSE(B)={res['base'][1]:.6f}")
    print(f"  Fusao (W0+tA+tB):        MSE(A)={res['fused'][0]:.6f}, MSE(B)={res['fused'][1]:.6f}")
    print(f"  Negacao (Fusao - tA):    MSE(A)={res['negated'][0]:.6f}, MSE(B)={res['negated'][1]:.6f}")
    print(f"  Ablacao SVD ({res['ablated_singular_values']} SVs zerados): MSE(A)={res['svd_ablated'][0]:.6f}, MSE(B)={res['svd_ablated'][1]:.6f}")

    assert mse_hyper < 0.05, "Hypernetwork deve sintetizar LoRA com baixo erro"
    assert res["fused"][0] < 1e-5 and res["fused"][1] < 1e-5
    assert res["svd_ablated"][0] > 0.1 * res["base"][0]  # Tarefa A esquecida
    assert res["svd_ablated"][1] < 1e-5  # Tarefa B intacta!
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
