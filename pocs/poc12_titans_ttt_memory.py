#!/usr/bin/env python3
"""
Etapa 9 (PoC 12): Test-Time Training (Titans / Fast-Weight Memory) em Inferencia
Compara um modelo estatico congelado vs. um modulo de memoria neural rapida (Titans/TTT)
que atualiza seus pesos rapidos M_t online em tempo de inferencia (1 passo de gradiente por
evento de surpresa), mantendo o backbone lento 100% congelado.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TitansTTTBlock(nn.Module):
    """
    Backbone lento (congelado) + Memoria Neural Rapida M_t
    atualizada em tempo de inferencia via Test-Time Training (regra de surpresa).
    """

    def __init__(self, d_in=8, d_mem=16, n_classes=4):
        super().__init__()
        # Backbone lento ortonormal congelado (preserva geometria da entrada)
        self.slow_encoder = nn.Linear(d_in, d_mem, bias=False)
        nn.init.orthogonal_(self.slow_encoder.weight)
        self.M_init = nn.Parameter(torch.zeros(n_classes, d_mem))

    def forward_with_memory(self, x, M):
        h = self.slow_encoder(x)
        return F.linear(h, M)


def generate_drifting_stream(seed=42, steps_per_regime=120, n_regimes=3, d_in=8, n_classes=4):
    rng = np.random.default_rng(seed)
    stream_x = []
    stream_y = []
    for _ in range(n_regimes):
        W_rule = rng.normal(0, 1.5, size=(d_in, n_classes))
        for _ in range(steps_per_regime):
            x = rng.normal(0, 1.0, size=(d_in,))
            y = int(np.argmax(x @ W_rule))
            stream_x.append(x)
            stream_y.append(y)
    return (
        torch.tensor(np.array(stream_x), dtype=torch.float32),
        torch.tensor(np.array(stream_y), dtype=torch.long),
    )


def main():
    torch.manual_seed(42)
    d_in, d_mem, n_classes = 8, 16, 4
    steps_per_regime = 120
    model = TitansTTTBlock(d_in=d_in, d_mem=d_mem, n_classes=n_classes)
    for p in model.parameters():
        p.requires_grad = False

    X_stream, Y_stream = generate_drifting_stream(
        seed=42, steps_per_regime=steps_per_regime, n_regimes=3, d_in=d_in, n_classes=n_classes
    )
    T_total = X_stream.shape[0]

    # 1) Baseline Estatico (sem TTT)
    static_correct = 0
    with torch.no_grad():
        for t in range(T_total):
            logits = model.forward_with_memory(X_stream[t : t + 1], model.M_init)
            if int(logits.argmax(dim=-1).item()) == int(Y_stream[t].item()):
                static_correct += 1

    # 2) Titans / Test-Time Training (atualiza M_t online via 1 passo de gradiente por surpresa)
    M = model.M_init.detach().clone().requires_grad_(True)
    ttt_lr = 0.55
    ttt_correct = 0
    regime_acc = {0: 0, 1: 0, 2: 0}

    t0 = time.perf_counter()
    for t in range(T_total):
        xt = X_stream[t : t + 1]
        yt = Y_stream[t : t + 1]

        logits = model.forward_with_memory(xt, M)
        pred = int(logits.argmax(dim=-1).item())
        is_ok = int(pred == int(yt.item()))
        ttt_correct += is_ok
        regime_acc[t // steps_per_regime] += is_ok

        # Atualizacao de surpresa Titans (Test-Time Training em 1 passo, backbone lento congelado)
        loss = F.cross_entropy(logits, yt)
        (g_M,) = torch.autograd.grad(loss, [M])
        with torch.no_grad():
            M = (0.985 * M - ttt_lr * g_M).detach().requires_grad_(True)
    t_ttt_ms = (time.perf_counter() - t0) * 1000.0

    acc_static = 100.0 * static_correct / T_total
    acc_ttt = 100.0 * ttt_correct / T_total

    print("=== Etapa 9 (PoC 12): Test-Time Training (Titans / Fast-Weight Memory) ===")
    print(f"Stream nao-estacionario:   {T_total} passos (3 mudancas bruscas de regime)")
    print(f"Atualizacoes no backbone:  0 (backbone lento 100% congelado)")
    print(f"Modelo Estatico (sem TTT): {static_correct}/{T_total} ({acc_static:.2f}%)")
    print(f"Titans / TTT (1 passo/tok):{ttt_correct}/{T_total} ({acc_ttt:.2f}%) | Tempo: {t_ttt_ms:.1f} ms")
    print(f"  Acuracia por regime:     R0={regime_acc[0]/steps_per_regime*100:.1f}%, R1={regime_acc[1]/steps_per_regime*100:.1f}%, R2={regime_acc[2]/steps_per_regime*100:.1f}%")
    print(f"Ganho Titans/TTT vs Estatico: +{acc_ttt - acc_static:.2f} pp")

    assert acc_ttt > acc_static + 30.0
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
