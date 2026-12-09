#!/usr/bin/env python3
"""
PoC 8: Comparacao Caminho 1B (Poda + Ternario) vs. Caminho 2A (Arquitetura Nova do Zero em Ternario)
Treina um professor FP32 e compara a destilacao STE para {-1, 0, +1} nos dois cenarios:
  - Caminho 1B: Professor podado estruturalmente e convertido para STE ternario.
  - Caminho 2A: Arquitetura compacta nativa em ternario treinada do zero via STE.
"""

import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed=2025):
    np.random.seed(seed)
    torch.manual_seed(seed)


def ternary_quantize_ste(w):
    """
    Quantizacao ternaria BitNet b1.58 com Straight-Through Estimator (STE):
    Escala gamma = mean(|W|), W_q = clip(round(W / gamma), -1, 1) * gamma
    """
    gamma = w.abs().mean().clamp(min=1e-5)
    w_scaled = w / gamma
    w_q = torch.clamp(torch.round(w_scaled), -1.0, 1.0)
    # STE: gradiente passa direto
    w_ste = w_scaled + (w_q - w_scaled).detach()
    return w_ste * gamma, w_q


class TernaryLinearSTE(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.05)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    @classmethod
    def from_fp32_linear(cls, linear_layer):
        mod = cls(linear_layer.in_features, linear_layer.out_features, bias=linear_layer.bias is not None)
        with torch.no_grad():
            mod.weight.copy_(linear_layer.weight)
            if linear_layer.bias is not None:
                mod.bias.copy_(linear_layer.bias)
        return mod

    def forward(self, x):
        w_ste, _ = ternary_quantize_ste(self.weight)
        # Quantizacao de ativacao INT8 simetrico com STE
        act_scale = x.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-5) / 127.0
        x_q = torch.clamp(torch.round(x / act_scale), -127.0, 127.0)
        x_ste = x + (x_q * act_scale - x).detach()
        return F.linear(x_ste, w_ste, self.bias)


class BlockNet(nn.Module):
    def __init__(self, d_in=32, d=96, n_blocks=6, n_classes=8, ternary=False):
        super().__init__()
        Lin = TernaryLinearSTE if ternary else nn.Linear
        self.in_proj = Lin(d_in, d)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "fc1": Lin(d, d * 2),
                "fc2": Lin(d * 2, d),
                "norm": nn.LayerNorm(d),
            })
            for _ in range(n_blocks)
        ])
        self.head = Lin(d, n_classes)

    def forward(self, x):
        h = F.gelu(self.in_proj(x))
        for blk in self.blocks:
            res = blk["fc2"](F.gelu(blk["fc1"](blk["norm"](h))))
            h = h + res
        return self.head(h)


def convert_to_ternary(model):
    m = copy.deepcopy(model)
    m.in_proj = TernaryLinearSTE.from_fp32_linear(m.in_proj)
    for blk in m.blocks:
        blk["fc1"] = TernaryLinearSTE.from_fp32_linear(blk["fc1"])
        blk["fc2"] = TernaryLinearSTE.from_fp32_linear(blk["fc2"])
    m.head = TernaryLinearSTE.from_fp32_linear(m.head)
    return m


def make_data(n=2000, d_in=32, n_classes=8, seed=0):
    g_proto = torch.Generator().manual_seed(777)
    prototypes = torch.randn(n_classes, d_in, generator=g_proto) * 1.4
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, n_classes, (n,), generator=g)
    X = prototypes[y] + torch.randn(n, d_in, generator=g) * 0.9
    return X, y


def eval_acc(model, X, y):
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(dim=-1) == y).float().mean().item()


def distill_ste(student, teacher, X_tr, y_tr, X_val, y_val, steps=150, lr=5e-3):
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    T = 2.0
    teacher.eval()
    with torch.no_grad():
        t_logits = teacher(X_tr)

    t0 = time.perf_counter()
    acc_history = []
    for step in range(steps):
        student.train()
        s_logits = student(X_tr)
        loss_kl = F.kl_div(
            F.log_softmax(s_logits / T, dim=-1),
            F.softmax(t_logits / T, dim=-1),
            reduction="batchmean",
        ) * (T * T)
        loss_ce = F.cross_entropy(s_logits, y_tr)
        loss = 0.7 * loss_kl + 0.3 * loss_ce
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) in (30, 60, 100, steps):
            acc_history.append((step + 1, eval_acc(student, X_val, y_val)))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return eval_acc(student, X_val, y_val), elapsed_ms, acc_history


def main():
    set_seed(2025)
    X_tr, y_tr = make_data(2000, seed=10)
    X_val, y_val = make_data(600, seed=20)

    # 1) Professor FP32 (6 blocos)
    teacher = BlockNet(d_in=32, d=96, n_blocks=6, n_classes=8, ternary=False)
    opt_t = torch.optim.AdamW(teacher.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(200):
        loss = F.cross_entropy(teacher(X_tr), y_tr)
        opt_t.zero_grad()
        loss.backward()
        opt_t.step()
    acc_teacher = eval_acc(teacher, X_val, y_val)

    # 2) Caminho 1B: Poda estrutural (6 -> 3 blocos) + Conversao Ternaria + Destilacao STE
    pruned_fp32 = copy.deepcopy(teacher)
    pruned_fp32.blocks = nn.ModuleList([teacher.blocks[0], teacher.blocks[2], teacher.blocks[5]])
    path1b_model = convert_to_ternary(pruned_fp32)
    acc_1b_zeroshot = eval_acc(path1b_model, X_val, y_val)
    acc_1b_final, t_1b_ms, hist_1b = distill_ste(path1b_model, teacher, X_tr, y_tr, X_val, y_val, steps=150, lr=5e-3)

    # 3) Caminho 2A: Arquitetura Nova do Zero em Ternario (3 blocos, d=96) + Destilacao STE
    path2a_model = BlockNet(d_in=32, d=96, n_blocks=3, n_classes=8, ternary=True)
    acc_2a_zeroshot = eval_acc(path2a_model, X_val, y_val)
    acc_2a_final, t_2a_ms, hist_2a = distill_ste(path2a_model, teacher, X_tr, y_tr, X_val, y_val, steps=150, lr=5e-3)

    p_teacher = sum(p.numel() for p in teacher.parameters())
    p_1b = sum(p.numel() for p in path1b_model.parameters())
    p_2a = sum(p.numel() for p in path2a_model.parameters())

    mem_teacher_kb = p_teacher * 4 / 1024.0
    mem_1b_kb = p_1b * 0.25 / 1024.0  # 2 bits/peso empacotado
    mem_2a_kb = p_2a * 0.25 / 1024.0

    print("=== PoC 8: Caminho 1B (Poda + Ternario) vs. Caminho 2A (Ternario do Zero) ===")
    print(f"Professor FP32 (6 blocos):    {p_teacher:,} params | {mem_teacher_kb:.1f} KB | Acc = {acc_teacher*100:.2f}%")
    print(f"Caminho 1B (Poda+Ternario):   {p_1b:,} params | {mem_1b_kb:.1f} KB ({mem_teacher_kb/mem_1b_kb:.1f}x menor)")
    print(f"  Zero-shot = {acc_1b_zeroshot*100:.2f}% -> Pos-STE (150 passos, {t_1b_ms:.1f} ms) = {acc_1b_final*100:.2f}%")
    print(f"  Curva 1B: {[(s, round(a*100, 1)) for s, a in hist_1b]}")
    print(f"Caminho 2A (Zero em Ternario):{p_2a:,} params | {mem_2a_kb:.1f} KB ({mem_teacher_kb/mem_2a_kb:.1f}x menor)")
    print(f"  Zero-shot = {acc_2a_zeroshot*100:.2f}% -> Pos-STE (150 passos, {t_2a_ms:.1f} ms) = {acc_2a_final*100:.2f}%")
    print(f"  Curva 2A: {[(s, round(a*100, 1)) for s, a in hist_2a]}")

    assert acc_1b_final >= 0.80 and acc_2a_final >= 0.80
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
