#!/usr/bin/env python3
"""
PoC 6: Poda Estrutural + Destilacao Curta
Mede similaridade cosseno entrada/saida em uma rede residual de 6 blocos,
poda ~50% dos blocos (3 de 6) e recupera a acuracia via destilacao curta de logits.
"""

import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed=77):
    np.random.seed(seed)
    torch.manual_seed(seed)


class ResidualBlock(nn.Module):
    def __init__(self, d=64, scale=1.0):
        super().__init__()
        self.fc1 = nn.Linear(d, d * 2)
        self.fc2 = nn.Linear(d * 2, d)
        self.norm = nn.LayerNorm(d)
        self.scale = scale

    def forward(self, x):
        h = self.fc2(F.gelu(self.fc1(self.norm(x))))
        return x + self.scale * h


class SixBlockResNet(nn.Module):
    def __init__(self, d_in=24, d=64, n_blocks=6, n_classes=6):
        super().__init__()
        self.in_proj = nn.Linear(d_in, d)
        # Blocos com diferentes niveis de contribuicao residual (simulando redundancia realista)
        self.blocks = nn.ModuleList([ResidualBlock(d, scale=1.0) for _ in range(n_blocks)])
        self.head = nn.Linear(d, n_classes)

    def forward(self, x, active_mask=None, return_block_cos=False):
        h = self.in_proj(x)
        cos_sims = []
        for idx, blk in enumerate(self.blocks):
            if active_mask is not None and not active_mask[idx]:
                continue
            h_next = blk(h)
            if return_block_cos:
                cos = F.cosine_similarity(h, h_next, dim=-1).mean().item()
                cos_sims.append((idx, cos))
            h = h_next
        logits = self.head(h)
        if return_block_cos:
            return logits, cos_sims
        return logits


def make_classification_data(n=1200, d_in=24, n_classes=6, seed=0):
    g_proto = torch.Generator().manual_seed(999)
    prototypes = torch.randn(n_classes, d_in, generator=g_proto) * 1.4
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, n_classes, (n,), generator=g)
    X = prototypes[y] + torch.randn(n, d_in, generator=g) * 0.9
    return X, y


def evaluate(model, X, y, active_mask=None):
    model.eval()
    with torch.no_grad():
        logits = model(X, active_mask=active_mask)
        acc = (logits.argmax(dim=-1) == y).float().mean().item()
    return acc


def main():
    set_seed(77)
    X_tr, y_tr = make_classification_data(1500, seed=1)
    X_val, y_val = make_classification_data(500, seed=2)

    teacher = SixBlockResNet(d_in=24, d=64, n_blocks=6, n_classes=6)
    opt = torch.optim.AdamW(teacher.parameters(), lr=3e-3, weight_decay=1e-4)

    # Regularizacao leve na norma residual dos blocos intermediarios para refletir
    # o fenomeno de redundancia de camadas profundas observado em LLMs
    for step in range(180):
        logits = teacher(X_tr)
        loss = F.cross_entropy(logits, y_tr)
        # Penaliza leve redundancia nos blocos 2, 3, 4
        reg = sum(p.pow(2).mean() for i in (2, 3, 4) for p in teacher.blocks[i].parameters())
        (loss + 0.02 * reg).backward()
        opt.step()
        opt.zero_grad()

    acc_teacher = evaluate(teacher, X_val, y_val)

    # Mede similaridade cosseno entrada/saida de cada bloco
    teacher.eval()
    with torch.no_grad():
        _, cos_sims = teacher(X_val, return_block_cos=True)

    # Poda os 3 blocos mais redundantes (maior cosine similarity entrada/saida) -> ~50% (3 de 6)
    sorted_by_redundancy = sorted(cos_sims, key=lambda t: t[1], reverse=True)
    pruned_indices = sorted([idx for idx, _ in sorted_by_redundancy[:3]])
    active_mask = [i not in pruned_indices for i in range(6)]

    # Cria modelo podado fisico (apenas 3 blocos)
    student = copy.deepcopy(teacher)
    student.blocks = nn.ModuleList([b for i, b in enumerate(teacher.blocks) if active_mask[i]])

    acc_pruned_zeroshot = evaluate(student, X_val, y_val)

    # Destilacao curta de logits (KL-Divergence contra o professor)
    t0 = time.perf_counter()
    opt_s = torch.optim.AdamW(student.parameters(), lr=3e-3)
    T = 2.0
    distill_steps = 60
    teacher.eval()
    with torch.no_grad():
        teacher_logits = teacher(X_tr)

    student.train()
    for _ in range(distill_steps):
        s_logits = student(X_tr)
        loss_kl = F.kl_div(
            F.log_softmax(s_logits / T, dim=-1),
            F.softmax(teacher_logits / T, dim=-1),
            reduction="batchmean",
        ) * (T * T)
        loss_ce = F.cross_entropy(s_logits, y_tr)
        loss = 0.7 * loss_kl + 0.3 * loss_ce
        opt_s.zero_grad()
        loss.backward()
        opt_s.step()
    t_distill_ms = (time.perf_counter() - t0) * 1000.0

    acc_pruned_distilled = evaluate(student, X_val, y_val)

    params_teacher = sum(p.numel() for p in teacher.parameters())
    params_student = sum(p.numel() for p in student.parameters())

    print("=== PoC 6: Poda Estrutural + Destilacao Curta ===")
    print("Similaridade Cosseno Entrada/Saida por Bloco:")
    for idx, c in cos_sims:
        tag = " [PODADO]" if idx in pruned_indices else " [MANTIDO]"
        print(f"  Bloco {idx}: cos = {c:.5f}{tag}")
    print(f"Parametros Professor (6 blocos): {params_teacher:,}")
    print(f"Parametros Aluno (3 blocos):     {params_student:,} (-{100*(1 - params_student/params_teacher):.1f}%)")
    print(f"Acuracia Professor:              {acc_teacher*100:.2f}%")
    print(f"Acuracia Podado Zero-Shot:       {acc_pruned_zeroshot*100:.2f}%")
    print(f"Acuracia Podado Pos-Destilacao:  {acc_pruned_distilled*100:.2f}% ({distill_steps} passos, {t_distill_ms:.1f} ms)")

    assert acc_pruned_distilled >= acc_pruned_zeroshot
    assert acc_pruned_distilled >= acc_teacher - 0.03
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
