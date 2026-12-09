#!/usr/bin/env python3
"""
PoC 2: Motor Ternario {-1, 0, +1} + LUT (BitNet / T-MAC)
Compara MatMul FP32 vs. Add/Sub/Skip vs. Look-Up Table (4 trits/byte e 5 trits/byte)
em uma camada 512x512, validando erro 0 bit a bit, reducao de memoria (16x-20x vs FP32)
e estimativa de energia sem multiplicadores.
"""

import time
import numpy as np


def pack_4trits_per_byte(W):
    """
    Empacota 4 trits {-1, 0, +1} por byte (base-3: 0..80 <= 255).
    Reducao: 4 pesos x 4 bytes (FP32) = 16 bytes -> 1 byte (16.0x).
    """
    rows, cols = W.shape
    assert cols % 4 == 0
    W_u = (W + 1).astype(np.uint8)  # {-1,0,+1} -> {0,1,2}
    W_4 = W_u.reshape(rows, cols // 4, 4)
    packed = (W_4[:, :, 0] * 27 + W_4[:, :, 1] * 9 + W_4[:, :, 2] * 3 + W_4[:, :, 3]).astype(np.uint8)
    return packed


def pack_5trits_per_byte(W):
    """
    Empacota 5 trits {-1, 0, +1} por byte (base-3: 3^5 = 243 <= 255).
    Reducao: 5 pesos x 4 bytes (FP32) = 20 bytes -> 1 byte (20.0x).
    """
    rows, cols = W.shape
    pad = (5 - (cols % 5)) % 5
    if pad > 0:
        W_pad = np.pad(W, ((0, 0), (0, pad)), constant_values=0)
    else:
        W_pad = W
    W_u = (W_pad + 1).astype(np.uint8)
    n_groups = W_u.shape[1] // 5
    W_5 = W_u.reshape(rows, n_groups, 5)
    packed = (
        W_5[:, :, 0] * 81
        + W_5[:, :, 1] * 27
        + W_5[:, :, 2] * 9
        + W_5[:, :, 3] * 3
        + W_5[:, :, 4]
    ).astype(np.uint8)
    return packed, cols


def build_4trit_lut(x_int8):
    """
    Constroi tabela de lookup para grupos de 4 ativacoes INT8.
    Cada grupo g tem 81 entradas possiveis (combinacoes de 4 trits in {-1, 0, +1}).
    Zero multiplicadores! Apenas somas/subtracoes na construcao da LUT.
    """
    n_groups = len(x_int8) // 4
    x4 = x_int8.astype(np.int32).reshape(n_groups, 4)
    # Gera todas as 81 combinacoes em {-1, 0, +1}^4
    trits = np.array(
        [[t0, t1, t2, t3]
         for t0 in (-1, 0, 1)
         for t1 in (-1, 0, 1)
         for t2 in (-1, 0, 1)
         for t3 in (-1, 0, 1)],
        dtype=np.int32,
    )  # (81, 4)
    # Na pratica em hardware, a LUT e construida por arvore de somas/subtracoes (0 muls).
    # Aqui computamos os valores exatos da LUT de forma vetorizada:
    lut = x4 @ trits.T  # (n_groups, 81) int32
    return lut


def lut_4trit_matvec(packed_w, lut):
    """Executa Y = W @ x via indexacao pura na LUT + acumulacao (0 multiplicadores)."""
    n_groups = packed_w.shape[1]
    group_idx = np.arange(n_groups)[None, :]
    # Indexa (rows, n_groups) na LUT (n_groups, 81) e soma ao longo dos grupos
    gathered = lut[group_idx, packed_w]
    return gathered.sum(axis=1, dtype=np.int32)


def add_sub_skip_matvec(W, x_int8):
    """Executa Y = W @ x apenas com mascaras + soma/subtracao (0 multiplicadores)."""
    x32 = x_int8.astype(np.int32)
    pos_mask = (W == 1)
    neg_mask = (W == -1)
    # Soma apenas elementos +1 e subtrai elementos -1
    y = np.zeros(W.shape[0], dtype=np.int32)
    for r in range(W.shape[0]):
        y[r] = x32[pos_mask[r]].sum() - x32[neg_mask[r]].sum()
    return y


def main():
    rng = np.random.default_rng(1234)
    M, K = 512, 512
    # Pesos ternarios {-1, 0, +1} com ~33% esparsidade
    W_int = rng.choice([-1, 0, 1], size=(M, K), p=[0.33, 0.34, 0.33]).astype(np.int32)
    W_fp32 = W_int.astype(np.float32)

    # Ativacoes INT8 em [-127, 127] (exatas em FP32 pois int8 cabe com 0 perda na mantissa de 24 bits)
    x_int8 = rng.integers(-127, 128, size=(K,), dtype=np.int8)
    x_fp32 = x_int8.astype(np.float32)

    # 1. Baseline FP32 MatMul
    t0 = time.perf_counter()
    for _ in range(50):
        y_fp32 = W_fp32 @ x_fp32
    t_fp32 = (time.perf_counter() - t0) / 50 * 1000.0

    # 2. Add/Sub/Skip (sem multiplicadores)
    t0 = time.perf_counter()
    for _ in range(10):
        y_addsub = add_sub_skip_matvec(W_int, x_int8)
    t_addsub = (time.perf_counter() - t0) / 10 * 1000.0

    # 3. Empacotamento e Motor LUT (4 trits/byte = 16x; 5 trits/byte = 20x)
    packed_4 = pack_4trits_per_byte(W_int)
    packed_5, _ = pack_5trits_per_byte(W_int)

    t0 = time.perf_counter()
    for _ in range(50):
        lut = build_4trit_lut(x_int8)
        y_lut = lut_4trit_matvec(packed_4, lut)
    t_lut = (time.perf_counter() - t0) / 50 * 1000.0

    # Validacao bit a bit (erro 0)
    y_fp32_int = y_fp32.astype(np.int32)
    err_addsub = int(np.max(np.abs(y_fp32_int - y_addsub)))
    err_lut = int(np.max(np.abs(y_fp32_int - y_lut)))
    bit_exact_addsub = np.array_equal(y_fp32_int, y_addsub)
    bit_exact_lut = np.array_equal(y_fp32_int, y_lut)

    # Memoria
    mem_fp32_bytes = W_fp32.nbytes
    mem_4trit_bytes = packed_4.nbytes
    mem_5trit_bytes = packed_5.nbytes
    ratio_4trit = mem_fp32_bytes / mem_4trit_bytes
    ratio_5trit = mem_fp32_bytes / mem_5trit_bytes

    # Estimativa fisica de energia (referencia Horowitz ISSCC, processo 45nm / escalado 7nm):
    # FP32 FMA = 3.7 pJ (mult) + 0.9 pJ (add) = 4.6 pJ/MAC (45nm)
    # INT16 Add = 0.05 pJ, SRAM/LUT read (81x16b) = ~0.2 pJ compartilhado por 4 pesos -> ~0.10 pJ/op efetivo
    n_ops = M * K
    energy_fp32_nj = (n_ops * 4.6) / 1e3  # nJ
    # Em T-MAC 4-trits/byte: 1 LUT lookup + 1 INT16 add a cada 4 pesos = (0.20 + 0.05)/4 = 0.0625 pJ/peso
    # Mais custo de construir a LUT: 128 grupos * 40 adds * 0.05 pJ = 0.256 nJ (desprezivel vs 512 linhas)
    energy_lut_nj = ((n_ops / 4) * (0.20 + 0.05) + (K / 4) * 40 * 0.05) / 1e3
    energy_reduction = energy_fp32_nj / energy_lut_nj

    print("=== PoC 2: Motor Ternario {-1, 0, +1} + LUT (BitNet / T-MAC) ===")
    print(f"Camada testada:            {M}x{K} ({n_ops:,} pesos)")
    print(f"Erro max Add/Sub/Skip:     {err_addsub} (bit-exact: {bit_exact_addsub})")
    print(f"Erro max LUT 4-trit/byte:  {err_lut} (bit-exact: {bit_exact_lut})")
    print(f"Memoria FP32:              {mem_fp32_bytes:,} bytes ({mem_fp32_bytes/1024:.1f} KB)")
    print(f"Memoria 4 trits/byte:      {mem_4trit_bytes:,} bytes ({mem_4trit_bytes/1024:.1f} KB) -> {ratio_4trit:.2f}x reducao")
    print(f"Memoria 5 trits/byte:      {mem_5trit_bytes:,} bytes ({mem_5trit_bytes/1024:.1f} KB) -> {ratio_5trit:.2f}x reducao")
    print(f"Latencia CPU FP32 BLAS:    {t_fp32:.3f} ms")
    print(f"Latencia CPU Add/Sub/Skip: {t_addsub:.3f} ms (loop Python puro)")
    print(f"Latencia CPU LUT 4-trit:   {t_lut:.3f} ms (NumPy gather)")
    print(f"Energia est. FP32 (45nm):  {energy_fp32_nj:.2f} nJ/camada (262,144 muls)")
    print(f"Energia est. T-MAC LUT:    {energy_lut_nj:.2f} nJ/camada (0 muls) -> {energy_reduction:.1f}x menos energia")

    assert bit_exact_addsub and bit_exact_lut
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
