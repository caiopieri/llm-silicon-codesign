#!/usr/bin/env python3
"""
Etapa 4: Co-Simulacao Ponta a Ponta (Pesos Reais da GPU -> Verilog RTL)
Carrega o recorte real de pesos ternarios exportado na Etapa 3 (cosim_sample.json),
converte para .hex ($readmemh), executa no pipeline RTL completo da Etapa 2 (iverilog/vvp)
e comprova match 100% bit a bit entre a saida do PyTorch/NumPy e a saida do Verilog.
"""

import json
import subprocess
from pathlib import Path
import numpy as np


def encode_trit(v: int) -> int:
    if v == 1:
        return 1  # 2'b01
    if v == -1:
        return 2  # 2'b10
    return 0      # 2'b00


def msb_pos_24(val: int) -> int:
    if val <= 0:
        return 0
    return int(val).bit_length() - 1


def main():
    sample_path = Path("results/exported_ternary/cosim_sample.json")
    assert sample_path.exists(), f"Arquivo {sample_path} nao encontrado! Rode a Etapa 3 primeiro."

    with open(sample_path) as f:
        sample = json.load(f)

    W = np.array(sample["w_16x16"], dtype=np.int32)  # (16, 16) in {-1, 0, +1}
    x = np.array(sample["x_16"], dtype=np.int32)     # (16,) in INT8

    # 1. Referencia exata PyTorch/NumPy (inteira, 0 multiplicadores)
    y_golden = (W @ x).astype(np.int32)  # (16,)

    # Referencia exata do estagio nao-linear (ReLU -> MSB Shift-Norm -> INT8 Sat) por grupo de 4 linhas
    nl_golden = np.zeros(16, dtype=np.int32)
    shifts_golden = []
    for rg in range(4):
        grp = y_golden[rg * 4 : (rg + 1) * 4]
        relu = np.maximum(0, grp)
        mx = int(np.max(relu))
        msb = msb_pos_24(mx)
        shift = max(0, msb - 6)
        shifts_golden.append(shift)
        normed = relu >> shift
        nl_golden[rg * 4 : (rg + 1) * 4] = np.clip(normed, 0, 127)

    # 2. Exporta .hex para $readmemh do Verilog
    out_dir = Path("results/exported_ternary")
    # Pesos empacotados em 16 palavras de 32 bits (4 row-groups x 4 k-tiles)
    # Cada palavra de 32 bits: 4 linhas x 4 colunas x 2 bits
    w_hex_lines = []
    for rg in range(4):
        for kt in range(4):
            word32 = 0
            for r in range(4):
                row_byte = 0
                for c in range(4):
                    code = encode_trit(int(W[rg * 4 + r, kt * 4 + c]))
                    row_byte |= (code << (c * 2))
                word32 |= (row_byte << (r * 8))
            w_hex_lines.append(f"{word32:08x}")

    (out_dir / "cosim_weights.hex").write_text("\n".join(w_hex_lines) + "\n")
    (out_dir / "cosim_inputs.hex").write_text("\n".join(f"{(int(v) & 0xff):02x}" for v in x) + "\n")
    (out_dir / "cosim_golden_y.hex").write_text("\n".join(f"{(int(v) & 0xffffff):06x}" for v in y_golden) + "\n")
    (out_dir / "cosim_golden_nl.hex").write_text("\n".join(f"{(int(v) & 0xff):02x}" for v in nl_golden) + "\n")

    # 3. Compila e executa no iverilog / vvp
    cmd_compile = [
        "iverilog", "-g2012", "-o", "/tmp/tb_cosim_etapa4.vvp",
        "rtl/symbolic_router_pg.v",
        "rtl/ternary_lut_tile_4x4.v",
        "rtl/nonlinear_pipeline.v",
        "rtl/ternary_npu_top.v",
        "rtl/tb_cosim_etapa4.v",
    ]
    subprocess.run(cmd_compile, check=True)
    vvp_res = subprocess.run(["vvp", "/tmp/tb_cosim_etapa4.vvp"], check=True, capture_output=True, text=True)

    report = [
        "=== Etapa 4: Co-Simulacao Ponta a Ponta (Pesos Reais GPU -> Verilog RTL) ===",
        f"Camada GPU origem: {sample['layer_name']} (gamma={sample['gamma']:.6f})",
        f"Recorte testado:   16x16 pesos ternarios ({np.count_nonzero(W)}/256 nao-zeros)",
        f"Saida PyTorch/NumPy Linear (16): {y_golden.tolist()}",
        f"Shifts MSB Shift-Norm (4 tiles): {shifts_golden}",
        f"Saida PyTorch/NumPy NL INT8 (16): {nl_golden.tolist()}",
        "--- Saida iverilog / vvp ---",
        vvp_res.stdout.strip(),
    ]
    out_text = "\n".join(report)
    Path("results/etapa4_cosim.log").write_text(out_text + "\n")
    print(out_text)


if __name__ == "__main__":
    main()
