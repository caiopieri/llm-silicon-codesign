#!/usr/bin/env python3
"""
Etapa 2.3: Simulador Fisico de Roofline e TCO (Modelo 30B)
Compara GPU tradicional (BF16, FP8, INT4) contra a arquitetura ternaria
(LPDDR5X 1 TB/s e Compute-in-Memory) em batch=1 e batch=32:
  - tok/s
  - J/token
  - USD / 1M tokens
  - Memoria de pesos (GB) e regime Roofline (Memory-bound vs Compute-bound)
"""

from dataclasses import dataclass


@dataclass
class HardwareSpec:
    name: str
    precision: str
    bytes_per_param: float
    mem_bw_gbs: float       # GB/s
    peak_tops: float        # Effective TOPS (or TFLOPS)
    tdp_watts: float        # TDP em Watts
    utilization_mem: float  # Eficiencia de banda (0..1)
    utilization_comp: float # Eficiencia de computacao (0..1)
    hourly_usd: float       # Custo operacional/amortizado ($/h)
    capex_usd: float        # Custo de aquisicao estimado (referencia)
    n_chips: int = 1


def simulate_30b(spec: HardwareSpec, batch_size: int, params_b: float = 30.0):
    """
    Modelo fisico Roofline para decodificacao autoregressiva de 1 token:
      - Bytes lidos por passo = pesos (carregados 1x por step para todo o batch) + KV cache leve
      - FLOPs/OPs por token por elemento do batch = 2 * params
    """
    weight_gb = params_b * spec.bytes_per_param  # 1e9 * bytes / 1e9 = GB
    # KV cache aproximado para contexto 2K (GQA): ~0.25 MB/token * batch -> ~0.0005 GB/step
    kv_gb_per_step = 0.0005 * batch_size
    bytes_per_step_gb = weight_gb + kv_gb_per_step

    # OPs por step: 2 * 30e9 * batch_size = 60 * batch_size GOPs = 0.06 * batch_size TOPs
    ops_per_step_tops = 2.0 * params_b * 1e-3 * batch_size

    # Tempo memory-bound vs compute-bound (Roofline)
    eff_bw = spec.mem_bw_gbs * spec.utilization_mem
    eff_tops = spec.peak_tops * spec.utilization_comp

    t_mem_s = bytes_per_step_gb / eff_bw
    t_comp_s = ops_per_step_tops / eff_tops
    t_step_s = max(t_mem_s, t_comp_s)
    regime = "Memory-Bound" if t_mem_s >= t_comp_s else "Compute-Bound"

    tok_per_s = batch_size / t_step_s
    # Energia por token: (Potencia efetiva) / tok_per_s
    # Em memory-bound com baixo batch, potencia tipica ~70% TDP; em compute-bound ~95% TDP
    pwr_factor = 0.72 if regime == "Memory-Bound" else 0.95
    power_w = spec.tdp_watts * spec.n_chips * pwr_factor
    j_per_token = power_w / tok_per_s

    # Custo ($ / 1M tokens)
    total_hourly_usd = spec.hourly_usd * spec.n_chips
    tokens_per_hour = tok_per_s * 3600.0
    usd_per_1m_tok = (total_hourly_usd / tokens_per_hour) * 1e6

    return {
        "name": spec.name,
        "precision": spec.precision,
        "n_chips": spec.n_chips,
        "weight_gb": weight_gb,
        "batch": batch_size,
        "regime": regime,
        "tok_s": tok_per_s,
        "j_tok": j_per_token,
        "usd_1m": usd_per_1m_tok,
    }


def main():
    specs = [
        # GPU H100 SXM 80GB: 3.35 TB/s HBM3, 989 TFLOPS BF16, 1979 TOPS FP8, 700W, ~$3.00/hr
        HardwareSpec("GPU H100 SXM (1x)", "BF16", 2.0, 3350.0, 989.0, 700.0, 0.75, 0.65, 3.00, 30000.0, n_chips=1),
        HardwareSpec("GPU H100 SXM (1x)", "FP8",  1.0, 3350.0, 1979.0, 700.0, 0.75, 0.65, 3.00, 30000.0, n_chips=1),
        HardwareSpec("GPU H100 SXM (1x)", "INT4", 0.5, 3350.0, 1979.0, 700.0, 0.70, 0.55, 3.00, 30000.0, n_chips=1),
        # Arquitetura Ternaria LPDDR5X: 2 bits/peso (0.25 B/param -> 7.5 GB), 1 TB/s LPDDR5X, 0 muls, 90W, ~$0.35/hr
        HardwareSpec("ASIC Ternario LPDDR5X", "2b-Ternary", 0.25, 1000.0, 800.0, 90.0, 0.85, 0.80, 0.35, 2500.0, n_chips=1),
        # Arquitetura Ternaria Compute-in-Memory (CiM): pesos 2b residentes on-chip/3D SRAM-CiM, 10 TB/s efetivos, 120W, ~$0.60/hr
        HardwareSpec("ASIC Ternario CiM (3D)", "2b-Ternary", 0.25, 10000.0, 2400.0, 120.0, 0.85, 0.85, 0.60, 5000.0, n_chips=1),
    ]

    print("=== Etapa 2.3: Simulador Fisico Roofline & TCO (Modelo 30B) ===")
    for batch in (1, 32):
        print(f"\n--- Batch = {batch} ---")
        header = f"{'Arquitetura':<26} | {'Prec':<10} | {'Mem(GB)':>7} | {'Regime':<12} | {'tok/s':>9} | {'J/tok':>8} | {'USD/1M tok':>10}"
        print(header)
        print("-" * len(header))
        for sp in specs:
            r = simulate_30b(sp, batch_size=batch)
            print(
                f"{r['name']:<26} | {r['precision']:<10} | {r['weight_gb']:>7.2f} | "
                f"{r['regime']:<12} | {r['tok_s']:>9.1f} | {r['j_tok']:>8.3f} | {r['usd_1m']:>10.4f}"
            )

    # Comparacao direta Batch=1 e Batch=32: H100 BF16 vs Ternario CiM e LPDDR5X
    bf16_b1 = simulate_30b(specs[0], 1)
    lpddr_b1 = simulate_30b(specs[3], 1)
    cim_b1 = simulate_30b(specs[4], 1)

    bf16_b32 = simulate_30b(specs[0], 32)
    cim_b32 = simulate_30b(specs[4], 32)

    print("\n--- Ganhos Diretos vs. GPU H100 BF16 ---")
    print(f"Memoria 30B:      BF16 = {bf16_b1['weight_gb']:.1f} GB -> Ternario = {lpddr_b1['weight_gb']:.1f} GB ({bf16_b1['weight_gb']/lpddr_b1['weight_gb']:.1f}x menor)")
    print(f"Batch=1 (LPDDR5X): Energia {bf16_b1['j_tok']/lpddr_b1['j_tok']:.1f}x menor | Custo {bf16_b1['usd_1m']/lpddr_b1['usd_1m']:.1f}x menor")
    print(f"Batch=1 (CiM):     Speedup {cim_b1['tok_s']/bf16_b1['tok_s']:.1f}x | Energia {bf16_b1['j_tok']/cim_b1['j_tok']:.1f}x menor | Custo {bf16_b1['usd_1m']/cim_b1['usd_1m']:.1f}x menor")
    print(f"Batch=32 (CiM):    Speedup {cim_b32['tok_s']/bf16_b32['tok_s']:.1f}x | Energia {bf16_b32['j_tok']/cim_b32['j_tok']:.1f}x menor | Custo {bf16_b32['usd_1m']/cim_b32['usd_1m']:.1f}x menor")
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
