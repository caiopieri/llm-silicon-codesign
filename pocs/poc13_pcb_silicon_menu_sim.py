#!/usr/bin/env python3
"""
Etapa 10 (PoC 13): Simulador Fisico de Cardapio de Silicio, PDN e Melhorias de PCB
Modela fisicamente:
  1) Cardapio de Silicio (FPGA ECP5, Chip Pequeno 22nm FDSOI, eASIC, Chip Grande 12nm LPDDR5X, 3D-CiM)
  2) Melhorias de PCB: Memory-Down LPDDR5X vs. SO-DIMM (energia PHY pJ/bit e banda)
  3) PDN (Power Delivery Network) sob Power Gating rapido de MoE (di/dt):
     Decoupling padrao vs. HDI Backside Decoupling (voltage droop mV)
  4) Interconexao Enxame na PCB: Ring/Mesh direto LVDS vs. Switch PCIe
"""

from dataclasses import dataclass


@dataclass
class SiliconTier:
    name: str
    node_nm: str
    target_model: str
    chip_bom_usd: float
    power_w: float
    bw_gbs: float
    model_active_gb: float
    nre_kusd: float


def part1_silicon_menu():
    tiers = [
        SiliconTier("FPGA Lattice ECP5 (Prototipo)", "40nm", "Roteador + Micro-MLP", 25.0, 2.5, 6.4, 0.002, 0.0),
        SiliconTier("Chip Pequeno 22nm FDSOI (Enxame)", "22nm", "BitNet 2B (1.58b)", 18.0, 12.0, 136.0, 0.50, 1500.0),
        SiliconTier("Structured eASIC (Medio)", "12nm", "BitNet 2B / 7B-MoE", 45.0, 30.0, 512.0, 0.85, 600.0),
        SiliconTier("Chip Grande Wide-LPDDR5X", "12nm", "MoE 35B-A3B (1.58b)", 180.0, 85.0, 1000.0, 0.875, 8000.0),
        SiliconTier("Chiplet 3D-CiM (Hybrid Bond)", "7nm+3D", "MoE 35B-A3B (1.58b)", 450.0, 120.0, 10000.0, 0.875, 25000.0),
    ]
    print("=== [1. Cardapio de Silicio: Embarcado Barato -> Chip Grande] ===")
    hdr = f"{'Opcao de Silicio':<34} | {'No':<7} | {'Modelo-Alvo':<20} | {'Chip($)':>7} | {'Pwr(W)':>6} | {'tok/s(B=1)':>10} | {'NRE(k$)':>8}"
    print(hdr)
    print("-" * len(hdr))
    for t in tiers:
        eff_bw = t.bw_gbs * 0.80
        tok_s = eff_bw / t.model_active_gb
        print(
            f"{t.name:<34} | {t.node_nm:<7} | {t.target_model:<20} | "
            f"{t.chip_bom_usd:>7.1f} | {t.power_w:>6.1f} | {tok_s:>10.1f} | {t.nre_kusd:>8.0f}"
        )


def part2_pcb_memory_interface():
    # Comparacao fisica de barramento de memoria na PCB para 1 TB/s (8 canais):
    # SO-DIMM DDR5 (trilha ~65mm, conector): ~11.5 pJ/bit, max ~6400 MT/s
    # Memory-Down LPDDR5X HDI (<12mm, sem conector): ~4.2 pJ/bit, 8533+ MT/s
    bw_bits_per_s = 1000.0 * 8 * 1e9  # 1 TB/s = 8 Tbps
    pwr_dimm_w = (bw_bits_per_s * 11.5e-12)
    pwr_lpddr_hdi_w = (bw_bits_per_s * 4.2e-12)
    print("\n=== [2. PCB Memory-Down (LPDDR5X HDI <12mm) vs. SO-DIMM (~65mm)] ===")
    print(f"SO-DIMM DDR5 (conector):       11.5 pJ/bit -> {pwr_dimm_w:.1f} W so no barramento PHY (1 TB/s)")
    print(f"LPDDR5X Soldada HDI (<12mm):    4.2 pJ/bit -> {pwr_lpddr_hdi_w:.1f} W so no barramento PHY ({pwr_dimm_w/pwr_lpddr_hdi_w:.2f}x menos energia I/O)")


def part3_pdn_power_gating_droop():
    # Modelo fisico de queda de tensao (droop) sob Power Gating rapido de MoE:
    # V_droop = L_eff * (di/dt) + R_pdn * I_step
    # Quando 2 experts ligam em 2 ns com I_step = 20 A: di/dt = 10 A/ns = 1e10 A/s
    i_step = 20.0  # Amperes
    t_rise = 2e-9  # 2 ns
    di_dt = i_step / t_rise

    # PCB padrao (decap apenas no topo, vias longas): L_eff = 28 pH, R = 1.2 mOhm
    v_droop_std_mv = (28e-12 * di_dt + 1.2e-3 * i_step) * 1e3
    # PCB HDI com Backside Decap (MLCC atras do die, via-in-pad): L_eff = 4.5 pH, R = 0.4 mOhm
    v_droop_hdi_mv = (4.5e-12 * di_dt + 0.4e-3 * i_step) * 1e3
    v_nom_mv = 750.0  # 0.75V core

    print("\n=== [3. PDN sob Power Gating Rapido MoE (I_step=20A em 2ns, V_core=750mV)] ===")
    print(f"PCB Padrao (decap lateral):     L=28.0 pH -> Droop = {v_droop_std_mv:.1f} mV ({100*v_droop_std_mv/v_nom_mv:.1f}% de Vdd -> RISCO DE RESET)")
    print(f"PCB HDI + Backside Decap:       L= 4.5 pH -> Droop = {v_droop_hdi_mv:.1f} mV ({100*v_droop_hdi_mv/v_nom_mv:.1f}% de Vdd -> ESTAVEL)")
    assert v_droop_hdi_mv < 0.10 * v_nom_mv


def part4_swarm_interconnect():
    # Comparacao para enxame de 8 chips pequenos na mesma PCB:
    # PCIe Gen4 Switch: latencia ~150 ns/hop, switch IC ~US$ 45, ~12W extra
    # Ring/Mesh LVDS direto na PCB: latencia ~12 ns/hop, US$ 0 switch, ~1.5W total
    print("\n=== [4. Interconexao na PCB para Enxame de 8 Chips Pequenos] ===")
    print("PCIe Gen4 Switch:     ~150 ns/hop | +US$ 45 BOM | +12.0 W")
    print("Ring/Mesh LVDS Direto: ~12 ns/hop | +US$  0 BOM |  +1.5 W (12.5x menor latencia, 8x menos energia)")


def main():
    part1_silicon_menu()
    part2_pcb_memory_interface()
    part3_pdn_power_gating_droop()
    part4_swarm_interconnect()
    print("\nSTATUS: PASS")


if __name__ == "__main__":
    main()
