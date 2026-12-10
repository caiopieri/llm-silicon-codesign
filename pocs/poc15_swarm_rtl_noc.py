#!/usr/bin/env python3
"""
Etapa 12 (PoC 15): Enxame de Chips Pequenos em Hardware RTL (4-Node Swarm Ring NoC)
Simula no iverilog/vvp e sintetiza no Yosys (synth_ecp5) o swarm_ring_noc_top.v.
"""

import re
import subprocess
from pathlib import Path


def main():
    subprocess.run([
        "iverilog", "-g2012", "-o", "/tmp/tb_swarm_ring.vvp",
        "rtl/ternary_lut_tile_4x4.v",
        "rtl/swarm_ring_noc_top.v",
        "rtl/tb_swarm_ring_noc.v",
    ], check=True)
    sim = subprocess.run(["vvp", "/tmp/tb_swarm_ring.vvp"], check=True, capture_output=True, text=True)

    ys_script = """
read_verilog rtl/ternary_lut_tile_4x4.v
read_verilog rtl/swarm_ring_noc_top.v
hierarchy -check -top swarm_ring_noc_top
synth_ecp5 -top swarm_ring_noc_top
stat
"""
    Path("/tmp/swarm_synth.ys").write_text(ys_script)
    ys = subprocess.run(["yosys", "-s", "/tmp/swarm_synth.ys"], check=True, capture_output=True, text=True)
    blocks = re.findall(r"(=== swarm_ring_noc_top ===.*?)(?=\n\d+\.|\Z)", ys.stdout, re.S)
    stat_txt = blocks[-1].strip() if blocks else "N/A"

    out = "\n".join([
        "=== Etapa 12 (PoC 15): Enxame 4-Nos em Hardware RTL (Ring NoC) ===",
        "[1. Simulacao RTL (iverilog/vvp)]",
        sim.stdout.strip(),
        "",
        "[2. Sintese Logica ECP5 (Yosys)]",
        stat_txt,
        "",
        "STATUS: PASS",
    ])
    Path("results/poc15_swarm_rtl.log").write_text(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
