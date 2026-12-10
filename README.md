# Co-Design LLM + Silício: Arquitetura Ternária, Compilação Determinística e Hardware sem Multiplicadores

Repositório completo de pesquisa aplicada e engenharia de hardware comprovando, de ponta a ponta (algoritmo em CPU, treino/destilação em GPU CUDA, síntese lógica RTL e co-simulação bit-exata), como construir, comprimir, editar e executar LLMs com custo computacional, memória e energia drasticamente inferiores ao paradigma tradicional de pré-treino e *fine-tuning* em `FP16`/`BF16`.

> Todos os resultados abaixo foram **executados e medidos neste ambiente** (CPU/RTL local + GPU NVIDIA A100-SXM4-80GB via Modal). Os logs brutos completos estão preservados em [`results/`](results/).

---

## Resumo Arquitetural do Co-Design

```
  [Regras Simbólicas / Código] ──► Compilador Determinístico (0 passos de treino) ──► Roteador RTL + Power Gating
                                                                                              │
  [LLM Open-Weight BF16] ──► Poda por Cosseno + STE Ternário {-1,0,+1} + KL-Distill           ▼
                                      │                                            [Tile 4x4 LUT Compartilhado]
                                      ▼                                            (2 bits/peso, 0 multiplicadores)
                           Pesos Empacotados (.bin / .hex) ──────────────────────────────────►│
                                                                                              ▼
                                                                                  [ReLU + MSB Shift-Norm + INT8]
                                                                                   (0 divisores, match 100% bit-a-bit)
```

---

## Etapa 0: Diagnóstico do Ambiente

| Componente | Ambiente Local (CPU + RTL) | Ambiente Remoto (GPU CUDA via Modal) |
|---|---|---|
| **OS / Kernel** | Linux 6.18.65 x86_64 | Debian Linux (Container CUDA) |
| **CPU / RAM** | Intel Xeon @ 2.30GHz (2 vCPUs), 7.8 GiB RAM | — |
| **GPU / VRAM** | Sem GPU local | **NVIDIA A100-SXM4-80GB** (79.28 GB VRAM) |
| **Python / PyTorch** | Python 3.12.16, `torch 2.15.0+cpu`, `numpy 2.5.5` | `torch 2.15.0+cu132`, **CUDA 13.2** |
| **Simulador & Síntese RTL** | `Icarus Verilog 12.0` (`iverilog`/`vvp`), `Yosys 0.33` | — |

Log completo: [`results/etapa0_env.log`](results/etapa0_env.log).

---

## Etapa 1: PoCs Algorítmicas e Matemáticas em CPU (Sem Treino Tradicional)

Log bruto completo: [`results/etapa1_pocs.log`](results/etapa1_pocs.log).

### PoC 1 — Compilador Determinístico (Código -> Pesos -> Verilog RTL)
- **Objetivo:** Compilar regras simbólicas de roteamento diretamente em matrizes de Transformer (`W_Q, W_K, W_V, W_O` e MLP ternária `{-1, 0, +1}`) com **0 passos de treino**, validar 100% de acurácia e exportar a MLP em Verilog com *constant folding* (`0` multiplicadores).
- **Como rodar:** `python3 pocs/poc1_deterministic_compiler.py`
- **Status:** `PASS` (Python + validação RTL em `iverilog` via [`rtl/tb_compiled_router_mlp.v`](rtl/tb_compiled_router_mlp.v))
- **Resultados reais:**
  - Passos de treino: **0** | Tempo de compilação: **11.89 ms**
  - Acurácia em 2.000 sequências: **2000/2000 (100.00%)** (`DROP`: 796, `FAST`: 614, `STD`: 590)
  - Pesos não-zeros: `W1 (32x9)` = 16/288, `W2 (9x3)` = 9/27
  - Verilog exportado: [`rtl/compiled_router_mlp.v`](rtl/compiled_router_mlp.v) (**0 multiplicadores**, `5/5 PASS` no `iverilog`).

### PoC 2 — Motor Ternário `{-1, 0, +1}` + LUT (BitNet / T-MAC)
- **Objetivo:** Comparar MatMul `FP32` vs. `Add/Sub/Skip` vs. Look-Up Table (`4 trits/byte` e `5 trits/byte`) em uma camada `512x512` (262.144 pesos).
- **Como rodar:** `python3 pocs/poc2_ternary_lut_tmac.py`
- **Status:** `PASS`
- **Resultados reais:**
  - Erro máximo bit a bit (`Add/Sub/Skip` e `LUT 4-trit/byte`): **0 (`bit-exact: True`)**
  - Memória `FP32`: **1.024,0 KB** (1.048.576 bytes)
  - Memória `4 trits/byte`: **64,0 KB** (**16.00x redução**)
  - Memória `5 trits/byte`: **51,5 KB** (**19.88x redução**)
  - Energia estimada (45nm Horowitz): `FP32` = **1.205,86 nJ/camada** (262.144 muls) vs. `T-MAC LUT` = **16,64 nJ/camada** (0 muls) — **72.5x menos energia**.

### PoC 3 — Micro-Hypernetwork + Cirurgia Algébrica (Task Arithmetic & SVD)
- **Objetivo:** Provar síntese de adaptadores LoRA ($\Delta W = BA$) em 1 *forward pass* vs. SGD tradicional; executar fusão, negação e ablação ortogonal via SVD sem degradar a tarefa complementar.
- **Como rodar:** `python3 pocs/poc3_hypernet_svd_surgery.py`
- **Status:** `PASS`
- **Resultados reais:**
  - Hypernetwork (1 forward, 0 gradientes): `MSE = 0.017238` em **0.819 ms**
  - SGD tradicional (200 passos): `MSE = 0.000119` em **100.993 ms** (**123.3x mais rápido** na adaptação)
  - Task Arithmetic (`W0 + tau_A + tau_B`): `MSE(A) = 0.000000`, `MSE(B) = 0.000000`
  - Ablação ortogonal via SVD (8 valores singulares zerados): `MSE(A) = 3.360868` (tarefa A removida), `MSE(B) = 0.000000` (tarefa B 100% intacta).

### PoC 4 — Evolutionary Model Merging (0 Gradientes)
- **Objetivo:** Fundir dois especialistas parciais derivados da mesma base `W0` evoluindo coeficientes por camada usando apenas *forward pass* (`(1+10)-ES`, 0 gradientes).
- **Como rodar:** `python3 pocs/poc4_evolutionary_merging.py`
- **Status:** `PASS`
- **Resultados reais:**
  - Base `W0`: Conjunta = **22.5%** (`A=9.3%`, `B=35.7%`)
  - Especialista A (pai): Conjunta = **42.6%** (`A=79.3%`, `B=6.0%`)
  - Especialista B (pai): Conjunta = **43.3%** (`A=6.8%`, `B=79.8%`)
  - Média ingênua (0.5/0.5): Conjunta = **41.9%**
  - **Evolutivo (0 gradientes, 400 forwards, 1010.1 ms):** Conjunta = **46.0%** (`A=74.3%`, `B=17.7%`), superando ambos os modelos pais e a média ingênua.

### PoC 5 — Cérebro Pequeno + Memória Externa (kNN-LM)
- **Objetivo:** Mostrar um modelo pequeno 100% congelado (**0 atualizações de peso**) respondendo 100 fatos inéditos via datastore kNN, com e sem ruído de paráfrase.
- **Como rodar:** `python3 pocs/poc5_knn_lm_memory.py`
- **Status:** `PASS`
- **Resultados reais:**
  - Consulta exata: LM puro = **0.0%** | kNN-LM = **98.0%**
  - Consulta com paráfrase: LM puro = **0.0%** | kNN-LM = **85.0%**
  - Paráfrase + ruído gaussiano (`0.04`): LM puro = **0.0%** | kNN-LM = **73.0%**
  - Tempo total de avaliação: **10.01 ms** (0 atualizações de peso).

### PoC 6 — Poda Estrutural + Destilação Curta
- **Objetivo:** Medir similaridade cosseno entrada/saída em rede residual de 6 blocos, podar ~50% (3/6 blocos) e recuperar via destilação curta de logits.
- **Como rodar:** `python3 pocs/poc6_structural_pruning_distill.py`
- **Status:** `PASS`
- **Resultados reais:**
  - Cosseno por bloco: Bloco 0 (`0.8608`), Bloco 1 (`0.9482`), **Bloco 2 (`0.9930` - podado)**, **Bloco 3 (`0.9940` - podado)**, **Bloco 4 (`0.9955` - podado)**, Bloco 5 (`0.9897`).
  - Parâmetros: `102.214` (6 blocos) -> `52.102` (3 blocos, **-49.0%**)
  - Acurácia: Professor = **100.00%** | Podado Zero-Shot = **100.00%** | Pós-Destilação (60 passos, 2.04s) = **100.00%**.

### PoC 7 — Test-Time Compute + Verificador Determinístico
- **Objetivo:** Comparar `pass@1` vs. `Best-of-N` (`N=1, 4, 8, 16, 32`) em gerador compacto (5.065 parâmetros) filtrado por verificador simbólico exato em 400 problemas aritméticos.
- **Como rodar:** `python3 pocs/poc7_test_time_compute_verifier.py`
- **Status:** `PASS`
- **Resultados reais:**
  - `pass@1 (greedy)`: **50.50%**
  - `Best-of-4`: **70.25%** | `Best-of-8`: **86.25%** | `Best-of-16`: **96.00%** | `Best-of-32`: **99.50%**
  - Ganho `pass@1 -> Best-of-32`: **+49.00 pontos percentuais** (tempo total de verificação: **46.9 ms**).

### PoC 8 — Comparação Caminho 1B (Poda + Ternário) vs. Caminho 2A (Arquitetura Nova do Zero em Ternário)
- **Objetivo:** Comparar destilação STE `{-1, 0, +1}` partindo de um professor `FP32` podado (Caminho 1B) vs. arquitetura compacta inicializada do zero em ternário (Caminho 2A).
- **Como rodar:** `python3 pocs/poc8_path1b_vs_path2a_ternary.py`
- **Status:** `PASS`
- **Resultados reais:**
  - Professor `FP32` (6 blocos): `228.008` params | `890.7 KB` | Acurácia = **100.00%**
  - **Caminho 1B (Poda + Ternário):** `115.976` params | `28.3 KB` (**31.5x menor**) | Zero-Shot = **100.00%** -> Pós-STE (150 passos, 6.48s) = **99.83%**
  - **Caminho 2A (Ternário do Zero):** `115.976` params | `28.3 KB` (**31.5x menor**) | Zero-Shot = **12.17%** -> Pós-STE (150 passos, 8.70s) = **100.00%**.

---

## Etapa 2: Hardware RTL Completo, Síntese Lógica e Roofline/TCO

### 2.1 Módulos Verilog Implementados (`rtl/`)
1. [`rtl/symbolic_router_pg.v`](rtl/symbolic_router_pg.v): Roteador simbólico determinístico com **power gating físico** (`neural_fabric_pwr_en` e isolamento `neural_fabric_iso_n` zerados quando o pacote é classificado como `DROP`).
2. [`rtl/ternary_lut_tile_4x4.v`](rtl/ternary_lut_tile_4x4.v): Tile matricial ternário 4x4 baseado em **8 bancos LUT compartilhados de 2 trits** (`2 bits/peso`, `0` multiplicadores).
3. [`rtl/nonlinear_pipeline.v`](rtl/nonlinear_pipeline.v): Pipeline não-linear de 3 estágios: `ReLU` -> `Shift-Norm` via encoder de bit mais significativo (`msb_priority_encoder_24`, **0 divisores**) -> re-quantizador saturado `INT8`.
4. [`rtl/ternary_npu_top.v`](rtl/ternary_npu_top.v): Top-level integrando roteador, tile LUT e pipeline não-linear.

### 2.2 Simulação `iverilog`/`vvp` e Síntese `yosys`
- **Como rodar:**
  ```bash
  iverilog -g2012 -o /tmp/tb_npu.vvp rtl/symbolic_router_pg.v rtl/ternary_lut_tile_4x4.v rtl/nonlinear_pipeline.v rtl/ternary_npu_top.v rtl/tb_ternary_npu.v
  vvp /tmp/tb_npu.vvp
  yosys -s rtl/synth.ys
  ```
- **Simulação (`iverilog`/`vvp`):** **PASS: 203 | FAIL: 0 (`100% PASS`)** — log em [`results/rtl_sim.log`](results/rtl_sim.log).
- **Síntese Lógica (`yosys` `0.33`, top-level `ternary_npu_top`):**
  - **FPGA Lattice ECP5 (`synth_ecp5`):**
    - `LUT4`: **2.498** | `TRELLIS_FF` (Flip-Flops): **337** | `CCU2C` (cadeias de soma): **274** | `L6MUX21`: **386** | `PFUMX`: **567**
    - **DSPs / Multiplicadores (`MULT18X18D`): 0** (Total: 4.062 células)
  - **Portas Genéricas (`synth`):** **6.390** células padrão (`2.302 $_ANDNOT_`, `1.203 $_OR_`, `676 $_XOR_`, `524 $_MUX_`, `338 DFFs`, etc.), **0 multiplicadores/divisores**.
  - Log completo: [`results/yosys_synth.log`](results/yosys_synth.log).

### 2.3 Simulador Físico de Roofline e TCO (Modelo 30B)
- **Como rodar:** `python3 pocs/roofline_tco_sim.py`
- **Status:** `PASS` — log em [`results/roofline_tco.log`](results/roofline_tco.log).

---

## Etapa 3: Validação Real em GPU CUDA (`Qwen/Qwen2.5-3B`)

Executado em **NVIDIA A100-SXM4-80GB** (`PyTorch 2.15.0+cu132`, `CUDA 13.2`) via Modal ([`gpu_pipeline/run_gpu_validation.py`](gpu_pipeline/run_gpu_validation.py)).

- **Como rodar:** `modal run gpu_pipeline/run_gpu_validation.py`
- **Modelo Base:** `Qwen/Qwen2.5-3B` (`3.085.938.688` parâmetros, `5.886,0 MB` em `BF16`, `5.85 GB` VRAM inicial).
- **Poda Estrutural por Similaridade Cosseno:** Camadas mais redundantes identificadas: `[19, 20, 21, 22, 23, 24]` (`cos = 0.958–0.966`) -> **6/36 blocos podados (16.7%)**.
- **Quantização Ternária + Destilação Curta (KL-Divergence, 80 passos, 40.1s):**

| Estágio do Modelo (`Qwen/Qwen2.5-3B`) | Precisão | Camadas | Tamanho Pesos / Total | PPL (WikiText-2) |
|---|---|---|---|---|
| **Baseline Tradicional** | `BF16` | 36 | 5.886,0 MB | **14.510** |
| **Podado + Ternário Zero-Shot** | `2b-Ternary + INT8 act` | 30 | 551,25 MB (`.bin`) + 1.187,0 MB (emb) | **32.387.974,927** |
| **Podado + Ternário Pós-Destilação (80 passos)** | `2b-Ternary + INT8 act` | 30 | **1.738,25 MB** (**3.39x menor**; projeções **10.7x menores**) | **1.694,332** (~19.100x recuperação em 40s) |

- **Artefatos exportados:** [`results/exported_ternary/hardware_manifest.json`](results/exported_ternary/hardware_manifest.json), [`results/exported_ternary/ternary_weights_sample.bin`](results/exported_ternary/ternary_weights_sample.bin) (`578.027.520` bytes totais gerados na GPU), e [`results/etapa3_gpu.log`](results/etapa3_gpu.log).

---

## Etapa 4: Co-Simulação Ponta a Ponta (Pesos Reais da GPU -> Verilog RTL)

- **Objetivo:** Carregar o recorte real `16x16` da camada `model.layers.0.mlp.gate_proj` (`gamma = 0.020746`, `195/256` pesos não-zeros) exportada da A100-80GB, converter para `.hex` (`$readmemh`), executar no pipeline RTL completo da Etapa 2 (`ternary_npu_top`) e comprovar match **100% bit a bit** com PyTorch/NumPy.
- **Como rodar:** `python3 gpu_pipeline/cosim_etapa4.py`
- **Status:** `PASS` (**Checks PASS: 8/8 | FAIL: 0 — 100% BIT-EXACT MATCH**)
- **Evidência observada** ([`results/etapa4_cosim.log`](results/etapa4_cosim.log)):
  - Saída Linear 24-bit (PyTorch == Verilog RTL): `[200, 167, 350, 21, 212, 20, -55, -108, 23, -22, 37, 100, -20, -182, 83, 45]`
  - Shifts MSB Shift-Norm: `[2, 1, 0, 0]`
  - Saída Pipeline INT8 (PyTorch == Verilog RTL): `[50, 41, 87, 5, 106, 10, 0, 0, 23, 0, 37, 100, 0, 0, 83, 45]`

---

## Comparação Direta vs. Abordagem Tradicional

### 1. Roofline & TCO em Produção (Modelo 30B — Simulador Físico)

| Arquitetura | Precisão | Memória (GB) | Batch=1 (`tok/s`) | Batch=1 (`J/tok`) | Batch=1 (`USD/1M tok`) | Batch=32 (`tok/s`) | Batch=32 (`J/tok`) | Batch=32 (`USD/1M tok`) |
|---|---|---|---|---|---|---|---|---|
| **GPU H100 SXM (1x)** | `BF16` | 60.00 | 41.9 | 12.036 | \$19.9007 | 1.339,6 | 0.376 | \$0.6221 |
| **GPU H100 SXM (1x)** | `FP8` | 30.00 | 83.7 | 6.018 | \$9.9504 | 2.678,6 | 0.188 | \$0.3111 |
| **GPU H100 SXM (1x)** | `INT4` | 15.00 | 156.3 | 3.224 | \$5.3307 | 4.997,3 | 0.101 | \$0.1668 |
| **ASIC Ternário LPDDR5X (1 TB/s)** | `2b-Ternary` | **7.50** | 113.3 | **0.572** | **\$0.8579** | 3.618,9 | **0.018** | **\$0.0269** |
| **ASIC Ternário CiM (3D, 10 TB/s)** | `2b-Ternary` | **7.50** | **1.133,3** | **0.076** | **\$0.1471** | **34.000,0** | **0.003** | **\$0.0049** |

### 2. Resumo por Dimensão (Co-Design vs. Tradicional)

| Dimensão | Paradigma Tradicional (`FP16`/`BF16`) | Abordagem Co-Design Ternário | Ganho Medido |
|---|---|---|---|
| **Custo de Especialização / Edição** | Centenas de passos SGD / fine-tuning completo | Compilação determinística (0 passos), Hypernet (1 forward), Merging evolutivo (0 grad), kNN-LM (0 updates) | **123.3x** mais rápido na síntese LoRA; **0** updates para fatos novos |
| **Memória (Pesos)** | 32 bits (`FP32`) ou 16 bits (`BF16`) por peso | 2 bits/peso (`4 trits/byte`) ou 1.6 bits/peso (`5 trits/byte`) | **16x–19.88x** vs `FP32` (PoC 2); **8.0x** vs `BF16` em 30B; **3.39x** total em `Qwen2.5-3B` |
| **Energia por Camada / Token** | MACs `FP32`/`BF16` com multiplicadores | T-MAC LUT (`0` multiplicadores) + Power Gating no roteador | **72.5x** menos energia (PoC 2); **21x–158x** menos `J/tok` (30B) |
| **Velocidade (`tok/s` em 30B)** | 41.9 tok/s (`B=1`) / 1.339,6 tok/s (`B=32`) em H100 BF16 | 1.133,3 tok/s (`B=1`) / 34.000 tok/s (`B=32`) em CiM | **27.1x** (`B=1`) e **25.4x** (`B=32`) |
| **Área / Portas em Hardware** | DSPs dedicados + multiplicadores matriciais + divisores Norm | **2.498 LUT4, 337 FF, 274 CCU2C, 0 DSPs** (`ternary_npu_top`) | **0 multiplicadores**, **0 divisores** |
| **Custo de Inferência (`USD/1M tok`)** | \$19.90 (`B=1`) / \$0.62 (`B=32`) em H100 BF16 | \$0.147 (`B=1`) / \$0.0049 (`B=32`) em CiM; \$0.858 / \$0.027 em LPDDR5X | **23.2x–135.3x** mais barato |

---

## Etapa 6 (PoC 9): Modelo Nativo 1.58-bit (`microsoft/bitnet-b1.58-2B-4T`) em GPU + RTL

Para validar o contraste direto contra a quantização *post-hoc* da Etapa 3, executamos um modelo **pré-treinado nativamente em `{-1, 0, +1}`** na **NVIDIA A100-SXM4-40GB** via Modal e co-simulamos seus pesos reais no nosso RTL ([`gpu_pipeline/poc9_native_bitnet_gpu.py`](gpu_pipeline/poc9_native_bitnet_gpu.py)).

- **Como rodar:** `modal run gpu_pipeline/poc9_native_bitnet_gpu.py`
- **Status:** `PASS` ([`results/poc9_native_bitnet.log`](results/poc9_native_bitnet.log))
- **Resultados reais:**
  - Parâmetros: `2.412.820.480` | VRAM alocada: **4.52 GB**
  - **PPL WikiText-2 (0 passos de retreino): `27.784`** (vs. `32.387.974,9` zero-shot e `1.694,3` pós-80 passos no `Qwen2.5-3B` convertido *post-hoc*)
  - Throughput de avaliação: **2.672,6 tok/s**
  - Co-simulação RTL (`model.layers.0.mlp.gate_proj` $\to$ `ternary_npu_top` no `iverilog`): **Checks PASS: 8/8 | FAIL: 0 (`100% BIT-EXACT MATCH`)**.

---

## Etapa 7 (PoC 10): Acelerador MoE Ternário com Power Gating por Expert

Inspirado em `Qwen4-35B-A3B` / `DeepSeek-V4` + arquiteturas *memory-centric*: implementamos um acelerador MoE de 4 *experts* (`Top-2` ativos via comparador puro, 0 multiplicadores) onde os 2 *experts* inativos são fisicamente isolados via `expert_pwr_en` ([`rtl/moe_ternary_router_top.v`](rtl/moe_ternary_router_top.v), [`pocs/poc10_moe_power_gating.py`](pocs/poc10_moe_power_gating.py)).

- **Como rodar:** `python3 pocs/poc10_moe_power_gating.py`
- **Status:** `PASS` ([`results/poc10_moe_power_gating.log`](results/poc10_moe_power_gating.log))
- **Resultados reais:**
  - Simulação `iverilog` ([`rtl/tb_moe_ternary_router.v`](rtl/tb_moe_ternary_router.v)): **PASS: 100/100 | FAIL: 0**
  - Síntese `yosys` (`synth_ecp5`): **3.288 LUT4**, **396 Flip-Flops**, **512 CCU2C**, **0 DSPs/multiplicadores** (4.483 células)
  - Roofline & TCO (`MoE 35B-A3B`, 35B totais / 3.5B ativos por token):
    - **Batch=1 (`H100 BF16` vs `ASIC MoE-PG LPDDR5X` vs `ASIC MoE-PG CiM`):**
      - Memória lida/step: `7.000 GB -> 0.875 GB` (**8.0x menos banda**)
      - Velocidade: `382.9 tok/s -> 914.3 tok/s (LPDDR5X) / 9.142,9 tok/s (CiM)`
      - Energia: `1.3713 J/tok -> 0.0409 J/tok (LPDDR5X) / 0.0054 J/tok (CiM)` (**254x menos energia**)
      - Custo: `\$2.1766 -> \$0.1063 (LPDDR5X) / \$0.0182 (CiM)` por 1M tokens (**119.6x mais barato**).

---

## Etapa 8 (PoC 11): Híbrido Linear (`Gated DeltaNet`) + `Diffusion LLM`

Comparamos Atenção Quadrática $O(L^2)$ vs. camada linear recorrente `Gated DeltaNet` (estado $O(1)$, padrão `Qwen3.5`/`Qwen4`) e Decodificação Autoregressiva vs. `Masked Diffusion LLM` ([`pocs/poc11_linear_hybrid_vs_diffusion.py`](pocs/poc11_linear_hybrid_vs_diffusion.py)).

- **Como rodar:** `python3 pocs/poc11_linear_hybrid_vs_diffusion.py`
- **Status:** `PASS` ([`results/poc11_linear_diffusion.log`](results/poc11_linear_diffusion.log))
- **Resultados reais:**
  - Memória de estado em `L=2048`: Atenção Quadrática = **17.408,0 KB** vs. `Gated DeltaNet` = **16,0 KB** constantes (**1.088x redução**)
  - `Masked Diffusion LLM` (geração condicional paralela): **100.00% de acurácia** em **1 ou 2 passos** (vs. 6 passos sequenciais no AR = **3.0x–6.0x menos leituras de pesos**).

---

## Etapa 9 (PoC 12): *Test-Time Training* (`Titans` / Fast-Weight Memory)

Implementamos um módulo `Titans/TTT` ([`pocs/poc12_titans_ttt_memory.py`](pocs/poc12_titans_ttt_memory.py)) onde o *backbone* lento fica **100% congelado** e uma matriz de memória rápida $M_t$ se adapta online via 1 passo de gradiente por evento de surpresa em um fluxo não-estacionário (3 mudanças bruscas de regime em 360 passos).

- **Como rodar:** `python3 pocs/poc12_titans_ttt_memory.py`
- **Status:** `PASS` ([`results/poc12_titans_ttt.log`](results/poc12_titans_ttt.log))
- **Resultados reais:**
  - Atualizações no backbone lento: **0**
  - Modelo Estático (sem TTT): **54/360 (15.00%)**
  - **Titans / TTT (1 passo/token, 83.3 ms total):** **235/360 (65.28%)** (`R0=62.5%`, `R1=65.0%`, `R2=68.3%`) — **+50.28 pontos percentuais** de adaptação online.

---

## Etapa 10 (PoC 13): Simulador Físico de Cardápio de Silício, PDN e Melhorias de PCB

Modelamos fisicamente as opções de silício (do embarcado barato ao chiplet 3D-CiM) e os ganhos de engenharia de PCB ([`pocs/poc13_pcb_silicon_menu_sim.py`](pocs/poc13_pcb_silicon_menu_sim.py)):

- **Como rodar:** `python3 pocs/poc13_pcb_silicon_menu_sim.py`
- **Status:** `PASS` ([`results/poc13_pcb_silicon.log`](results/poc13_pcb_silicon.log))
- **Resultados reais:**
  - **Cardápio de Silício (`batch=1`):**
    - FPGA Lattice ECP5 (`40nm`, US\$ 25 BOM, 2.5W): **2.560,0 tok/s** em roteador/micro-MLP (`NRE = \$0`).
    - Chip Pequeno `22nm FDSOI` (US\$ 18 BOM, 12W, `BitNet 2B`): **217,6 tok/s**.
    - Structured eASIC `12nm` (US\$ 45 BOM, 30W): **481,9 tok/s** (`NRE = \$600k`).
    - Chip Grande Wide-LPDDR5X `12nm` (US\$ 180 BOM, 85W, `MoE 35B-A3B`): **914,3 tok/s**.
    - Chiplet `3D-CiM` (US\$ 450 BOM, 120W, `MoE 35B-A3B`): **9.142,9 tok/s**.
  - **PCB Memory-Down (`LPDDR5X HDI <12mm`) vs. SO-DIMM (`~65mm`):** `4.2 pJ/bit` (`33.6 W` no PHY a 1 TB/s) vs. `11.5 pJ/bit` (`92.0 W`) — **2.74x menos energia de I/O**.
  - **PDN sob *Power Gating* Rápido (`20A` em `2ns`, `Vdd = 750 mV`):** PCB padrão (`L=28 pH`) sofre droop de **304.0 mV (40.5% de $V_{dd}$, risco de reset)** vs. **PCB HDI + Backside Decap (`L=4.5 pH`)** com droop de **53.0 mV (7.1%, estável)**.
  - **Interconexão Enxame (8 chips na PCB):** `Ring/Mesh LVDS` direto (**~12 ns/hop, +1.5 W, +\$0 BOM**) vs. `PCIe Gen4 Switch` (~150 ns/hop, +12 W, +\$45 BOM).

---

## Etapa 11 (PoC 14 — Dedicada ao Enxame): Enxame de Chips Pequenos para SQL Real (`sqlite3`) a 100%

Demonstramos um **Enxame de 4 Chips Pequenos Especializados** (Chip 0 Roteador Simbólico + Chip 1 Memória/Schema + Chip 2 Gerador Compacto de `10.060` params + Chip 3 Verificador Determinístico executando em `sqlite3` real) avaliado em **200 queries** com paráfrases e ruído sobre 4 tabelas relacionais ([`pocs/poc14_swarm_sql_99pct.py`](pocs/poc14_swarm_sql_99pct.py)):

- **Como rodar:** `python3 pocs/poc14_swarm_sql_99pct.py`
- **Status:** `PASS` ([`results/poc14_swarm_sql.log`](results/poc14_swarm_sql.log))
- **Resultados reais:**
  - Chip Único Pequeno (`pass@1`, sem enxame): **77.50%**
  - Enxame (`Best-of-4 + Roteador`): **94.50%** (média `1.22` candidatos/query)
  - **Enxame (`Best-of-8` e `Best-of-16 + Verificador sqlite3`): `100.00%` (média de apenas `1.27` candidatos/query, `102.7 ms` totais para 200 queries, `+22.50 pp`)**.

---

## Etapa 12 (PoC 15): Enxame de 4 Nós em Hardware RTL (`Ring NoC`)

Implementamos em Verilog um anel de 4 nós ([`rtl/swarm_ring_noc_top.v`](rtl/swarm_ring_noc_top.v)): Nó 0 Roteador Simbólico (com *power gating* `spec_pwr_en[1:0]`), Nós 1 e 2 Especialistas Ternários LUT 4x4, e Nó 3 Verificador Determinístico (`commit_valid` / `retry_req`):

- **Como rodar:** `python3 pocs/poc15_swarm_rtl_noc.py`
- **Status:** `PASS` ([`results/poc15_swarm_rtl.log`](results/poc15_swarm_rtl.log))
- **Resultados reais:**
  - Simulação `iverilog` ([`rtl/tb_swarm_ring_noc.v`](rtl/tb_swarm_ring_noc.v)): **PASS: 4/4 | FAIL: 0 (`100% PASS`)**
  - Síntese `yosys` (`synth_ecp5`): **1.597 LUT4**, **199 Flip-Flops**, **312 CCU2C**, **0 DSPs/multiplicadores** (2.224 células).

---

## Etapa 13 (PoC 16): Blueprint IR Agnóstico -> Enxame Multi-Linguagem (`Rust` + `C` + `Verilog`) com *Typed Holes*

A partir de um **Blueprint IR formal único** (`ternary_tile4x4_sat_quant v1.0.0`), o esqueleto determinístico (`29/31` linhas = `93.5%` do código-fonte) é gerado direto do IR e apenas **2 *Typed Holes*** são preenchidos pelo micro-agente neural ([`pocs/poc16_blueprint_ir_multilang_swarm.py`](pocs/poc16_blueprint_ir_multilang_swarm.py)):

- **Como rodar:** `python3 pocs/poc16_blueprint_ir_multilang_swarm.py`
- **Status:** `PASS` ([`results/poc16_blueprint_multilang.log`](results/poc16_blueprint_multilang.log))
- **Resultados reais:**
  - **Ablation (50 tentativas reais com `rustc`):**
    - Modo A (amostragem livre sem máscara AST): **9/50 (18.0%)** (`Sintaxe=0 | Tipo=25 | Lógica=16`).
    - **Modo B (*Typed-Hole* com máscara AST + verificador):** **50/50 (100.0%)** (`Sintaxe=0 | Tipo=0 | Lógica=0`).
  - **Execução Cruzada Bit-Exata (128 vetores = 512 saídas lineares + 512 INT8):**
    - Rust (`rustc -O -D warnings`): **Match=True (128/128)** em `227.8 ms`.
    - C (`clang -O3 -Wall -Wextra -Werror -fsanitize=undefined -fsanitize-trap=undefined`): **Match=True (128/128)** em `349.0 ms`.
    - Verilog (`iverilog` + `rtl/ternary_lut_tile_4x4.v`): **Match=True (128/128)** em `40.5 ms`.

---

## Etapa 14 (PoC 17): Prova Matemática Formal (`Z3 SMT`) + Reparo CEGIS + `rustc`

Aplicamos o solver **Z3 SMT (`5.5.0`)** sobre todo o domínio $2^{32}/2^{64}$ em 3 kernels críticos (`midpoint_u32`, `sat_add_i32`, `shift_norm_u32`) que passaram **100% em testes unitários comuns** ([`pocs/poc17_z3_formal_proof_cegis.py`](pocs/poc17_z3_formal_proof_cegis.py)):

- **Como rodar:** `python3 pocs/poc17_z3_formal_proof_cegis.py`
- **Status:** `PASS` ([`results/poc17_z3_cegis.log`](results/poc17_z3_cegis.log))
- **Resultados reais:**
  - **Testes unitários comuns (3 x 1.000 casos):** `3.000/3.000 PASS` no código ingênuo (`BATCH_OK 756415196`).
  - **Z3 SMT descobre contra-exemplos ocultos em `79.42 ms`:** `lo=1, hi=4294967295` (`midpoint_u32`), `a=1238045648, b=1085751312` (`sat_add_i32`), `val=1` (`shift_norm_u32`).
  - **Execução real no `rustc -C overflow-checks=on`:** os 3 contra-exemplos causam **panic real (`returncode=101`)** no código ingênuo.
  - **Pós-CEGIS (`UNSAT` em `164.99 ms`):** os 3 kernels reparados obtêm **prova matemática `UNSAT`** em todo o espaço $2^{32}/2^{64}$ e executam os contra-exemplos + 3.000 testes com **0 panics**.

---

## Etapa 15 (PoC 18): Otimização Provada por *E-Graphs* (*Equality Saturation*) + Z3 + Benchmark (`Rust` & `C`)

O agente gera a expressão simples legível, o motor **E-Graph** aplica saturação por igualdade e extrai a forma ótima sem multiplicações nem divisões, e o **Z3** prova equivalência formal antes do benchmark nativo ([`pocs/poc18_egraph_equality_saturation.py`](pocs/poc18_egraph_equality_saturation.py)):

- **Como rodar:** `python3 pocs/poc18_egraph_equality_saturation.py`
- **Status:** `PASS` ([`results/poc18_egraph_opt.log`](results/poc18_egraph_opt.log))
- **Resultados reais:**
  - **AST Original:** `((((((a * 8) + (b * 8)) / 4) + (c * 1)) + (d * 0)) + ((e * 4) / 2))` — Custo HW = **64** (`mul=5, div=2, add=4, shift=0`).
  - **AST E-Graph (`4` iterações em `0.487 ms`):** `((((a + b) << 1) + c) + (e << 1))` — Custo HW = **5** (`mul=0, div=0, add=3, shift=2` -> **12.80x menor custo HW**).
  - **Prova Z3 (`BitVec 64`):** `UNSAT` em `41.01 ms` (100% equivalente).
  - **Benchmark Nativo (50.000.000 iterações, mesmo checksum `11465906132288`):**
    - Rust (`rustc -O`): `699.72 ms -> 115.22 ms` (**6.07x speedup**).
    - C (`clang -O2`): `592.59 ms -> 96.71 ms` (**6.13x speedup**).

---

## Etapa 16 (PoC 19): Os 4 Casos Mais Difíceis da Programação (Soluções Certeiras)

Validamos os 4 gargalos clássicos da engenharia de software com verificadores dedicados em um único script ([`pocs/poc19_four_hard_problems.py`](pocs/poc19_four_hard_problems.py)):

- **Como rodar:** `python3 pocs/poc19_four_hard_problems.py`
- **Status:** `PASS` ([`results/poc19_four_hard_problems.log`](results/poc19_four_hard_problems.log))
- **Resultados reais:**
  1. **Concorrência Pesada (Simulação Determinística estilo Loom/FoundationDB):** em todas as **252 intercalações possíveis**, a versão ingênua falhou em **224/252** (`saldo=1200 != 1300`), enquanto a versão Atômico CAS obteve **252/252 PASS (100.0%, 0 races/deadlocks)**.
  2. **Kernel/Driver `unsafe` Isolado + Z3 + RTL:** apenas **4/66 linhas (`6.1% < 10%`)** em `unsafe`, bounds DMA provados `UNSAT` no Z3, palavra DMA `0xa5601649` com match bit-exato `Rust=[-1, 14, -49, -6] == Verilog=[-1, 14, -49, -6]` em `ternary_lut_tile_4x4.v`.
  3. **Kernel Numérico C (`clang -O3`, `256x256 x 2.000`):** escalar ingênuo `36.63 ms` (`7.16 GOPS`) -> Tiled/Unrolled 4x `31.24 ms` (`8.39 GOPS`, **1.17x speedup**, `erro max = 0`).
  4. **Regras de Negócio Ambíguas -> Contrato Formal + Replay 500 Requisições:** implementação ingênua acertou `242/500 (48.4%)` vs. Contrato + Replay **`500/500 (100.0%)`**.

---

## Etapa 17 (PoC 20): Memória Certificada de Blocos Provados (*Proof-Carrying Cache*)

Fluxo de **100 tarefas de síntese Rust** (20 famílias x 5 variações com paráfrase e mutação de parâmetros) comparando execução fria vs. `CertifiedBlockStore` (kNN + validação de pré-condições sem rechamar Z3/`rustc`) ([`pocs/poc20_certified_code_memory.py`](pocs/poc20_certified_code_memory.py)):

- **Como rodar:** `python3 pocs/poc20_certified_code_memory.py`
- **Status:** `PASS` ([`results/poc20_certified_memory.log`](results/poc20_certified_memory.log))
- **Resultados reais:**
  - **Modo A (Cold, sem memória):** `20.008,2 ms` (`Z3=100`, `rustc=100`).
  - **Modo B (Certified Memory):** `4.382,4 ms` (`Z3=20`, `rustc=20`).
  - **Cache Hit Rate (kNN):** **`80/100 (80.0%)`** | **Redução de compilações:** `100 -> 20` (**5.0x menos chamadas**) | **Speedup fim-a-fim real:** **`4.57x`** | **Equivalência funcional:** `100/100 (100.0%)`.

---

## Etapa 18 (PoC 21 — O "Santo Graal" Unificado Ponta a Ponta)

O orquestrador [`HolyGrailPipeline`](pocs/poc21_holy_grail_e2e.py) recebe **uma única Especificação de Arquiteto** para um *Edge AI Ternary Telemetry Gateway* de 5 módulos e executa todo o funil determinístico + formal + E-Graph + co-simulação RTL + enxame SQL, emitindo certificado criptográfico em [`results/holy_grail_certificate.json`](results/holy_grail_certificate.json):

- **Como rodar:** `python3 pocs/poc21_holy_grail_e2e.py`
- **Status:** `PASS` (`5/5 CERTIFIED` em `1.470,55 ms`, `sintaxe=0`, `tipo=0`, `overflow/UB=0`, `mismatch_RTL=0`) — log em [`results/poc21_holy_grail_e2e.log`](results/poc21_holy_grail_e2e.log)
- **Módulos certificados no certificado (`Spec SHA-256: 6d2ad1a58520daca`):**
  1. `packet_router`: compilação determinística (**0 IA**) -> **`Rust == C == Verilog (54/54)`** (`339.6 ms`).
  2. `ring_buffer`: Typed-Hole + Z3 (`UNSAT`) + `rustc -O -C overflow-checks=on -D warnings` (`412.9 ms`).
  3. `shift_norm_opt`: E-Graph (`39 -> 3`, 0 mul, 0 div) + Z3 (`UNSAT`) + **`Rust == C = 4495500`** (`420.61 ms`).
  4. `ternary_dma_core`: `unsafe` isolado (**`6.67% < 10%`**) + Z3 (`UNSAT`) + co-simulação `ternary_npu_top.v`: **`Rust == RTL [50, -10, -20, 65, 50, 0, 0, 65]`** (`295.75 ms`).
  5. `audit_sql_store`: Enxame SQL + `sqlite3` -> **`40/40 (100.0%)`** (`1.17 ms`).

---

## Conclusões Práticas e Próximos Passos para FPGA / ASIC

1. **Validação ponta a ponta comprovada:** É possível sair de um modelo open-weight real (`Qwen/Qwen2.5-3B` em GPU CUDA), comprimir projeções lineares para `{-1, 0, +1}` empacotadas em `2 bits/peso`, e executar o recorte real diretamente em RTL Verilog sem nenhum multiplicador ou divisor com **match 100% bit a bit**.
2. **Qualidade em modelos 3B+:** A destilação curta de 80 passos (40s) recuperou a perplexidade em quase 20.000x (`3.24e7 -> 1.69e3`), mas a recuperação integral até `<20 PPL` em modelos pré-treinados de bilhões de parâmetros exige *Quantization-Aware Training* (QAT) prolongado ou modelos treinados nativamente em 1.58-bit (como demonstrado no Caminho 2A da PoC 8).
3. **Próximos passos para FPGA (Lattice ECP5 / Xilinx UltraScale+) e ASIC:**
   - Instanciar múltiplos tiles `ternary_lut_tile_4x4` em arranjo sistólico (ex: 16x16 = 16 tiles, ~40K LUT4) alimentados por BRAM/URAM em *double-buffering*.
   - Integrar interface AXI4-Stream para leitura direta do arquivo `.bin` (`2 bits/peso`) gerado pelo `hardware_manifest.json`.
   - Executar Place & Route (`nextpnr-ecp5` ou OpenLane/Sky130 para ASIC) para medir $F_{\max}$ e potência dinâmica real pós-roteamento.
