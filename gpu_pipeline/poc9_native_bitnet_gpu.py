#!/usr/bin/env python3
"""
Etapa 6 (PoC 9): Modelo Nativo 1.58-bit (microsoft/bitnet-b1.58-2B-4T) em GPU CUDA + RTL
Valida um LLM treinado nativamente em {-1, 0, +1} (sem colapso de PPL pos-quantizacao),
mede PPL real no WikiText-2, VRAM e throughput, e exporta um recorte real 16x16
para co-simulacao bit-exata no pipeline Verilog RTL (ternary_npu_top).

Execucao via Modal:
  modal run gpu_pipeline/poc9_native_bitnet_gpu.py
"""

import json
import math
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("llm-silicon-codesign-poc9-bitnet")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.6.0",
        "transformers>=4.51.0",
        "datasets>=3.0.0",
        "accelerate>=1.0.0",
        "numpy>=1.26.0",
    )
)


@app.function(image=image, gpu="A100-40GB", timeout=1800)
def run_native_bitnet():
    import numpy as np
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)

    model_id = "microsoft/bitnet-b1.58-2B-4T"
    print(f"=== Etapa 6 (PoC 9): Modelo Nativo 1.58-bit ({model_id}) ===")
    print(f"GPU: {gpu_name} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16
    ).to(device)
    model.eval()
    torch.cuda.synchronize()
    vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Carregado em {time.time() - t0:.1f}s | Params: {n_params:,} | VRAM alocada: {vram_gb:.2f} GB")

    # Carrega WikiText-2
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    eval_text = "\n\n".join([t for t in ds["test"]["text"] if len(t.strip()) > 40][:120])
    eval_ids = tokenizer(eval_text, return_tensors="pt").input_ids[0]
    seq_len = 256
    eval_chunks = [
        eval_ids[i : i + seq_len]
        for i in range(0, min(len(eval_ids) - seq_len, seq_len * 24), seq_len)
    ]
    eval_batch = torch.stack(eval_chunks).to(device)

    total_nll = 0.0
    total_tok = 0
    t_eval0 = time.time()
    with torch.no_grad():
        for i in range(0, eval_batch.shape[0], 4):
            inp = eval_batch[i : i + 4]
            out = model(inp, labels=inp)
            n_tok = inp.numel() - inp.shape[0]
            total_nll += out.loss.item() * n_tok
            total_tok += n_tok
    torch.cuda.synchronize()
    eval_sec = time.time() - t_eval0
    ppl = math.exp(total_nll / total_tok)
    tok_per_s = total_tok / eval_sec
    print(f"PPL Nativo 1.58-bit (WikiText-2, 0 passos de retreino): {ppl:.3f}")
    print(f"Throughput avaliacao: {tok_per_s:.1f} tok/s ({total_tok} tokens em {eval_sec:.2f}s)")

    # Teste rapido de geracao coerente
    prompt = "The main advantage of ternary neural network hardware is"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    gen_text = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
    print(f"Amostra de geracao: {gen_text!r}")

    # Extrai recorte real 16x16 de uma camada BitLinear / gate_proj para co-simulacao RTL
    cosim_sample = None
    for name, mod in model.named_modules():
        if hasattr(mod, "weight") and ("gate_proj" in name or "up_proj" in name):
            w = mod.weight.detach()
            # Em BitNet, pesos podem estar em uint8 empacotado (4 por byte) ou float ternario {-1,0,+1}*scale
            if w.dtype == torch.uint8:
                # Desempacota 2-bit BitNet: 0->-1, 1->0, 2->+1 (ou similar); extrai primeiros 16x16
                w_u = w[:4, :16].cpu().numpy()  # 4 linhas empacotadas -> 16 linhas
                unpacked = np.zeros((16, 16), dtype=np.int8)
                for r in range(4):
                    for sub in range(4):
                        vals = ((w_u[r] >> (sub * 2)) & 0x3).astype(np.int8) - 1
                        unpacked[r * 4 + sub] = np.clip(vals, -1, 1)
                w_slice = unpacked
            else:
                w_f = w[:16, :16].float().cpu()
                scale = w_f.abs().mean().clamp(min=1e-5)
                w_slice = torch.clamp(torch.round(w_f / scale), -1.0, 1.0).to(torch.int8).numpy()

            rng = np.random.default_rng(99)
            x_slice = rng.integers(-64, 65, size=(16,), dtype=np.int8)
            cosim_sample = {
                "model_id": model_id,
                "layer_name": name,
                "orig_dtype": str(w.dtype),
                "w_16x16": w_slice.tolist(),
                "x_16": x_slice.tolist(),
            }
            break

    return {
        "model_id": model_id,
        "gpu": gpu_name,
        "params": n_params,
        "vram_gb": round(vram_gb, 2),
        "ppl_wikitext2": round(ppl, 3),
        "tok_per_s": round(tok_per_s, 1),
        "gen_text": gen_text,
        "cosim_sample": cosim_sample,
    }


@app.local_entrypoint()
def main():
    res = run_native_bitnet.remote()
    out_dir = Path("results/poc9_bitnet")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(res, f, indent=2)

    # Co-simulacao RTL com o recorte real do BitNet 1.58-bit
    sample = res["cosim_sample"]
    import numpy as np

    W = np.array(sample["w_16x16"], dtype=np.int32)
    x = np.array(sample["x_16"], dtype=np.int32)
    y_golden = (W @ x).astype(np.int32)

    nl_golden = np.zeros(16, dtype=np.int32)
    for rg in range(4):
        grp = y_golden[rg * 4 : (rg + 1) * 4]
        relu = np.maximum(0, grp)
        mx = int(np.max(relu))
        msb = (mx.bit_length() - 1) if mx > 0 else 0
        shift = max(0, msb - 6)
        nl_golden[rg * 4 : (rg + 1) * 4] = np.clip(relu >> shift, 0, 127)

    # Reutiliza os arquivos .hex em results/exported_ternary/ para rodar tb_cosim_etapa4.v
    exp_dir = Path("results/exported_ternary")
    exp_dir.mkdir(parents=True, exist_ok=True)

    def enc(v):
        return 1 if v == 1 else (2 if v == -1 else 0)

    w_hex = []
    for rg in range(4):
        for kt in range(4):
            w32 = 0
            for r in range(4):
                rb = 0
                for c in range(4):
                    rb |= enc(int(W[rg * 4 + r, kt * 4 + c])) << (c * 2)
                w32 |= rb << (r * 8)
            w_hex.append(f"{w32:08x}")

    (exp_dir / "cosim_weights.hex").write_text("\n".join(w_hex) + "\n")
    (exp_dir / "cosim_inputs.hex").write_text("\n".join(f"{(int(v) & 0xff):02x}" for v in x) + "\n")
    (exp_dir / "cosim_golden_y.hex").write_text("\n".join(f"{(int(v) & 0xffffff):06x}" for v in y_golden) + "\n")
    (exp_dir / "cosim_golden_nl.hex").write_text("\n".join(f"{(int(v) & 0xff):02x}" for v in nl_golden) + "\n")

    subprocess.run([
        "iverilog", "-g2012", "-o", "/tmp/tb_poc9_cosim.vvp",
        "rtl/symbolic_router_pg.v", "rtl/ternary_lut_tile_4x4.v",
        "rtl/nonlinear_pipeline.v", "rtl/ternary_npu_top.v", "rtl/tb_cosim_etapa4.v",
    ], check=True)
    vvp_out = subprocess.run(["vvp", "/tmp/tb_poc9_cosim.vvp"], check=True, capture_output=True, text=True)

    log_txt = (
        f"=== Etapa 6 (PoC 9): Modelo Nativo 1.58-bit -> Verilog RTL ===\n"
        f"Modelo: {res['model_id']} | GPU: {res['gpu']}\n"
        f"Params: {res['params']:,} | VRAM: {res['vram_gb']} GB\n"
        f"PPL WikiText-2 (0 passos retreino): {res['ppl_wikitext2']}\n"
        f"Throughput: {res['tok_per_s']} tok/s\n"
        f"Geracao: {res['gen_text']}\n"
        f"Camada RTL: {sample['layer_name']} (dtype={sample['orig_dtype']})\n"
        f"Co-Sim RTL:\n{vvp_out.stdout.strip()}\n"
    )
    Path("results/poc9_native_bitnet.log").write_text(log_txt)
    print(log_txt)
