#!/usr/bin/env python3
"""
Etapa 3: Validacao Real em GPU CUDA (Modal) com Modelo Open-Weight (Qwen/Qwen2.5-3B)
1. Carrega Qwen/Qwen2.5-3B em BF16, mede PPL (WikiText-2) e VRAM como baseline.
2. Mede redundancia por camada (similaridade cosseno entrada/saida) e aplica poda estrutural (~16.7%, 6/36 blocos).
3. Converte projecoes lineares para TernaryLinearSTE ({-1, 0, +1} + ativacao INT8).
4. Mede PPL Ternario Zero-Shot e roda destilacao curta (KL-Divergence vs professor BF16).
5. Registra PPL Pos-Destilacao, tamanho em disco/VRAM antes e depois.
6. Exporta pesos ternarios empacotados (2 bits/peso em .bin + hardware_manifest.json)
   incluindo um recorte real da primeira camada MLP para co-simulacao RTL na Etapa 4.

Execucao via Modal:
  modal run gpu_pipeline/run_gpu_validation.py
"""

import json
import math
import os
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("llm-silicon-codesign-etapa3")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.6.0",
        "transformers>=4.46.0",
        "datasets>=3.0.0",
        "accelerate>=1.0.0",
        "numpy>=1.26.0",
    )
)


@app.function(image=image, gpu="A100-40GB", timeout=1800)
def run_on_gpu():
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    assert torch.cuda.is_available(), "CUDA nao disponivel!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    nvidia_smi_out = subprocess.check_output(["nvidia-smi"], text=True)

    print("=== Etapa 3: Diagnostico GPU CUDA ===")
    print(f"GPU: {gpu_name} | VRAM Total: {total_vram_gb:.2f} GB")
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")

    model_id = "Qwen/Qwen2.5-3B"
    print(f"\nCarregando {model_id} em BF16...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    teacher = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16
    ).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    torch.cuda.synchronize()
    vram_teacher_gb = torch.cuda.max_memory_allocated() / (1024**3)
    n_params_orig = sum(p.numel() for p in teacher.parameters())
    bf16_disk_mb = n_params_orig * 2 / (1024**2)
    print(f"Parametros originais: {n_params_orig:,} | Tamanho BF16: {bf16_disk_mb:.1f} MB | VRAM alocada: {vram_teacher_gb:.2f} GB")

    # Carrega WikiText-2 (namespace canonico Salesforce/wikitext)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    eval_text = "\n\n".join([t for t in ds["test"]["text"] if len(t.strip()) > 40][:120])
    train_texts = [t for t in ds["train"]["text"] if len(t.strip()) > 60][:400]

    eval_ids = tokenizer(eval_text, return_tensors="pt").input_ids[0]
    seq_len = 256
    eval_chunks = [
        eval_ids[i : i + seq_len]
        for i in range(0, min(len(eval_ids) - seq_len, seq_len * 24), seq_len)
    ]
    eval_batch = torch.stack(eval_chunks).to(device)  # (24, 256)

    def measure_ppl(mdl, batch):
        mdl.eval()
        total_nll = 0.0
        total_tok = 0
        with torch.no_grad():
            for i in range(0, batch.shape[0], 4):
                inp = batch[i : i + 4]
                out = mdl(inp, labels=inp)
                n_tok = inp.numel() - inp.shape[0]
                total_nll += out.loss.item() * n_tok
                total_tok += n_tok
        return math.exp(total_nll / total_tok)

    ppl_bf16 = measure_ppl(teacher, eval_batch)
    print(f"PPL Baseline BF16 (WikiText-2): {ppl_bf16:.3f}")

    # 2. Medir redundancia por camada (similaridade cosseno entrada/saida)
    layer_cos = []
    n_layers = len(teacher.model.layers)

    def make_hook(idx, store):
        def hook_fn(mod, inp, out):
            x_in = inp[0].detach().float()
            x_out = out[0].detach().float() if isinstance(out, tuple) else out.detach().float()
            cos = F.cosine_similarity(x_in.reshape(-1, x_in.shape[-1]), x_out.reshape(-1, x_out.shape[-1]), dim=-1).mean().item()
            store[idx] = cos
        return hook_fn

    cos_dict = {}
    hooks = [teacher.model.layers[i].register_forward_hook(make_hook(i, cos_dict)) for i in range(n_layers)]
    with torch.no_grad():
        _ = teacher(eval_batch[:4])
    for h in hooks:
        h.remove()

    print("\nSimilaridade Cosseno Entrada/Saida por Camada (Top-8 mais redundantes):")
    sorted_layers = sorted(cos_dict.items(), key=lambda x: x[1], reverse=True)
    for idx, c in sorted_layers[:8]:
        print(f"  Layer {idx:2d}: cos = {c:.5f}")

    # Poda estrutural de 6 camadas (~16.7% das 36 camadas) — evitando camada 0 e ultima (35)
    prunable = [idx for idx, _ in sorted_layers if idx not in (0, n_layers - 1)]
    pruned_set = sorted(prunable[:6])
    kept_indices = [i for i in range(n_layers) if i not in pruned_set]
    print(f"Camadas podadas ({len(pruned_set)}/{n_layers} = {100*len(pruned_set)/n_layers:.1f}%): {pruned_set}")

    # 3. Cria aluno podado e converte projecoes lineares para TernaryLinearSTE
    import copy
    student = copy.deepcopy(teacher)
    student.model.layers = nn.ModuleList([student.model.layers[i] for i in kept_indices])
    for new_idx, layer in enumerate(student.model.layers):
        layer.self_attn.layer_idx = new_idx

    class TernaryLinearSTE(nn.Module):
        def __init__(self, orig_linear: nn.Linear):
            super().__init__()
            self.in_features = orig_linear.in_features
            self.out_features = orig_linear.out_features
            self.weight = nn.Parameter(orig_linear.weight.detach().clone())
            self.bias = nn.Parameter(orig_linear.bias.detach().clone()) if orig_linear.bias is not None else None

        def forward(self, x):
            w = self.weight
            gamma = w.abs().mean().clamp(min=1e-5)
            w_scaled = w / gamma
            w_q = torch.clamp(torch.round(w_scaled), -1.0, 1.0)
            w_ste = (w_scaled + (w_q - w_scaled).detach()) * gamma
            # Quantizacao simetrica INT8 nas ativacoes com STE
            x_scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
            x_q = torch.clamp(torch.round(x / x_scale), -127.0, 127.0)
            x_ste = x + (x_q * x_scale - x).detach()
            return F.linear(x_ste.to(w_ste.dtype), w_ste, self.bias)

    target_proj_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    ternary_layers_count = 0
    for layer in student.model.layers:
        for attr_parent in (layer.self_attn, layer.mlp):
            for pname in target_proj_names:
                if hasattr(attr_parent, pname):
                    orig = getattr(attr_parent, pname)
                    if isinstance(orig, nn.Linear):
                        setattr(attr_parent, pname, TernaryLinearSTE(orig))
                        ternary_layers_count += 1

    student.to(device)
    for p in student.parameters():
        p.requires_grad = True

    ppl_ternary_zeroshot = measure_ppl(student, eval_batch)
    print(f"PPL Ternario + Poda Zero-Shot ({ternary_layers_count} projecoes): {ppl_ternary_zeroshot:.3f}")

    # 4. Destilacao curta (KL-Divergence contra logits do professor BF16)
    train_text = "\n\n".join(train_texts)
    train_ids = tokenizer(train_text, return_tensors="pt").input_ids[0]
    train_chunks = [
        train_ids[i : i + seq_len]
        for i in range(0, min(len(train_ids) - seq_len, seq_len * 200), seq_len)
    ]
    train_tensor = torch.stack(train_chunks)

    opt = torch.optim.AdamW(student.parameters(), lr=1.5e-4, weight_decay=0.01)
    distill_steps = 80
    batch_size = 4
    T = 2.0

    t_distill0 = time.time()
    student.train()
    for step in range(distill_steps):
        idx = torch.randint(0, train_tensor.shape[0], (batch_size,))
        inp = train_tensor[idx].to(device)
        with torch.no_grad():
            t_logits = teacher(inp).logits.float()
        s_out = student(inp, labels=inp)
        s_logits = s_out.logits.float()

        loss_kl = F.kl_div(
            F.log_softmax(s_logits / T, dim=-1),
            F.softmax(t_logits / T, dim=-1),
            reduction="batchmean",
        ) * (T * T)
        loss = 0.7 * loss_kl + 0.3 * s_out.loss.float()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if (step + 1) % 20 == 0:
            print(f"  [Distill step {step+1:3d}/{distill_steps}] loss = {loss.item():.4f}")

    distill_sec = time.time() - t_distill0
    ppl_ternary_distilled = measure_ppl(student, eval_batch)
    vram_peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"PPL Ternario Pos-Destilacao ({distill_steps} passos, {distill_sec:.1f}s): {ppl_ternary_distilled:.3f}")

    # 5. Empacota pesos ternarios (2 bits/peso) em .bin + hardware_manifest.json
    # Codificacao 2 bits/peso: 00 -> 0, 01 -> +1, 10 -> -1 (4 pesos por byte)
    student.eval()
    packed_chunks = []
    manifest_layers = []
    byte_offset = 0
    total_ternary_params = 0
    total_non_ternary_params = 0

    # Tambem exportamos um recorte exato 16x16 de weights + 16 ativacoes INT8 para co-simulacao RTL (Etapa 4)
    cosim_sample = None

    for name, mod in student.named_modules():
        if isinstance(mod, TernaryLinearSTE):
            w = mod.weight.detach().float()
            gamma = w.abs().mean().clamp(min=1e-5).item()
            w_q = torch.clamp(torch.round(w / gamma), -1.0, 1.0).cpu().to(torch.int8).numpy()
            total_ternary_params += w_q.size

            if cosim_sample is None and "mlp.gate_proj" in name:
                # Recorte 16x16 real da primeira camada MLP
                w_slice = w_q[:16, :16].copy()
                rng = np.random.default_rng(42)
                x_slice = rng.integers(-64, 65, size=(16,), dtype=np.int8)
                cosim_sample = {
                    "layer_name": name,
                    "gamma": gamma,
                    "w_16x16": w_slice.tolist(),
                    "x_16": x_slice.tolist(),
                }

            # Empacota 4 trits por byte (2 bits/peso: 0->00, +1->01, -1->10)
            flat = w_q.reshape(-1)
            pad = (4 - (flat.size % 4)) % 4
            if pad > 0:
                flat = np.pad(flat, (0, pad), constant_values=0)
            codes = np.zeros_like(flat, dtype=np.uint8)
            codes[flat == 1] = 1
            codes[flat == -1] = 2
            c4 = codes.reshape(-1, 4)
            packed = (c4[:, 0] | (c4[:, 1] << 2) | (c4[:, 2] << 4) | (c4[:, 3] << 6)).astype(np.uint8)
            raw_bytes = packed.tobytes()
            packed_chunks.append(raw_bytes)

            manifest_layers.append({
                "name": name,
                "shape": list(w_q.shape),
                "gamma": gamma,
                "byte_offset": byte_offset,
                "byte_length": len(raw_bytes),
                "sparsity_zero_pct": float(np.mean(w_q == 0) * 100.0),
            })
            byte_offset += len(raw_bytes)
        elif isinstance(mod, (nn.Embedding, nn.Linear)):
            total_non_ternary_params += sum(p.numel() for p in mod.parameters())

    bin_bytes = b"".join(packed_chunks)
    ternary_bin_mb = len(bin_bytes) / (1024**2)
    embed_fp16_mb = total_non_ternary_params * 2 / (1024**2)
    total_student_disk_mb = ternary_bin_mb + embed_fp16_mb

    manifest = {
        "model_id": model_id,
        "gpu": gpu_name,
        "vram_total_gb": round(total_vram_gb, 2),
        "vram_peak_gb": round(vram_peak_gb, 2),
        "orig_params": n_params_orig,
        "orig_bf16_mb": round(bf16_disk_mb, 2),
        "pruned_layers": pruned_set,
        "kept_layers": kept_indices,
        "ternary_params": total_ternary_params,
        "ternary_bin_mb": round(ternary_bin_mb, 2),
        "non_ternary_fp16_mb": round(embed_fp16_mb, 2),
        "total_compressed_mb": round(total_student_disk_mb, 2),
        "ppl_bf16": round(ppl_bf16, 3),
        "ppl_ternary_zeroshot": round(ppl_ternary_zeroshot, 3),
        "ppl_ternary_distilled": round(ppl_ternary_distilled, 3),
        "distill_steps": distill_steps,
        "distill_sec": round(distill_sec, 2),
        "encoding": "2bit_per_trit (00=0, 01=+1, 10=-1, LSB-first 4/byte)",
        "layers": manifest_layers,
    }

    print(f"\n=== Resumo Exportacao Etapa 3 ===")
    print(f"Tamanho BF16 original:   {bf16_disk_mb:.1f} MB")
    print(f"Pesos ternarios (.bin):  {ternary_bin_mb:.1f} MB (2 bits/peso)")
    print(f"Total comprimido (+emb): {total_student_disk_mb:.1f} MB ({bf16_disk_mb/total_student_disk_mb:.2f}x reducao)")
    print(f"Tempo total GPU:         {time.time() - t_start:.1f}s")

    return {
        "manifest": manifest,
        "cosim_sample": cosim_sample,
        "nvidia_smi": nvidia_smi_out,
        # Retorna primeiros 64 KB do .bin como amostra real verificavel + tamanho total
        "bin_head_bytes": bin_bytes[:65536],
        "bin_total_bytes": len(bin_bytes),
    }


@app.local_entrypoint()
def main():
    res = run_on_gpu.remote()
    out_dir = Path("results/exported_ternary")
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "hardware_manifest.json", "w") as f:
        json.dump(res["manifest"], f, indent=2)
    with open(out_dir / "cosim_sample.json", "w") as f:
        json.dump(res["cosim_sample"], f, indent=2)
    with open(out_dir / "ternary_weights_sample.bin", "wb") as f:
        f.write(res["bin_head_bytes"])

    log_lines = [
        "=== Etapa 3: Validacao Real em GPU CUDA (Modal) ===",
        res["nvidia_smi"],
        json.dumps({k: v for k, v in res["manifest"].items() if k != "layers"}, indent=2),
        f"Total .bin gerado na GPU: {res['bin_total_bytes']:,} bytes ({res['bin_total_bytes']/(1024**2):.2f} MB)",
        f"Amostra salva em: {out_dir}/ternary_weights_sample.bin",
        f"Manifesto salvo em: {out_dir}/hardware_manifest.json",
        f"Recorte 16x16 para Etapa 4 salvo em: {out_dir}/cosim_sample.json",
    ]
    with open("results/etapa3_gpu.log", "w") as f:
        f.write("\n".join(log_lines))
    print("\n".join(log_lines[-5:]))
