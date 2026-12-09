#!/usr/bin/env python3
"""
PoC 1: Compilador Deterministico (Codigo -> Pesos -> Verilog RTL)
Compila regras simbolicas de roteamento diretamente em matrizes de Transformer
(W_Q, W_K, W_V, W_O e MLP ternaria {-1, 0, +1}) com 0 passos de treino,
valida 100% de acuracia em 2.000 sequencias e exporta a MLP em Verilog com
constant folding (0 multiplicadores).
"""

import os
import time
import numpy as np


# Vocabulario simbolico (8 tokens)
# Sequencia de entrada: 4 tokens [SRC_ZONE, DST_ZONE, PROTO, PRIORITY]
# Tokens:
#   0: ZONE_INT (Interna)
#   1: ZONE_DMZ (DMZ)
#   2: ZONE_EXT (Externa)
#   3: PROTO_HTTPS
#   4: PROTO_SSH
#   5: PROTO_DROP_FLAG (Malformado/Blacklist)
#   6: PRIO_LOW
#   7: PRIO_HIGH

TOKEN_NAMES = [
    "ZONE_INT", "ZONE_DMZ", "ZONE_EXT",
    "PROTO_HTTPS", "PROTO_SSH", "PROTO_BAD",
    "PRIO_LOW", "PRIO_HIGH"
]

# Acoes de saida (classes 0, 1, 2):
#   0: DROP
#   1: FORWARD_FAST (Alta prioridade / Interno->DMZ ou HTTPS High)
#   2: FORWARD_STD  (Trafego valido padrao)
ACTION_NAMES = ["DROP", "FORWARD_FAST", "FORWARD_STD"]


def symbolic_routing_oracle(seq):
    """Regra simbolica exata de roteamento (especificacao em codigo)."""
    src, dst, proto, prio = seq
    # Regra 1: Protocolo ruim ou origem externa indo direto para interna -> DROP
    if proto == 5:  # PROTO_BAD
        return 0
    if src == 2 and dst == 0:  # ZONE_EXT -> ZONE_INT bloqueado
        return 0
    # Regra 2: Alta prioridade ou SSH interno->DMZ -> FORWARD_FAST
    if prio == 7:  # PRIO_HIGH
        return 1
    if src == 0 and dst == 1 and proto == 4:  # INT -> DMZ via SSH
        return 1
    # Regra 3: Caso contrario -> FORWARD_STD
    return 2


def compile_transformer_weights():
    """
    Compila as regras simbolicas diretamente em pesos de Transformer (0 passos de treino).
    d_model = 12:
      - dims 0..7: one-hot do token
      - dims 8..11: one-hot da posicao (0=SRC, 1=DST, 2=PROTO, 3=PRIO)
    """
    d_model = 12
    # Embedding deterministico (identidade para token + posicao)
    E_tok = np.zeros((8, d_model), dtype=np.int32)
    for i in range(8):
        E_tok[i, i] = 1
    E_pos = np.zeros((4, d_model), dtype=np.int32)
    for p in range(4):
        E_pos[p, 8 + p] = 1

    # 4 cabecas de atencao deterministicas: cada cabeca k atende estritamente a posicao k
    # usando W_Q e W_K sobre as dimensoes posicionais (8..11) com escala alta (hard attention).
    # W_O concatena o token de cada posicao em um vetor de estado de 32 bits/dims (4 x 8).
    heads = []
    for pos in range(4):
        W_Q = np.zeros((d_model, 4), dtype=np.float64)
        W_K = np.zeros((d_model, 4), dtype=np.float64)
        # Query sempre ativa para ler a posicao `pos`
        W_Q[8:, pos] = 10.0  # qualquer posicao pergunta pela posicao `pos`
        W_K[8 + pos, pos] = 10.0  # apenas a posicao `pos` responde
        W_V = np.zeros((d_model, 8), dtype=np.int32)
        W_V[:8, :] = np.eye(8, dtype=np.int32)
        W_O = np.zeros((8, 32), dtype=np.int32)
        W_O[:, pos * 8:(pos + 1) * 8] = np.eye(8, dtype=np.int32)
        heads.append((W_Q, W_K, W_V, W_O))

    # Agora o estado concatenado na posicao 0 tem dim=32:
    #   x[0..7]   = SRC   (0: INT, 1: DMZ, 2: EXT)
    #   x[8..15]  = DST   (8: INT, 9: DMZ, 10: EXT)
    #   x[16..23] = PROTO (19: HTTPS, 20: SSH, 21: BAD)
    #   x[24..31] = PRIO  (30: LOW, 31: HIGH)
    #
    # Compilamos a MLP ternaria W1 in {-1, 0, +1}^{32 x H}, b1, W2 in {-1, 0, +1}^{H x 3}, b2
    # Neuronios ocultos (H = 5) com ReLU(x @ W1 + b1):
    #   h0: PROTO_BAD -> x[21] >= 1 => b1=0
    #   h1: EXT->INT  -> x[2] + x[8] - 1 >= 1 (so ativa se ambos == 1) => b1=-1
    #   h2: PRIO_HIGH -> x[31] >= 1 => b1=0
    #   h3: INT->DMZ SSH -> x[0] + x[9] + x[20] - 2 >= 1 (so ativa se todos 3 == 1) => b1=-2
    #   h4: Bias constante ativo = 1 (para default FORWARD_STD)
    H = 5
    W1 = np.zeros((32, H), dtype=np.int32)
    b1 = np.zeros((H,), dtype=np.int32)

    # h0: PROTO_BAD
    W1[21, 0] = 1
    b1[0] = 0

    # h1: SRC=EXT (2) & DST=INT (8)
    W1[2, 1] = 1
    W1[8, 1] = 1
    b1[1] = -1

    # h2: PRIO=HIGH (31)
    W1[31, 2] = 1
    b1[2] = 0

    # h3: SRC=INT (0) & DST=DMZ (9) & PROTO=SSH (20)
    W1[0, 3] = 1
    W1[9, 3] = 1
    W1[20, 3] = 1
    b1[3] = -2

    # h4: sempre 1 (via soma de todas as posicoes de SRC: x[0]+x[1]+x[2] == 1)
    W1[0, 4] = 1
    W1[1, 4] = 1
    W1[2, 4] = 1
    b1[4] = 0

    # W2: {-1, 0, +1}^{H x 3} com prioridades via pesos inteiros ternarios?
    # Note: para manter W2 estritamente ternario {-1, 0, +1}, usamos:
    #   DROP (0): +h0 + h1 - h4  (se h0 ou h1=1, score>=0; se nenhum, score=-1)
    #   Wait: precisamos que DROP ganhe de FAST quando ambos h0/h1 e h2/h3=1!
    #   Solucao limpa com pesos estritamente em {-1, 0, +1}:
    #   Adicionamos h5, h6 como copias ou suprimimos FAST quando DROP esta ativo!
    #   Melhor ainda: W1/W2 estritamente {-1, 0, +1} adicionando inibicao direta em h2 e h3:
    #   h2_clean = ReLU(x[31] - x[21] - x[2] - x[8] + ...) -> espera: se x[2]=1 e x[8]=0, nao eh DROP!
    #   Entao adicionamos h2_inhib = h1 (ja temos!) em uma 2a camada ou duplicamos h0/h1 em H!
    #   Duplicar h0 e h1 em neuronios redundantes mantem W1 e W2 100% em {-1, 0, +1}:
    #   Se h0_a, h0_b, h0_c (3 copias de PROTO_BAD) e h1_a, h1_b, h1_c (3 copias de EXT->INT),
    #   entao DROP tem score 3 quando ativo, vencendo FAST (score max 2) e STD (score 1)!
    H = 9
    W1 = np.zeros((32, H), dtype=np.int32)
    b1 = np.zeros((H,), dtype=np.int32)

    # h0, h1, h2: 3 copias de PROTO_BAD
    for j in (0, 1, 2):
        W1[21, j] = 1
        b1[j] = 0
    # h3, h4, h5: 3 copias de EXT->INT
    for j in (3, 4, 5):
        W1[2, j] = 1
        W1[8, j] = 1
        b1[j] = -1
    # h6: PRIO_HIGH
    W1[31, 6] = 1
    b1[6] = 0
    # h7: INT->DMZ SSH
    W1[0, 7] = 1
    W1[9, 7] = 1
    W1[20, 7] = 1
    b1[7] = -2
    # h8: Default active (=1)
    W1[0, 8] = 1
    W1[1, 8] = 1
    W1[2, 8] = 1
    b1[8] = 0

    W2 = np.zeros((H, 3), dtype=np.int32)
    # Class 0 (DROP): +1 para h0..h5
    W2[0:6, 0] = 1
    # Class 1 (FAST): +1 para h6, h7
    W2[6:8, 1] = 1
    # Class 2 (STD): +1 para h8
    W2[8, 2] = 1
    b2 = np.array([0, 0, 0], dtype=np.int32)

    # Verifica estritamente ternario {-1, 0, +1}
    assert set(np.unique(W1)).issubset({-1, 0, 1})
    assert set(np.unique(W2)).issubset({-1, 0, 1})

    return E_tok, E_pos, heads, W1, b1, W2, b2


def forward_compiled(seq, weights):
    E_tok, E_pos, heads, W1, b1, W2, b2 = weights
    X = E_tok[seq] + E_pos  # (4, 12)

    # Multi-head attention
    concat_out = np.zeros((32,), dtype=np.int32)
    for W_Q, W_K, W_V, W_O in heads:
        Q = X @ W_Q  # (4, 4)
        K = X @ W_K  # (4, 4)
        scores = Q @ K.T  # (4, 4)
        # Softmax deterministico (hardmax no token 0)
        exps = np.exp(scores[0] - np.max(scores[0]))
        attn = exps / np.sum(exps)
        # Arredonda para inteiro exato (pesos = 100.0 garantem 1.0000000)
        attn_idx = int(np.argmax(attn))
        V = X @ W_V  # (4, 8)
        head_out = V[attn_idx]  # (8,)
        concat_out += head_out @ W_O

    # Ternary MLP: ReLU(concat_out @ W1 + b1) @ W2 + b2
    h_pre = concat_out @ W1 + b1
    h = np.maximum(0, h_pre)
    logits = h @ W2 + b2
    # Desempate deterministico: DROP > FAST > STD (ordem 0, 1, 2 ja favorece menor indice no argmax)
    return int(np.argmax(logits)), concat_out, h, logits


def export_mlp_verilog(W1, b1, W2, b2, out_path):
    """
    Exporta a MLP ternaria para Verilog RTL com constant folding:
    pesos 0 sao omitidos, pesos +1 viram soma, pesos -1 viram subtracao.
    Zero multiplicadores!
    """
    H = W1.shape[1]
    lines = [
        "// Gerado automaticamente por poc1_deterministic_compiler.py",
        "// Constant folding ternario {-1, 0, +1}: ZERO multiplicadores",
        "module compiled_router_mlp (",
        "    input  wire [31:0] features_in,",
        "    output wire [1:0]  action_out,",
        "    output wire signed [7:0] score_drop,",
        "    output wire signed [7:0] score_fast,",
        "    output wire signed [7:0] score_std",
        ");",
        "",
    ]

    for j in range(H):
        terms = []
        for i in range(32):
            w = int(W1[i, j])
            if w == 1:
                terms.append(f"$signed({{7'b0, features_in[{i}]}})")
            elif w == -1:
                terms.append(f"-$signed({{7'b0, features_in[{i}]}})")
        if int(b1[j]) != 0:
            val = int(b1[j])
            b_lit = f"(-8'sd{abs(val)})" if val < 0 else f"8'sd{val}"
            terms.append(b_lit)
        expr = " + ".join(terms) if terms else "8'sd0"
        lines.append(f"    wire signed [7:0] h_pre_{j} = {expr};")
        lines.append(f"    wire signed [7:0] h_{j} = (h_pre_{j} > 0) ? h_pre_{j} : 8'sd0;")

    lines.append("")
    out_names = ["score_drop", "score_fast", "score_std"]
    for c in range(3):
        terms = []
        for j in range(H):
            w = int(W2[j, c])
            if w == 1:
                terms.append(f"h_{j}")
            elif w == -1:
                terms.append(f"-h_{j}")
        if int(b2[c]) != 0:
            terms.append(f"$signed(8'sd{int(b2[c])})")
        expr = " + ".join(terms) if terms else "8'sd0"
        lines.append(f"    assign {out_names[c]} = {expr};")

    lines.extend([
        "",
        "    // Argmax deterministico",
        "    assign action_out = (score_drop >= score_fast && score_drop >= score_std) ? 2'd0 :",
        "                        (score_fast >= score_std) ? 2'd1 : 2'd2;",
        "",
        "endmodule",
        ""
    ])

    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def main():
    t0 = time.perf_counter()
    weights = compile_transformer_weights()
    t_compile = (time.perf_counter() - t0) * 1000.0

    rng = np.random.default_rng(42)
    n_seqs = 2000
    correct = 0
    class_counts = {0: 0, 1: 0, 2: 0}

    t1 = time.perf_counter()
    for _ in range(n_seqs):
        src = int(rng.choice([0, 1, 2]))
        dst = int(rng.choice([0, 1, 2]))
        proto = int(rng.choice([3, 4, 5]))
        prio = int(rng.choice([6, 7]))
        seq = [src, dst, proto, prio]

        gt = symbolic_routing_oracle(seq)
        pred, _, _, _ = forward_compiled(seq, weights)
        class_counts[gt] += 1
        if pred == gt:
            correct += 1
    t_eval = (time.perf_counter() - t1) * 1000.0

    _, _, _, W1, b1, W2, b2 = weights
    os.makedirs("rtl", exist_ok=True)
    verilog_path = os.path.join("rtl", "compiled_router_mlp.v")
    export_mlp_verilog(W1, b1, W2, b2, verilog_path)

    acc = 100.0 * correct / n_seqs
    nonzero_w1 = int(np.count_nonzero(W1))
    nonzero_w2 = int(np.count_nonzero(W2))

    print("=== PoC 1: Compilador Deterministico (Codigo -> Pesos -> Verilog RTL) ===")
    print(f"Passos de treino:          0")
    print(f"Tempo de compilacao:       {t_compile:.4f} ms")
    print(f"Sequencias testadas:       {n_seqs}")
    print(f"Distribuicao (DROP/FAST/STD): {class_counts}")
    print(f"Acuracia:                  {correct}/{n_seqs} ({acc:.2f}%)")
    print(f"Tempo de inferencia (CPU): {t_eval:.2f} ms ({t_eval/n_seqs:.4f} ms/seq)")
    print(f"Pesos ternarios W1:        {W1.shape}, nao-zeros = {nonzero_w1}/{W1.size}")
    print(f"Pesos ternarios W2:        {W2.shape}, nao-zeros = {nonzero_w2}/{W2.size}")
    print(f"Multiplicadores no RTL:    0 (constant folding)")
    print(f"Verilog exportado em:      {verilog_path}")
    assert acc == 100.0, f"Esperado 100%, obtido {acc}%"
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
