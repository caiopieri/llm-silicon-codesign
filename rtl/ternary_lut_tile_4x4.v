// Tile Matricial Ternario 4x4 baseado em Bancos LUT Compartilhados de 2 Trits
// Codificacao 2 bits/peso: 2'b00 = 0, 2'b01 = +1, 2'b10 = -1, 2'b11 = 0
// ZERO multiplicadores: apenas somas, subtracoes e multiplexacao.

module lut_2trit_bank (
    input  wire signed [7:0]  x0,
    input  wire signed [7:0]  x1,
    input  wire        [3:0]  trits_2, // {w1[1:0], w0[1:0]}
    output reg  signed [9:0]  lut_val
);
    wire signed [9:0] s_x0 = {{2{x0[7]}}, x0};
    wire signed [9:0] s_x1 = {{2{x1[7]}}, x1};

    // Precomputacao compartilhada das combinacoes de 2 trits (0 multiplicadores)
    wire signed [9:0] p0_p1 = s_x0 + s_x1;
    wire signed [9:0] p0_m1 = s_x0 - s_x1;
    wire signed [9:0] m0_p1 = s_x1 - s_x0;
    wire signed [9:0] m0_m1 = -(s_x0 + s_x1);

    always @(*) begin
        case (trits_2)
            4'b00_00: lut_val = 10'sd0;
            4'b00_01: lut_val = s_x0;
            4'b00_10: lut_val = -s_x0;
            4'b01_00: lut_val = s_x1;
            4'b01_01: lut_val = p0_p1;
            4'b01_10: lut_val = m0_p1;
            4'b10_00: lut_val = -s_x1;
            4'b10_01: lut_val = p0_m1;
            4'b10_10: lut_val = m0_m1;
            default:  lut_val = 10'sd0;
        endcase
    end
endmodule

module ternary_lut_tile_4x4 (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               pwr_en,     // Power/Clock gating do roteador
    input  wire               acc_clear,  // Zera acumuladores antes de um novo dot-product
    input  wire               acc_en,     // Habilita acumulacao do tile atual
    input  wire signed [7:0]  x0, x1, x2, x3,
    // Pesos empacotados: 4 linhas x 4 colunas x 2 bits = 32 bits
    // Linha r usa bits [r*8 +: 8] = {w_r3[1:0], w_r2[1:0], w_r1[1:0], w_r0[1:0]}
    input  wire        [31:0] weights_packed,
    output reg  signed [23:0] y0, y1, y2, y3,
    output reg                valid_out
);

    wire signed [9:0] lut_g0 [0:3];
    wire signed [9:0] lut_g1 [0:3];

    genvar r;
    generate
        for (r = 0; r < 4; r = r + 1) begin : gen_rows
            lut_2trit_bank bank_low (
                .x0(x0),
                .x1(x1),
                .trits_2(weights_packed[r*8 + 3 : r*8]),
                .lut_val(lut_g0[r])
            );
            lut_2trit_bank bank_high (
                .x0(x2),
                .x1(x3),
                .trits_2(weights_packed[r*8 + 7 : r*8 + 4]),
                .lut_val(lut_g1[r])
            );
        end
    endgenerate

    wire signed [23:0] sum0 = {{14{lut_g0[0][9]}}, lut_g0[0]} + {{14{lut_g1[0][9]}}, lut_g1[0]};
    wire signed [23:0] sum1 = {{14{lut_g0[1][9]}}, lut_g0[1]} + {{14{lut_g1[1][9]}}, lut_g1[1]};
    wire signed [23:0] sum2 = {{14{lut_g0[2][9]}}, lut_g0[2]} + {{14{lut_g1[2][9]}}, lut_g1[2]};
    wire signed [23:0] sum3 = {{14{lut_g0[3][9]}}, lut_g0[3]} + {{14{lut_g1[3][9]}}, lut_g1[3]};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            y0        <= 24'sd0;
            y1        <= 24'sd0;
            y2        <= 24'sd0;
            y3        <= 24'sd0;
            valid_out <= 1'b0;
        end else if (!pwr_en) begin
            // Power-gated: mantem saidas isoladas em 0 e nao chaveia acumuladores
            y0        <= 24'sd0;
            y1        <= 24'sd0;
            y2        <= 24'sd0;
            y3        <= 24'sd0;
            valid_out <= 1'b0;
        end else if (acc_clear && !acc_en) begin
            y0        <= 24'sd0;
            y1        <= 24'sd0;
            y2        <= 24'sd0;
            y3        <= 24'sd0;
            valid_out <= 1'b0;
        end else if (acc_en) begin
            y0        <= acc_clear ? sum0 : (y0 + sum0);
            y1        <= acc_clear ? sum1 : (y1 + sum1);
            y2        <= acc_clear ? sum2 : (y2 + sum2);
            y3        <= acc_clear ? sum3 : (y3 + sum3);
            valid_out <= 1'b1;
        end else begin
            valid_out <= 1'b0;
        end
    end

endmodule
