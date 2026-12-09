// Etapa 7 (PoC 10): Acelerador MoE Ternario com Power Gating Fisico por Expert
// Top-2-of-4 Router (0 multiplicadores) ativa apenas 2 dos 4 tiles LUT ternarios 4x4;
// os outros 2 experts permanecem fisicamente power-gated (expert_pwr_en = 0).

module moe_top2_router (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              valid_in,
    input  wire signed [7:0] s0, s1, s2, s3,
    output reg         [3:0] expert_pwr_en,
    output reg         [1:0] top1_idx,
    output reg         [1:0] top2_idx,
    output reg               valid_out
);
    // Comparacao combinacional Top-2 de 4 scores (sem softmax / sem divisao)
    reg [1:0] idx1, idx2;
    reg signed [7:0] v1, v2;
    integer i;
    reg signed [7:0] arr [0:3];

    always @(*) begin
        arr[0] = s0; arr[1] = s1; arr[2] = s2; arr[3] = s3;
        idx1 = 2'd0; v1 = arr[0];
        idx2 = 2'd1; v2 = arr[1];
        if (v2 > v1) begin
            idx1 = 2'd1; v1 = arr[1];
            idx2 = 2'd0; v2 = arr[0];
        end
        for (i = 2; i < 4; i = i + 1) begin
            if (arr[i] > v1) begin
                idx2 = idx1; v2 = v1;
                idx1 = i[1:0]; v1 = arr[i];
            end else if (arr[i] > v2) begin
                idx2 = i[1:0]; v2 = arr[i];
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            expert_pwr_en <= 4'b0000;
            top1_idx      <= 2'd0;
            top2_idx      <= 2'd0;
            valid_out     <= 1'b0;
        end else if (valid_in) begin
            expert_pwr_en <= (4'b0001 << idx1) | (4'b0001 << idx2);
            top1_idx      <= idx1;
            top2_idx      <= idx2;
            valid_out     <= 1'b1;
        end else begin
            expert_pwr_en <= 4'b0000;
            valid_out     <= 1'b0;
        end
    end
endmodule

module moe_ternary_router_top (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               router_valid,
    input  wire signed [7:0]  score0, score1, score2, score3,
    input  wire               acc_clear,
    input  wire               acc_en,
    input  wire signed [7:0]  x0, x1, x2, x3,
    // Pesos dos 4 experts (4 x 32 bits = 128 bits)
    input  wire        [31:0] w_exp0, w_exp1, w_exp2, w_exp3,
    output wire        [3:0]  expert_pwr_en,
    output wire        [1:0]  top1_idx,
    output wire        [1:0]  top2_idx,
    output wire signed [23:0] moe_y0, moe_y1, moe_y2, moe_y3,
    output wire               moe_valid
);
    wire r_valid;

    moe_top2_router u_moe_router (
        .clk(clk), .rst_n(rst_n),
        .valid_in(router_valid),
        .s0(score0), .s1(score1), .s2(score2), .s3(score3),
        .expert_pwr_en(expert_pwr_en),
        .top1_idx(top1_idx),
        .top2_idx(top2_idx),
        .valid_out(r_valid)
    );

    wire signed [23:0] ey0 [0:3];
    wire signed [23:0] ey1 [0:3];
    wire signed [23:0] ey2 [0:3];
    wire signed [23:0] ey3 [0:3];
    wire [3:0] ev;
    wire [31:0] w_all [0:3];
    assign w_all[0] = w_exp0;
    assign w_all[1] = w_exp1;
    assign w_all[2] = w_exp2;
    assign w_all[3] = w_exp3;

    genvar e;
    generate
        for (e = 0; e < 4; e = e + 1) begin : gen_experts
            ternary_lut_tile_4x4 u_exp (
                .clk(clk),
                .rst_n(rst_n),
                .pwr_en(expert_pwr_en[e]),
                .acc_clear(acc_clear),
                .acc_en(acc_en),
                .x0(x0), .x1(x1), .x2(x2), .x3(x3),
                .weights_packed(w_all[e]),
                .y0(ey0[e]), .y1(ey1[e]), .y2(ey2[e]), .y3(ey3[e]),
                .valid_out(ev[e])
            );
        end
    endgenerate

    // Soma das saidas dos experts (experts desligados ja entregam 0)
    assign moe_y0 = ey0[0] + ey0[1] + ey0[2] + ey0[3];
    assign moe_y1 = ey1[0] + ey1[1] + ey1[2] + ey1[3];
    assign moe_y2 = ey2[0] + ey2[1] + ey2[2] + ey2[3];
    assign moe_y3 = ey3[0] + ey3[1] + ey3[2] + ey3[3];
    assign moe_valid = |ev;

endmodule
