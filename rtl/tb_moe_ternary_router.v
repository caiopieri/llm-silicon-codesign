`timescale 1ns/1ps

module tb_moe_ternary_router;
    reg clk = 0;
    always #5 clk = ~clk;

    reg rst_n;
    reg router_valid;
    reg signed [7:0] score0, score1, score2, score3;
    reg acc_clear, acc_en;
    reg signed [7:0] x0, x1, x2, x3;
    reg [31:0] w_exp0, w_exp1, w_exp2, w_exp3;

    wire [3:0] expert_pwr_en;
    wire [1:0] top1_idx, top2_idx;
    wire signed [23:0] moe_y0, moe_y1, moe_y2, moe_y3;
    wire moe_valid;

    moe_ternary_router_top dut (
        .clk(clk), .rst_n(rst_n),
        .router_valid(router_valid),
        .score0(score0), .score1(score1), .score2(score2), .score3(score3),
        .acc_clear(acc_clear), .acc_en(acc_en),
        .x0(x0), .x1(x1), .x2(x2), .x3(x3),
        .w_exp0(w_exp0), .w_exp1(w_exp1), .w_exp2(w_exp2), .w_exp3(w_exp3),
        .expert_pwr_en(expert_pwr_en),
        .top1_idx(top1_idx), .top2_idx(top2_idx),
        .moe_y0(moe_y0), .moe_y1(moe_y1), .moe_y2(moe_y2), .moe_y3(moe_y3),
        .moe_valid(moe_valid)
    );

    integer seed = 777;
    integer t, e, r, c, pass_cnt = 0, fail_cnt = 0;
    reg [31:0] w_arr [0:3];
    reg signed [7:0] xv [0:3];
    reg signed [23:0] exp_y [0:3];
    reg [1:0] code;

    function signed [23:0] trit_mul;
        input [1:0] c_in;
        input signed [7:0] x_in;
        begin
            case (c_in)
                2'b01: trit_mul = {{16{x_in[7]}}, x_in};
                2'b10: trit_mul = -{{16{x_in[7]}}, x_in};
                default: trit_mul = 24'sd0;
            endcase
        end
    endfunction

    initial begin
        rst_n = 0; router_valid = 0; acc_clear = 0; acc_en = 0;
        score0 = 0; score1 = 0; score2 = 0; score3 = 0;
        x0 = 0; x1 = 0; x2 = 0; x3 = 0;
        w_exp0 = 0; w_exp1 = 0; w_exp2 = 0; w_exp3 = 0;
        #20;
        rst_n = 1;

        for (t = 0; t < 50; t = t + 1) begin
            score0 = $random(seed);
            score1 = $random(seed);
            score2 = $random(seed);
            score3 = $random(seed);

            xv[0] = $random(seed); xv[1] = $random(seed);
            xv[2] = $random(seed); xv[3] = $random(seed);
            x0 = xv[0]; x1 = xv[1]; x2 = xv[2]; x3 = xv[3];

            for (e = 0; e < 4; e = e + 1) begin
                for (r = 0; r < 4; r = r + 1) begin
                    for (c = 0; c < 4; c = c + 1) begin
                        case ($urandom(seed) % 3)
                            0: code = 2'b00;
                            1: code = 2'b01;
                            default: code = 2'b10;
                        endcase
                        w_arr[e][r*8 + c*2 +: 2] = code;
                    end
                end
            end
            w_exp0 = w_arr[0]; w_exp1 = w_arr[1]; w_exp2 = w_arr[2]; w_exp3 = w_arr[3];

            router_valid = 1;
            acc_clear = 1; acc_en = 0;
            @(posedge clk); #1; // Ciclo 1: Router seleciona top-2 e ativa expert_pwr_en

            // Verifica exatamente 2 bits ativos em expert_pwr_en
            if ((expert_pwr_en[0] + expert_pwr_en[1] + expert_pwr_en[2] + expert_pwr_en[3]) == 2 &&
                expert_pwr_en[top1_idx] == 1'b1 && expert_pwr_en[top2_idx] == 1'b1) begin
                pass_cnt = pass_cnt + 1;
            end else begin
                $display("FAIL Router Test %0d: pwr_en=%b top1=%0d top2=%0d", t, expert_pwr_en, top1_idx, top2_idx);
                fail_cnt = fail_cnt + 1;
            end

            acc_clear = 1; acc_en = 1;
            @(posedge clk); #1; // Ciclo 2: Apenas os 2 experts ativos computam

            for (r = 0; r < 4; r = r + 1) begin
                exp_y[r] = 24'sd0;
                for (c = 0; c < 4; c = c + 1) begin
                    exp_y[r] = exp_y[r] + trit_mul(w_arr[top1_idx][r*8 + c*2 +: 2], xv[c])
                                        + trit_mul(w_arr[top2_idx][r*8 + c*2 +: 2], xv[c]);
                end
            end

            if (moe_valid === 1'b1 &&
                moe_y0 === exp_y[0] && moe_y1 === exp_y[1] &&
                moe_y2 === exp_y[2] && moe_y3 === exp_y[3]) begin
                pass_cnt = pass_cnt + 1;
            end else begin
                $display("FAIL MoE Compute %0d: got=(%0d,%0d,%0d,%0d) exp=(%0d,%0d,%0d,%0d)",
                         t, moe_y0, moe_y1, moe_y2, moe_y3,
                         exp_y[0], exp_y[1], exp_y[2], exp_y[3]);
                fail_cnt = fail_cnt + 1;
            end
        end

        $display("=== PoC 10 MoE Ternary RTL Testbench ===");
        $display("PASS: %0d/100 | FAIL: %0d", pass_cnt, fail_cnt);
        if (fail_cnt == 0)
            $display("STATUS: 100%% PASS (Top-2 Power Gating + Bit-Exact MoE)");
        else
            $fatal(1, "MoE RTL falhou!");
        $finish;
    end
endmodule
