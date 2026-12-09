`timescale 1ns/1ps

// Testbench de Co-Simulacao Ponta a Ponta (Etapa 4):
// Carrega pesos ternarios reais exportados da GPU (.hex via $readmemh),
// executa no pipeline RTL completo da Etapa 2 (ternary_npu_top)
// e compara bit a bit contra a saida golden do PyTorch/NumPy.

module tb_cosim_etapa4;
    reg clk = 0;
    always #5 clk = ~clk;

    reg rst_n;
    reg pkt_valid;
    reg [1:0] src_zone, dst_zone, proto;
    reg prio_high;
    reg acc_clear, acc_en, nl_trigger;
    reg signed [7:0] x0, x1, x2, x3;
    reg [31:0] weights_packed;

    wire [1:0] router_action;
    wire neural_pwr_en;
    wire signed [23:0] tile_y0, tile_y1, tile_y2, tile_y3;
    wire tile_valid;
    wire signed [7:0] nl_out0, nl_out1, nl_out2, nl_out3;
    wire [4:0] nl_shift_used;
    wire nl_valid;

    ternary_npu_top dut (
        .clk(clk), .rst_n(rst_n),
        .pkt_valid(pkt_valid), .src_zone(src_zone), .dst_zone(dst_zone),
        .proto(proto), .prio_high(prio_high),
        .acc_clear(acc_clear), .acc_en(acc_en), .nl_trigger(nl_trigger),
        .x0(x0), .x1(x1), .x2(x2), .x3(x3),
        .weights_packed(weights_packed),
        .router_action(router_action), .neural_pwr_en(neural_pwr_en),
        .tile_y0(tile_y0), .tile_y1(tile_y1), .tile_y2(tile_y2), .tile_y3(tile_y3),
        .tile_valid(tile_valid),
        .nl_out0(nl_out0), .nl_out1(nl_out1), .nl_out2(nl_out2), .nl_out3(nl_out3),
        .nl_shift_used(nl_shift_used), .nl_valid(nl_valid)
    );

    // Memoria para recorte 16x16 = 4 row-groups x 4 k-tiles = 16 palavras de 32 bits
    reg [31:0] w_tiles_mem [0:15];
    reg signed [7:0] x_mem [0:15];
    reg signed [23:0] golden_y [0:15];
    reg signed [7:0] golden_nl [0:15];

    integer rg, kt;
    integer pass_cnt = 0;
    integer fail_cnt = 0;

    initial begin
        $readmemh("results/exported_ternary/cosim_weights.hex", w_tiles_mem);
        $readmemh("results/exported_ternary/cosim_inputs.hex", x_mem);
        $readmemh("results/exported_ternary/cosim_golden_y.hex", golden_y);
        $readmemh("results/exported_ternary/cosim_golden_nl.hex", golden_nl);

        rst_n = 0;
        pkt_valid = 0;
        src_zone = 2'd0; dst_zone = 2'd1; proto = 2'd0; prio_high = 1'b1; // FORWARD_FAST -> pwr_en=1
        acc_clear = 0; acc_en = 0; nl_trigger = 0;
        x0 = 0; x1 = 0; x2 = 0; x3 = 0;
        weights_packed = 32'd0;
        #20;
        rst_n = 1;
        pkt_valid = 1;
        @(posedge clk); #1; // Roteador habilita neural_pwr_en

        // Executa os 4 grupos de 4 linhas da matriz real 16x16
        for (rg = 0; rg < 4; rg = rg + 1) begin
            for (kt = 0; kt < 4; kt = kt + 1) begin
                x0 = x_mem[kt*4 + 0];
                x1 = x_mem[kt*4 + 1];
                x2 = x_mem[kt*4 + 2];
                x3 = x_mem[kt*4 + 3];
                weights_packed = w_tiles_mem[rg*4 + kt];
                acc_clear = (kt == 0) ? 1'b1 : 1'b0;
                acc_en    = 1'b1;
                nl_trigger = 1'b0;
                @(posedge clk); #1;
            end

            // Verifica acumulador 24-bit exato contra PyTorch/NumPy
            if (tile_y0 === golden_y[rg*4 + 0] && tile_y1 === golden_y[rg*4 + 1] &&
                tile_y2 === golden_y[rg*4 + 2] && tile_y3 === golden_y[rg*4 + 3]) begin
                pass_cnt = pass_cnt + 1;
            end else begin
                $display("FAIL Linear RG %0d: RTL=(%0d,%0d,%0d,%0d) vs PyTorch=(%0d,%0d,%0d,%0d)",
                         rg, tile_y0, tile_y1, tile_y2, tile_y3,
                         golden_y[rg*4+0], golden_y[rg*4+1], golden_y[rg*4+2], golden_y[rg*4+3]);
                fail_cnt = fail_cnt + 1;
            end

            // Dispara pipeline nao-linear (ReLU -> Shift-Norm -> INT8 Sat)
            acc_clear = 0; acc_en = 0; nl_trigger = 1;
            @(posedge clk); #1;
            nl_trigger = 0;
            @(posedge clk);
            @(posedge clk); #1;

            if (nl_valid === 1'b1 &&
                nl_out0 === golden_nl[rg*4 + 0] && nl_out1 === golden_nl[rg*4 + 1] &&
                nl_out2 === golden_nl[rg*4 + 2] && nl_out3 === golden_nl[rg*4 + 3]) begin
                pass_cnt = pass_cnt + 1;
            end else begin
                $display("FAIL NL RG %0d: valid=%b RTL=(%0d,%0d,%0d,%0d) vs PyTorch=(%0d,%0d,%0d,%0d)",
                         rg, nl_valid, nl_out0, nl_out1, nl_out2, nl_out3,
                         golden_nl[rg*4+0], golden_nl[rg*4+1], golden_nl[rg*4+2], golden_nl[rg*4+3]);
                fail_cnt = fail_cnt + 1;
            end
        end

        $display("=== Co-Simulacao Etapa 4 (Pesos Reais GPU -> Verilog RTL) ===");
        $display("Checks PASS: %0d/8 | FAIL: %0d", pass_cnt, fail_cnt);
        if (fail_cnt == 0)
            $display("STATUS: 100%% BIT-EXACT MATCH (PyTorch == Verilog RTL)");
        else
            $fatal(1, "Divergencia bit a bit detectada!");
        $finish;
    end
endmodule
