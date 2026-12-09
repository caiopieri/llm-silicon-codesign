`timescale 1ns/1ps

module tb_ternary_npu;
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

    integer pass_cnt = 0;
    integer fail_cnt = 0;
    integer t, r, c;
    reg [1:0] w_code;
    reg signed [23:0] exp_y [0:3];
    reg signed [7:0] xv [0:3];
    reg signed [23:0] r0, r1, r2, r3, mx;
    reg [4:0] exp_msb, exp_shift;
    reg signed [7:0] exp_nl [0:3];
    integer seed = 12345;

    function signed [23:0] trit_mul;
        input [1:0] code;
        input signed [7:0] x;
        begin
            case (code)
                2'b01: trit_mul = {{16{x[7]}}, x};
                2'b10: trit_mul = -{{16{x[7]}}, x};
                default: trit_mul = 24'sd0;
            endcase
        end
    endfunction

    initial begin
        rst_n = 0;
        pkt_valid = 0;
        src_zone = 0; dst_zone = 0; proto = 0; prio_high = 0;
        acc_clear = 0; acc_en = 0; nl_trigger = 0;
        x0 = 0; x1 = 0; x2 = 0; x3 = 0;
        weights_packed = 32'd0;
        #20;
        rst_n = 1;
        #10;

        // Teste 1: Power Gating no roteador (PROTO_BAD -> DROP -> pwr_en=0)
        pkt_valid = 1; src_zone = 2'd0; dst_zone = 2'd1; proto = 2'd2; prio_high = 1;
        x0 = 8'sd50; x1 = 8'sd50; x2 = 8'sd50; x3 = 8'sd50;
        weights_packed = 32'h55555555; // todos +1
        acc_clear = 1; acc_en = 1;
        @(posedge clk); #1;
        if (router_action === 2'd0 && neural_pwr_en === 1'b0 && tile_y0 === 24'sd0) begin
            pass_cnt = pass_cnt + 1;
        end else begin
            $display("FAIL Power-Gating Test 1: action=%d pwr=%b y0=%d", router_action, neural_pwr_en, tile_y0);
            fail_cnt = fail_cnt + 1;
        end

        // Teste 2: Power Gating (EXT -> INT -> DROP -> pwr_en=0)
        src_zone = 2'd2; dst_zone = 2'd0; proto = 2'd0; prio_high = 0;
        @(posedge clk); #1;
        if (router_action === 2'd0 && neural_pwr_en === 1'b0 && tile_y0 === 24'sd0) begin
            pass_cnt = pass_cnt + 1;
        end else begin
            $display("FAIL Power-Gating Test 2");
            fail_cnt = fail_cnt + 1;
        end

        // Teste 3: Habilita roteador (INT -> DMZ HTTPS -> FORWARD_STD -> pwr_en=1)
        src_zone = 2'd0; dst_zone = 2'd1; proto = 2'd0; prio_high = 0;
        acc_clear = 0; acc_en = 0;
        @(posedge clk); #1;
        if (router_action === 2'd2 && neural_pwr_en === 1'b1) begin
            pass_cnt = pass_cnt + 1;
        end else begin
            $display("FAIL Router Forward Test");
            fail_cnt = fail_cnt + 1;
        end

        // Teste 4: 100 vetores aleatorios no Tile 4x4 + Pipeline Nao-Linear
        for (t = 0; t < 100; t = t + 1) begin
            xv[0] = $random(seed);
            xv[1] = $random(seed);
            xv[2] = $random(seed);
            xv[3] = $random(seed);
            x0 = xv[0]; x1 = xv[1]; x2 = xv[2]; x3 = xv[3];

            for (r = 0; r < 4; r = r + 1) begin
                exp_y[r] = 24'sd0;
                for (c = 0; c < 4; c = c + 1) begin
                    case ($urandom(seed) % 3)
                        0: w_code = 2'b00;
                        1: w_code = 2'b01;
                        default: w_code = 2'b10;
                    endcase
                    weights_packed[r*8 + c*2 +: 2] = w_code;
                    exp_y[r] = exp_y[r] + trit_mul(w_code, xv[c]);
                end
            end

            acc_clear = 1; acc_en = 1; nl_trigger = 0;
            @(posedge clk); #1;
            if (tile_y0 === exp_y[0] && tile_y1 === exp_y[1] &&
                tile_y2 === exp_y[2] && tile_y3 === exp_y[3]) begin
                pass_cnt = pass_cnt + 1;
            end else begin
                $display("FAIL Tile Test %0d: got (%0d,%0d,%0d,%0d) exp (%0d,%0d,%0d,%0d)",
                         t, tile_y0, tile_y1, tile_y2, tile_y3,
                         exp_y[0], exp_y[1], exp_y[2], exp_y[3]);
                fail_cnt = fail_cnt + 1;
            end

            // Dispara pipeline nao-linear (3 ciclos: ReLU -> Shift-Norm -> Sat INT8)
            acc_clear = 0; acc_en = 0; nl_trigger = 1;
            @(posedge clk); #1; // S1: ReLU
            nl_trigger = 0;
            @(posedge clk); // S2: Shift-Norm
            @(posedge clk); #1; // S3: INT8 Sat

            // Modelo de referencia do estagio nao-linear
            r0 = (exp_y[0] > 0) ? exp_y[0] : 24'sd0;
            r1 = (exp_y[1] > 0) ? exp_y[1] : 24'sd0;
            r2 = (exp_y[2] > 0) ? exp_y[2] : 24'sd0;
            r3 = (exp_y[3] > 0) ? exp_y[3] : 24'sd0;
            mx = r0;
            if (r1 > mx) mx = r1;
            if (r2 > mx) mx = r2;
            if (r3 > mx) mx = r3;
            exp_msb = 0;
            for (c = 0; c < 24; c = c + 1)
                if (mx[c]) exp_msb = c[4:0];
            exp_shift = (exp_msb > 5'd6) ? (exp_msb - 5'd6) : 5'd0;
            exp_nl[0] = ((r0 >> exp_shift) > 127) ? 8'sd127 : (r0 >> exp_shift);
            exp_nl[1] = ((r1 >> exp_shift) > 127) ? 8'sd127 : (r1 >> exp_shift);
            exp_nl[2] = ((r2 >> exp_shift) > 127) ? 8'sd127 : (r2 >> exp_shift);
            exp_nl[3] = ((r3 >> exp_shift) > 127) ? 8'sd127 : (r3 >> exp_shift);

            if (nl_valid === 1'b1 && nl_shift_used === exp_shift &&
                nl_out0 === exp_nl[0] && nl_out1 === exp_nl[1] &&
                nl_out2 === exp_nl[2] && nl_out3 === exp_nl[3]) begin
                pass_cnt = pass_cnt + 1;
            end else begin
                $display("FAIL NL Test %0d: valid=%b shift=%0d/%0d got=(%0d,%0d,%0d,%0d) exp=(%0d,%0d,%0d,%0d)",
                         t, nl_valid, nl_shift_used, exp_shift,
                         nl_out0, nl_out1, nl_out2, nl_out3,
                         exp_nl[0], exp_nl[1], exp_nl[2], exp_nl[3]);
                fail_cnt = fail_cnt + 1;
            end
        end

        $display("=== RTL Testbench Summary ===");
        $display("PASS: %0d | FAIL: %0d", pass_cnt, fail_cnt);
        if (fail_cnt == 0)
            $display("STATUS: 100%% PASS");
        else
            $fatal(1, "Testbench falhou!");
        $finish;
    end
endmodule
