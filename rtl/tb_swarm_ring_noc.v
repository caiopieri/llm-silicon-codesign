`timescale 1ns/1ps

module tb_swarm_ring_noc;
    reg clk = 0;
    always #5 clk = ~clk;

    reg rst_n, req_valid;
    reg [1:0] task_route;
    reg signed [7:0] x0, x1, x2, x3;
    reg [31:0] w_spec_a, w_spec_b;
    reg signed [23:0] bound_max;

    wire [1:0] spec_pwr_en;
    wire signed [23:0] final_y0, final_y1, final_y2, final_y3;
    wire commit_valid, retry_req;

    swarm_ring_noc_top dut (
        .clk(clk), .rst_n(rst_n),
        .req_valid(req_valid), .task_route(task_route),
        .x0(x0), .x1(x1), .x2(x2), .x3(x3),
        .w_spec_a(w_spec_a), .w_spec_b(w_spec_b),
        .bound_max(bound_max),
        .spec_pwr_en(spec_pwr_en),
        .final_y0(final_y0), .final_y1(final_y1),
        .final_y2(final_y2), .final_y3(final_y3),
        .commit_valid(commit_valid), .retry_req(retry_req)
    );

    integer pass_cnt = 0, fail_cnt = 0;

    initial begin
        rst_n = 0; req_valid = 0; task_route = 2'b00;
        x0 = 0; x1 = 0; x2 = 0; x3 = 0;
        w_spec_a = 32'h55555555; // todos +1
        w_spec_b = 32'hAAAAAAAA; // todos -1
        bound_max = 24'sd200;
        #20;
        rst_n = 1;

        // 1) DROP (task_route=00 -> ambos desligados)
        req_valid = 1; task_route = 2'b00;
        x0 = 8'sd10; x1 = 8'sd10; x2 = 8'sd10; x3 = 8'sd10;
        @(posedge clk); #1; // Router
        @(posedge clk); #1; // Tile
        if (spec_pwr_en === 2'b00 && final_y0 === 24'sd0)
            pass_cnt = pass_cnt + 1;
        else
            fail_cnt = fail_cnt + 1;

        // 2) Spec A apenas (task_route=01 -> sum = 40 <= 200 -> commit_valid=1)
        task_route = 2'b01;
        @(posedge clk); #1; // Router
        @(posedge clk); #1; // Tile (+40)
        @(posedge clk); #1; // Verificador
        if (final_y0 === 24'sd40 && commit_valid === 1'b1 && retry_req === 1'b0)
            pass_cnt = pass_cnt + 1;
        else begin
            $display("FAIL Spec A: y0=%0d commit=%b retry=%b", final_y0, commit_valid, retry_req);
            fail_cnt = fail_cnt + 1;
        end

        // 3) Spec B apenas com violacao de bound (bound=20 -> |-40| > 20 -> retry_req=1)
        bound_max = 24'sd20;
        task_route = 2'b10;
        @(posedge clk); #1;
        @(posedge clk); #1;
        @(posedge clk); #1;
        if (final_y0 === -24'sd40 && commit_valid === 1'b0 && retry_req === 1'b1)
            pass_cnt = pass_cnt + 1;
        else begin
            $display("FAIL Spec B Retry: y0=%0d commit=%b retry=%b", final_y0, commit_valid, retry_req);
            fail_cnt = fail_cnt + 1;
        end

        // 4) Fusao A+B (+40 + (-40) = 0 <= 20 -> commit_valid=1)
        task_route = 2'b11;
        @(posedge clk); #1;
        @(posedge clk); #1;
        @(posedge clk); #1;
        if (final_y0 === 24'sd0 && commit_valid === 1'b1 && retry_req === 1'b0)
            pass_cnt = pass_cnt + 1;
        else begin
            $display("FAIL Fusion: y0=%0d commit=%b retry=%b", final_y0, commit_valid, retry_req);
            fail_cnt = fail_cnt + 1;
        end

        $display("=== PoC 15 Swarm Ring NoC RTL ===");
        $display("PASS: %0d/4 | FAIL: %0d", pass_cnt, fail_cnt);
        if (fail_cnt == 0)
            $display("STATUS: 100%% PASS");
        else
            $fatal(1, "Swarm Ring RTL falhou!");
        $finish;
    end
endmodule
