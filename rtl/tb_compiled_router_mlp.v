`timescale 1ns/1ps

module tb_compiled_router_mlp;
    reg [31:0] features_in;
    wire [1:0] action_out;
    wire signed [7:0] score_drop, score_fast, score_std;

    compiled_router_mlp dut (
        .features_in(features_in),
        .action_out(action_out),
        .score_drop(score_drop),
        .score_fast(score_fast),
        .score_std(score_std)
    );

    integer pass_cnt = 0;
    integer fail_cnt = 0;

    task check_case;
        input [2:0] src, dst, proto;
        input [1:0] prio;
        input [1:0] exp_action;
        begin
            features_in = 32'd0;
            features_in[src] = 1'b1;         // 0..2
            features_in[8 + dst] = 1'b1;     // 8..10
            features_in[19 + proto] = 1'b1;  // 19=HTTPS(0), 20=SSH(1), 21=BAD(2)
            features_in[30 + prio] = 1'b1;   // 30=LOW(0), 31=HIGH(1)
            #5;
            if (action_out === exp_action)
                pass_cnt = pass_cnt + 1;
            else begin
                $display("FAIL src=%0d dst=%0d proto=%0d prio=%0d: got=%0d exp=%0d",
                         src, dst, proto, prio, action_out, exp_action);
                fail_cnt = fail_cnt + 1;
            end
        end
    endtask

    initial begin
        // 0: INT->DMZ HTTPS LOW -> STD (2)
        check_case(0, 1, 0, 0, 2'd2);
        // 1: INT->DMZ SSH LOW -> FAST (1)
        check_case(0, 1, 1, 0, 2'd1);
        // 2: INT->EXT HTTPS HIGH -> FAST (1)
        check_case(0, 2, 0, 1, 2'd1);
        // 3: EXT->INT HTTPS HIGH -> DROP (0)
        check_case(2, 0, 0, 1, 2'd0);
        // 4: INT->DMZ BAD HIGH -> DROP (0)
        check_case(0, 1, 2, 1, 2'd0);

        $display("PoC 1 Compiled Router MLP RTL: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        if (fail_cnt != 0) $fatal(1, "FAIL");
        $finish;
    end
endmodule
