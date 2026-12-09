// Gerado automaticamente por poc1_deterministic_compiler.py
// Constant folding ternario {-1, 0, +1}: ZERO multiplicadores
module compiled_router_mlp (
    input  wire [31:0] features_in,
    output wire [1:0]  action_out,
    output wire signed [7:0] score_drop,
    output wire signed [7:0] score_fast,
    output wire signed [7:0] score_std
);

    wire signed [7:0] h_pre_0 = $signed({7'b0, features_in[21]});
    wire signed [7:0] h_0 = (h_pre_0 > 0) ? h_pre_0 : 8'sd0;
    wire signed [7:0] h_pre_1 = $signed({7'b0, features_in[21]});
    wire signed [7:0] h_1 = (h_pre_1 > 0) ? h_pre_1 : 8'sd0;
    wire signed [7:0] h_pre_2 = $signed({7'b0, features_in[21]});
    wire signed [7:0] h_2 = (h_pre_2 > 0) ? h_pre_2 : 8'sd0;
    wire signed [7:0] h_pre_3 = $signed({7'b0, features_in[2]}) + $signed({7'b0, features_in[8]}) + (-8'sd1);
    wire signed [7:0] h_3 = (h_pre_3 > 0) ? h_pre_3 : 8'sd0;
    wire signed [7:0] h_pre_4 = $signed({7'b0, features_in[2]}) + $signed({7'b0, features_in[8]}) + (-8'sd1);
    wire signed [7:0] h_4 = (h_pre_4 > 0) ? h_pre_4 : 8'sd0;
    wire signed [7:0] h_pre_5 = $signed({7'b0, features_in[2]}) + $signed({7'b0, features_in[8]}) + (-8'sd1);
    wire signed [7:0] h_5 = (h_pre_5 > 0) ? h_pre_5 : 8'sd0;
    wire signed [7:0] h_pre_6 = $signed({7'b0, features_in[31]});
    wire signed [7:0] h_6 = (h_pre_6 > 0) ? h_pre_6 : 8'sd0;
    wire signed [7:0] h_pre_7 = $signed({7'b0, features_in[0]}) + $signed({7'b0, features_in[9]}) + $signed({7'b0, features_in[20]}) + (-8'sd2);
    wire signed [7:0] h_7 = (h_pre_7 > 0) ? h_pre_7 : 8'sd0;
    wire signed [7:0] h_pre_8 = $signed({7'b0, features_in[0]}) + $signed({7'b0, features_in[1]}) + $signed({7'b0, features_in[2]});
    wire signed [7:0] h_8 = (h_pre_8 > 0) ? h_pre_8 : 8'sd0;

    assign score_drop = h_0 + h_1 + h_2 + h_3 + h_4 + h_5;
    assign score_fast = h_6 + h_7;
    assign score_std = h_8;

    // Argmax deterministico
    assign action_out = (score_drop >= score_fast && score_drop >= score_std) ? 2'd0 :
                        (score_fast >= score_std) ? 2'd1 : 2'd2;

endmodule
