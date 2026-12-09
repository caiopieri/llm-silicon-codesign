// Top-Level Co-Design: Roteador Simbolico (Power Gating) + Tile LUT Ternario 4x4 + Pipeline Nao-Linear
module ternary_npu_top (
    input  wire               clk,
    input  wire               rst_n,
    // Interface do Roteador Simbolico
    input  wire               pkt_valid,
    input  wire        [1:0]  src_zone,
    input  wire        [1:0]  dst_zone,
    input  wire        [1:0]  proto,
    input  wire               prio_high,
    // Interface do Tile Matricial Ternario 4x4
    input  wire               acc_clear,
    input  wire               acc_en,
    input  wire               nl_trigger,  // Dispara estagio nao-linear apos fim da acumulacao
    input  wire signed [7:0]  x0, x1, x2, x3,
    input  wire        [31:0] weights_packed,
    // Saidas
    output wire        [1:0]  router_action,
    output wire               neural_pwr_en,
    output wire signed [23:0] tile_y0, tile_y1, tile_y2, tile_y3,
    output wire               tile_valid,
    output wire signed [7:0]  nl_out0, nl_out1, nl_out2, nl_out3,
    output wire        [4:0]  nl_shift_used,
    output wire               nl_valid
);

    wire router_iso_n;
    wire router_valid;

    symbolic_router_pg u_router (
        .clk(clk),
        .rst_n(rst_n),
        .pkt_valid(pkt_valid),
        .src_zone(src_zone),
        .dst_zone(dst_zone),
        .proto(proto),
        .prio_high(prio_high),
        .action_out(router_action),
        .neural_fabric_pwr_en(neural_pwr_en),
        .neural_fabric_iso_n(router_iso_n),
        .out_valid(router_valid)
    );

    // Power-gating fisico: se o roteador descartar (pwr_en=0), o tecido neural fica isolado
    wire fabric_active = neural_pwr_en & router_iso_n;

    ternary_lut_tile_4x4 u_tile (
        .clk(clk),
        .rst_n(rst_n),
        .pwr_en(fabric_active),
        .acc_clear(acc_clear),
        .acc_en(acc_en),
        .x0(x0), .x1(x1), .x2(x2), .x3(x3),
        .weights_packed(weights_packed),
        .y0(tile_y0), .y1(tile_y1), .y2(tile_y2), .y3(tile_y3),
        .valid_out(tile_valid)
    );

    nonlinear_pipeline u_nl (
        .clk(clk),
        .rst_n(rst_n),
        .pwr_en(fabric_active),
        .in_valid(nl_trigger),
        .in0(tile_y0), .in1(tile_y1), .in2(tile_y2), .in3(tile_y3),
        .out0(nl_out0), .out1(nl_out1), .out2(nl_out2), .out3(nl_out3),
        .shift_used(nl_shift_used),
        .out_valid(nl_valid)
    );

endmodule
