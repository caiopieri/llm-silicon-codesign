// Etapa 12 (PoC 15): Enxame de 4 Nos em Hardware RTL (Ring NoC / PCB)
//   No 0: Roteador Simbolico (ativa spec_pwr_en[1:0] conforme tarefa)
//   No 1: Especialista A (ternary_lut_tile_4x4 com power gating)
//   No 2: Especialista B (ternary_lut_tile_4x4 com power gating)
//   No 3: Verificador Deterministico (valida limites e gera commit_valid ou retry_req)

module swarm_ring_noc_top (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               req_valid,
    input  wire        [1:0]  task_route,   // 00: DROP, 01: Spec A, 10: Spec B, 11: Ambos (Fusao)
    input  wire signed [7:0]  x0, x1, x2, x3,
    input  wire        [31:0] w_spec_a,
    input  wire        [31:0] w_spec_b,
    input  wire signed [23:0] bound_max,    // Limite simbolico do verificador
    output reg         [1:0]  spec_pwr_en,
    output wire signed [23:0] final_y0, final_y1, final_y2, final_y3,
    output reg                commit_valid,
    output reg                retry_req
);
    // No 0: Roteador Simbolico -> Power Gating por No
    reg tile_acc_en;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            spec_pwr_en <= 2'b00;
            tile_acc_en <= 1'b0;
        end else if (req_valid) begin
            spec_pwr_en <= task_route;
            tile_acc_en <= (task_route != 2'b00);
        end else begin
            spec_pwr_en <= 2'b00;
            tile_acc_en <= 1'b0;
        end
    end

    // No 1: Especialista A (Tile LUT Ternario 4x4)
    wire signed [23:0] ay0, ay1, ay2, ay3;
    wire av;
    ternary_lut_tile_4x4 u_spec_a (
        .clk(clk), .rst_n(rst_n),
        .pwr_en(spec_pwr_en[0]),
        .acc_clear(1'b1), .acc_en(tile_acc_en & spec_pwr_en[0]),
        .x0(x0), .x1(x1), .x2(x2), .x3(x3),
        .weights_packed(w_spec_a),
        .y0(ay0), .y1(ay1), .y2(ay2), .y3(ay3),
        .valid_out(av)
    );

    // No 2: Especialista B (Tile LUT Ternario 4x4)
    wire signed [23:0] by0, by1, by2, by3;
    wire bv;
    ternary_lut_tile_4x4 u_spec_b (
        .clk(clk), .rst_n(rst_n),
        .pwr_en(spec_pwr_en[1]),
        .acc_clear(1'b1), .acc_en(tile_acc_en & spec_pwr_en[1]),
        .x0(x0), .x1(x1), .x2(x2), .x3(x3),
        .weights_packed(w_spec_b),
        .y0(by0), .y1(by1), .y2(by2), .y3(by3),
        .valid_out(bv)
    );

    // Ring Hop: Combinacao das saidas ativas
    assign final_y0 = ay0 + by0;
    assign final_y1 = ay1 + by1;
    assign final_y2 = ay2 + by2;
    assign final_y3 = ay3 + by3;

    // No 3: Verificador Deterministico (checa limites sem multiplicadores)
    wire any_valid = av | bv;
    wire ok_0 = (final_y0 <= bound_max) && (final_y0 >= -bound_max);
    wire ok_1 = (final_y1 <= bound_max) && (final_y1 >= -bound_max);
    wire ok_2 = (final_y2 <= bound_max) && (final_y2 >= -bound_max);
    wire ok_3 = (final_y3 <= bound_max) && (final_y3 >= -bound_max);
    wire all_ok = ok_0 & ok_1 & ok_2 & ok_3;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            commit_valid <= 1'b0;
            retry_req    <= 1'b0;
        end else if (any_valid) begin
            commit_valid <= all_ok;
            retry_req    <= ~all_ok;
        end else begin
            commit_valid <= 1'b0;
            retry_req    <= 1'b0;
        end
    end

endmodule
