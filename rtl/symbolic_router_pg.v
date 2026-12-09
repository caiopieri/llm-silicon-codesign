// Roteador Simbolico Deterministico com Power Gating Fisico
// Quando um pacote e classificado como DROP (proto_bad ou EXT->INT),
// o sinal neural_fabric_pwr_en vai a 0, isolando/desligando o tecido neural.
module symbolic_router_pg (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       pkt_valid,
    input  wire [1:0] src_zone,   // 0: INT, 1: DMZ, 2: EXT
    input  wire [1:0] dst_zone,   // 0: INT, 1: DMZ, 2: EXT
    input  wire [1:0] proto,      // 0: HTTPS, 1: SSH, 2: BAD
    input  wire       prio_high,  // 1: HIGH, 0: LOW
    output reg  [1:0] action_out, // 0: DROP, 1: FORWARD_FAST, 2: FORWARD_STD
    output reg        neural_fabric_pwr_en,
    output reg        neural_fabric_iso_n, // 0 = isolado (power-gated)
    output reg        out_valid
);

    wire is_drop = (proto == 2'd2) || (src_zone == 2'd2 && dst_zone == 2'd0);
    wire is_fast = (!is_drop) && (prio_high || (src_zone == 2'd0 && dst_zone == 2'd1 && proto == 2'd1));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            action_out           <= 2'd0;
            neural_fabric_pwr_en <= 1'b0;
            neural_fabric_iso_n  <= 1'b0;
            out_valid            <= 1'b0;
        end else if (pkt_valid) begin
            out_valid <= 1'b1;
            if (is_drop) begin
                action_out           <= 2'd0; // DROP
                neural_fabric_pwr_en <= 1'b0; // Power gate ON (desliga tecido neural)
                neural_fabric_iso_n  <= 1'b0; // Isola entradas do bloco desligado
            end else if (is_fast) begin
                action_out           <= 2'd1; // FORWARD_FAST
                neural_fabric_pwr_en <= 1'b1;
                neural_fabric_iso_n  <= 1'b1;
            end else begin
                action_out           <= 2'd2; // FORWARD_STD
                neural_fabric_pwr_en <= 1'b1;
                neural_fabric_iso_n  <= 1'b1;
            end
        end else begin
            out_valid            <= 1'b0;
            neural_fabric_pwr_en <= 1'b0;
            neural_fabric_iso_n  <= 1'b0;
        end
    end

endmodule
