// Estagio Nao-Linear em Pipeline:
//   Estagio 1: ReLU (0 multiplicadores)
//   Estagio 2: Shift-Norm via Encoder de Bit Mais Significativo (0 divisores)
//   Estagio 3: Re-quantizador Saturado INT8 [0..127]

module msb_priority_encoder_24 (
    input  wire [23:0] val,
    output reg  [4:0]  msb_pos
);
    integer i;
    always @(*) begin
        msb_pos = 5'd0;
        for (i = 0; i < 24; i = i + 1) begin
            if (val[i])
                msb_pos = i[4:0];
        end
    end
endmodule

module nonlinear_pipeline (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               pwr_en,
    input  wire               in_valid,
    input  wire signed [23:0] in0, in1, in2, in3,
    output reg  signed [7:0]  out0, out1, out2, out3,
    output reg  [4:0]         shift_used,
    output reg                out_valid
);

    // --- Estagio 1: ReLU ---
    reg [23:0] relu0, relu1, relu2, relu3;
    reg        v_s1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            relu0 <= 24'd0;
            relu1 <= 24'd0;
            relu2 <= 24'd0;
            relu3 <= 24'd0;
            v_s1  <= 1'b0;
        end else if (!pwr_en) begin
            relu0 <= 24'd0;
            relu1 <= 24'd0;
            relu2 <= 24'd0;
            relu3 <= 24'd0;
            v_s1  <= 1'b0;
        end else begin
            relu0 <= (in0 > 24'sd0) ? in0[23:0] : 24'd0;
            relu1 <= (in1 > 24'sd0) ? in1[23:0] : 24'd0;
            relu2 <= (in2 > 24'sd0) ? in2[23:0] : 24'd0;
            relu3 <= (in3 > 24'sd0) ? in3[23:0] : 24'd0;
            v_s1  <= in_valid;
        end
    end

    // --- Estagio 2: Max + MSB Priority Encoder (Shift-Norm, 0 divisores) ---
    wire [23:0] max_01  = (relu0 >= relu1) ? relu0 : relu1;
    wire [23:0] max_23  = (relu2 >= relu3) ? relu2 : relu3;
    wire [23:0] max_all = (max_01 >= max_23) ? max_01 : max_23;

    wire [4:0] msb_pos;
    msb_priority_encoder_24 u_msb (
        .val(max_all),
        .msb_pos(msb_pos)
    );

    // Normaliza para faixa [0..127] (7 bits de magnitude): shift = max(0, msb_pos - 6)
    wire [4:0] shift_calc = (msb_pos > 5'd6) ? (msb_pos - 5'd6) : 5'd0;

    reg [23:0] norm0, norm1, norm2, norm3;
    reg [4:0]  shift_s2;
    reg        v_s2;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            norm0    <= 24'd0;
            norm1    <= 24'd0;
            norm2    <= 24'd0;
            norm3    <= 24'd0;
            shift_s2 <= 5'd0;
            v_s2     <= 1'b0;
        end else if (!pwr_en) begin
            norm0    <= 24'd0;
            norm1    <= 24'd0;
            norm2    <= 24'd0;
            norm3    <= 24'd0;
            shift_s2 <= 5'd0;
            v_s2     <= 1'b0;
        end else begin
            norm0    <= relu0 >> shift_calc;
            norm1    <= relu1 >> shift_calc;
            norm2    <= relu2 >> shift_calc;
            norm3    <= relu3 >> shift_calc;
            shift_s2 <= shift_calc;
            v_s2     <= v_s1;
        end
    end

    // --- Estagio 3: Re-quantizador Saturado INT8 ---
    function signed [7:0] sat_int8;
        input [23:0] v;
        begin
            if (v > 24'd127)
                sat_int8 = 8'sd127;
            else
                sat_int8 = $signed(v[7:0]);
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out0       <= 8'sd0;
            out1       <= 8'sd0;
            out2       <= 8'sd0;
            out3       <= 8'sd0;
            shift_used <= 5'd0;
            out_valid  <= 1'b0;
        end else if (!pwr_en) begin
            out0       <= 8'sd0;
            out1       <= 8'sd0;
            out2       <= 8'sd0;
            out3       <= 8'sd0;
            shift_used <= 5'd0;
            out_valid  <= 1'b0;
        end else begin
            out0       <= sat_int8(norm0);
            out1       <= sat_int8(norm1);
            out2       <= sat_int8(norm2);
            out3       <= sat_int8(norm3);
            shift_used <= shift_s2;
            out_valid  <= v_s2;
        end
    end

endmodule
