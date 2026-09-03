/* synthesis PAP_MARK_DEBUG="1" */
module key_switch_top #(
    parameter CLK_FREQ    = 148_500_000,  // pix_clk_out 148.5MHz
    parameter DEBOUGH_US  = 20_000        // 20ms消抖
)(
    input               clk             ,  // 主时钟：pix_clk_out
    input               rst_n           ,  // 复位：ddr_ip_rst_n
    input               key_in          ,  // 按键输入 key2
    output reg          display_sel        // 0:原图 1:掩码图
);

localparam CNT_MAX = CLK_FREQ / 1_000_000 * DEBOUGH_US;

// 1. 异步按键同步
reg [1:0] key_sync;
always @(posedge clk or negedge rst_n) begin
    if(!rst_n) key_sync <= 2'b11;
    else key_sync <= {key_sync[0], key_in};
end
wire key_sync_f = key_sync[1];

// 2. 消抖计数器
reg [31:0] cnt;
reg cnt_en;
always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        cnt <= 0;
        cnt_en <= 0;
    end else if(!key_sync_f) begin
        cnt_en <= 1;
        cnt <= cnt + 1;
    end else begin
        cnt_en <= 0;
        cnt <= 0;
    end
end

// 3. 稳定按下标志
reg key_stable;
always @(posedge clk or negedge rst_n) begin
    if(!rst_n) key_stable <= 1;
    else if(cnt >= CNT_MAX) key_stable <= 0;
    else key_stable <= 1;
end

// 4. 下降沿单脉冲
reg key_stable_d0;
wire key_pulse;
always @(posedge clk or negedge rst_n) begin
    if(!rst_n) key_stable_d0 <= 1;
    else key_stable_d0 <= key_stable;
end
assign key_pulse = key_stable_d0 & ~key_stable;

// 5. 切换标志
always @(posedge clk or negedge rst_n) begin
    if(!rst_n)
        display_sel <= 1'b0;
    else if(key_pulse)
        display_sel <= ~display_sel;
end

endmodule