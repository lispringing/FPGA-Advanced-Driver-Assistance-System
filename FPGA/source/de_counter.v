// 模块功能：统计一帧图像中 DE 的有效行数（检测DE上升沿数量）
module de_counter #(
    parameter VIDEO_HEIGHT = 1080  // 可配置行数
)(
    input wire          pix_clk_in,      // 像素时钟
    input wire          rst_n,           // 复位（低有效）
    input wire          vs_in,           // 场同步
    input wire          de_in,           // 数据有效信号
    output reg [15:0]   de_line_cnt      // 输出：统计到的DE行数
);

// 状态机定义
localparam DE_IN_WAIT  = 0;  // 等待场下降沿
localparam DE_IN_CNT   = 1;  // 计数DE行数
localparam DE_IN_END   = 2;  // 计数完成，等待场上升沿复位

// 内部信号
reg [1:0]   de_in_state;
reg         vs_in_d0;
reg         vs_in_d1;
reg         de_in_d0;
reg         de_in_d1;

// 打拍：用于检测边沿
always @(posedge pix_clk_in or negedge rst_n) begin
    if(!rst_n) begin
        vs_in_d0 <= 1'b0;
        vs_in_d1 <= 1'b0;
        de_in_d0 <= 1'b0;
        de_in_d1 <= 1'b0;
    end else begin
        vs_in_d0 <= vs_in;
        vs_in_d1 <= vs_in_d0;
        de_in_d0 <= de_in;
        de_in_d1 <= de_in_d0;
    end
end

// 状态机 + 计数核心逻辑
always @(posedge pix_clk_in or negedge rst_n) begin
    if(!rst_n) begin
        de_line_cnt  <= 16'd0;
        de_in_state  <= DE_IN_WAIT;
    end else begin
        case(de_in_state)
            DE_IN_WAIT: begin
                // 等待 VS 下降沿 → 开始计数
                if(!vs_in_d0 && vs_in_d1) begin  
                    de_in_state <= DE_IN_CNT;
                end
            end
            
            DE_IN_CNT: begin
                // DE 上升沿 → 计数+1
                if(de_in_d0 && !de_in_d1) begin  
                    de_line_cnt <= de_line_cnt + 1'd1;
                end
                
                // 计数达到设定高度 → 结束
                if(de_line_cnt == VIDEO_HEIGHT) begin  
                    de_in_state <= DE_IN_END;
                end
            end
            
            DE_IN_END: begin
                // 等待 VS 上升沿 → 清零并回到等待
                if(vs_in_d0 && !vs_in_d1) begin  
                    de_line_cnt <= 16'd0;
                    de_in_state <= DE_IN_WAIT;
                end
            end
        endcase
    end
end

endmodule