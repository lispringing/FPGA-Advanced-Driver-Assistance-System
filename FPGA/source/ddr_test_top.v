//小春子大王
//高阶常系数微分方程队伍
//CICC1000206

`timescale 1ps/1ps
`define DDR3

module FPGA #(
    parameter VIDEO_LENGTH         = 1920,
    parameter VIDEO_HIGTH          = 1080,
    parameter ZOOM_VIDEO_LENGTH    = 960,
    parameter ZOOM_VIDEO_HIGTH     = 540,
    parameter PIXEL_WIDTH          = 32,
    parameter MEM_ROW_ADDR_WIDTH   = 15,
    parameter MEM_COL_ADDR_WIDTH   = 10,
    parameter MEM_BADDR_WIDTH      = 3,
    parameter MEM_DQ_WIDTH         = 32,
    parameter MEM_DM_WIDTH         = MEM_DQ_WIDTH/8,
    parameter MEM_DQS_WIDTH        = MEM_DQ_WIDTH/8,
    parameter M_AXI_BRUST_LEN      = 8,
    parameter RW_ADDR_MIN          = 20'b0,
    parameter RW_ADDR_MAX          = ZOOM_VIDEO_LENGTH*ZOOM_VIDEO_HIGTH*PIXEL_WIDTH/MEM_DQ_WIDTH,
    parameter CTRL_ADDR_WIDTH      = MEM_ROW_ADDR_WIDTH + MEM_BADDR_WIDTH + MEM_COL_ADDR_WIDTH
)
/****************************** Input / Output ********************************************/
(
    // 全局时钟与复位
    input                                   ref_clk,
    input                                   rst_board,
    output                                  ddr_pll_lock,
    output                                  ddr_init_done,

    // DDR3 硬件接口
    output                                  mem_rst_n,
    output                                  mem_ck,
    output                                  mem_ck_n,
    output                                  mem_cke,
    output                                  mem_cs_n,
    output                                  mem_ras_n,
    output                                  mem_cas_n,
    output                                  mem_we_n,
    output                                  mem_odt,
    output     [MEM_ROW_ADDR_WIDTH-1:0]     mem_a,
    output     [MEM_BADDR_WIDTH-1:0]        mem_ba,
    inout      [MEM_DQS_WIDTH-1:0]          mem_dqs,
    inout      [MEM_DQS_WIDTH-1:0]          mem_dqs_n,
    inout      [MEM_DQ_WIDTH-1:0]           mem_dq,
    output     [MEM_DM_WIDTH-1:0]           mem_dm,

    // MS72XX 配置 & HDMI 控制
    output wire                             hdmi_rst,
    output                                  iic_tx_scl,
    inout                                   iic_tx_sda,
    output                                  iic_scl,
    inout                                   iic_sda,
    output wire                             hdmi_int_led,
    output wire                             fram0_done,
    output wire                             fram1_done,
    output wire                             fram2_done,
    output wire                             fram3_done,

    // HDMI IN
    input wire                              pix_clk_in,
    input wire                              vs_in,
    input wire                              hs_in,
    input wire                              de_in,
    input wire [7:0]                        r_in,
    input wire [7:0]                        g_in,
    input wire [7:0]                        b_in,

    // HDMI OUT
    output                                  pix_clk_out,
    output reg                              r_vs_out,
    output reg                              r_hs_out,
    output reg                              r_de_out,
    output reg  [7:0]                       r_r_out,
    output reg  [7:0]                       r_g_out,
    output reg  [7:0]                       r_b_out,

    // CMOS1
    inout                                   cmos1_scl,
    inout                                   cmos1_sda,
    input                                   cmos1_vsync,
    input                                   cmos1_href,
    input                                   cmos1_pclk,
    input   [7:0]                           cmos1_data,
    output                                  cmos1_reset,

    // CMOS2
    inout                                   cmos2_scl,
    inout                                   cmos2_sda,
    input                                   cmos2_vsync,
    input                                   cmos2_href,
    input                                   cmos2_pclk,
    input   [7:0]                           cmos2_data,
    output                                  cmos2_reset,

    // 以太网 PORT0
    output wire                             eth_rst_n_0,
    input  wire                             eth_rgmii_rxc_0,
    input  wire                             eth_rgmii_rx_ctl_0,
    input  wire [3:0]                       eth_rgmii_rxd_0,
    output wire                             eth_rgmii_txc_0,
    output wire                             eth_rgmii_tx_ctl_0,
    output wire [3:0]                       eth_rgmii_txd_0,

    // PCIe
    input                                   pcie_perst_n,

    // 按键
    output                                  led4           // LED4 (A3) 常亮
);

/****************************** Local Parameter ********************************************/
parameter DQ_WIDTH       = MEM_DQ_WIDTH;
parameter DE_IN_WAIT     = 4'd0;
parameter DE_IN_CNT      = 4'd1;
parameter DE_IN_END      = 4'd2;
parameter DE_OUT_WAIT    = 4'd0;
parameter DE_OUT_CNT     = 4'd1;
parameter DE_OUT_END     = 4'd2;
parameter PIX_IN_WAIT    = 3'd0;
parameter PIX_IN_CNT     = 3'd1;
parameter PIX_IN_END     = 3'd2;
parameter PIX_OUT_WAIT   = 3'd0;
parameter PIX_OUT_CNT    = 3'd1;
parameter PIX_OUT_END    = 3'd2;

parameter BOARD_MAC      = 48'h00_11_22_33_44_55;
parameter BOARD_IP       = {8'd192,8'd168,8'd1,8'd10};
parameter DES_MAC        = 48'hff_ff_ff_ff_ff_ff;
parameter DES_IP         = {8'd192,8'd168,8'd1,8'd102};

/****************************** Wire ********************************************/
// DDR & AXI 接口
wire                                    ddr_ip_clk;
wire                                    ddr_ip_rst_n;
wire [3:0]                              M_AXI_AWID;
wire [CTRL_ADDR_WIDTH-1:0]              M_AXI_AWADDR;
wire                                    M_AXI_AWUSER;
wire                                    M_AXI_AWVALID;
wire                                    M_AXI_AWREADY;
wire [DQ_WIDTH*8-1:0]                   M_AXI_WDATA;
wire [DQ_WIDTH-1:0]                     M_AXI_WSTRB;
wire                                    M_AXI_WLAST;
wire [3:0]                              M_AXI_WUSER;
wire                                    M_AXI_WREADY;
wire [3:0]                              M_AXI_ARID;
wire                                    M_AXI_ARUSER;
wire [CTRL_ADDR_WIDTH-1:0]              M_AXI_ARADDR;
wire                                    M_AXI_ARVALID;
wire                                    M_AXI_ARREADY;
wire [3:0]                              M_AXI_RID;
wire [DQ_WIDTH*8-1:0]                   M_AXI_RDATA;
wire                                    M_AXI_RLAST;
wire                                    M_AXI_RVALID;

// Debug 控制
wire [1:0]                              init_read_clk_ctrl;
wire [3:0]                              init_slip_step;
wire                                    force_read_clk_ctrl;

// 视频数据通道
wire [31:0]                             rgb_in;
wire [31:0]                             video0_data_out;
wire [31:0]                             video1_data_out;
wire [31:0]                             video2_data_out;
wire [31:0]                             video3_data_out;

// 时钟与同步
wire                                    iic_clk;
wire                                    pll_init_done;
wire [11:0]                             x_act;
wire [11:0]                             y_act;
wire                                    vs_out;
wire                                    hs_out;
wire                                    de_out;
wire                                    zoom_de_out;
wire [PIXEL_WIDTH-1:0]                  zoom_data_out;
wire                                    clk_25M;
wire [1:0]                              cmos_init_done;
wire [15:0]                             cmos1_d_16bit;
wire                                    cmos1_href_16bit;
wire                                    cmos1_pclk_16bit;
wire [15:0]                             cmos2_d_16bit;
wire                                    cmos2_href_16bit;
wire                                    cmos2_pclk_16bit;
wire [15:0]                             de_in_cnt;


// 视频增强
wire                                    video_enhance_vs_out;
wire                                    video_enhance_hs_out;
wire                                    video_enhance_de_out;
wire [7:0]                              video_enhance_r_out;
wire [7:0]                              video_enhance_g_out;
wire [7:0]                              video_enhance_b_out;
wire [7:0]                              video_enhance_lightdown_num;
wire                                    video_enhance_lightdown_sw;
wire [7:0]                              video_enhance_darkup_num;
wire                                    video_enhance_darkup_sw;

// 以太网视频
wire                                    eth_zoom_de_out;
wire [31:0]                             eth_zoom_data_out;
wire [31:0]                             eth_zoom_data__in;

// 以太网通信
wire                                    rgmii_clk_0;
wire                                    tx_req;
wire                                    udp_tx_done;
wire                                    tx_start_en;
wire [31:0]                             tx_data;
wire [15:0]                             tx_byte_num;
wire                                    mac_tx_data_valid_0;
wire [7:0]                              mac_tx_data_0;
wire                                    mac_rx_error_0;
wire                                    mac_rx_data_valid_0;
wire [7:0]                              mac_rx_data_0;
wire                                    rec_pkt_done;
wire                                    rec_en;
wire [31:0]                             rec_data;
wire [15:0]                             rec_byte_num;

/****************************** Reg ********************************************/
// 视频同步打拍
reg                                     de_in_d0;
reg                                     de_in_d1;
reg                                     vs_in_d0;
reg                                     vs_in_d1;
reg [3:0]                               de_in_state;

reg                                     zoom_vs_in_d0;
reg                                     zoom_vs_in_d1;
reg                                     zoom_de_in_d0;
reg                                     zoom_de_in_d1;
reg [11:0]                              zoom_de_in_cnt;
reg [3:0]                               zoom_de_in_state;

reg [11:0]                              de_out_cnt;
reg                                     r_de_out_d0;
reg                                     r_vs_out_d0;
reg                                     de_out_d0;
reg                                     de_out_d1;
reg                                     vs_out_d0;
reg                                     vs_out_d1;
reg [3:0]                               de_out_state;

reg [11:0]                              r_x_act_d0;
reg [11:0]                              r_x_act;

// FIFO 读控制
reg                                     video0_rd_en;
reg                                     video1_rd_en;
reg                                     video2_rd_en;
reg                                     video3_rd_en;
reg                                     video_pre_rd_flag;
wire                                    w_video_pre_rd_flag;

// 全局控制
reg                                     v_sync_flag;
reg [15:0]                              rstn_1ms;

// CMOS 打拍
reg [7:0]                               cmos1_d_d0;
reg                                     cmos1_href_d0;
reg                                     cmos1_vsync_d0;
reg [7:0]                               cmos2_d_d0;
reg                                     cmos2_href_d0;
reg                                     cmos2_vsync_d0;

// 输出状态机
reg [2:0]                               out_state;

// CMOS 计数
reg [11:0]                              cmos1_de_in_cnt;
reg [11:0]                              cmos1_h_cnt;
reg                                     cmos1_de_in_d0;
reg                                     cmos1_de_in_d1;
reg                                     cmos1_vs_in_d0;
reg                                     cmos1_vs_in_d1;
reg [3:0]                               cmos1_de_in_state;

/****************************** Assign ********************************************/
assign w_video_pre_rd_flag = video_pre_rd_flag;
assign des_mac             = DES_MAC;
assign des_ip              = DES_IP;

assign rgb_in[31:24] = r_in;
assign rgb_in[23:22] = 2'd0;
assign rgb_in[21:14] = g_in;
assign rgb_in[13:12] = 2'd0;
assign rgb_in[11:4]  = b_in;
assign rgb_in[3:0]   = 4'd0;

assign eth_rst_n_0 = ddr_ip_rst_n;


// 以太网缩放数据
assign eth_zoom_data__in = {video_enhance_r_out,2'b0,video_enhance_g_out,2'b0,video_enhance_b_out,4'b0};

/****************************** Always Logic ********************************************/
// 测量 ZOOM DE 行数
always @(posedge pix_clk_in) begin
    if(!ddr_ip_rst_n) begin
        zoom_vs_in_d0     <= 1'b0;
        zoom_vs_in_d1     <= 1'b0;
        zoom_de_in_d0     <= 1'b0;
        zoom_de_in_d1     <= 1'b0;
        zoom_de_in_cnt    <= 12'd0;
        zoom_de_in_state  <= 4'd0;
    end
    else begin
        case(zoom_de_in_state)
            DE_IN_WAIT: begin
                zoom_vs_in_d0 <= vs_in;
                zoom_vs_in_d1 <= zoom_vs_in_d0;
                if(!zoom_vs_in_d0 && zoom_vs_in_d1)
                    zoom_de_in_state <= DE_IN_CNT;
            end
            DE_IN_CNT: begin
                zoom_de_in_d0 <= zoom_de_out;
                zoom_de_in_d1 <= zoom_de_in_d0;
                if(zoom_de_in_d0 && !zoom_de_in_d1)
                    zoom_de_in_cnt <= zoom_de_in_cnt + 1'd1;
                else if(zoom_de_in_cnt == ZOOM_VIDEO_HIGTH)
                    zoom_de_in_state <= DE_IN_END;
            end
            DE_IN_END: begin
                zoom_vs_in_d0 <= vs_in;
                zoom_vs_in_d1 <= zoom_vs_in_d0;
                if(vs_in_d0 && !vs_in_d1) begin
                    zoom_de_in_cnt   <= 12'd0;
                    zoom_de_in_state <= DE_IN_WAIT;
                end
            end
        endcase
    end
end

// 测量输出 DE 行数
always @(posedge pix_clk_out) begin
    if(!ddr_ip_rst_n) begin
        vs_out_d0     <= 1'b0;
        vs_out_d1     <= 1'b0;
        de_out_d0     <= 1'b0;
        de_out_d1     <= 1'b0;
        de_out_cnt    <= 12'd0;
        de_out_state  <= 4'd0;
    end
    else begin
        case(de_out_state)
            DE_OUT_WAIT: begin
                vs_out_d0 <= vs_out;
                vs_out_d1 <= vs_out_d0;
                if(!vs_out_d0 && vs_out_d1)
                    de_out_state <= DE_OUT_CNT;
            end
            DE_OUT_CNT: begin
                de_out_d0 <= de_out;
                de_out_d1 <= de_out_d0;
                if(de_out_d0 && !de_out_d1)
                    de_out_cnt <= de_out_cnt + 1'd1;
                else if(de_out_cnt == VIDEO_HIGTH)
                    de_out_state <= DE_OUT_END;
            end
            DE_OUT_END: begin
                vs_out_d0 <= vs_out;
                vs_out_d1 <= vs_out_d0;
                if(vs_out_d0 && !vs_out_d1) begin
                    de_out_cnt    <= 12'd0;
                    de_out_state  <= DE_OUT_WAIT;
                end
            end
        endcase
    end
end

// HDMI 输出拼接控制
always @(posedge pix_clk_out) begin
    if(!ddr_ip_rst_n) begin
        r_vs_out         <= 1'b0;
        r_hs_out         <= 1'b0;
        r_de_out         <= 1'b0;
        r_r_out          <= 8'd0;
        r_g_out          <= 8'd0;
        r_b_out          <= 8'd0;
        v_sync_flag      <= 1'b0;
        video0_rd_en     <= 1'b0;
        video1_rd_en     <= 1'b0;
        video2_rd_en     <= 1'b0;
        video3_rd_en     <= 1'b0;
        video_pre_rd_flag <= 1'b0;
        out_state        <= 3'd0;
    end
    else if(ddr_init_done) begin
        r_vs_out_d0  <= vs_out;
        r_vs_out     <= r_vs_out_d0;
        r_hs_out     <= hs_out;
        r_de_out_d0  <= de_out;
        r_de_out     <= r_de_out_d0;
        r_x_act_d0   <= x_act;
        r_x_act      <= r_x_act_d0;

        if(vs_out_d0 && !vs_out_d1)
            video_pre_rd_flag <= 1'b0;
        else if(!vs_out_d0 && vs_out_d1 && !video_pre_rd_flag && (fram0_done || fram1_done || fram2_done || fram3_done)) begin
            video0_rd_en      <= 1'b1;
            video1_rd_en      <= 1'b1;
            video2_rd_en      <= 1'b1;
            video3_rd_en      <= 1'b1;
            video_pre_rd_flag <= 1'b1;
            out_state         <= 3'd1;
        end
        else begin
            if(fram0_done && (r_x_act >= 0) && (r_x_act < ZOOM_VIDEO_LENGTH - 1) && (y_act < ZOOM_VIDEO_HIGTH) && (y_act >= 0)) begin
                r_r_out      <= video0_data_out[31:24];
                r_g_out      <= video0_data_out[21:14];
                r_b_out      <= video0_data_out[11:4];
                video0_rd_en <= de_out;
                video1_rd_en <= 1'b0;
                video2_rd_en <= 1'b0;
                video3_rd_en <= 1'b0;
                out_state    <= 3'd2;
                if(r_x_act == ZOOM_VIDEO_LENGTH - 2) begin
                    video1_rd_en <= de_out;
                    video0_rd_en <= 1'b0;
                end
            end
            if(fram1_done && (r_x_act >= ZOOM_VIDEO_LENGTH - 1) && (r_x_act < VIDEO_LENGTH - 1) && (y_act < ZOOM_VIDEO_HIGTH) && (y_act >= 0)) begin
                r_r_out      <= video1_data_out[31:24];
                r_g_out      <= video1_data_out[21:14];
                r_b_out      <= video1_data_out[11:4];
                video0_rd_en <= 1'b0;
                video1_rd_en <= de_out;
                video2_rd_en <= 1'b0;
                video3_rd_en <= 1'b0;
                out_state    <= 3'd3;
            end
            if(fram2_done && (r_x_act >= 0) && (r_x_act < ZOOM_VIDEO_LENGTH - 1) && (y_act < VIDEO_HIGTH) && (y_act >= ZOOM_VIDEO_HIGTH)) begin
                r_r_out      <= video2_data_out[31:24];
                r_g_out      <= video2_data_out[21:14];
                r_b_out      <= video2_data_out[11:4];
                video0_rd_en <= 1'b0;
                video1_rd_en <= 1'b0;
                video2_rd_en <= de_out;
                video3_rd_en <= 1'b0;
                out_state    <= 3'd4;
                if(r_x_act == ZOOM_VIDEO_LENGTH - 2) begin
                    video3_rd_en <= de_out;
                    video2_rd_en <= 1'b0;
                end
            end
            if(fram3_done && (r_x_act >= ZOOM_VIDEO_LENGTH - 1) && (r_x_act < VIDEO_LENGTH - 1) && (y_act < VIDEO_HIGTH) && (y_act >= ZOOM_VIDEO_HIGTH)) begin
                r_r_out      <= video3_data_out[31:24];
                r_g_out      <= video3_data_out[21:14];
                r_b_out      <= video3_data_out[11:4];
                video0_rd_en <= 1'b0;
                video1_rd_en <= 1'b0;
                video2_rd_en <= 1'b0;
                video3_rd_en <= de_out;
                out_state    <= 3'd5;
            end
        end
    end
    else begin
        r_vs_out     <= 1'b0;
        r_hs_out     <= 1'b0;
        r_de_out     <= 1'b0;
        r_r_out      <= 8'hff;
        r_g_out      <= 8'h00;
        r_b_out      <= 8'h00;
        video0_rd_en <= 1'b0;
        video1_rd_en <= 1'b0;
        video2_rd_en <= 1'b0;
        video3_rd_en <= 1'b0;
        out_state    <= 3'd7;
    end
end

// HDMI 复位延时
always @(posedge iic_clk) begin
    if(!pll_init_done || !ddr_init_done || !rst_board)
        rstn_1ms <= 16'd0;
    else begin
        if(rstn_1ms == 16'h2710)
            rstn_1ms <= rstn_1ms;
        else
            rstn_1ms <= rstn_1ms + 1'b1;
    end
end
assign hdmi_rst = (rstn_1ms == 16'h2710);

// CMOS1 8→16bit 打拍
always @(posedge cmos1_pclk) begin
    cmos1_d_d0     <= cmos1_data;
    cmos1_href_d0  <= cmos1_href;
    cmos1_vsync_d0 <= cmos1_vsync;
end

// CMOS2 8→16bit 打拍
always @(posedge cmos2_pclk) begin
    cmos2_d_d0     <= cmos2_data;
    cmos2_href_d0  <= cmos2_href;
    cmos2_vsync_d0 <= cmos2_vsync;
end

// CMOS1 行场计数
always @(posedge cmos1_pclk_16bit) begin
    if(!ddr_ip_rst_n) begin
        cmos1_vs_in_d0    <= 1'b0;
        cmos1_vs_in_d1    <= 1'b0;
        cmos1_de_in_d0    <= 1'b0;
        cmos1_de_in_d1    <= 1'b0;
        cmos1_de_in_cnt   <= 12'd0;
        cmos1_de_in_state <= 4'd0;
        cmos1_h_cnt       <= 12'd0;
    end
    else begin
        case(cmos1_de_in_state)
            DE_IN_WAIT: begin
                cmos1_vs_in_d0 <= cmos1_vsync;
                cmos1_vs_in_d1 <= cmos1_vs_in_d0;
                if(!cmos1_vs_in_d0 && cmos1_vs_in_d1)
                    cmos1_de_in_state <= DE_IN_CNT;
            end
            DE_IN_CNT: begin
                cmos1_de_in_d0 <= cmos1_href_16bit;
                cmos1_de_in_d1 <= cmos1_de_in_d0;
                if(cmos1_de_in_d0 && !cmos1_de_in_d1)
                    cmos1_de_in_cnt <= cmos1_de_in_cnt + 1'd1;
                if(cmos1_href_16bit)
                    cmos1_h_cnt <= cmos1_h_cnt + 1'd1;
                else
                    cmos1_h_cnt <= 12'd0;

                cmos1_vs_in_d0 <= cmos1_vsync;
                cmos1_vs_in_d1 <= cmos1_vs_in_d0;
                if(cmos1_vs_in_d0 && !cmos1_vs_in_d1) begin
                    cmos1_de_in_cnt   <= 12'd0;
                    cmos1_de_in_state <= DE_IN_WAIT;
                end
            end
        endcase
    end
end

/****************************** Submodule Instantiation ********************************************/
// DE 计数器
de_counter u_de_counter (
    .pix_clk_in     (pix_clk_in),
    .rst_n          (ddr_ip_rst_n),
    .vs_in          (vs_in),
    .de_in          (de_in),
    .de_line_cnt    (de_in_cnt)
);

// HDMI I2C 配置
hdmi_ctrl user_hdmi_ctrl (
    .clk            (iic_clk),
    .rst_n          (hdmi_rst),
    .init_over      (hdmi_int_led),
    .iic_tx_scl     (iic_tx_scl),
    .iic_tx_sda     (iic_tx_sda),
    .iic_scl        (iic_scl),
    .iic_sda        (iic_sda)
);

// CMOS1 寄存器配置
ov5640_reg_cfg_0 coms1_reg_config (
    .clk_25M        (clk_25M),
    .camera_rstn    (cmos1_reset),
    .initial_en     (initial_en),
    .i2c_sclk       (cmos1_scl),
    .i2c_sdat       (cmos1_sda),
    .reg_conf_done  (cmos_init_done[0]),
    .reg_index      (),
    .clock_20k      ()
);

// CMOS2 寄存器配置
ov5640_reg_config coms2_reg_config (
    .clk_25M        (clk_25M),
    .camera_rstn    (cmos2_reset),
    .initial_en     (initial_en),
    .i2c_sclk       (cmos2_scl),
    .i2c_sdat       (cmos2_sda),
    .reg_conf_done  (cmos_init_done[1]),
    .reg_index      (),
    .clock_20k      ()
);

// CMOS 上电延时
ov5640_power_on_delay power_on_delay_inst (
    .clk_50M        (ref_clk),
    .reset_n        (ddr_ip_rst_n),
    .camera1_rstn   (cmos1_reset),
    .camera2_rstn   (cmos2_reset),
    .camera_pwnd    (),
    .initial_en     (initial_en)
);

// CMOS1 8bit → 16bit
cmos_8_16bit cmos1_8_16bit (
    .pclk           (cmos1_pclk),
    .rst_n          (cmos_init_done[0]),
    .pdata_i        (cmos1_d_d0),
    .de_i           (cmos1_href_d0),
    .vs_i           (cmos1_vsync_d0),
    .pixel_clk      (cmos1_pclk_16bit),
    .pdata_o        (cmos1_d_16bit),
    .de_o           (cmos1_href_16bit)
);

// CMOS2 8bit → 16bit
cmos_8_16bit cmos2_8_16bit (
    .pclk           (cmos2_pclk),
    .rst_n          (cmos_init_done[1]),
    .pdata_i        (cmos2_d_d0),
    .de_i           (cmos2_href_d0),
    .vs_i           (cmos2_vsync_d0),
    .pixel_clk      (cmos2_pclk_16bit),
    .pdata_o        (cmos2_d_16bit),
    .de_o           (cmos2_href_16bit)
);

// 复位同步
ipsxb_rst_sync_v1_1 u_core_clk_rst_sync (
    .clk            (ref_clk),
    .rst_n          (rst_board),
    .sig_async      (1'b1),
    .sig_synced     (ddr_ip_rst_n)
);

// AXI 仲裁 & 视频缓存
axi_m_arbitration #(
    .VIDEO_LENGTH        (VIDEO_LENGTH),
    .VIDEO_HIGTH         (VIDEO_HIGTH),
    .ZOOM_VIDEO_LENGTH   (ZOOM_VIDEO_LENGTH),
    .ZOOM_VIDEO_HIGTH    (ZOOM_VIDEO_HIGTH),
    .PIXEL_WIDTH         (PIXEL_WIDTH),
    .CTRL_ADDR_WIDTH     (CTRL_ADDR_WIDTH),
    .DQ_WIDTH            (DQ_WIDTH),
    .M_AXI_BRUST_LEN     (M_AXI_BRUST_LEN)
)
user_axi_m_arbitration (
    .DDR_INIT_DONE       (ddr_init_done),
    .M_AXI_ACLK          (ddr_ip_clk),
    .M_AXI_ARESETN       (ddr_ip_rst_n && ddr_init_done),
    .pix_clk_out         (pix_clk_out),

    // AXI 写地址
    .M_AXI_AWID          (M_AXI_AWID),
    .M_AXI_AWADDR        (M_AXI_AWADDR),
    .M_AXI_AWUSER        (M_AXI_AWUSER),
    .M_AXI_AWVALID       (M_AXI_AWVALID),
    .M_AXI_AWREADY       (M_AXI_AWREADY),

    // AXI 写数据
    .M_AXI_WDATA         (M_AXI_WDATA),
    .M_AXI_WSTRB         (M_AXI_WSTRB),
    .M_AXI_WLAST         (M_AXI_WLAST),
    .M_AXI_WUSER         (M_AXI_WUSER),
    .M_AXI_WREADY        (M_AXI_WREADY),

    // AXI 读地址
    .M_AXI_ARID          (M_AXI_ARID),
    .M_AXI_ARUSER        (M_AXI_ARUSER),
    .M_AXI_ARADDR        (M_AXI_ARADDR),
    .M_AXI_ARVALID       (M_AXI_ARVALID),
    .M_AXI_ARREADY       (M_AXI_ARREADY),

    // AXI 读数据
    .M_AXI_RID           (M_AXI_RID),
    .M_AXI_RDATA         (M_AXI_RDATA),
    .M_AXI_RLAST         (M_AXI_RLAST),
    .M_AXI_RVALID        (M_AXI_RVALID),

    // 视频同步
    .vs_in               (vs_in),
    .vs_out              (vs_out),

    // FIFO0
    .video0_clk_in       (pix_clk_in),
    .video0_de_in        (zoom_de_out),
    .video0_data_in      (zoom_data_out),
    .video0_rd_en        (video0_rd_en),
    .video0_data_out     (video0_data_out),
    .fram0_done          (fram0_done),
    .video0_vs_in        (vs_in),

    // FIFO1
    .video1_clk_in       (pix_clk_in),
    .video1_de_in        (zoom_de_out),
    .video1_data_in      (zoom_data_out),
    .video1_rd_en        (video1_rd_en),
    .video1_data_out     (video1_data_out),
    .fram1_done          (fram1_done),
    .video1_vs_in        (vs_in),

//fifo2信号，接CMOS1                                  
    .video2_clk_in           (cmos1_pclk_16bit),                       
    .video2_de_in            (cmos1_href_16bit ),
    .video2_data_in          ({cmos1_d_16bit[4:0],5'b0,cmos1_d_16bit[10:5],4'b0,cmos1_d_16bit[15:11],7'b0}),//27
    .video2_rd_en            (video2_rd_en   ),
    .video2_data_out         (video2_data_out),
    .fram2_done              (fram2_done     ),
    .video2_vs_in            (cmos1_vsync_d0 ),//用于抓取复位
//fifo3信号                                        
    .video3_clk_in           (cmos2_pclk_16bit),                       
    .video3_de_in            (cmos2_href_16bit    ),
    .video3_data_in          ({cmos2_d_16bit[4:0],5'b0,cmos2_d_16bit[10:5],4'b0,cmos2_d_16bit[15:11],7'b0}  ),
    .video3_rd_en            (video3_rd_en   ),
    .video3_data_out         (video3_data_out),
    .fram3_done              (fram3_done     ),
    .video3_vs_in            (cmos2_vsync_d0 ),//用于抓取复位
    // 地址
    .wr_addr_min         (RW_ADDR_MIN),
    .wr_addr_max         (RW_ADDR_MAX),
    .y_act               (y_act),
    .x_act               (x_act)
);

// 时序发生器
sync_generator user_sync_gen (
    .clk        (pix_clk_out),
    .rstn       (ddr_ip_rst_n && ddr_init_done),
    .vs_out     (vs_out),
    .hs_out     (hs_out),
    .de_out     (de_out),
    .de_re      (),
    .x_act      (x_act),
    .y_act      (y_act)
);

// HDMI 图像缩放
video_zoom hdmi_video_zoom (
    .clk                (pix_clk_in),
    .rstn               (ddr_ip_rst_n && ddr_init_done),
    .vs_in              (vs_in),
    .hs_in              (hs_in),
    .de_in              (de_in),
    .video_data_in      (rgb_in),
    .de_out             (zoom_de_out),
    .video_data_out     (zoom_data_out)
);

// 系统 PLL
pll_cfg user_pll_cfg (
    .clkin1     (ref_clk),
    .pll_lock   (pll_init_done),
    .clkout0    (iic_clk),
    .clkout1    (clk_25M)
);

// 视频输出 PLL
pll_video_out user_pll_video_out (
    .clkin1     (ref_clk),
    .pll_lock   (pll_lock),
    .clkout0    (pix_clk_out)
);

// DDR3 控制器
ddr_test #(
    .MEM_ROW_WIDTH       (MEM_ROW_ADDR_WIDTH),
    .MEM_COLUMN_WIDTH    (MEM_COL_ADDR_WIDTH),
    .MEM_BANK_WIDTH      (MEM_BADDR_WIDTH),
    .MEM_DQ_WIDTH        (MEM_DQ_WIDTH),
    .MEM_DM_WIDTH        (MEM_DM_WIDTH),
    .MEM_DQS_WIDTH       (MEM_DQS_WIDTH),
    .CTRL_ADDR_WIDTH     (CTRL_ADDR_WIDTH)
)
I_ipsxb_ddr_top (
    .ref_clk             (ref_clk),
    .resetn              (ddr_ip_rst_n),
    .ddr_init_done       (ddr_init_done),
    .ddrphy_clkin        (ddr_ip_clk),
    .pll_lock            (ddr_pll_lock),

    // AXI 写地址
    .axi_awaddr          (M_AXI_AWADDR),
    .axi_awuser_ap       (M_AXI_AWUSER),
    .axi_awuser_id       (M_AXI_AWID),
    .axi_awlen           (M_AXI_BRUST_LEN),
    .axi_awready         (M_AXI_AWREADY),
    .axi_awvalid         (M_AXI_AWVALID),

    // AXI 写数据
    .axi_wdata           (M_AXI_WDATA),
    .axi_wstrb           (M_AXI_WSTRB),
    .axi_wready          (M_AXI_WREADY),
    .axi_wusero_id       (M_AXI_WUSER),
    .axi_wusero_last     (M_AXI_WLAST),

    // AXI 读地址
    .axi_araddr          (M_AXI_ARADDR),
    .axi_aruser_ap       (M_AXI_ARUSER),
    .axi_aruser_id       (M_AXI_ARID),
    .axi_arlen           (M_AXI_BRUST_LEN),
    .axi_arready         (M_AXI_ARREADY),
    .axi_arvalid         (M_AXI_ARVALID),

    // AXI 读数据
    .axi_rdata           (M_AXI_RDATA),
    .axi_rid             (M_AXI_RID),
    .axi_rlast           (M_AXI_RLAST),
    .axi_rvalid          (M_AXI_RVALID),

    // APB 未使用
    .apb_clk             (1'b0),
    .apb_rst_n           (1'b1),
    .apb_sel             (1'b0),
    .apb_enable          (1'b0),
    .apb_addr            (8'b0),
    .apb_write           (1'b0),
    .apb_ready           (),
    .apb_wdata           (16'b0),
    .apb_rdata           (),
    .apb_int             (),

    // Debug 未使用
    .debug_data          (),
    .debug_slice_state   (),
    .debug_calib_ctrl    (),
    .ck_dly_set_bin      (),
    .force_ck_dly_en     (1'b0),
    .force_ck_dly_set_bin(8'h05),
    .dll_step            (),
    .dll_lock            (),
    .init_read_clk_ctrl  (2'b0),
    .init_slip_step      (4'b0),
    .force_read_clk_ctrl (1'b0),
    .ddrphy_gate_update_en (1'b0),
    .update_com_val_err_flag (),
    .rd_fake_stop        (1'b0),

    // DDR 硬件接口
    .mem_rst_n           (mem_rst_n),
    .mem_ck              (mem_ck),
    .mem_ck_n            (mem_ck_n),
    .mem_cke             (mem_cke),
    .mem_cs_n            (mem_cs_n),
    .mem_ras_n           (mem_ras_n),
    .mem_cas_n           (mem_cas_n),
    .mem_we_n            (mem_we_n),
    .mem_odt             (mem_odt),
    .mem_a               (mem_a),
    .mem_ba              (mem_ba),
    .mem_dqs             (mem_dqs),
    .mem_dqs_n           (mem_dqs_n),
    .mem_dq              (mem_dq),
    .mem_dm              (mem_dm)
);

// 视频增强
video_enhance u_video_enhance (
    .pix_clk                     (pix_clk_out),
    .vs_in                       (r_vs_out),
    .hs_in                       (),
    .de_in                       (r_de_out),
    .r_in                        (r_r_out),
    .g_in                        (r_g_out),
    .b_in                        (r_b_out),

    .vs_out                      (video_enhance_vs_out),
    .hs_out                      (video_enhance_hs_out),
    .de_out                      (video_enhance_de_out),
    .r_out                       (video_enhance_r_out),
    .g_out                       (video_enhance_g_out),
    .b_out                       (video_enhance_b_out),

    .video_enhance_lightdown_num (video_enhance_lightdown_num),
    .video_enhance_lightdown_sw  (video_enhance_lightdown_sw),
    .video_enhance_darkup_num    (video_enhance_darkup_num),
    .video_enhance_darkup_sw     (video_enhance_darkup_sw)
);

// 以太网图像缩放
video_zoom eth_video_zoom (
    .clk                (pix_clk_out),
    .rstn               (rst_board),
    .vs_in              (video_enhance_vs_out),
    .hs_in              (video_enhance_hs_out),
    .de_in              (video_enhance_de_out),
    .video_data_in      (eth_zoom_data__in),
    .de_out             (eth_zoom_de_out),
    .video_data_out     (eth_zoom_data_out)
);

// 以太网图像打包
eth_img_pkt eth0_img_pkt (
    .rst_n              (rst_board),
    .cam_pclk           (pix_clk_out),
    .img_vsync          (video_enhance_vs_out),
    .img_data_en        (eth_zoom_de_out),
    .img_data           ({eth_zoom_data_out[31:27],eth_zoom_data_out[21:16],eth_zoom_data_out[11:7]}),
    .transfer_flag      (1),
    .eth_tx_clk         (rgmii_clk_0),
    .udp_tx_req         (tx_req),
    .udp_tx_done        (udp_tx_done),
    .udp_tx_start_en    (tx_start_en),
    .udp_tx_data        (tx_data),
    .udp_tx_byte_num    (tx_byte_num)
);

// GMII ?? RGMII 转换
gmii_to_rgmii eth0_gmii_to_rgmii (
    .rgmii_clk          (rgmii_clk_0),
    .rst                (rst_board),
    .mac_tx_data_valid  (mac_tx_data_valid_0),
    .mac_tx_data        (mac_tx_data_0),
    .mac_rx_error       (mac_rx_error_0),
    .mac_rx_data_valid  (mac_rx_data_valid_0),
    .mac_rx_data        (mac_rx_data_0),
    .rgmii_rxc          (eth_rgmii_rxc_0),
    .rgmii_rx_ctl       (eth_rgmii_rx_ctl_0),
    .rgmii_rxd          (eth_rgmii_rxd_0),
    .rgmii_txc          (eth_rgmii_txc_0),
    .rgmii_tx_ctl       (eth_rgmii_tx_ctl_0),
    .rgmii_txd          (eth_rgmii_txd_0)
);

// UDP 协议栈
udp_top #(
    .BOARD_MAC  (BOARD_MAC),
    .BOARD_IP   (BOARD_IP),
    .DES_MAC    (DES_MAC),
    .DES_IP     (DES_IP)
)
u_udp (
    .rst_n          (rst_board),
    .gmii_rx_clk    (rgmii_clk_0),
    .gmii_rx_dv     (mac_rx_data_valid_0),
    .gmii_rxd       (mac_rx_data_0),
    .gmii_tx_clk    (rgmii_clk_0),
    .gmii_tx_en     (mac_tx_data_valid_0),
    .gmii_txd       (mac_tx_data_0),
    .rec_pkt_done   (rec_pkt_done),
    .rec_en         (rec_en),
    .rec_data       (rec_data),
    .rec_byte_num   (rec_byte_num),
    .tx_start_en    (tx_start_en),
    .tx_data        (tx_data),
    .tx_byte_num    (tx_byte_num),
    .des_mac        (DES_MAC),
    .des_ip         (DES_IP),
    .tx_done        (udp_tx_done),
    .tx_req         (tx_req)
);

assign led4 = 1'b1;  // LED4 (A3) 常亮

endmodule