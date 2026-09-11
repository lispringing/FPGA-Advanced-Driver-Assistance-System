# RK3568 端 PCIe 上位机（对接盘古50K / PGL50H）

本文档是 RK 侧的完整开发与联调说明。FPGA 侧（`../FPGA/source/pcie_dma_ctrl.v`）已经就绪，
RK 侧只要按本目录代码编译、加载、运行即可。

## 1. 接口协议（来自 FPGA `pcie_dma_ctrl.v`）

| 方向 | BAR0+偏移 | 含义 | 说明 |
|---|---|---|---|
| RC→FPGA | `0x110` | 下发 DMA 目标物理地址 | **连写 4 次**，循环填入 4 个帧缓冲页；4 个地址都非 0 后，FPGA 在下一个 vsync 边沿开始 DMA |
| RC→FPGA | `0x130` | 停止/清除 DMA | 任意写 |
| RC→FPGA | `0x140` | 高光压制参数 | 低 8 位有效，写后生效 |
| RC→FPGA | `0x150` | 暗光增强参数 | 低 8 位有效，写后生效 |
| RC→FPGA | `0x160` | 停止视频增强 | 任意写 |
| FPGA→RC | — | 视频帧数据 | FPGA 主动发 3DW MWr TLP，写入主机物理内存；每帧 `1920×1080×2 = 4147200 B`，4 页循环 |
| FPGA→RC | — | 帧尾标记 | 每帧最后 1 个 TLP（64B）写入帧计数 `fram_cnt`（1..255 循环），**无中断，主机轮询该标记** |

- 主机写的必须是 **1DW（4 字节）MWr**，驱动里 `iowrite32` 正好满足
- DMA 地址必须是 **32bit 物理地址**（FPGA 用 3DW 头），驱动用 `dma_alloc_coherent + 32bit mask` 保证
- 帧几何参数（宽/高/位深/标记长度）在 `include/fpga_pcie.h` 顶部，按你的实际输出调整

## 2. 目录结构

```
RK3568/
├── include/fpga_pcie.h       # 共享头：寄存器偏移、ioctl、帧参数
├── driver/fpga_pcie.c        # 内核驱动（misc 字符设备 /dev/fpga_pcie）
├── driver/Makefile
├── app/fpga_pcie_app.c       # 用户态上位机
├── app/Makefile
└── dts/pcie_devicetree.dtsi  # 设备树片段（两种接法）
```

## 3. 编译

```bash
# 驱动：在 RK3568 SDK 环境（kernel 源码 + 交叉工具链）
cd RK3568/driver
make ARCH=arm64 CROSS_COMPILE=aarch64-linux-gnu- \
     KDIR=/path/to/rk3568-sdk/kernel modules

# 应用：同上交叉编译
cd RK3568/app
make CROSS=aarch64-linux-gnu-

# 也可以拷到板子上本机编译（需要 kernel headers）
```

## 4. 设备树

按你的底板接法选 `dts/pcie_devicetree.dtsi` 里的方案 A（PCIe2.1 ×1 槽）
或方案 B（M.2 Key M + M.2→PCIe 转接卡，正点原子 ATK-DLRK3568 类底板）。
**GPIO / 电源必须按底板原理图核对**。重新编译 kernel/dtb 后烧写。

## 5. 加载与验证（按顺序）

```bash
# ① 确认链路枚举成功
lspci -nn | grep -i 0755        # 应看到 0000:01:00.0 0755:0755
lspci -vv -s 01:00.0 | grep -E "LnkSta|Region 0"   # LnkSta: 5 GT/s, x1/x2

# ② 加载驱动（FPGA VID/DID 若非 0x0755，用模块参数）
insmod fpga_pcie.ko            # dmesg 看 buf0..3 物理地址和 link 状态

# ③ 先做寄存器读写自检（读/写 BAR0 任意可读寄存器回读）
./fpga_pcie_app info
./fpga_pcie_app reg r 0x110    # 读回刚写的值（若 FPGA 不回读，会全 0/全 F，属正常）

# ④ 下发 DMA 地址并采集
./fpga_pcie_app addr
./fpga_pcie_app grab 30 ./frames     # 抓 30 帧到 frames/ 目录
./fpga_pcie_app cap                  # 持续采集，打印 fps / MB/s

# ⑤ 视频增强控制
./fpga_pcie_app enhance 0 64    # 高光压制 64
./fpga_pcie_app enhance 1 48    # 暗光增强 48
./fpcie_pcie_app enhance 2      # 停止增强

# ⑥ 停止
./fpga_pcie_app stop
```

## 6. 帧数据怎么看

raw 帧是 `1920×1080×2 = 4147200 B`（16bit/像素）。像素格式按你 FPGA 实际输出，
可用 ffmpeg 试：

```bash
# 若是 YUYV：
ffmpeg -f rawvideo -pixel_format yuyv422 -video_size 1920x1080 \
       -i frame_000001.raw out1.png
# 若是 RGB565（小端）：
ffmpeg -f rawvideo -pixel_format rgb565le -video_size 1920x1080 \
       -i frame_000001.raw out2.png
```

## 7. 常见问题

| 现象 | 排查 |
|---|---|
| `lspci` 看不到 0755 | FPGA 程序要先固化/加载并上电；PERST# 时序；检查 refclk 100MHz 是否从 RC 提供；`dmesg` 看 pcie link |
| link 只有 Gen1（2.5 GT/s） | refclk 质量、走线、`max-link-speed=<2>`；FPGA 侧确认 Target_Link_Speed=5GT/s |
| `dma_alloc_coherent` 失败 | 内核 cmdline 加 `cma=64M`（或 128M），4 页共约 16MB 连续内存 |
| 下发地址后一直没帧 | 视频源（HDMI/CMOS）要真的在出帧；检查 `vs_in` 是否进来；先 `grab` 观察 |
| 帧尾标记检测不到 | 确认 `MARKER_OFF/MARKER_LEN` 与 FPGA 一致；若 FPGA 标记在别的位置改头文件重编 |
| 画面花/错位 | 每帧是否 4,147,200 B；像素格式不对，见第 6 节 |

## 8. 带宽预期

- Gen2 ×1：理论 500 MB/s，有效 ≈350–450 MB/s（1080p30 16bit ≈ 124 MB/s，余量很大）
- Gen2 ×2（M.2 转接）：理论 1000 MB/s
- `cap` 模式打印的 MB/s 是实测值
