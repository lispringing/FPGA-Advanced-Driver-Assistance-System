/* SPDX-License-Identifier: GPL-2.0 */
/*
 * fpga_pcie.h - 盘古50K(PGL50H) <-> RK3568 PCIe 上位机 共享定义
 *
 * 对应 FPGA 侧：pcie_dma_ctrl.v（BAR0 命令寄存器，RC 写 1DW MWr）
 *   0x110 : 下发 DMA 目标物理地址（连写 4 次，循环写入 4 个帧缓冲页）
 *   0x130 : 停止/清除 DMA
 *   0x140 : 高光压制参数（低 8 位有效）
 *   0x150 : 暗光增强参数（低 8 位有效）
 *   0x160 : 停止视频增强
 *
 * 数据流：FPGA 主动发 MWr TLP，把每帧 ~1920x1080x2 字节写入主机物理内存
 *         4 页循环；每帧末尾 64 字节写入帧计数标记（fram_cnt 重复，1..255 循环）
 * 无中断：主机轮询帧尾标记判断帧完成。
 */
#ifndef __FPGA_PCIE_H
#define __FPGA_PCIE_H

#ifdef __KERNEL__
#include <linux/ioctl.h>
#else
#include <sys/ioctl.h>
#endif

/* ---- FPGA EP 的 PCI ID（PDS IP 配置，见 ipcore/pcie_test/pcie_test.idf） ---- */
#define FPGA_PCIE_VENDOR_ID      0x0755
#define FPGA_PCIE_DEVICE_ID      0x0755

/* ---- 帧几何参数（与 FPGA pcie_dma_ctrl.v 一致，可按实际调整） ---- */
#define FRAME_WIDTH              1920
#define FRAME_HEIGHT             1080
#define FRAME_BPP                2          /* 16bit/像素，1080p 帧 = 4147200B */
#define FRAME_DATA_SIZE          ((FRAME_WIDTH) * (FRAME_HEIGHT) * (FRAME_BPP))
#define MARKER_LEN               64         /* 帧尾标记区长度（1 个 TLP = 16DW） */
#define MARKER_OFF               FRAME_DATA_SIZE
#define PAGE_TOTAL               (((FRAME_DATA_SIZE) + (MARKER_LEN) + 4095UL) & ~4095UL)

#define FPGA_PCIE_NBUF           4          /* 帧缓冲页数 */

/* ---- ioctl ---- */
#define FPGA_PCIE_MAGIC          'F'

struct fpga_pcie_buf_info {
	unsigned int nbuf;
	unsigned int page_size;      /* 每页大小 PAGE_TOTAL */
	unsigned int frame_size;     /* 图像数据大小 FRAME_DATA_SIZE */
	unsigned int marker_off;     /* 标记偏移 MARKER_OFF */
	unsigned int marker_len;     /* MARKER_LEN */
	unsigned int phys[FPGA_PCIE_NBUF];   /* 4 个 DMA 缓冲物理地址（供 FPGA 使用） */
};

struct fpga_pcie_enhance {
	unsigned int mode;           /* 0=高光压制  1=暗光增强  2=停止增强 */
	unsigned int value;          /* 8bit 参数（mode=2 忽略） */
};

struct fpga_pcie_regrw {
	unsigned int offset;         /* BAR0 内偏移，4 字节对齐 */
	unsigned int value;
	unsigned int is_write;       /* 1=写 0=读 */
};

struct fpga_pcie_wait {
	unsigned int timeout_ms;     /* 输入：等待超时 */
	unsigned int pages;          /* 输出：有更新帧的页位图 bit0..3 */
};

#define FPGA_IOCTL_GET_BUF_INFO  _IOR(FPGA_PCIE_MAGIC, 1, struct fpga_pcie_buf_info)
#define FPGA_IOCTL_SET_DMA_ADDRS _IO(FPGA_PCIE_MAGIC, 2)
#define FPGA_IOCTL_DMA_STOP      _IO(FPGA_PCIE_MAGIC, 3)
#define FPGA_IOCTL_SET_ENHANCE   _IOW(FPGA_PCIE_MAGIC, 4, struct fpga_pcie_enhance)
#define FPGA_IOCTL_WAIT_FRAME    _IOWR(FPGA_PCIE_MAGIC, 5, struct fpga_pcie_wait)
#define FPGA_IOCTL_REG_RW        _IOWR(FPGA_PCIE_MAGIC, 6, struct fpga_pcie_regrw)
#define FPGA_IOCTL_RESET_MARKER  _IO(FPGA_PCIE_MAGIC, 7)

#endif /* __FPGA_PCIE_H */
