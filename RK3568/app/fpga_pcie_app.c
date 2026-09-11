/*
 * fpga_pcie_app.c - RK3568 PCIe 上位机（用户态）
 *
 * 用法：
 *   fpga_pcie_app info                     # 查看驱动/DMA 缓冲信息
 *   fpga_pcie_app reg r <offset>           # 读 BAR0 寄存器(调试)
 *   fpga_pcie_app reg w <offset> <val>     # 写 BAR0 寄存器(调试)
 *   fpga_pcie_app addr                     # 下发 4 个 DMA 地址（启动传输）
 *   fpga_pcie_app stop                     # 停止 DMA
 *   fpga_pcie_app enhance 0 <v>            # 高光压制参数 0..255
 *   fpga_pcie_app enhance 1 <v>            # 暗光增强参数 0..255
 *   fpga_pcie_app enhance 2                # 停止增强
 *   fpga_pcie_app grab <N> [dir]           # 抓 N 帧存 raw 文件（0=无限）
 *   fpga_pcie_app cap [dir]                # 持续采集并打印 fps/带宽
 *
 * 构建：aarch64-linux-gnu-gcc -O2 -static -o fpga_pcie_app fpga_pcie_app.c
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <signal.h>
#include <time.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "fpga_pcie.h"

#define DEV_PATH "/dev/fpga_pcie"

static volatile int g_running = 1;
static void on_sig(int s) { (void)s; g_running = 0; }

static void die(const char *msg)
{
	perror(msg);
	exit(1);
}

static double now_s(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void cmd_info(int fd)
{
	struct fpga_pcie_buf_info bi;
	int i;

	if (ioctl(fd, FPGA_IOCTL_GET_BUF_INFO, &bi) < 0)
		die("GET_BUF_INFO");
	printf("nbuf      = %u\n", bi.nbuf);
	printf("page_size = %u (%.2f MiB)\n", bi.page_size,
	       bi.page_size / 1048576.0);
	printf("frame     = %ux%ux%d -> %u bytes\n", FRAME_WIDTH, FRAME_HEIGHT,
	       FRAME_BPP, bi.frame_size);
	printf("marker    = off 0x%x len %u\n", bi.marker_off, bi.marker_len);
	for (i = 0; i < (int)bi.nbuf; i++)
		printf("buf[%d] phys = 0x%08x\n", i, bi.phys[i]);
}

static void cmd_reg(int fd, int argc, char **argv)
{
	struct fpga_pcie_regrw r;

	if (argc < 4)
		die("usage: reg r <offset> | reg w <offset> <val>");
	r.offset = (unsigned int)strtoul(argv[3], NULL, 0);
	if (!strcmp(argv[2], "r")) {
		r.is_write = 0;
		if (ioctl(fd, FPGA_IOCTL_REG_RW, &r) < 0)
			die("REG_RW");
		printf("BAR0+0x%x = 0x%08x\n", r.offset, r.value);
	} else if (!strcmp(argv[2], "w") && argc >= 5) {
		r.is_write = 1;
		r.value = (unsigned int)strtoul(argv[4], NULL, 0);
		if (ioctl(fd, FPGA_IOCTL_REG_RW, &r) < 0)
			die("REG_RW");
		printf("write BAR0+0x%x = 0x%08x ok\n", r.offset, r.value);
	} else {
		die("usage: reg r <offset> | reg w <offset> <val>");
	}
}

static void cmd_addr(int fd)
{
	if (ioctl(fd, FPGA_IOCTL_SET_DMA_ADDRS, 0) < 0)
		die("SET_DMA_ADDRS");
	printf("DMA 地址已下发（4 页），FPGA 将在下一帧 vsync 后开始写入\n");
}

static void cmd_stop(int fd)
{
	if (ioctl(fd, FPGA_IOCTL_DMA_STOP, 0) < 0)
		die("DMA_STOP");
	printf("已发送 DMA 停止命令\n");
}

static void cmd_enhance(int fd, int argc, char **argv)
{
	struct fpga_pcie_enhance e;

	if (argc < 4)
		die("usage: enhance <0|1|2> [value]");
	e.mode = (unsigned int)strtoul(argv[3], NULL, 0);
	e.value = argc >= 5 ? (unsigned int)strtoul(argv[4], NULL, 0) : 0;
	if (ioctl(fd, FPGA_IOCTL_SET_ENHANCE, &e) < 0)
		die("SET_ENHANCE");
	printf("enhance mode=%u value=%u ok\n", e.mode, e.value);
}

/* 采集 N 帧：0 = 无限；save=1 存 raw 文件 */
static int run_capture(int fd, unsigned int frames, int save,
		       const char *dir)
{
	struct fpga_pcie_buf_info bi;
	void *map[FPGA_PCIE_NBUF] = { 0 };
	int i, fd_out = -1;
	unsigned long count = 0;
	double t0 = now_s();

	if (ioctl(fd, FPGA_IOCTL_GET_BUF_INFO, &bi) < 0)
		die("GET_BUF_INFO");

	for (i = 0; i < (int)bi.nbuf; i++) {
		map[i] = mmap(NULL, bi.page_size, PROT_READ, MAP_SHARED, fd,
			      (off_t)i);
		if (map[i] == MAP_FAILED)
			die("mmap");
	}

	if (ioctl(fd, FPGA_IOCTL_SET_DMA_ADDRS, 0) < 0)
		die("SET_DMA_ADDRS");

	printf("开始采集：%ux%u 16bit/px，每帧 %u B，%u 页循环，Ctrl-C 停止\n",
	       FRAME_WIDTH, FRAME_HEIGHT, bi.frame_size, bi.nbuf);
	fflush(stdout);

	while (g_running && (frames == 0 || count < frames)) {
		struct fpga_pcie_wait w;
		int p;

		w.timeout_ms = 2000;
		w.pages = 0;
		if (ioctl(fd, FPGA_IOCTL_WAIT_FRAME, &w) < 0) {
			if (errno == ETIMEDOUT)
				continue;          /* 2s 无新帧，继续等 */
			perror("WAIT_FRAME");
			break;
		}

		for (p = 0; p < (int)bi.nbuf; p++) {
			char path[512];
			ssize_t wr;

			if (!(w.pages & (1u << p)))
				continue;
			count++;
			if (save) {
				snprintf(path, sizeof(path), "%s/frame_%06lu.raw",
					 dir ? dir : ".", count);
				fd_out = open(path, O_WRONLY | O_CREAT | O_TRUNC,
					      0644);
				if (fd_out < 0)
					die("open raw");
				wr = write(fd_out, map[p], bi.frame_size);
				close(fd_out);
				if (wr != (ssize_t)bi.frame_size)
					fprintf(stderr, "write short %zd\n", wr);
			}
			if (count == 1 || (count % 30) == 0) {
				double dt = now_s() - t0;
				double mbps = (count * bi.frame_size) / dt /
					      1048576.0;
				printf("frame %lu: page=%d  fps=%.1f  %.1f MB/s\n",
				       count, p, count / dt, mbps);
				fflush(stdout);
			}
		}
	}

	for (i = 0; i < (int)bi.nbuf; i++)
		munmap(map[i], bi.page_size);
	ioctl(fd, FPGA_IOCTL_DMA_STOP, 0);
	printf("采集结束，共 %lu 帧，平均 %.1f fps\n", count,
	       count / (now_s() - t0));
	return 0;
}

int main(int argc, char **argv)
{
	int fd;

	if (argc < 2) {
		fprintf(stderr,
			"usage: %s <info|reg|addr|stop|enhance|grab|cap> ...\n",
			argv[0]);
		return 1;
	}

	fd = open(DEV_PATH, O_RDWR);
	if (fd < 0)
		die("open /dev/fpga_pcie (驱动加载了吗？insmod fpga_pcie.ko)");

	signal(SIGINT, on_sig);
	signal(SIGTERM, on_sig);

	if (!strcmp(argv[1], "info"))
		cmd_info(fd);
	else if (!strcmp(argv[1], "reg"))
		cmd_reg(fd, argc, argv);
	else if (!strcmp(argv[1], "addr"))
		cmd_addr(fd);
	else if (!strcmp(argv[1], "stop"))
		cmd_stop(fd);
	else if (!strcmp(argv[1], "enhance"))
		cmd_enhance(fd, argc, argv);
	else if (!strcmp(argv[1], "grab")) {
		unsigned int n = argc >= 3 ? strtoul(argv[2], NULL, 0) : 1;
		run_capture(fd, n, 1, argc >= 4 ? argv[3] : ".");
	} else if (!strcmp(argv[1], "cap")) {
		run_capture(fd, 0, 0, NULL);
	} else {
		fprintf(stderr, "unknown cmd: %s\n", argv[1]);
	}

	close(fd);
	return 0;
}
