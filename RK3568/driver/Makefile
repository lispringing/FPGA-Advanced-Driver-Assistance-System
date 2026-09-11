# fpga_pcie 驱动 Makefile（在 RK3568 SDK 内核目录外编译）
# 用法：
#   make ARCH=arm64 CROSS_COMPILE=aarch64-linux-gnu- \
#        KDIR=/path/to/rk3568-sdk/kernel modules
# 或放到内核 drivers/misc/ 下用内核 Kconfig 编译

obj-m := fpga_pcie.o
fpga_pcie-y := fpga_pcie.o

KDIR ?= /lib/modules/$(shell uname -r)/build

all:
	$(MAKE) -C $(KDIR) M=$(PWD) modules

clean:
	$(MAKE) -C $(KDIR) M=$(PWD) clean
