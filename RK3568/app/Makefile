# 上位机应用 Makefile（在 RK3568 上本机编译，或 SDK 交叉编译）
CROSS ?= aarch64-linux-gnu-
CC := $(CROSS)gcc
CFLAGS := -O2 -Wall -I../include

all: fpga_pcie_app

fpga_pcie_app: fpga_pcie_app.c ../include/fpga_pcie.h
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f fpga_pcie_app

.PHONY: all clean
