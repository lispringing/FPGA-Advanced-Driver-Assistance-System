// SPDX-License-Identifier: GPL-2.0
/*
 * fpga_pcie.c - RK3568 端 PCIe 上位机驱动（对接盘古50K PGL50H FPGA EP）
 *
 * 功能：
 *   - 探测 FPGA EP（VID/DID 默认 0x0755/0x0755）
 *   - 分配 4 个 DMA 缓冲（dma_alloc_coherent，32bit 物理地址）
 *   - 通过 BAR0 命令寄存器下发 DMA 地址 / 停止 / 视频增强参数
 *   - 轮询帧尾标记，向用户态报告新帧到达的页
 *   - mmap 让用户态直接读帧数据（非缓存映射）
 *
 * 构建（RK3568 SDK 内核源码目录下）：
 *   make ARCH=arm64 CROSS_COMPILE=aarch64-linux-gnu- M=$PWD modules
 * 加载：
 *   insmod fpga_pcie.ko            # 若 FPGA VID/DID 不是 0x0755，见 README
 */
#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/pci.h>
#include <linux/io.h>
#include <linux/dma-mapping.h>
#include <linux/miscdevice.h>
#include <linux/uaccess.h>
#include <linux/delay.h>
#include <linux/slab.h>
#include <linux/fs.h>
#include <linux/jiffies.h>
#include <linux/pagemap.h>
#include <linux/mm.h>
#include <linux/bits.h>

#include "fpga_pcie.h"

#define DRV_NAME "fpga_pcie"

/* ---- FPGA BAR0 命令寄存器（pcie_dma_ctrl.v） ---- */
#define REG_DMA_CMD_L_ADDR          0x110
#define REG_DMA_CMD_CLEAR_ADDR      0x130
#define REG_CMD_VIDEO_HIGHTLIGHT_SUB 0x140
#define REG_CMD_VIDEO_LOWLIGHT_ADD   0x150
#define REG_CMD_VIDEO_ENHANCE_CLEAR  0x160

struct fpga_pcie_buf {
	void *vaddr;                 /* CPU 虚拟地址（一致性映射） */
	dma_addr_t phys;             /* 物理地址（下发 FPGA） */
};

struct fpga_pcie_dev {
	struct pci_dev *pdev;
	void __iomem *bar0;
	unsigned long bar0_len;
	int nbuf;
	struct fpga_pcie_buf buf[FPGA_PCIE_NBUF];
	u8 last_marker[FPGA_PCIE_NBUF];   /* 各页上次帧计数标记 */
	struct mutex lock;
	struct miscdevice mdev;
};

static unsigned int vid = FPGA_PCIE_VENDOR_ID;
static unsigned int did = FPGA_PCIE_DEVICE_ID;
static int nbuf = FPGA_PCIE_NBUF;
module_param(vid, uint, 0444);
module_param(did, uint, 0444);
module_param(nbuf, int, 0444);
MODULE_PARM_DESC(vid, "FPGA PCI vendor ID (default 0x0755)");
MODULE_PARM_DESC(did, "FPGA PCI device ID (default 0x0755)");
MODULE_PARM_DESC(nbuf, "DMA frame buffer pages (default 4)");

/* ---------------- 帧标记检测 ---------------- */

/* 读一页帧尾标记：标记区全部字节相等且非 0 则返回该值，否则返回 0 */
static u8 fpga_read_marker(struct fpga_pcie_dev *dev, int idx)
{
	const u8 *p = (const u8 *)dev->buf[idx].vaddr + MARKER_OFF;
	u8 v = p[0];
	int i;

	if (v == 0)
		return 0;
	for (i = 1; i < MARKER_LEN; i++) {
		if (p[i] != v)
			return 0;
	}
	return v;
}

static int fpga_wait_frame(struct fpga_pcie_dev *dev, unsigned int timeout_ms,
			   unsigned int *pages)
{
	unsigned long end = jiffies + msecs_to_jiffies(timeout_ms);
	unsigned int seen = 0;
	int i;

	do {
		for (i = 0; i < dev->nbuf; i++) {
			u8 v = fpga_read_marker(dev, i);

			if (v && v != dev->last_marker[i]) {
				dev->last_marker[i] = v;
				seen |= BIT(i);
			}
		}
		if (seen)
			break;
		msleep(5);
	} while (time_before(jiffies, end));

	*pages = seen;
	return seen ? 0 : -ETIMEDOUT;
}

/* ---------------- ioctl ---------------- */

static int fpga_get_buf_info(struct fpga_pcie_dev *dev,
			     struct fpga_pcie_buf_info __user *arg)
{
	struct fpga_pcie_buf_info info;
	int i;

	memset(&info, 0, sizeof(info));
	info.nbuf = dev->nbuf;
	info.page_size = PAGE_TOTAL;
	info.frame_size = FRAME_DATA_SIZE;
	info.marker_off = MARKER_OFF;
	info.marker_len = MARKER_LEN;
	for (i = 0; i < dev->nbuf; i++)
		info.phys[i] = (unsigned int)dev->buf[i].phys;

	if (copy_to_user(arg, &info, sizeof(info)))
		return -EFAULT;
	return 0;
}

/* 下发 4 个 DMA 目标物理地址（连写 4 次 0x110），并清零帧标记记录 */
static int fpga_set_dma_addrs(struct fpga_pcie_dev *dev)
{
	int i;

	for (i = 0; i < dev->nbuf; i++) {
		iowrite32((u32)dev->buf[i].phys,
			  dev->bar0 + REG_DMA_CMD_L_ADDR);
		dev->last_marker[i] = 0;
	}
	wmb();
	dev_info(&dev->pdev->dev, "DMA addrs written to BAR0+0x110 x%d\n",
		 dev->nbuf);
	return 0;
}

static int fpga_set_enhance(struct fpga_pcie_dev *dev,
			    struct fpga_pcie_enhance __user *arg)
{
	struct fpga_pcie_enhance e;

	if (copy_from_user(&e, arg, sizeof(e)))
		return -EFAULT;

	switch (e.mode) {
	case 0:                          /* 高光压制 */
		iowrite32(e.value & 0xff,
			  dev->bar0 + REG_CMD_VIDEO_HIGHTLIGHT_SUB);
		break;
	case 1:                          /* 暗光增强 */
		iowrite32(e.value & 0xff,
			  dev->bar0 + REG_CMD_VIDEO_LOWLIGHT_ADD);
		break;
	case 2:                          /* 停止增强 */
		iowrite32(0, dev->bar0 + REG_CMD_VIDEO_ENHANCE_CLEAR);
		break;
	default:
		return -EINVAL;
	}
	return 0;
}

static int fpga_reg_rw(struct fpga_pcie_dev *dev,
		       struct fpga_pcie_regrw __user *arg)
{
	struct fpga_pcie_regrw r;

	if (copy_from_user(&r, arg, sizeof(r)))
		return -EFAULT;
	if ((r.offset & 0x3) || r.offset >= dev->bar0_len)
		return -EINVAL;

	if (r.is_write) {
		iowrite32(r.value, dev->bar0 + r.offset);
	} else {
		r.value = ioread32(dev->bar0 + r.offset);
		if (copy_to_user(arg, &r, sizeof(r)))
			return -EFAULT;
	}
	return 0;
}

static long fpga_pcie_ioctl(struct file *filp, unsigned int cmd,
			    unsigned long arg)
{
	struct fpga_pcie_dev *dev = filp->private_data;
	struct fpga_pcie_wait w;
	long ret = 0;

	if (mutex_lock_interruptible(&dev->lock))
		return -ERESTARTSYS;

	switch (cmd) {
	case FPGA_IOCTL_GET_BUF_INFO:
		ret = fpga_get_buf_info(dev, (void __user *)arg);
		break;
	case FPGA_IOCTL_SET_DMA_ADDRS:
		ret = fpga_set_dma_addrs(dev);
		break;
	case FPGA_IOCTL_DMA_STOP:
		iowrite32(0, dev->bar0 + REG_DMA_CMD_CLEAR_ADDR);
		dev_info(&dev->pdev->dev, "DMA stop cmd sent\n");
		break;
	case FPGA_IOCTL_SET_ENHANCE:
		ret = fpga_set_enhance(dev, (void __user *)arg);
		break;
	case FPGA_IOCTL_WAIT_FRAME:
		if (copy_from_user(&w, (void __user *)arg, sizeof(w))) {
			ret = -EFAULT;
			break;
		}
		ret = fpga_wait_frame(dev, w.timeout_ms ?: 1000, &w.pages);
		if (copy_to_user((void __user *)arg, &w, sizeof(w)))
			ret = -EFAULT;
		break;
	case FPGA_IOCTL_REG_RW:
		ret = fpga_reg_rw(dev, (void __user *)arg);
		break;
	case FPGA_IOCTL_RESET_MARKER:
		memset(dev->last_marker, 0, sizeof(dev->last_marker));
		break;
	default:
		ret = -ENOTTY;
		break;
	}

	mutex_unlock(&dev->lock);
	return ret;
}

/* ---------------- mmap：用户态映射 DMA 帧缓冲（非缓存） ---------------- */

static int fpga_pcie_mmap(struct file *filp, struct vm_area_struct *vma)
{
	struct fpga_pcie_dev *dev = filp->private_data;
	unsigned long off = vma->vm_pgoff;       /* 页索引 0..nbuf-1 */
	unsigned long size = vma->vm_end - vma->vm_start;
	struct page *page;
	int i;

	if (off >= (unsigned long)dev->nbuf)
		return -EINVAL;
	if (size > PAGE_TOTAL)
		return -EINVAL;

	/* FPGA 写主机内存、CPU 只读，用非缓存映射避免 cache 陈旧 */
	vma->vm_page_prot = pgprot_noncached(vma->vm_page_prot);

	page = virt_to_page(dev->buf[off].vaddr);
	for (i = 0; i < size; i += PAGE_SIZE) {
		if (remap_pfn_range(vma, vma->vm_start + i,
				    page_to_pfn(page) + i / PAGE_SIZE,
				    PAGE_SIZE, vma->vm_page_prot))
			return -EAGAIN;
	}
	return 0;
}

static int fpga_pcie_open(struct inode *inode, struct file *filp)
{
	struct fpga_pcie_dev *dev = container_of(filp->private_data,
						 struct fpga_pcie_dev, mdev);
	filp->private_data = dev;
	return 0;
}

static int fpga_pcie_release(struct inode *inode, struct file *filp)
{
	return 0;
}

static const struct file_operations fpga_pcie_fops = {
	.owner          = THIS_MODULE,
	.open           = fpga_pcie_open,
	.release        = fpga_pcie_release,
	.unlocked_ioctl = fpga_pcie_ioctl,
	.mmap           = fpga_pcie_mmap,
};

/* ---------------- PCI 探测/移除 ---------------- */

static int fpga_pcie_probe(struct pci_dev *pdev, const struct pci_device_id *id)
{
	struct fpga_pcie_dev *dev;
	u16 lnksta;
	int i, ret;

	dev = kzalloc(sizeof(*dev), GFP_KERNEL);
	if (!dev)
		return -ENOMEM;
	dev->pdev = pdev;
	dev->nbuf = clamp(nbuf, 1, FPGA_PCIE_NBUF);
	mutex_init(&dev->lock);

	ret = pci_enable_device(pdev);
	if (ret) {
		dev_err(&pdev->dev, "pci_enable_device failed %d\n", ret);
		goto err_free;
	}
	pci_set_master(pdev);

	ret = pci_request_regions(pdev, DRV_NAME);
	if (ret) {
		dev_err(&pdev->dev, "pci_request_regions failed %d\n", ret);
		goto err_disable;
	}

	dev->bar0_len = pci_resource_len(pdev, 0);
	dev->bar0 = pci_iomap(pdev, 0, dev->bar0_len);
	if (!dev->bar0) {
		dev_err(&pdev->dev, "BAR0 iomap failed\n");
		ret = -ENOMEM;
		goto err_release;
	}

	/* FPGA 用 32bit 地址发 MWr，DMA 缓冲必须落在 4GB 内 */
	ret = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(32));
	if (ret) {
		dev_err(&pdev->dev, "dma 32bit mask failed %d\n", ret);
		goto err_unmap;
	}

	for (i = 0; i < dev->nbuf; i++) {
		dev->buf[i].vaddr = dma_alloc_coherent(&pdev->dev, PAGE_TOTAL,
						      &dev->buf[i].phys,
						      GFP_KERNEL);
		if (!dev->buf[i].vaddr) {
			dev_err(&pdev->dev,
				"dma_alloc_coherent(%d) failed, 增大 CMA(cma=64M)\n",
				PAGE_TOTAL);
			ret = -ENOMEM;
			goto err_buf;
		}
		dev_info(&pdev->dev, "buf%d: phys=0x%08x size=%d\n", i,
			 (u32)dev->buf[i].phys, PAGE_TOTAL);
	}

	/* 打印链路状态便于排障 */
	pcie_capability_read_word(pdev, PCI_EXP_LNKSTA, &lnksta);
	dev_info(&pdev->dev, "link: Gen%d x%d  BAR0: 0x%llx len=%ld\n",
		 (lnksta & PCI_EXP_LNKSTA_SPEED),
		 (lnksta & PCI_EXP_LNKSTA_NLW) >> 4,
		 (unsigned long long)pci_resource_start(pdev, 0),
		 dev->bar0_len);

	dev->mdev.name = DRV_NAME;
	dev->mdev.minor = MISC_DYNAMIC_MINOR;
	dev->mdev.fops = &fpga_pcie_fops;
	dev->mdev.parent = &pdev->dev;
	ret = misc_register(&dev->mdev);
	if (ret) {
		dev_err(&pdev->dev, "misc_register failed %d\n", ret);
		goto err_buf;
	}

	pci_set_drvdata(pdev, dev);
	dev_info(&pdev->dev, "fpga_pcie ready: /dev/%s\n", DRV_NAME);
	return 0;

err_buf:
	for (i = 0; i < dev->nbuf; i++) {
		if (dev->buf[i].vaddr)
			dma_free_coherent(&pdev->dev, PAGE_TOTAL,
					  dev->buf[i].vaddr, dev->buf[i].phys);
	}
err_unmap:
	pci_iounmap(pdev, dev->bar0);
err_release:
	pci_release_regions(pdev);
err_disable:
	pci_disable_device(pdev);
err_free:
	kfree(dev);
	return ret;
}

static void fpga_pcie_remove(struct pci_dev *pdev)
{
	struct fpga_pcie_dev *dev = pci_get_drvdata(pdev);
	int i;

	misc_deregister(&dev->mdev);
	/* 通知 FPGA 停止 DMA */
	iowrite32(0, dev->bar0 + REG_DMA_CMD_CLEAR_ADDR);
	for (i = 0; i < dev->nbuf; i++) {
		if (dev->buf[i].vaddr)
			dma_free_coherent(&pdev->dev, PAGE_TOTAL,
					  dev->buf[i].vaddr, dev->buf[i].phys);
	}
	pci_iounmap(pdev, dev->bar0);
	pci_release_regions(pdev);
	pci_disable_device(pdev);
	kfree(dev);
}

static const struct pci_device_id fpga_pcie_ids[] = {
	{ PCI_DEVICE(FPGA_PCIE_VENDOR_ID, FPGA_PCIE_DEVICE_ID) },
	{ }
};
MODULE_DEVICE_TABLE(pci, fpga_pcie_ids);

static struct pci_driver fpga_pcie_driver = {
	.name     = DRV_NAME,
	.id_table = fpga_pcie_ids,
	.probe    = fpga_pcie_probe,
	.remove   = fpga_pcie_remove,
};

module_pci_driver(fpga_pcie_driver);

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("RK3568 PCIe host driver for Pangu50K (PGL50H) FPGA");
MODULE_AUTHOR("FPGA-ADAS");
