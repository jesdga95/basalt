// SPDX-License-Identifier: GPL-2.0
// Copyright (c) 2026 the SSDamn authors. The licence's text: COPYING, beside this file.
// bardma: exports a user mapping of a PCI BAR (PFNMAP) as a dma-buf, so another PCI device can write into it directly.
#include <linux/module.h>
#include <linux/miscdevice.h>
#include <linux/dma-buf.h>
#include <linux/dma-mapping.h>
#include <linux/fdtable.h>
#include <linux/mm.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("dma-buf over a user mapping of a PCI BAR");
MODULE_IMPORT_NS("DMA_BUF");
struct kd_req { __u64 addr, len; __s32 fd; __u32 runs; };
#define KD_EXPORT _IOWR('k', 1, struct kd_req)
struct kd_run { phys_addr_t at; size_t len; };
struct kd_buf { size_t len; unsigned int n; struct kd_run run[]; };
static struct sg_table *kd_map(struct dma_buf_attachment *a, enum dma_data_direction dir)
{
	struct kd_buf *b = a->dmabuf->priv;
	struct sg_table *t = kzalloc(sizeof(*t), GFP_KERNEL);
	struct scatterlist *s;
	int i, j;
	if (!t) return ERR_PTR(-ENOMEM);
	if (sg_alloc_table(t, b->n, GFP_KERNEL)) { kfree(t); return ERR_PTR(-ENOMEM); }
	for_each_sg(t->sgl, s, b->n, i) {
		dma_addr_t d = dma_map_resource(a->dev, b->run[i].at, b->run[i].len, dir, 0);
		if (dma_mapping_error(a->dev, d)) {
			struct scatterlist *q;
			for_each_sg(t->sgl, q, i, j) dma_unmap_resource(a->dev, sg_dma_address(q), sg_dma_len(q), dir, 0);
			sg_free_table(t); kfree(t);
			return ERR_PTR(-EIO);
		}
		sg_set_page(s, NULL, b->run[i].len, 0);
		sg_dma_address(s) = d;
		sg_dma_len(s) = b->run[i].len;
	}
	t->nents = b->n;
	return t;
}
static void kd_unmap(struct dma_buf_attachment *a, struct sg_table *t, enum dma_data_direction dir)
{
	struct scatterlist *s;
	int i;
	for_each_sg(t->sgl, s, t->nents, i) dma_unmap_resource(a->dev, sg_dma_address(s), sg_dma_len(s), dir, 0);
	sg_free_table(t);
	kfree(t);
}
static void kd_release(struct dma_buf *d) { kvfree(d->priv); }
static const struct dma_buf_ops kd_ops = { .map_dma_buf = kd_map, .unmap_dma_buf = kd_unmap, .release = kd_release };
static long kd_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
	struct kd_req r;
	struct kd_buf *b;
	struct mm_struct *mm = current->mm;
	unsigned long at;
	size_t pages, cap;
	struct dma_buf *d;
	DEFINE_DMA_BUF_EXPORT_INFO(ei);
	int rc = 0;
	if (cmd != KD_EXPORT) return -ENOTTY;
	/* who may call is the device node's mode: 0600, its owner */
	if (copy_from_user(&r, (void __user *)arg, sizeof(r))) return -EFAULT;
	if (!r.len || !PAGE_ALIGNED(r.addr) || !PAGE_ALIGNED(r.len) || r.len > (16ULL << 30)) return -EINVAL;
	pages = r.len >> PAGE_SHIFT;
	cap = min_t(size_t, pages, 1 << 18);
	b = kvzalloc(struct_size(b, run, cap), GFP_KERNEL);
	if (!b) return -ENOMEM;
	b->len = r.len;
	mmap_read_lock(mm);
	for (at = r.addr; at < r.addr + r.len; at += PAGE_SIZE) {
		struct vm_area_struct *v = vma_lookup(mm, at);
		struct follow_pfnmap_args fa = { .vma = v, .address = at };
		phys_addr_t p;
		if (!v || !(v->vm_flags & VM_PFNMAP)) { rc = -EFAULT; break; }
		rc = follow_pfnmap_start(&fa);
		if (rc) break;
		p = (phys_addr_t)fa.pfn << PAGE_SHIFT;
		follow_pfnmap_end(&fa);
		if (pfn_valid(PHYS_PFN(p))) { rc = -EPERM; break; }	/* never system memory */
		if (b->n && b->run[b->n - 1].at + b->run[b->n - 1].len == p && b->run[b->n - 1].len < SZ_1G) b->run[b->n - 1].len += PAGE_SIZE;
		else {
			if (b->n == cap) { rc = -E2BIG; break; }
			b->run[b->n].at = p;
			b->run[b->n++].len = PAGE_SIZE;
		}
		if (!(at & (SZ_64M - 1))) cond_resched();
	}
	mmap_read_unlock(mm);
	if (rc) { kvfree(b); return rc; }
	pr_info("bardma: %zu MiB, %u runs, first %pa\n", b->len >> 20, b->n, &b->run[0].at);
	ei.ops = &kd_ops; ei.size = b->len; ei.flags = O_RDWR | O_CLOEXEC; ei.priv = b;
	r.runs = b->n;
	d = dma_buf_export(&ei);
	if (IS_ERR(d)) { kvfree(b); return PTR_ERR(d); }
	r.fd = dma_buf_fd(d, O_CLOEXEC | O_RDWR);
	if (r.fd < 0) { dma_buf_put(d); return r.fd; }
	if (copy_to_user((void __user *)arg, &r, sizeof(r))) {
		close_fd(r.fd);
		return -EFAULT;
	}
	return 0;
}
static const struct file_operations kd_fops = { .owner = THIS_MODULE, .unlocked_ioctl = kd_ioctl };
static struct miscdevice kd_dev = { .minor = MISC_DYNAMIC_MINOR, .name = "bardma", .fops = &kd_fops, .mode = 0600 };
module_misc_device(kd_dev);
