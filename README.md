# WM_CRONOS — 胶质瘤纵向影像的时空流匹配

本仓库基于 **CRONOS**（`MIC-DKFZ/Longitudinal4DMed`，Apache-2.0）改造，目标是
**在 LUMIERE + MU-Glioma-Post 两个胶质瘤纵向队列上，用体素空间流匹配做随访预测**。

第一笔提交是上游源码的**逐字节快照**，所以：

```bash
git diff upstream/main --stat     # 只显示我们的改动
```

归属与上游 pin 见 [NOTICE](NOTICE)、[docs/UPSTREAM.md](docs/UPSTREAM.md)。
