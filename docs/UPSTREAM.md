# 上游参考（Upstream reference）

| 项 | 值 |
|---|---|
| 仓库 | `MIC-DKFZ/Longitudinal4DMed` |
| 地址 | https://github.com/MIC-DKFZ/Longitudinal4DMed |
| 许可证 | Apache-2.0（`license.txt`） |
| pin 的 commit | `856a1360dcbdb1e89fb9c847b3cc28748b7dc11f` |
| commit 日期 | 2026-10-02 |
| commit 标题 | `readme update and CronosFlex` |
| 上游 tree hash | `79fc7c5930f72c08e3a769a97f3f0d958af598c1` |
| 本仓库基线 commit | `vendor: CRONOS (MIC-DKFZ/Longitudinal4DMed) @ 856a136, byte-exact tree` |

## 论文

```bibtex
@misc{disch2025cronoscontinuoustimereconstruction,
      title={CRONOS: Continuous Time Reconstruction for 4D Medical Longitudinal Series},
      author={Nico Albert Disch and Saikat Roy and Constantin Ulrich and Yannick Kirchhoff and
              Maximilian Rokuss and Robin Peretzke and Daniel Zimmerer and Klaus Maier-Hein},
      year={2025}, eprint={2512.16577}, archivePrefix={arXiv}, primaryClass={cs.CV},
      url={https://arxiv.org/abs/2512.16577}}

@misc{disch2025temporalflowmatchinglearning,
      title={Temporal Flow Matching for Learning Spatio-Temporal Trajectories in 4D Longitudinal Medical Imaging},
      author={Nico Albert Disch and Yannick Kirchhoff and Robin Peretzke and Maximilian Rokuss and
              Saikat Roy and Constantin Ulrich and David Zimmerer and Klaus Maier-Hein},
      year={2025}, eprint={2508.21580}, archivePrefix={arXiv}, primaryClass={cs.CV},
      url={https://arxiv.org/abs/2508.21580}}
```

## 添加 remote

```bash
git remote add upstream https://github.com/MIC-DKFZ/Longitudinal4DMed.git
git remote add mirror   https://ghproxy.net/https://github.com/MIC-DKFZ/Longitudinal4DMed.git
```

## 拉取上游更新

这台机器上 Windows 的 schannel TLS 后端是坏的（`git` 默认后端会报
`SEC_E_NO_CREDENTIALS`），必须显式指定 OpenSSL 后端，并且清掉坏代理：

```bash
git -c http.sslBackend=openssl -c http.proxy= fetch mirror main:refs/remotes/upstream/main
```

或者直连（时好时坏）：

```bash
git -c http.sslBackend=openssl -c http.proxy= fetch upstream main:refs/remotes/upstream/main
```

## 看我们改了什么

这是我们保留逐字节快照的**唯一目的**：

```bash
git fetch upstream                      # 或上面那条 mirror 命令
git diff upstream/main --stat           # 只有我们的改动
git diff upstream/main                  # 逐行
```

## 同步策略

1. `git diff upstream/main` 看清楚上游改了什么
2. 新建分支合并：`git switch -c sync/upstream-YYYYMM` → `git merge upstream/main`
3. 解决冲突后跑 `python src/train.py --dummy --device cpu --debug` 冒烟
4. 合并回 `main`，并在 `WMGL.md` §6 的改动表里补一行

不要用 `git pull` 直接覆盖 `main`——`main` 上带着我们的改动，先看 diff 再合。

## 上一版参考仓库（只读，不要改成主工作区）

```
D:\WM_NESDE\refs\Longitudinal4DMed\      # --depth 1 的浅克隆，含 mirror remote
```

它适合做"上游原文对照"，**不要**在里面开发：浅克隆无法干净地推到新仓库，
而且它的 `core.autocrlf=true` 让工作区是 CRLF、blob 是 LF（本仓库的基线快照是从
git blob 里逐字节导出的，不是 copy 工作区，原因就在这里）。
