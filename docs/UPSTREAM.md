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

## remote（已配好）

```
upstream  https://github.com/MIC-DKFZ/Longitudinal4DMed.git
mirror    https://gh-proxy.com/https://github.com/MIC-DKFZ/Longitudinal4DMed.git
```

`refs/remotes/upstream/main` **已经 fetch 好了**（指向 `856a136`），所以现在离线也能直接跑 `git diff upstream/main`。

## 拉取上游更新

```bash
# 直连 GitHub（时通时断）
git fetch upstream main

# 走镜像（更稳）
git fetch mirror main:refs/remotes/upstream/main

# 完全不联网：用本地全量克隆
git fetch D:\WM_NESDE\refs\up_gpcom main:refs/remotes/upstream/main
```

### 传输参数（已写进本仓库 `.git/config`，不需要每次加 `-c`）

| 配置 | 值 | 为什么 |
|---|---|---|
| `http.sslBackend` | `openssl` | 这台机器 Windows schannel 后端坏了，报 `SEC_E_NO_CREDENTIALS` |
| `http.version` | `HTTP/1.1` | 默认 HTTP/2 走 ghproxy 会 `curl 92 HTTP/2 stream not closed cleanly` 断流 |
| `http.proxy` | 空 | 覆盖**全局 `~/.gitconfig`** 里那个已失效的 `http://127.0.0.1:65533` |

实测（2026-12-02）：

- `ghproxy.net` + HTTP/2 → 两次都在 `fetch-pack` 阶段 `early EOF` 失败
- `ghproxy.net` + HTTP/1.1 → 卡住（已中止）
- **`gh-proxy.com` + HTTP/1.1 → 成功**（38 个 commit，完整历史）

如果想在**所有仓库**都摆脱那个坏代理：

```bash
git config --global --unset http.proxy
git config --global --unset https.proxy
```

（那个 `127.0.0.1:65533` 是 Windows「Internet 选项」里的系统代理留下的，代理进程已经不存在了。）

## 本地参考克隆

| 路径 | 内容 | 用途 |
|---|---|---|
| `D:\WM_NESDE\refs\up_gpcom` | **完整历史**（38 commit），HEAD = `856a136` | 离线 fetch 源；可以做 `git log`/`git blame` |
| `D:\WM_NESDE\refs\Longitudinal4DMed` | `--depth 1` 浅克隆 | 只读对照；**不要在里面开发**（浅克隆推不出去，且 `core.autocrlf=true` 让工作区是 CRLF、blob 是 LF） |

> 本仓库的基线提交是从 **git blob 逐字节导出**的，不是 copy 工作区 —— 原因就是那个 `core.autocrlf`。
> 已验证：`src/`、`configs/`、`laugen/`、`assets/` 四个子树的 tree hash 与上游完全一致。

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
