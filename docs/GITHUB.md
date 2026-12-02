# 把这个仓库推到自己的 GitHub

本仓库已经是一个独立的 git 仓库（`main` 分支，已有 1 笔 vendor 基线提交 + 1 笔脚手架提交），
**只差一个远端地址**。以下命令按顺序执行。

## 0. 先确认本地状态

```powershell
cd D:\WM_NESDE\WM_CRONOS
git log --oneline
git status
git remote -v
```

应该有 `main` 分支和至少 2 笔提交，`git status` 干净。

---

## 1. 在 GitHub 上建空仓库

打开 https://github.com/new ，填：

| 字段 | 值 |
|---|---|
| Repository name | `WM_CRONOS` |
| Description | 可选，例如 `CRONOS baseline for glioma longitudinal world model` |
| Visibility | Private（推荐，论文投稿前） |
| Initialize this repository with | **全部不勾**（不勾 README / .gitignore / license） |

新建出来的仓库必须是**完全空的**，否则推送会报 `non-fast-forward`。

---

## 2. 添加远端并推送

把 `<你的用户名>` 换掉：

```powershell
cd D:\WM_NESDE\WM_CRONOS
git remote add origin https://github.com/<你的用户名>/WM_CRONOS.git
git push -u origin main
```

> **传输参数已经写进本仓库的 `.git/config` 了，不用再带 `-c` 标志**：
> `http.sslBackend=openssl`（Windows schannel 后端在这台机器上坏了）、
> `http.version=HTTP/1.1`（HTTP/2 会 `curl 92` 断流）、`http.proxy=` 空（覆盖全局那个已失效的
> `127.0.0.1:65533`）。
>
> 如果换到别的机器/别的仓库遇到同样的错，加上这三个：
> ```powershell
> git -c http.sslBackend=openssl -c http.version=HTTP/1.1 -c http.proxy= push -u origin main
> ```

推送成功后会提示：

```
branch 'main' set up to track 'origin/main'.
```

之后普通 `git push` 就行。

---

## 3. 认证

第一次推送会弹浏览器登录（Git Credential Manager），登录一次就会被缓存。
如果弹不出来或者失败，二选一：

### 方案 A：Personal Access Token（最快）

1. https://github.com/settings/tokens → **Generate new token (classic)**
2. 勾 `repo` 权限，有效期按需
3. 复制 token（`ghp_...`），推送时**用户名填你的 GitHub 用户名、密码填 token**

或者直接把 token 写进 URL（会留在 `.git/config` 里，私有仓库勉强可接受，别外传）：

```powershell
git remote set-url origin https://<用户名>:<token>@github.com/<用户名>/WM_CRONOS.git
```

### 方案 B：SSH

```powershell
ssh-keygen -t ed25519 -C "wm_cronos"
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub | Set-Clipboard
```

把公钥贴到 https://github.com/settings/keys ，然后：

```powershell
git remote set-url origin git@github.com:<你的用户名>/WM_CRONOS.git
git -c http.sslBackend=openssl push -u origin main
```

---

## 4. 验证

```powershell
git remote -v
# origin    https://github.com/<用户名>/WM_CRONOS.git (fetch)
# origin    https://github.com/<用户名>/WM_CRONOS.git (push)
# upstream  https://github.com/MIC-DKFZ/Longitudinal4DMed.git (fetch)
# upstream  https://github.com/MIC-DKFZ/Longitudinal4DMed.git (push)

git ls-remote origin
```

`git ls-remote origin` 能打印出 `refs/heads/main` 就说明远端通了。

---

## 5. 以后每次开发

```powershell
cd D:\WM_NESDE\WM_CRONOS
git switch -c feat/<短名字>      # 一个改动一个分支
# ... 改代码 ...
git add -A
git commit -m "feat: ..."
git push -u origin feat/<短名字>   # 然后去 GitHub 开 PR
```

`main` 只放经过冒烟的东西。

---

## 6. 注意

- **不要提交数据**：`data/`、`*.npy`、`*.npz`、`*.pt`、`checkpoints/`、`outputs/` 都在 `.gitignore` 里。
  仓库里只有代码（约 11 MB，其中 10 MB 是上游 README 用的 `assets/*.gif`）。
- 想瘦身可以删掉 gif（README 的图会挂）：
  ```powershell
  git rm -r --cached assets
  Add-Content .gitignore "assets/"
  git commit -m "chore: drop decorative assets"
  ```
- `upstream` remote **不要**删，`git diff upstream/main` 是以后每篇论文都要用到的。
