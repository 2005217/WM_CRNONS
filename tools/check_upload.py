"""上传过滤：拒绝把数据 / 权重 / 训练输出 / 大文件提交进这个仓库。

两道防线里的第二道。`.gitignore` 只能挡住"还没被 git 跟踪"的文件；
一旦有人用 `git add -f` 或者文件在加 .gitignore 之前就已经进去了，
只有真正的检查才能拦下来。所以这个脚本会**真的读文件大小**。

用法
----
    python tools/check_upload.py                 # 只检查已 staged 的文件（pre-commit 用这个）
    python tools/check_upload.py --all           # 全量：已跟踪 + 未跟踪且未被忽略
    python tools/check_upload.py --all --max-mb 2
    python tools/check_upload.py --list-rules    # 打印规则

退出码
------
    0  通过
    1  有违规文件
    2  环境问题（不在 git 仓库里等）

自动化
------
    git config core.hooksPath .githooks      # 之后每次 commit 自动跑
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

MiB = 1024 * 1024

#: 这些扩展名一律不许进仓库
BLOCKED_EXT = {
    # 影像 / 体积
    '.npy', '.npz', '.nii', '.dcm', '.mha', '.mhd', '.nrrd', '.mgz', '.mgh',
    '.h5', '.hdf5',
    # 序列化对象 / 表格导出
    '.pkl', '.pickle', '.joblib', '.feather', '.parquet',
    # 权重 / 检查点
    '.pt', '.pth', '.ckpt', '.safetensors', '.onnx', '.bin', '.msgpack',
    '.tfrecord',
    # 归档
    '.tar', '.tgz', '.zip', '.7z', '.gz', '.bz2', '.xz',
}

#: 这些目录下的任何东西都不许进（唯一例外见 ALLOW）
BLOCKED_DIRS = ('data', 'runs', 'outputs', 'checkpoints')

#: 明确允许的路径（相对于仓库根），不受上面规则限制
ALLOW = {
    'data/README.md',
    # 上游 README 用到的两张演示 gif，必须留着（它们本来就已在上游仓库里）
    'assets/gt_hero.gif',
    'assets/gt_hero_diff.gif',
}

#: 默认单文件上限
DEFAULT_MAX_MB = 10.0


def repo_root() -> Path:
    out = subprocess.run(['git', 'rev-parse', '--show-toplevel'],
                         capture_output=True, text=True)
    if out.returncode != 0:
        print('错误：当前目录不是 git 仓库', file=sys.stderr)
        raise SystemExit(2)
    return Path(out.stdout.strip())


def staged_files(root: Path) -> list[str]:
    """已 staged 的新增/修改/重命名文件（不删除）。"""
    out = subprocess.run(
        ['git', '-C', str(root), 'diff', '--cached', '--name-only', '-z',
         '--diff-filter=ACMR'],
        capture_output=True, check=True)
    return [p.decode('utf-8', 'replace') for p in out.stdout.split(b'\x00') if p]


def all_files(root: Path) -> list[str]:
    """已跟踪 + 未跟踪且未被忽略的文件。"""
    tracked = subprocess.run(
        ['git', '-C', str(root), 'ls-files', '-z'],
        capture_output=True, check=True).stdout
    others = subprocess.run(
        ['git', '-C', str(root), 'ls-files', '--others', '--exclude-standard', '-z'],
        capture_output=True, check=True).stdout
    names = {p.decode('utf-8', 'replace') for p in (tracked + others).split(b'\x00') if p}
    return sorted(names)


def check_one(rel: str, root: Path, max_bytes: int) -> list[str]:
    """返回该文件的违规原因列表（空 = 通过）。"""
    reasons: list[str] = []
    if rel in ALLOW:
        return reasons

    path = root / rel
    parts = Path(rel).parts
    if parts and parts[0] in BLOCKED_DIRS:
        reasons.append(f'在受保护目录 {parts[0]}/ 下')

    ext = ''.join(Path(rel).suffixes).lower()
    short = Path(rel).suffix.lower()
    if ext in BLOCKED_EXT or short in BLOCKED_EXT:
        reasons.append(f'禁止的扩展名 {short}')

    if path.is_file():
        size = path.stat().st_size
        if size > max_bytes:
            reasons.append(f'{size / MiB:.1f} MiB > 上限 {max_bytes / MiB:.1f} MiB')
    elif not path.exists():
        reasons.append('文件不存在（已从磁盘删除但还在索引里？）')
    return reasons


def human(n: int) -> str:
    for unit in ('B', 'KB', 'MB', 'GB'):
        if n < 1024 or unit == 'GB':
            return f'{n:.1f} {unit}' if unit != 'B' else f'{n} B'
        n /= 1024
    return f'{n:.1f} GB'


def list_rules() -> None:
    print('禁止的扩展名：')
    for e in sorted(BLOCKED_EXT):
        print(f'  {e}')
    print('\n受保护的目录（顶层）：')
    for d in BLOCKED_DIRS:
        print(f'  {d}/')
    print('\n明确允许：')
    for a in sorted(ALLOW):
        print(f'  {a}')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--staged', action='store_true',
                    help='只检查已 staged 的文件（默认行为，显式写出便于 hook 调用）')
    ap.add_argument('--all', action='store_true',
                    help='全量检查（已跟踪 + 未跟踪未被忽略），默认只查 staged')
    ap.add_argument('--max-mb', type=float, default=DEFAULT_MAX_MB,
                    help=f'单文件大小上限，默认 {DEFAULT_MAX_MB} MiB')
    ap.add_argument('--list-rules', action='store_true')
    ap.add_argument('--quiet', action='store_true', help='通过时不打印摘要')
    args = ap.parse_args(argv)

    if args.list_rules:
        list_rules()
        return 0

    root = repo_root()
    files = all_files(root) if args.all else staged_files(root)
    mode = '全量' if args.all else 'staged'
    max_bytes = int(args.max_mb * MiB)

    if not files:
        if not args.quiet:
            print(f'上传过滤（{mode}）：没有文件需要检查')
        return 0

    bad: list[tuple[str, list[str]]] = []
    total = 0
    for rel in files:
        p = root / rel
        if p.is_file():
            total += p.stat().st_size
        reasons = check_one(rel, root, max_bytes)
        if reasons:
            bad.append((rel, reasons))

    if bad:
        print(f'上传过滤失败（{mode}）：{len(bad)} 个文件不该进仓库\n')
        width = min(60, max(len(r) for r, _ in bad))
        for rel, reasons in bad:
            print(f'  ✗ {rel:<{width}}  {"; ".join(reasons)}')
        print()
        print('怎么处理：')
        print('  1) 取消暂存：      git restore --staged <file>')
        print('  2) 确认已被忽略：  git check-ignore -v <file>')
        print('  3) 确实要提交：    git commit --no-verify   （不推荐）')
        print('  4) 该放别处：      数据放 data/（已忽略），权重放 runs/ 或服务器')
        return 1

    if not args.quiet:
        print(f'上传过滤通过（{mode}）：{len(files)} 个文件，共 {human(total)}，'
              f'单文件上限 {args.max_mb:g} MiB')
    return 0


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    raise SystemExit(main())
