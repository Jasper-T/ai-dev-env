#!/usr/bin/env python3
"""从本地 devel 镜像或 docker save 归档离线提取 runtime。"""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from contextlib import contextmanager
from uuid import uuid4

RUNTIME_END = ["WORKDIR /workspace", 'CMD ["bash"]']
DEVEL_END = ["ENV UV_NO_SYNC=1", *RUNTIME_END]


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def platform_flags(action, api, minimum):
    if api >= minimum and "--platform" in docker("image", action, "--help"):
        return ["--platform", "linux/amd64"]
    return []


@contextmanager
def archive(path, save):
    if path:
        with tarfile.open(path, "r:*") as source:
            yield source
        return

    with subprocess.Popen(save, stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|*", bufsize=1024**2) as source:
            yield source
        # tarfile stops at the end marker. Drain trailing padding before waiting.
        while proc.stdout.read(1024**2):
            pass
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, save)


def metadata(source):
    # OCI blobs can precede manifest.json. Keep only small JSON candidates.
    configs = {}
    manifest = None
    files = set()
    for member in source:
        if not member.isfile():
            continue
        files.add(member.name)
        if member.size > 16 * 1024**2:
            continue
        if member.name == "manifest.json":
            manifest = json.load(source.extractfile(member))
        elif member.name.startswith("blobs/sha256/") or member.name.endswith(".json"):
            data = source.extractfile(member).read()
            if not data.lstrip().startswith(b"{"):
                continue
            try:
                obj = json.loads(data)
            except (ValueError, UnicodeError):
                continue
            ids = obj.get("rootfs", {}).get("diff_ids")
            if ids and (obj.get("os"), obj.get("architecture")) == ("linux", "amd64"):
                configs[member.name] = obj
    matches = [m for m in manifest or [] if m["Config"] in configs]
    if len(matches) != 1:
        raise ValueError("无法唯一匹配源镜像配置，需要包含 manifest.json 的 docker save 格式")
    entry = matches[0]
    return configs[entry["Config"]], entry["Layers"], files


def detect_cuda(config, expected):
    env = dict(v.split("=", 1) for v in config["config"]["Env"] if "=" in v)
    version = env.get("CUDA_VERSION", "")
    major, dot, _ = version.partition(".")
    if not dot or major not in ("11", "12"):
        raise ValueError(f"不支持的 CUDA_VERSION={version}")
    if expected and major != expected:
        raise ValueError(f"期望 CUDA {expected}，实际为 {version}")
    return major, version


def runtime(config, layers):
    history = config["history"]
    ids = config["rootfs"]["diff_ids"]
    if len(ids) != len(layers) or len(ids) != sum(not h.get("empty_layer") for h in history):
        raise ValueError("镜像层与历史不匹配，无法提取已扁平化或缺少历史的镜像")

    commands = [h.get("created_by", "").split(" # buildkit", 1)[0].strip()
                for h in history]
    boundary = RUNTIME_END + ["WORKDIR /opt/ai-dev-env"]
    cuts = [i + 2 for i in range(len(commands) - 3)
            if commands[i:i+3] == boundary and "build-essential" in commands[i+3]]
    if len(cuts) != 1:
        raise ValueError("找不到唯一的 runtime → devel 阶段边界")
    cut = cuts[0]
    count = sum(not h.get("empty_layer") for h in history[:cut])
    if not 0 < count < len(ids):
        raise ValueError("无效的 runtime 层数")

    settings = config["config"]
    env = settings["Env"]
    if settings["WorkingDir"] != "/workspace" or settings["Cmd"] != ["bash"]:
        raise ValueError("源镜像的工作目录或启动命令与项目不符")
    # Both Dockerfiles restore WORKDIR and CMD. Only UV_NO_SYNC is new.
    if (commands[-3:] != DEVEL_END
            or "UV_NO_SYNC=1" not in env
            or any(v.startswith("ENV UV_NO_SYNC=") for v in commands[:cut])):
        raise ValueError("无法确认 devel 环境变量")
    for cmd in commands[cut:-3]:
        if not cmd.startswith(("WORKDIR ", "RUN ", "COPY ", "/bin/sh -c ")):
            raise ValueError("不支持的 devel 配置变更: " + cmd[:80])
    settings["Env"] = [v for v in env if not v.startswith("UV_NO_SYNC=")]
    config["history"] = history[:cut]
    config["rootfs"]["diff_ids"] = ids[:count]
    config.pop("moby.buildkit.cache.v0", None)
    config.pop("moby.buildkit.buildinfo.v1", None)
    config.pop("created", None)
    if history[cut-1].get("created"):
        config["created"] = history[cut-1]["created"]
    return layers[:count]


def add_bytes(archive, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


def write_image(source, output, config, layers, target):
    data = json.dumps(config, separators=(",", ":")).encode()
    name = hashlib.sha256(data).hexdigest() + ".json"
    manifest = [{"Config": name, "RepoTags": [target], "Layers": layers}]
    pending = set(layers)
    with tarfile.open(fileobj=output, mode="w|", bufsize=1024**2) as dest:
        add_bytes(dest, name, data)
        for member in source:
            if member.name in pending:
                if not member.isfile() or ".." in member.name.split("/") or member.name.startswith("/"):
                    raise ValueError("无效的镜像层路径")
                dest.addfile(member, source.extractfile(member))
                pending.remove(member.name)
        if pending:
            raise ValueError("导出缺少 runtime 层")
        add_bytes(dest, "manifest.json", json.dumps(manifest).encode())


def verify(result, config):
    if result["RootFS"]["Layers"] != config["rootfs"]["diff_ids"] or any(
            result["Config"].get(k) != config["config"].get(k)
            for k in ("Env", "WorkingDir", "Cmd", "Entrypoint")):
        raise ValueError("导入后镜像层或配置校验失败")


def check_target_available(target):
    if docker("image", "ls", "-q", target):
        raise ValueError(f"目标 {target} 已存在，请用 --target 指定其他标签")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例
  %(prog)s --cuda 11
  %(prog)s my-env:devel -t my-env:runtime
  %(prog)s --tar /data/devel.tar --dry-run
  %(prog)s --tar /data/devel.tar

环境变量 IMAGE、CUDA、TARGET 提供默认值，DRY_RUN=1 等效于 --dry-run。""",
    )
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("image", nargs="?", help="本地 devel 镜像，默认 ai-env:cu12-devel")
    inputs.add_argument("--tar", metavar="FILE", help="直接读取 docker save 单镜像归档，忽略 IMAGE")
    parser.add_argument("--cuda", choices=("11", "12"), help="校验 CUDA 主版本，也用于选择默认源镜像")
    parser.add_argument("-t", "--target", help="目标 repo:tag，默认 ai-env:cu11-runtime 或 ai-env:cu12-runtime")
    parser.add_argument("--dry-run", action="store_true", help="仅检查分层和版本，不导入镜像")
    args = parser.parse_args()
    cuda = args.cuda or os.getenv("CUDA")
    if cuda and cuda not in ("11", "12"):
        parser.error("CUDA 必须为 11 或 12")
    dry_run = args.dry_run or os.getenv("DRY_RUN") == "1"
    api = 0
    if not args.tar or not dry_run:
        version = docker("version", "--format", "{{.Server.APIVersion}}")
        if version.startswith("1."):
            api = int(version[2:])
    save = None
    if not args.tar:
        image = args.image or os.getenv("IMAGE") or f"ai-env:cu{cuda or '12'}-devel"
        save = ["docker", "image", "save", *platform_flags("save", api, 48), "--", image]
    with archive(args.tar, save) as source:
        config, layers, files = metadata(source)
    major, version = detect_cuda(config, cuda)
    selected = runtime(config, layers)
    missing = set(selected) - files
    if missing:
        raise ValueError("归档缺少 runtime 层文件: " + ", ".join(sorted(missing)))
    target = args.target or os.getenv("TARGET") or f"ai-env:cu{major}-runtime"
    repo, sep, tag = target.rsplit("/", 1)[-1].partition(":")
    if target.startswith("-") or "@" in target or not (repo and sep and tag) or ":" in tag:
        parser.error(f"无效的目标标签 {target}")
    print(f"CUDA {version}，保留前 {len(selected)}/{len(layers)} 层，目标 {target}", flush=True)
    if dry_run:
        return
    check_target_available(target)
    temporary = f"ai-env-extract:{uuid4().hex}"
    try:
        with subprocess.Popen(["docker", "image", "load"], stdin=subprocess.PIPE) as load:
            with archive(args.tar, save) as source:
                write_image(source, load.stdin, config, selected, temporary)
        if load.returncode:
            raise subprocess.CalledProcessError(load.returncode, load.args)
        flags = platform_flags("inspect", api, 49)
        verify(json.loads(docker("image", "inspect", *flags, temporary))[0], config)
        check_target_available(target)
        docker("image", "tag", temporary, target)
    finally:
        try:
            if docker("image", "ls", "-q", temporary):
                docker("image", "rm", "--no-prune", temporary)
        except (OSError, subprocess.CalledProcessError) as error:
            print(f"警告: 请检查临时标签 {temporary}，自动清理失败: {error}", file=sys.stderr)
    print(f"已验证 {target}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError, tarfile.TarError, ValueError, KeyError, IndexError, TypeError) as error:
        sys.exit("提取失败: " + str(error))
