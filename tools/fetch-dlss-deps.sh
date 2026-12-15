#!/usr/bin/env sh
# DLSS 构建依赖自动获取（幂等）：deps/ 为 gitignored 缓存，
# 首次构建自动下载，之后全走缓存不联网。来源均为官方公开渠道：
#   - DLSS SDK v310.9.1（dlss_wgpu 6.0.1 的版本锁定要求）
#   - LLVM 23.1.6 官方便携包（仅取 bindgen 需要的 libclang）
# 用法：sh tools/fetch-dlss-deps.sh [-f|--force]

set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
dlss="$root/deps/DLSS"
llvm="$root/deps/LLVM"
vkh="$root/deps/Vulkan-Headers"
tmp_root="${TEMP:-/tmp}"

force=0
for arg in "$@"; do
  case "$arg" in
    -f | --force | -Force) force=1 ;;
    *)
      echo "未知参数：$arg" >&2
      exit 2
      ;;
  esac
done

win() { cygpath -w "$1"; }

max_entry() {
  best=""
  for entry in "$1"/*; do
    [ -d "$entry" ] || continue
    name=${entry##*/}
    if [ -z "$best" ] || [ "$name" \> "$best" ]; then best="$name"; fi
  done
  printf '%s' "$best"
}

dlss_tag=v310.9.1
dlss_base="https://raw.githubusercontent.com/NVIDIA/DLSS/$dlss_tag"

# 构建必需：NGX 头文件（bindgen）+ 导入库（链接）+ 运行时 DLL；
# LICENSE 为分发合规要求保留。doc/ 编程指南 6 MB 非构建依赖，不进必需清单。
dlss_files='LICENSE.txt
include/nvsdk_ngx.h
include/nvsdk_ngx_defs.h
include/nvsdk_ngx_defs_dlssd.h
include/nvsdk_ngx_defs_dlssg.h
include/nvsdk_ngx_defs_vk.h
include/nvsdk_ngx_helpers.h
include/nvsdk_ngx_helpers_cuda.h
include/nvsdk_ngx_helpers_d3d.h
include/nvsdk_ngx_helpers_dlssd.h
include/nvsdk_ngx_helpers_dlssd_cuda.h
include/nvsdk_ngx_helpers_dlssd_d3d.h
include/nvsdk_ngx_helpers_dlssd_vk.h
include/nvsdk_ngx_helpers_dlssg.h
include/nvsdk_ngx_helpers_dlssg_d3d.h
include/nvsdk_ngx_helpers_dlssg_vk.h
include/nvsdk_ngx_helpers_vk.h
include/nvsdk_ngx_loader.h
include/nvsdk_ngx_params.h
include/nvsdk_ngx_params_dlssd.h
include/nvsdk_ngx_params_dlssg.h
include/nvsdk_ngx_standalone_common.h
include/nvsdk_ngx_standalone_cuda.h
include/nvsdk_ngx_vk.h
lib/Windows_x86_64/x64/nvsdk_ngx_d.lib
lib/Windows_x86_64/x64/nvsdk_ngx_s.lib
lib/Windows_x86_64/rel/nvngx_dlss.dll
lib/Windows_x86_64/rel/nvngx_dlssd.dll'

fetched=0
for f in $dlss_files; do
  dst="$dlss/$f"
  if [ "$force" = 0 ] && [ -f "$dst" ]; then continue; fi
  mkdir -p "$(dirname "$dst")"
  # 二进制（lib/）用 1 KB 下限防 HTML 错误页；头文件与文档本身可以很小
  case "$f" in lib/*) min=1024 ;; *) min=64 ;; esac
  ok=0
  attempt=1
  while [ "$attempt" -le 2 ]; do
    if [ "$attempt" = 1 ]; then
      # --speed-limit/--speed-time：连接停滞（<1 KB/s 持续 30 s）即中断，防 raw CDN 挂死
      curl -sL --retry 3 --speed-limit 1024 --speed-time 30 -o "$(win "$dst")" "$dlss_base/$f" || true
    else
      # raw CDN 对大文件（DLL）常断流：走 contents API 的 raw media type
      curl -sL --retry 3 --speed-limit 1024 --speed-time 30 \
        -H 'Accept: application/vnd.github.raw' -o "$(win "$dst")" \
        "https://api.github.com/repos/NVIDIA/DLSS/contents/$f?ref=$dlss_tag" || true
    fi
    if [ -f "$dst" ] && [ "$(wc -c <"$dst")" -ge "$min" ]; then
      ok=1
      break
    fi
    attempt=$((attempt + 1))
  done
  if [ "$ok" = 0 ]; then
    rm -f "$dst"
    echo "DLSS 依赖下载失败：$f" >&2
    exit 1
  fi
  fetched=$((fetched + 1))
done
echo "DLSS SDK $dlss_tag → deps/DLSS（新增 $fetched 项）"

# ---- libclang（bindgen 解析 NGX 头文件用）
# 优先复用系统 LLVM（bindgen 兼容 libclang 9+，NGX 头文件为纯 C 声明）；
# 无系统安装才下载 263 MB 便携包。libclang 按自身相对路径找资源目录 ⇒ 布局与便携包一致。
libclang="$llvm/bin/libclang.dll"
clang_ver=23
if [ "$force" = 0 ] && [ -f "$libclang" ]; then
  echo "libclang → 已存在，跳过"
else
  if [ -n "${PROGRAMFILES:-}" ]; then
    sys_llvm="$(cygpath -u "$PROGRAMFILES")/LLVM"
  else
    sys_llvm="/c/Program Files/LLVM"
  fi
  if [ -f "$sys_llvm/bin/libclang.dll" ]; then
    sys_ver=$(max_entry "$sys_llvm/lib/clang")
    mkdir -p "$llvm/bin" "$llvm/lib/clang"
    cp -f "$sys_llvm/bin/libclang.dll" "$llvm/bin/"
    cp -R "$sys_llvm/lib/clang/$sys_ver" "$llvm/lib/clang/"
    echo "libclang → 复用系统 LLVM $sys_ver"
  else
    tar_url="https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.6/clang+llvm-23.1.6-x86_64-pc-windows-msvc.tar.zst"
    tmp="$tmp_root/clang+llvm-23.1.6-win64.tar.zst"
    if [ ! -f "$tmp" ]; then
      echo "下载 LLVM 便携包（263 MB，仅一次）…"
      curl -sL --retry 3 --speed-limit 4096 --speed-time 60 -o "$(win "$tmp")" "$tar_url" || true
    fi
    mkdir -p "$llvm/bin" "$llvm/lib/clang"
    # 只解出 bindgen 需要的两个成员；bsdtar 按模式匹配
    tar --zstd -xf "$(win "$tmp")" -C "$(win "$llvm")" bin/libclang.dll "lib/clang/$clang_ver/include/*" >/dev/null 2>&1 || true
    if [ ! -f "$libclang" ]; then
      echo "libclang 解压失败（tar 不支持 zst？可手动安装 LLVM 后重跑）" >&2
      exit 1
    fi
    rm -f "$tmp"
    echo "libclang 23.1.6 → deps/LLVM"
  fi
fi

# ---- Vulkan 头文件（dlss_wgpu 构建脚本要求 VULKAN_SDK 指向含 Include/ 的目录）
# Vulkan-Headers 为 Apache-2.0，可自由分发；vendored 后新机器无需安装 Vulkan SDK。
vkh_mark="$vkh/Include/vulkan/vulkan_core.h"
if [ "$force" = 0 ] && [ -f "$vkh_mark" ]; then
  echo "Vulkan-Headers → 已存在，跳过"
else
  ver=v1.4.321
  zip="$tmp_root/Vulkan-Headers-$ver.zip"
  curl -sL --retry 3 -o "$(win "$zip")" "https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/$ver.zip" || true
  ex="$tmp_root/Vulkan-Headers-${ver#v}"
  rm -rf "$ex"
  mkdir -p "$ex"
  tar -xf "$(win "$zip")" -C "$(win "$ex")" >/dev/null 2>&1 || true
  src="$ex/Vulkan-Headers-${ver#v}/include/vulkan"
  if [ ! -d "$src" ]; then
    echo "Vulkan-Headers 获取失败" >&2
    exit 1
  fi
  mkdir -p "$vkh/Include"
  cp -R "$src" "$vkh/Include/vulkan"
  if [ -f "$ex/LICENSE.txt" ]; then cp -f "$ex/LICENSE.txt" "$vkh/"; fi
  rm -rf "$zip" "$ex"
  if [ ! -f "$vkh_mark" ]; then
    echo "Vulkan-Headers 获取失败" >&2
    exit 1
  fi
  echo "Vulkan-Headers $ver → deps/Vulkan-Headers"
fi
echo "依赖就绪。"
