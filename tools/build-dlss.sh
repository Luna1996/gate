#!/usr/bin/env sh
# DLSS 构建包装：依赖自检 → vcvars 自动发现 → MSVC target 构建 → 运行 DLL 落位。
# NGX 链接库只有 MSVC 格式，因此 DLSS 构建固定走 msvc target；--gnu 走本机默认 toolchain。
# 用法：sh tools/build-dlss.sh [build-fast|balance|run-fast] [--gnu] [--run]

set -eu

self_dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$self_dir/.." && pwd)
cd "$root"

profile=build-fast
gnu=0
run=0
for arg in "$@"; do
  case "$arg" in
    build-fast | balance | run-fast) profile="$arg" ;;
    --gnu) gnu=1 ;;
    --run | -r) run=1 ;;
    -h | --help)
      echo "用法：sh tools/build-dlss.sh [build-fast|balance|run-fast] [--gnu] [--run]"
      exit 0
      ;;
    *)
      echo "未知参数：$arg" >&2
      exit 2
      ;;
  esac
done

if [ "$gnu" = 1 ]; then
  cargo build --profile "$profile" -p gate-app
  bin="target/$profile/gate-app.exe"
else
  sh "$self_dir/fetch-dlss-deps.sh"

  target_dir=x86_64-pc-windows-msvc
  vcvars=""
  for f in "/c/Program Files/Microsoft Visual Studio"/*/*/VC/Auxiliary/Build/vcvars64.bat \
    "/c/Program Files (x86)/Microsoft Visual Studio"/*/*/VC/Auxiliary/Build/vcvars64.bat; do
    [ -f "$f" ] || continue
    if [ -z "$vcvars" ] || [ "$f" \> "$vcvars" ]; then vcvars="$f"; fi
  done
  if [ -z "$vcvars" ]; then
    echo "找不到 vcvars64.bat：需安装 VS BuildTools（含 C++ 工具集与 Windows SDK）" >&2
    exit 1
  fi

  vc=$(dirname "$(dirname "$(dirname "$vcvars")")")
  toolset=""
  for d in "$vc"/Tools/MSVC/*; do
    [ -d "$d" ] || continue
    name=${d##*/}
    if [ -z "$toolset" ] || [ "$name" \> "$toolset" ]; then toolset="$name"; fi
  done
  if [ -z "$toolset" ]; then
    echo "MSVC 工具集缺失：$vc/Tools/MSVC" >&2
    exit 1
  fi
  echo "MSVC 工具集：$toolset（$vcvars）"

  # vcvars 只影响子进程环境；cmd 里的引号必须由 .bat 承载，
  # sh 侧带内嵌引号的参数会被转义成字面反斜杠。
  bat="target/build-msvc.bat"
  mkdir -p target
  {
    printf '@echo off\r\n'
    printf 'call "%s" -vcvars_ver=%s >nul || exit /b 1\r\n' "$(cygpath -w "$vcvars")" "$toolset"
    printf 'cargo build --profile %s -p gate-app --features dlss --target %s\r\n' "$profile" "$target_dir"
  } >"$bat"
  cmd //c 'target\build-msvc.bat'
  rm -f "$bat"

  # NGX 运行时 DLL 与 exe 同目录（缺失时 NGX 探测失败、自动回退普通 blit）
  cp -f deps/DLSS/lib/Windows_x86_64/rel/nvngx_dlss.dll "target/$target_dir/$profile/"
cp -f deps/DLSS/lib/Windows_x86_64/rel/nvngx_dlssd.dll "target/$target_dir/$profile/"
  bin="target/$target_dir/$profile/gate-app.exe"
fi

echo "OK: $root/$bin"
if [ "$run" = 1 ]; then exec "$bin"; fi


