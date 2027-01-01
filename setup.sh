#!/bin/sh
# Installs MyMind on macOS or Linux, then sets it up.
#
#   sh setup.sh           the server and push-to-talk (setup then asks how this computer will be used)
#   sh setup.sh client    push-to-talk only, for a MyMind server on another computer
#
# It installs uv (https://docs.astral.sh/uv/) if need be, which brings its own Python; then MyMind from this folder
# (or from MYMIND_FROM: another folder, or a git URL), with the speech package that suits this computer; then runs
# `mymind setup`. Run it again at any time: it installs this copy over the last one and keeps your settings.
# MYMIND_EXTRAS adds packages it wouldn't choose: MYMIND_EXTRAS=stt-parakeet sh setup.sh
set -eu

case "${1:-}" in
  "") use=server ;;
  client) use=client ;;
  *) echo "usage: sh setup.sh [client]" >&2; exit 2 ;;
esac

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv, which installs MyMind and its Python…"
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  else
    wget -qO- https://astral.sh/uv/install.sh | sh
  fi
  PATH="${XDG_BIN_HOME:-$HOME/.local/bin}:$HOME/.cargo/bin:$PATH"
  export PATH
fi

if [ "$use" = client ]; then
  extras=client
elif [ "$(uname -s)" = Darwin ]; then
  if [ "$(uname -m)" = arm64 ]; then
    extras=server,client,stt-mlx  # Apple Silicon: speech on the GPU; voices from macOS's `say`
  else
    extras=server,client,stt-whispercpp
  fi
else
  extras=server,client,stt-faster,tts-piper
fi

if [ -n "${MYMIND_EXTRAS:-}" ]; then
  extras=$extras,$MYMIND_EXTRAS
fi

from=${MYMIND_FROM:-$(cd "$(dirname "$0")" && pwd)}
case "$from" in
  git+*) source=$from ;;
  *://*) source=git+$from ;;
  *) source=file://$(cd "$from" && pwd | sed 's/ /%20/g') ;;
esac

echo "Installing MyMind ($extras)…"
uv tool install --force --reinstall-package mymind --python 3.13 "mymind[$extras] @ $source"
uv tool update-shell >/dev/null 2>&1 || true  # `mymind` and `mymind-client` in new terminals

[ -t 0 ] || exec </dev/tty  # (run through a pipe: setup's questions are for you)
exec "$(uv tool dir --bin)/mymind" setup
