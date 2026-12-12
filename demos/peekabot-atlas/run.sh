#!/usr/bin/env bash
set -euo pipefail

PEEKABOT_SHA=f3fffe877aa86148a0c426c2322cc05d7e05aef0
ATLAS_SHA=051e587aaa36dfe42863b3924277936d04d201c7
UPSTREAM=https://github.com/XinningHe/CIS5810-Peekabot.git
DEST="${PEEKABOT_DEMO_DIR:-$HOME/peekabot-atlas-demo}"

fail() { printf '%s\n' "$*" >&2; exit 1; }
prepare() {
  if [[ ! -e "$DEST" ]]; then
    git clone --no-checkout --branch demo "$UPSTREAM" "$DEST"
    git -C "$DEST" checkout --detach "$PEEKABOT_SHA"
  else
    [[ -d "$DEST/.git" ]] || fail "Refusing to modify a non-checkout: $DEST"
    [[ "$(git -C "$DEST" remote get-url origin)" == "$UPSTREAM" ]] || fail "Unexpected origin: $DEST"
    [[ "$(git -C "$DEST" rev-parse HEAD)" == "$PEEKABOT_SHA" ]] || fail "Unexpected Peekabot revision. Use a new PEEKABOT_DEMO_DIR."
    [[ -z "$(git -C "$DEST" status --porcelain --untracked-files=no --ignore-submodules=dirty)" ]] || fail "Tracked changes detected. Use a clean checkout."
  fi
  [[ "$(git -C "$DEST" ls-tree HEAD vendor/robotics | awk '{print $3}')" == "$ATLAS_SHA" ]] || fail "Unexpected Atlas gitlink."
  if [[ -e "$DEST/vendor/robotics/.git" ]]; then
    [[ -z "$(git -C "$DEST/vendor/robotics" status --porcelain --untracked-files=no)" ]] || fail "Atlas contains tracked changes."
    [[ "$(git -C "$DEST/vendor/robotics" rev-parse HEAD)" == "$ATLAS_SHA" ]] || fail "Existing Atlas checkout differs from the frozen pair."
  fi
  git -C "$DEST" submodule update --init --recursive
  [[ "$(git -C "$DEST/vendor/robotics" rev-parse HEAD)" == "$ATLAS_SHA" ]] || fail "Atlas revision verification failed."
  printf 'Peekabot: %s\nAtlas:    %s\nCheckout: %s\n' "$PEEKABOT_SHA" "$ATLAS_SHA" "$DEST"
}
case "${1:-}" in
  prepare) prepare ;;
  setup|launch)
    action="$1"
    prepare
    cd "$DEST"
    exec bash scripts/workstation.sh "$action"
    ;;
  *) printf 'Usage: bash %s {prepare|setup|launch}\n' "$0" >&2; exit 2 ;;
esac
