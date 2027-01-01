#!/usr/bin/env bash
set -euo pipefail
spec="${1:?usage: [MULTI=1] push.sh FAMILY[:model,...] [ACCOUNT_USER TOKEN_FILE]}"
family="${spec%%:*}"
only="$([[ $spec == *:* ]] && echo "\"${spec#*:}\"" | sed 's/,/", "/g' || true)"
user="${2:?kaggle user}"
token="${3:-$HOME/.kaggle/access_token}"
src="$(dirname "$0")"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
grep -q "^    \"$family\": (" "$src/eval.py" || { echo "unknown family: $family" >&2; exit 1; }
sed -e "s/^FAMILY = .*/FAMILY = \"$family\"/" -e "s/^ONLY = \[\]/ONLY = [$only]/" "$src/eval.py" > "$tmp/eval.py"
multi="${MULTI:+-langs}"
# LORA_FROM=user/kernel[,user/kernel]: attach training kernels; their lora_*.gguf run on the ternary model
lora="${LORA_FROM:+-lora}"
[[ -z $multi ]] || sed -i "s/^MULTI = False/MULTI = True/" "$tmp/eval.py"
# Kaggle slugs turn "_" into "-", so id and title must already use "-".
sed -e "s/FAMILY/${family//_/-}${multi:-${only:+-rerun}}/g" -e "s#<kaggle-user>/#$user/#" -e "s#\"kernel_sources\": \[\]#\"kernel_sources\": [$( [[ -n ${LORA_FROM:-} ]] && echo "\"${LORA_FROM//,/\", \"}\"")]#" \
    -e "s/-${family//_/-}\"/-${family//_/-}${lora}\"/g" "$src/kernel-metadata.json" > "$tmp/kernel-metadata.json"
KAGGLE_API_TOKEN="$(cat "$token")" kaggle kernels push -p "$tmp"
