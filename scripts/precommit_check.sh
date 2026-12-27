#!/bin/sh
# Block staged files that are too large or look like local-only/secret files.
MAX=$((5*1024*1024))
bad=0
for f in $(git diff --cached --name-only --diff-filter=AM); do
  [ -f "$f" ] || continue
  size=$(wc -c < "$f")
  if [ "$size" -gt "$MAX" ]; then echo "BLOCKED (>5MB): $f"; bad=1; fi
  case "$f" in
    *.mp4|*.mov|*.mkv|*.avi|*.heic|*.HEIC|*.dng|*.cr2|*.cr3|*.nef|*.arw|.env|*.pem|*.key|reference-google/*|building-drawings/*|old-q-map/*|local/*|street-photos-raw/*)
      echo "BLOCKED (local-only pattern): $f"; bad=1;;
  esac
done
# Private strings and locations (values are read from local/, see scripts/pilot/check_privacy.py).
root=$(git rev-parse --show-toplevel)
py="$root/.venv/bin/python"
[ -x "$py" ] || py=python3
"$py" "$root/scripts/pilot/check_privacy.py" --staged || bad=1
exit $bad
