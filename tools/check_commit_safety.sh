#!/bin/bash
# Check the STAGED content before a commit: nothing large, nothing private,
# nothing that must stay out of git. Exit 1 (commit refused) on any finding.
#
#   tools/check_commit_safety.sh            # what `git commit` would record
#   tools/install_git_hooks.sh              # run it automatically on every commit
#
# Checks
#   1. size: any staged file over MAX_MB (default 5 MB);
#   2. paths that are never committed: anything under
#      private_do_not_distribute/, the Volume-E files, training caches,
#      checkpoints' weights (*.ckpt), outputs under runs/, site.env, plus any
#      glob listed one per line in the UNTRACKED file
#      private_do_not_distribute/private_paths.txt (e.g. your local notes);
#   3. private text in the added lines: e-mail addresses, absolute site paths
#      (/projects/, /home/, /scratch/, /work/, /Users/), key- or token-like
#      assignments, private keys;
#   4. site-specific words (user names, accounts, partitions, host names) listed
#      one extended regex per line in the UNTRACKED file
#      private_do_not_distribute/private_patterns.txt, so the words themselves
#      never enter git.
# A reviewed false positive can be allowed with a line ending in the marker
# `commit-safety: ok` (keep such markers rare and explain them in the line).
set -u
MAX_MB="${MAX_MB:-5}"
root="$(git rev-parse --show-toplevel)" || exit 2
cd "$root"
fail=0
report() { echo "commit-safety: $*" >&2; fail=1; }

mapfile -t files < <(git diff --cached --name-only --diff-filter=ACMR)

# 1-2: size and forbidden paths
for f in "${files[@]}"; do
  case "$f" in
    private_do_not_distribute/*|\
    */volume_e_raw.json|volume_e_raw.json|*/lg_wyckoff_tables.pt|*_ori.pt|*.ckpt|runs/*|*/runs/*|site.env|SITE_LOCAL.md)
      report "path must not be committed: $f" ;;
  esac
  if [ -f "$f" ]; then
    size=$(git cat-file -s ":$f" 2>/dev/null || echo 0)
    [ "$size" -gt $((MAX_MB * 1024 * 1024)) ] && report "larger than ${MAX_MB} MB ($size bytes): $f"
  fi
done

# 2b: local forbidden paths (globs), kept out of git
ppat="private_do_not_distribute/private_paths.txt"
if [ -s "$ppat" ]; then
  while IFS= read -r g; do
    case "$g" in ''|'#'*) continue ;; esac
    for f in "${files[@]}"; do
      # shellcheck disable=SC2254
      case "$f" in $g) report "path must not be committed: $f" ;; esac
    done
  done < "$ppat"
fi

# 3-4: text of the added lines only (binary files are skipped by git diff)
generic='[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}'
generic+='|(^|[^A-Za-z0-9_.])/(projects|home|scratch|work|Users)/[A-Za-z0-9_.-]+'
# key/token assignments: a quoted value of 16+ characters, or an unquoted one
# containing a digit (so `token = replace_nan_token` is not a finding)
kv='(api[_-]?key|secret|passwd|password|token)[A-Za-z_]*[[:space:]]*[:=][[:space:]]*'
generic+="|${kv}[\"'][A-Za-z0-9_\\-]{16,}"
generic+="|${kv}[A-Za-z_\\-]*[0-9][A-Za-z0-9_\\-]{8,}"
generic+='|BEGIN [A-Z ]*PRIVATE KEY'
allow_email='git@github\.com'
# added lines with the diff's leading "+" removed (else "+@decorator" looks
# like an e-mail address)
added="$(git diff --cached -U0 --no-color -- "${files[@]}" 2>/dev/null \
         | grep -E '^\+[^+]' | sed 's/^+//' | grep -v 'commit-safety: ok')"
hits="$(printf '%s\n' "$added" | grep -E -i -n "$generic" | grep -v -E "$allow_email")"
[ -n "$hits" ] && report "private-looking text in added lines:
$hits"

pat="private_do_not_distribute/private_patterns.txt"
if [ -s "$pat" ]; then
  hits="$(printf '%s\n' "$added" | grep -E -i -n -f <(grep -v '^[[:space:]]*\(#\|$\)' "$pat"))"
  [ -n "$hits" ] && report "site-specific words from $pat in added lines:
$hits"
else
  echo "commit-safety: note: $pat missing, site-specific words not checked" >&2
fi

if [ "$fail" -ne 0 ]; then
  echo "commit-safety: REFUSED. Fix the lines above (or unstage the files)." >&2
  exit 1
fi
echo "commit-safety: ${#files[@]} staged files checked, nothing large or private."
