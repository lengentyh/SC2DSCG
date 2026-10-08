#!/bin/bash
# Install the local pre-commit hook that runs tools/check_commit_safety.sh.
# Hooks live in .git/hooks and are not versioned, so run this once per clone.
set -eu
root="$(git rev-parse --show-toplevel)"
hook="$root/.git/hooks/pre-commit"
cat > "$hook" <<'EOF'
#!/bin/bash
exec "$(git rev-parse --show-toplevel)/tools/check_commit_safety.sh"
EOF
chmod +x "$hook"
echo "installed $hook"
