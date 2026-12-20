#!/usr/bin/env bash
# Publish this folder to GitHub as a new repo, from Termux (or any Linux/macOS shell).
#
#   bash scripts/publish.sh [repo-name]          # public repo, default name: Vu4ka
#   VISIBILITY=private bash scripts/publish.sh   # private repo instead
set -euo pipefail

REPO_NAME="${1:-Vu4ka}"
VISIBILITY="${VISIBILITY:-public}"
DESC="Vu4ka: a modern graphics language (Vulkan-style) for 2D (.vka2) and 3D (.vkal) games. Compiles to GLSL, SPIR-V, JSON and C headers."
TOPICS="vulkan opengl shader-language graphics programming-language compiler glsl spir-v gamedev termux"

cd "$(dirname "$0")/.."

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

# 1. tools -------------------------------------------------------------------
say "Checking tools (git, gh, python)"
need=""
for c in git gh python3; do
  command -v "$c" >/dev/null 2>&1 || need="$need $c"
done
if [ -n "$need" ]; then
  if command -v pkg >/dev/null 2>&1; then
    # Termux: package names are git, gh, python
    pkg install -y git gh python
  else
    echo "Missing:$need. Install them and run this script again." >&2
    exit 1
  fi
fi

# 2. tests ---------------------------------------------------------------------
say "Running tests"
python3 -m unittest discover -s tests

# 3. GitHub login -------------------------------------------------------------
if ! gh auth status >/dev/null 2>&1; then
  say "Logging in to GitHub (choose: GitHub.com -> HTTPS -> Login with a web browser)"
  gh auth login
fi
gh auth setup-git >/dev/null 2>&1 || true

login="$(gh api user --jq .login)"
uid="$(gh api user --jq .id)"

# 4. git identity + first commit ---------------------------------------------
[ -d .git ] || git init -b main >/dev/null
if [ -z "$(git config user.name || true)" ]; then
  git config user.name "$login"
fi
if [ -z "$(git config user.email || true)" ]; then
  git config user.email "${uid}+${login}@users.noreply.github.com"
fi
git add -A
if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
  say "Creating first commit"
  git commit -q -m "Vu4ka 0.1.0: compiler, 2D/3D profiles, examples, docs"
elif ! git diff --cached --quiet; then
  git commit -q -m "Update Vu4ka"
fi
git branch -M main

# 5. create / push repo -----------------------------------------------------
if gh repo view "$login/$REPO_NAME" >/dev/null 2>&1; then
  say "Repo $login/$REPO_NAME already exists, pushing to it"
  git remote get-url origin >/dev/null 2>&1 || git remote add origin "https://github.com/$login/$REPO_NAME.git"
  git push -u origin main
else
  say "Creating $VISIBILITY repo $login/$REPO_NAME"
  gh repo create "$REPO_NAME" "--$VISIBILITY" --source=. --remote=origin --push --description "$DESC"
fi

for t in $TOPICS; do
  gh repo edit "$login/$REPO_NAME" --add-topic "$t" >/dev/null 2>&1 || true
done

say "Done: https://github.com/$login/$REPO_NAME"
echo "Tip: set assets/social-preview.png as the social image in the repo's Settings -> General."
