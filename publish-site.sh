#!/bin/sh
# Publish the site/ folder to GitHub Pages (the gh-pages branch).
# Run from this folder after committing your changes on main:
#   sh publish-site.sh
set -e
cd "$(dirname "$0")"
if [ -n "$(git status --porcelain)" ]; then
  echo "You have uncommitted changes. Commit them first (git add -A && git commit -m '...')."
  exit 1
fi
git push origin main
rev=$(git subtree split --prefix site main)
git push --force origin "$rev:refs/heads/gh-pages"
echo "Published. The site updates in about a minute:"
echo "  https://sabit-ekin.github.io/$(basename "$(git rev-parse --show-toplevel)" | tr 'A-Z' 'a-z')/"
