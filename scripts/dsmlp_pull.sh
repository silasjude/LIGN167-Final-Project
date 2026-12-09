#!/usr/bin/env bash
# Update the code on DSMLP without losing results produced here:  bash scripts/dsmlp_pull.sh
#
# results/ is produced on DSMLP and committed from a laptop, so DSMLP's copy is usually newer
# than the committed one, and a plain `git pull` refuses to run. This sets DSMLP's results
# aside, pulls, then puts them back on top (DSMLP's version wins). The set-aside copy is kept.
set -euo pipefail
cd "$(dirname "$0")/.."
backup="$HOME/results-backup-$(date +%Y%m%d-%H%M%S)"
mv results "$backup"
git reset -q -- results                       # unstage any results someone `git add`-ed here
git checkout -- results 2>/dev/null || true   # restore the committed results so the pull is clean
git pull --ff-only
mkdir -p results
cp -a "$backup"/. results/
echo "pulled $(git log -1 --format='%h %s'); DSMLP results kept (copy in $backup)"
