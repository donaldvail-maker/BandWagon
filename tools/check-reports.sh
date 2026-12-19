#!/bin/bash
# "Check reports": list problem reports that nobody has handled yet, and fetch them so they can be read.
#   tools/check-reports.sh            list new reports (newest last) and download them to the inbox
#   tools/check-reports.sh done NAME  mark a report as handled (so it is not listed again)
# Reports (and feature requests) are copied, trimmed and scrubbed, into the reports/ and requests/ folders of the private
# BandWagon repo by the owner's test Pi, so this script just pulls the repo (no Drive needed). Set $BANDWAGON_REPORTS_REMOTE
# to an rclone folder (old mode, only bandwagon-report-* files) or to "local" to read only ~/bandwagon-reports/inbox.
# State lives outside the repo: ~/bandwagon-reports/ (inbox/ and .processed).
for v in DIR REMOTE; do o=SDRTERM_REPORTS_$v; n=BANDWAGON_REPORTS_$v; [ -n "${!o+x}" ] && [ -z "${!n+x}" ] && export "$n=${!o}"; done   # old names
BASE=${BANDWAGON_REPORTS_DIR:-$HOME/bandwagon-reports}
[ -d "$HOME/sdrterm-reports" ] && [ ! -e "$BASE" ] && mv "$HOME/sdrterm-reports" "$BASE"       # keep the handled-list
BANDWAGON_REPORTS_REMOTE=${BANDWAGON_REPORTS_REMOTE-git}
here=$(cd "$(dirname "$0")" && pwd)
[ "$BANDWAGON_REPORTS_REMOTE" = local ] && BANDWAGON_REPORTS_REMOTE=
INBOX=$BASE/inbox
DONE=$BASE/.processed
mkdir -p "$INBOX"; touch "$DONE"
if [ "$1" = done ] && [ -n "$2" ]; then echo "$2" >> "$DONE"; echo "marked $2 as handled"; exit 0; fi
if [ "$BANDWAGON_REPORTS_REMOTE" = git ]; then
  REPO=$(python3 "$here/sync.py" repo | tail -1) || { echo "could not update the repo clone"; exit 1; }
  (cd "$REPO" && ls -1 reports/*.txt requests/*.txt 2>/dev/null | sed 's#.*/##' | sort -t- -k4) > "$BASE/.listing"
  for d in reports requests; do cp -n "$REPO"/$d/*.txt "$INBOX"/ 2>/dev/null; done
  BANDWAGON_REPORTS_REMOTE=
elif [ -n "$BANDWAGON_REPORTS_REMOTE" ]; then
  # always sort by date and re-list right before saying "nothing new": a report may have just arrived
  timeout 90 rclone lsl "$BANDWAGON_REPORTS_REMOTE" | sort -k2,3 | awk '{print $NF}' | grep -E '^(bandwagon|sdrterm)-report-.*\.(txt|jpg|png)$' > "$BASE/.listing" || { echo "could not list $BANDWAGON_REPORTS_REMOTE"; exit 1; }
else
  (cd "$INBOX" && ls -1tr) > "$BASE/.listing"
fi
new=0
while read -r f; do
  case "$f" in *.jpg|*.png) continue;; esac
  grep -qxF "$f" "$DONE" && continue
  new=$((new+1))
  if [ -n "$BANDWAGON_REPORTS_REMOTE" ]; then
    timeout 90 rclone copy "$BANDWAGON_REPORTS_REMOTE/$f" "$INBOX" 2>/dev/null
    s="${f%.txt}"; timeout 90 rclone copy "$BANDWAGON_REPORTS_REMOTE/$s.jpg" "$INBOX" 2>/dev/null   # a screenshot sent with it, if any
  fi
  echo "NEW: $f"
  sed -n '/^Time:/p;/^App:/p;/^App version:/p;/^Model:/p;/^Note:/p' "$INBOX/$f" | head -8
  echo "     (full file: $INBOX/$f)"
done < "$BASE/.listing"
[ $new -eq 0 ] && echo "No new reports."
exit 0
