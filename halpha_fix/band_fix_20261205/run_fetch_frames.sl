#!/bin/bash
#SBATCH --job-name=iphas_dl
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4g
#SBATCH -t 2-00:00:00
#SBATCH --output=logs/iphas_dl_%j.out

# Downloads the frames listed in iphas_urls.txt into raw_frames/ (4 at a time, resumable: just resubmit if it stops).
#   python fetch_iphas_frames.py --table <full frame table> --out iphas_urls.txt   (makes the list first)
#   sbatch run_fetch_frames.sl
mkdir -p logs raw_frames
URLS=${URLS:-iphas_urls.txt}
echo "$(wc -l < "$URLS") urls; $(ls raw_frames | wc -l) files already in raw_frames"
xargs -a "$URLS" -P 4 -n 1 wget -q -c --tries=5 --timeout=60 -P raw_frames
echo "done: $(ls raw_frames | wc -l) files, $(du -sh raw_frames | cut -f1)"
echo "missing:"; while read -r u; do [ -s "raw_frames/$(basename "$u")" ] || echo "$u"; done < "$URLS" | head -20
