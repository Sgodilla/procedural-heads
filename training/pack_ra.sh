#!/bin/bash
# train1 Round A (pack_v3.sh unchanged but for the names): plain tars of the export for the box, made on D: (pictures never leave D: on the laptop).
#   bash pack_ra.sh EXPORT_ROOT(ra1_final) OUT_DIR SET...   members are <set>/..., unpacked on the box under /root/train1/ra
# small.tar: every set's jsonl and system text, and the EVAL sets' pictures (explicit list; upload_guard.py checks every tar); img_K.tar: the train pictures by first hex digit.
set -euo pipefail
R=$1; O=$2; shift 2
mkdir -p $O; cd $R
: > $O/small.list
for s in "$@"; do
  for f in train.jsonl val.jsonl system_r3a_code.txt; do [ -e $s/$f ] && echo $s/$f >> $O/small.list; done     # an explicit list: nothing else of the export goes (no stats, no seen_face_gap.json)
  [ $s = train ] || find $s/images -maxdepth 1 -type f -name '*.jpg' >> $O/small.list
done
nice -n 15 tar -cf $O/small.tar -T $O/small.list
k=0
for g in '[0-3]' '[4-7]' '[89ab]' '[c-f]'; do
  find train/images -maxdepth 1 -type f -name "$g*.jpg" > $O/img_$k.list
  nice -n 15 tar -cf $O/img_$k.tar -T $O/img_$k.list
  k=$((k + 1))
done
python3 -I $(dirname $0)/upload_guard.py $O/small.tar $O/img_?.tar
for t in $O/small.tar $O/img_?.tar; do echo "$(basename $t) $(tar -tf $t | wc -l) members $(du -m $t | cut -f1) MB"; done
echo "train pictures on disk: $(ls train/images | wc -l); in tars: $(cat $O/img_?.list | wc -l)"
