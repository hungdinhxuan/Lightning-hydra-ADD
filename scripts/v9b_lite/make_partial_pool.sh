#!/bin/bash
# partial-spoof rows (and PartialSpoof's own bona fide) of a v8 training index -> pool for extra_pools. usage: <v8_train.tsv> <out.tsv>
awk -F'\t' 'NR==1 || $3 ~ /^(partialspoof|partialedit|had|vocsplice|llamaps)$/' "$1" > "$2"
