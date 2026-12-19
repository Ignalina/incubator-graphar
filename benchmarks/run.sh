#!/usr/bin/env bash
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

# Runs the benchmark of every language in its container, see README.md.
# Every setting can be given as --name value.
set -euo pipefail
cd "$(dirname "$0")"

CONTAINER=${CONTAINER:-docker}      # the program that runs containers
store=disk                          # disk, local-s3, local-hdfs or all
languages="cpp java spark rust"
operations="write_vertices write_edges read_edges csr neighbors count"
sf=0.01                             # scale factor, 1 = 1000000 vertices
warmup=3                            # seconds, not in the numbers
seconds=10                          # seconds that are measured
repeats=3
readers=1                           # threads that run the operation at once
memory=4096                         # MiB for the container of a language
half=$(($(nproc) / 2))
cpus=0-$((half > 1 ? half - 1 : 0))               # cores of a language
store_cpus=$half-$(($(nproc) - 1))  # cores of the store, never shared
build=yes                           # build the images first
results=results

while [ $# -gt 0 ]; do
  name=${1#--}
  name=${name//-/_}
  case $name in
    store | languages | operations | sf | warmup | seconds | repeats | readers | \
      memory | cpus | store_cpus | build | results) ;;
    *) echo "unknown setting $1" >&2; exit 2 ;;
  esac
  printf -v "$name" '%s' "${2:?a value for $1}"
  shift 2
done
[ "$store" = all ] && store="disk local-s3 local-hdfs"
vertices=$(awk "BEGIN { printf \"%d\", $sf * 1000000 }")

if [ "$build" = yes ]; then
  for language in $languages cpp; do
    $CONTAINER build -f "$language/Dockerfile" -t "graphar-bench-$language" ..
  done
fi

# bench <language> <operation> <dataset it reads> <dataset it writes>
bench() {
  $CONTAINER run --rm --cpuset-cpus "$cpus" \
    --memory "${memory}m" --memory-swap "${memory}m" \
    -v "$data:/data" \
    -e VERTICES="$vertices" -e SECONDS_TOTAL=$((warmup + seconds)) \
    -e READERS="$readers" -e HEAP=$((memory * 3 / 4))m \
    -e DATA="$base/$3/" -e OUT="$base/$4/" -e STARTED="$(date +%s.%N)" \
    "graphar-bench-$1" "$2"
}

# Removes what the containers wrote, they run as root.
clean() {
  $CONTAINER run --rm -v "$data:/data" --entrypoint sh graphar-bench-cpp \
    -c "rm -rf $*"
}

for where in $store; do
  out=$results/$where-sf$sf
  mkdir -p "$out/data"
  data=$(cd "$out/data" && pwd)
  base=/data
  clean "/data/*"
  rm -f "$out"/*.csv
  printf '%s\n' "store,$where" "sf,$sf" "vertices,$vertices" "warmup,$warmup" \
    "seconds,$seconds" "repeats,$repeats" "readers,$readers" "memory,$memory" \
    "cpus,$cpus" "store_cpus,$store_cpus" "machine,$(nproc) cores" \
    "load,$(cut -d' ' -f1 /proc/loadavg)" > "$out/settings.csv"

  echo "== $where: every language writes the graph, and reads what all wrote"
  bench cpp generate none reference
  for language in $languages; do
    bench "$language" generate none "by-$language" \
      || echo "$language could not write the graph"
  done
  (cd "$data" && find . -type f -printf '%P,%s\n') > "$out/files.csv"
  for language in $languages; do
    for dataset in reference $(printf 'by-%s ' $languages); do
      bench "$language" check "$dataset" none | grep '^check,' \
        | sed "s/^check,/check,$dataset,/" | tee -a "$out/$language.csv" || true
    done
  done

  for repeat in $(seq "$repeats"); do
    for language in $languages; do
      for operation in $operations; do
        echo "== $where, repeat $repeat: $language $operation"
        code=0
        bench "$language" "$operation" reference "tmp-$language" \
          > "$out/last.txt" || code=$?
        grep -E '^(startup|run|peak_kb|error|unsupported),' "$out/last.txt" \
          | sed "s/^/$operation,$repeat,/" >> "$out/$language.csv" || true
        echo "$operation,$repeat,exit,$code" >> "$out/$language.csv"
        [ $code = 0 ] || echo "exit $code"
        clean "/data/tmp-*"
      done
    done
  done
  rm "$out/last.txt"
  clean "/data/*"
done
python3 report.py "$results"/*/ | tee "$results/table.md"
