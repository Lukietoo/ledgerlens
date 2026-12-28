#!/usr/bin/env bash
# A created Job does not mean its controller has created a Pod yet.
# Wait for discovery first, then require Ready on that exact Job-owned Pod.
set -euo pipefail
ns=$1
job=$2
max_polls=${3:-120}
uid=$(kubectl -n "$ns" get job "$job" -o jsonpath='{.metadata.uid}')
[ -n "$uid" ] || { echo "Job $job has no UID" >&2; exit 1; }
pod=""
for ((i=0; i<max_polls; i++)); do
  pod=$(kubectl -n "$ns" get pods -l "batch.kubernetes.io/controller-uid=$uid" -o name)
  [ -n "$pod" ] && break
  if ((i+1<max_polls)); then sleep 1; fi
done
if [ -z "$pod" ] || [[ "$pod" == *$'\n'* ]]; then
  echo "Expected exactly one Pod for Job $job, got: ${pod:-none}" >&2
  exit 1
fi
kubectl -n "$ns" wait --for=condition=ready "$pod" --timeout=120s
