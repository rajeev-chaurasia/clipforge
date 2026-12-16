#!/usr/bin/env bash
# Lists every billable resource the corpus run could have left in the project
# and exits 1 if any remain. Run after terraform destroy; its output is the
# record that the project was left clean. Only clipforge resources are checked,
# since the project also runs other services.
set -uo pipefail
PROJECT=${1:?project}
found=0

check() {
  local what=$1; shift
  local out
  out=$("$@" 2>/dev/null)
  if [ -n "$out" ]; then
    echo "LEFT: $what"
    echo "$out" | sed 's/^/  /'
    found=1
  else
    echo "none: $what"
  fi
}

check "clipforge instances"  gcloud compute instances list --project "$PROJECT" --filter="name~^clipforge OR labels.clipforge=true" --format="value(name,zone)"
check "clipforge disks"      gcloud compute disks list --project "$PROJECT" --filter="name~^clipforge OR labels.clipforge=true" --format="value(name,zone)"
check "clipforge snapshots"  gcloud compute snapshots list --project "$PROJECT" --filter="labels.clipforge=true" --format="value(name)"
check "clipforge addresses"  gcloud compute addresses list --project "$PROJECT" --filter="name~^clipforge" --format="value(name,region)"
check "clipforge buckets"    gcloud storage buckets list --project "$PROJECT" --filter="name~clipforge" --format="value(name)"

if [ "$found" = 1 ]; then
  echo "resources remain"
  exit 1
fi
echo "project clean"
