#!/bin/bash
# Create the kind cluster the sandbox integration tests run on.
#
# Usage: setup-kind.sh [cluster-name]   (default: v6sandbox)
#
# Creates the cluster from kind-config.yaml (the sandbox NodePorts bound to
# 127.0.0.1), applies the local-storage StorageClass the sandbox PVCs use,
# caps containerd's file-descriptor limit inside the node (uwsgi sizes a
# table by RLIMIT_NOFILE: with the host's fs.nr_open = 2^31 one HQ worker
# balloons to ~16 GiB and is OOMKilled), restarts containerd and waits for
# the node to be Ready.
set -euo pipefail

CLUSTER="${1:-v6sandbox}"
HERE="$(cd "$(dirname "$0")" && pwd)"
NODE="${CLUSTER}-control-plane"

kind create cluster --name "$CLUSTER" --config "$HERE/kind-config.yaml"
kubectl apply -f "$HERE/local-storage.yaml"

# Cap RLIMIT_NOFILE for containerd inside the kind node (see above).
docker exec "$NODE" sh -c '
  mkdir -p /etc/systemd/system/containerd.service.d
  printf "[Service]\nLimitNOFILE=1048576\n" > /etc/systemd/system/containerd.service.d/limitnofile.conf
  systemctl daemon-reload
  systemctl restart containerd
'

kubectl wait --for=condition=Ready node "$NODE" --timeout=300s
echo "kind cluster '$CLUSTER' is ready"
