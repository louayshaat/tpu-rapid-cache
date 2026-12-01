# Serve Qwen3-32B with vLLM (TorchTPU) on Trillium TPU with Cloud Storage Rapid Cache (Single-Host)

In this guide, we show how to serve Qwen3-32B (`Qwen/Qwen3-32B`, BF16 weights + FP8 KV Cache) with vLLM using the **TorchTPU** backend on Trillium (TPU v6e) using Google Kubernetes Engine (GKE). The model weights and XLA compile cache are stored in a Cloud Storage bucket. [Rapid Cache](https://docs.cloud.google.com/storage/docs/rapid/rapid-cache) (formerly Anywhere Cache) speeds up reading them.

Rapid Cache is a managed, SSD-backed, **zonal read cache** for a Cloud Storage bucket. Reads from clients in the cache's zone are served from the cache instead of the bucket. Clients need no changes: the pods mount the bucket with the [Cloud Storage FUSE CSI driver](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/cloud-storage-fuse-csi-driver) as usual, and their reads hit the cache automatically.

We deploy it on a single **ct6e-standard-4t** node from a TPU reservation (`2x2` topology, 4 TPU v6e chips, 128 GB HBM total) using **Tensor Parallelism (TP) size of 4**.

This recipe is the Rapid Cache variant of the [Hyperdisk-based Qwen3-32B single-host recipe](../single-host/README.md):

| | Hyperdisk recipe | This recipe (Cloud Storage + Rapid Cache) |
| :---- | :---- | :---- |
| Where the weights live | Downloaded from Hugging Face by every pod into its own `ReadWriteOnce` Hyperdisk Balanced PVC | Downloaded **once** into a Cloud Storage bucket, then mounted by every pod through a `ReadWriteMany` Cloud Storage FUSE volume |
| How they're read | From the pod's own disk | From the **zonal Rapid Cache** (SSD), in front of the bucket |
| XLA compile cache | Per-pod, on Hyperdisk | In the bucket, shared by all replicas and kept across restarts |
| Scaling `replicas` beyond 1 | Each replica re-downloads and re-compiles | Replicas read the cached weights and the shared XLA cache |
| Hugging Face access at serve time | Required | Not required (`HF_HUB_OFFLINE=1`) |
| Storage to provision | A disk per pod | A bucket and a cache; no capacity to size, pay-per-use |

## Verified Models

| Model | Parameters | Min TPUs (Chips) | Topology | HuggingFace |
| :---- | :---- | :---- | :---- | :---- |
| Qwen3-32B | 32.8B Dense | 4× (`ct6e-standard-4t`) | `2x2` (1 host) | [Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) |

> [!NOTE]
> On 4 chips, the ~65 GB of BF16 weights take about half of the 128 GB HBM (~16 GB per chip). With `--gpu-memory-utilization=0.90` and the FP8 KV cache, roughly 45–50 GB is left for KV cache: about 350k tokens. That's plenty for interactive use and for the `1k/1k` benchmark at 64 concurrent requests. Long-context benchmarks at high concurrency (for example `8k/1k` with 64 concurrent requests) can exceed it, and vLLM then preempts requests, so lower `--max-concurrency` or `--max-num-seqs` for those.

## Prerequisites

1. A Google Cloud project with billing enabled and a **TPU v6e reservation** for one `ct6e-standard-4t` host (4 chips) in your chosen zone.
2. `gcloud` CLI and `kubectl` installed, and `gcloud auth login` completed.
3. IAM roles: Kubernetes Engine Admin, Compute Network Admin, Service Usage Admin, and **Storage Admin** (`roles/storage.admin`, which includes managing Rapid Cache).
4. (Optional) A Hugging Face access token. `Qwen/Qwen3-32B` is public, so the token only helps with rate limits.

The zone must support TPU v6e, and it must be **inside the bucket's location**, because a Rapid Cache only serves clients in its own zone. This guide uses a regional bucket in `us-east5`, with the cache, reservation and TPU node in `us-east5-a`.

> [!IMPORTANT]
> Run every step in the **same terminal session**. The commands use the variables from Step 1. If you open a new terminal, or your session times out, run the Step 1 block again before continuing.

> [!NOTE]
> Every step creates its resources. If a resource from an earlier attempt already exists (for example the network, firewall rules or the cluster), its create command fails with `already exists`. Skip that command and move on to the next one.

---

## Step 1: Define Parameters

```shell
# Project and location
export PROJECT_ID="tpu-launchpad-playground"
export REGION="us-east5"
export ZONE="us-east5-a"

# Network
export NETWORK="qwen-demo-vpc"
export SUBNET="qwen-demo-subnet"
export SUBNET_RANGE="10.128.0.0/20"        # GKE nodes
export PODS_RANGE="10.4.0.0/14"            # GKE Pods (secondary range)
export SERVICES_RANGE="10.8.0.0/20"        # GKE Services (secondary range)

# GKE
export CLUSTER_NAME="qwen-demo-cluster"
export NODEPOOL_NAME="qwen3-32b-v6e-pool"
export NAMESPACE="vllm-qwen3-32b"
export KSA_NAME="vllm-sa"

# TPU reservation. For a Calendar mode reservation, use the AUTO-CREATED
# reservation name ("Reservation name" in the console), not the request name.
export RESERVATION_NAME="reservation-20261201-023814"

# Cloud Storage + Rapid Cache
export BUCKET_NAME="tpu-launchpad-playground-qwen-demo"   # bucket names are global; change it if taken
export CACHE_ID="tpu-launchpad-playground-qwen-demo/us-east5-a"   # BUCKET_NAME/ZONE
export CACHE_TTL="1d"

gcloud config set project ${PROJECT_ID}
export PROJECT_NUMBER=$(gcloud projects describe ${PROJECT_ID} --format="value(projectNumber)")
```

Check that every variable is set. No value should be empty:

```shell
echo "PROJECT_ID=${PROJECT_ID} PROJECT_NUMBER=${PROJECT_NUMBER} REGION=${REGION} ZONE=${ZONE}"
echo "NETWORK=${NETWORK} SUBNET=${SUBNET} CLUSTER_NAME=${CLUSTER_NAME} NODEPOOL_NAME=${NODEPOOL_NAME}"
echo "RESERVATION_NAME=${RESERVATION_NAME} BUCKET_NAME=${BUCKET_NAME} CACHE_ID=${CACHE_ID}"
```

---

## Step 2: Enable the Required APIs

```shell
gcloud services enable compute.googleapis.com container.googleapis.com storage.googleapis.com \
    --project=${PROJECT_ID}
```

---

## Step 3: Create the VPC Network

The demo uses its own custom-mode VPC instead of `default`. Rapid Cache needs no peering or extra firewall rules.

| Range | CIDR | Used by |
| :---- | :---- | :---- |
| Subnet primary | `10.128.0.0/20` | GKE nodes |
| Secondary `pods` | `10.4.0.0/14` | GKE Pods |
| Secondary `services` | `10.8.0.0/20` | GKE Services |

1. Create the network:

```shell
gcloud compute networks create ${NETWORK} \
    --project=${PROJECT_ID} \
    --subnet-mode=custom
```

2. Create the subnet with secondary ranges for GKE Pods and Services:

```shell
gcloud compute networks subnets create ${SUBNET} \
    --project=${PROJECT_ID} \
    --network=${NETWORK} \
    --region=${REGION} \
    --range=${SUBNET_RANGE} \
    --secondary-range=pods=${PODS_RANGE},services=${SERVICES_RANGE} \
    --enable-private-ip-google-access
```

3. Check the network and its firewall rules:

```shell
gcloud compute networks subnets describe ${SUBNET} --region=${REGION} --project=${PROJECT_ID} \
    --format="yaml(ipCidrRange,secondaryIpRanges,privateIpGoogleAccess)"

gcloud compute firewall-rules list --filter="network:${NETWORK}" --project=${PROJECT_ID}
```

> [!NOTE]
> Firewall rules left from an earlier Managed Lustre setup (for example `${NETWORK}-allow-lustre`) can stay; Rapid Cache doesn't use them. GKE adds the rules the cluster needs when it is created in Step 6.

---

## Step 4: Create the Cloud Storage Bucket

1. Create a **regional** bucket in the same region as the TPU node:

```shell
gcloud storage buckets create gs://${BUCKET_NAME} \
    --project=${PROJECT_ID} \
    --location=${REGION} \
    --default-storage-class=STANDARD \
    --uniform-bucket-level-access
```

> [!TIP]
> If you get `only accepts bucket URLs ... Received: "gs://"`, then `BUCKET_NAME` is empty in this terminal. Run the Step 1 block again. If the error says the name is already taken, choose a different `BUCKET_NAME` and `CACHE_ID` in Step 1.

2. Check that it's in `US-EAST5`:

```shell
gcloud storage buckets describe gs://${BUCKET_NAME} --format="value(name,location,location_type)"
```

---

## Step 5: Create the Rapid Cache

1. Create a Rapid Cache for the bucket in the TPU node's zone. The `gcloud` commands still use the original `anywhere-caches` name.

```shell
gcloud storage buckets anywhere-caches create gs://${BUCKET_NAME} ${ZONE} \
    --ttl=${CACHE_TTL} \
    --enable-ingest-on-write
```

`--enable-ingest-on-write` adds objects to the cache as they are written. The model weights written in Step 10 are therefore already in the cache, and even the first vLLM start reads them from it. The TTL is counted from the last read, from 1 day (minimum) to 7 days.

2. Check the state. Creation runs in the background, so repeat this until it shows `RUNNING`:

```shell
gcloud storage buckets anywhere-caches describe ${CACHE_ID} --format="value(state)"
```

> [!IMPORTANT]
> Wait for `RUNNING` before Step 10, so the weights are cached as they are written. Creation usually takes minutes, but if SSD capacity is short in the zone, Cloud Storage keeps retrying for up to 48 hours. You can carry on with Steps 6–9 meanwhile.

---

## Step 6: Create the GKE Cluster

1. Create a regional cluster with its nodes in `${ZONE}`, the **Cloud Storage FUSE CSI driver** add-on, and Workload Identity Federation. The default node pool is a small CPU pool for system pods and the model download Job.

```shell
gcloud container clusters create ${CLUSTER_NAME} \
    --project=${PROJECT_ID} \
    --location=${REGION} \
    --node-locations=${ZONE} \
    --network=${NETWORK} \
    --subnetwork=${SUBNET} \
    --enable-ip-alias \
    --cluster-secondary-range-name=pods \
    --services-secondary-range-name=services \
    --release-channel=regular \
    --workload-pool=${PROJECT_ID}.svc.id.goog \
    --machine-type=e2-standard-8 \
    --num-nodes=1 \
    --addons=GcsFuseCsiDriver,HttpLoadBalancing
```

2. **If the cluster already exists**, skip the create command above and turn on the Cloud Storage FUSE CSI driver instead. This can take several minutes:

```shell
gcloud container clusters update ${CLUSTER_NAME} \
    --location=${REGION} \
    --project=${PROJECT_ID} \
    --update-addons=GcsFuseCsiDriver=ENABLED
```

3. Check the cluster's network, zone, Workload Identity pool and the CSI driver:

```shell
gcloud container clusters describe ${CLUSTER_NAME} --location=${REGION} --project=${PROJECT_ID} \
    --format="yaml(network,subnetwork,locations,workloadIdentityConfig,addonsConfig.gcsFuseCsiDriverConfig)"
```

`workloadIdentityConfig.workloadPool` must be `tpu-launchpad-playground.svc.id.goog` and `gcsFuseCsiDriverConfig.enabled` must be `true`. If the workload pool is missing on an existing cluster, enable it with:

```shell
gcloud container clusters update ${CLUSTER_NAME} \
    --location=${REGION} \
    --project=${PROJECT_ID} \
    --workload-pool=${PROJECT_ID}.svc.id.goog
```

---

## Step 7: Create the TPU v6e Node Pool from the Reservation

1. Check the reservation. It must be in `us-east5-a` and have an unused host.

```shell
gcloud compute reservations describe ${RESERVATION_NAME} \
    --project=${PROJECT_ID} \
    --zone=${ZONE} \
    --format=yaml
```

> [!NOTE]
> **Calendar mode reservations.** In the console, a Calendar mode reservation has two names. The request name is what you chose, for example `louays-rapidcache-reservation`. Once the request is fulfilled, Google auto-creates a reservation with a generated name, shown as **Reservation name** (for example `reservation-20261201-023814`). GKE and the `reservations describe` command use the **auto-created** name; the request name returns `404 not found`, or `Reservation ... is incorrect for the requested resources` when used for a node pool. You can also look up the auto-created name with:
>
> ```shell
> gcloud compute future-reservations describe louays-rapidcache-reservation \
>     --project=${PROJECT_ID} --zone=${ZONE} \
>     --format="yaml(status.autoCreatedReservations)"
> ```
>
> The auto-created reservation, and the TPU node using it, are deleted at the reservation's end time.

2. Create a TPU v6e (Trillium) node pool with the `ct6e-standard-4t` machine type and `2x2` topology (1 host, 4 chips) from the reservation:

```shell
gcloud container node-pools create ${NODEPOOL_NAME} \
    --project=${PROJECT_ID} \
    --cluster=${CLUSTER_NAME} \
    --location=${REGION} \
    --node-locations=${ZONE} \
    --num-nodes=1 \
    --machine-type=ct6e-standard-4t \
    --tpu-topology=2x2 \
    --reservation-affinity=specific \
    --reservation=${RESERVATION_NAME} \
    --workload-metadata=GKE_METADATA
```

3. Check that the node pool is `RUNNING` and points at the reservation:

```shell
gcloud container node-pools describe ${NODEPOOL_NAME} \
    --cluster=${CLUSTER_NAME} --location=${REGION} --project=${PROJECT_ID} \
    --format="yaml(status,config.machineType,config.reservationAffinity)"
```

> [!IMPORTANT]
> If a node pool creation fails (for example with a reservation error), the failed node pool may still exist in an error state. Delete it before you try again:
>
> ```shell
> gcloud container node-pools delete ${NODEPOOL_NAME} \
>     --cluster=${CLUSTER_NAME} --location=${REGION} --project=${PROJECT_ID} --quiet
> ```

---

## Step 8: Configure kubectl, Namespace and Bucket Access

1. Fetch cluster credentials and check the nodes:

```shell
gcloud container clusters get-credentials ${CLUSTER_NAME} \
    --location=${REGION} \
    --project=${PROJECT_ID}

kubectl get nodes -L cloud.google.com/gke-tpu-accelerator,cloud.google.com/gke-tpu-topology
```

2. Create the namespace and the Kubernetes service account that the pods run as:

```shell
kubectl create namespace ${NAMESPACE}
kubectl create serviceaccount ${KSA_NAME} --namespace=${NAMESPACE}
```

3. Grant the Kubernetes service account read/write access to the bucket through Workload Identity Federation. Write access is needed for the download Job and the XLA compile cache.

```shell
gcloud storage buckets add-iam-policy-binding gs://${BUCKET_NAME} \
    --member="principal://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${PROJECT_ID}.svc.id.goog/subject/ns/${NAMESPACE}/sa/${KSA_NAME}" \
    --role="roles/storage.objectUser"
```

4. (Optional) Create the Hugging Face token secret used by the download Job:

```shell
export HF_TOKEN="YOUR_HUGGING_FACE_API_TOKEN"
kubectl create secret generic hf-secret \
    --namespace=${NAMESPACE} \
    --from-literal=hf_api_token=${HF_TOKEN}
```

---

## Step 9: Mount the Bucket (PV/PVC)

[gcs_pv.yaml](./gcs_pv.yaml) defines a static PersistentVolume for the bucket and its claim. It uses the Cloud Storage FUSE mount options from the published GCS-based vLLM TPU recipe: aggressive metadata caching, buffered reads and a large read-ahead. It doesn't enable the Cloud Storage FUSE local file cache, because repeated reads are served by Rapid Cache.

Fill in the bucket name and apply it:

```shell
cd tpu-recipes/inference/trillium/vLLM/vLLM-TorchTPU/Qwen3-32B/single-host-rapid-cache
sed "s|<BUCKET_NAME>|${BUCKET_NAME}|g" gcs_pv.yaml | kubectl apply -f -

kubectl get pv gcs-qwen3-pv
kubectl get pvc -n ${NAMESPACE} gcs-qwen3-pvc
```

---

## Step 10: Download the Model to the Bucket

1. Confirm that the Rapid Cache is `RUNNING`:

```shell
gcloud storage buckets anywhere-caches describe ${CACHE_ID} --format="value(state)"
```

2. Run the one-time download Job in [model-download-job.yaml](./model-download-job.yaml). It runs on the CPU node and writes the weights to `gs://${BUCKET_NAME}/models/Qwen/Qwen3-32B` through the Cloud Storage FUSE mount:

```shell
kubectl apply -f model-download-job.yaml
kubectl logs -n ${NAMESPACE} job/qwen3-32b-download -c hf-download -f
```

3. Wait for the Job to complete, then check the objects in the bucket:

```shell
kubectl wait -n ${NAMESPACE} --for=condition=complete job/qwen3-32b-download --timeout=60m

gcloud storage du -s -r gs://${BUCKET_NAME}/models/Qwen/Qwen3-32B
gcloud storage ls gs://${BUCKET_NAME}/models/Qwen/Qwen3-32B/
```

Layout of the bucket used by this recipe:

```text
gs://BUCKET_NAME/                         (mounted at /data in the pods)
├── models/Qwen/Qwen3-32B/                (weights, tokenizer, config)
└── cache/qwen3-32b-v6e-2x2-tp4/
    └── xla_cache/                        (VLLM_XLA_CACHE_PATH)
```

---

## Step 11: Deploy the vLLM Server

Apply the vLLM server manifest using [qwen3-32b-server.yaml](./qwen3-32b-server.yaml):

```shell
kubectl apply -f qwen3-32b-server.yaml
```

Monitor the deployment and follow the logs during model loading and XLA compilation:

```shell
kubectl get pods -n ${NAMESPACE} -w
kubectl logs -n ${NAMESPACE} deployment/vllm-qwen3-32b -c vllm-torchtpu -f
```

Each vLLM pod also runs a `gke-gcsfuse-sidecar` container, which is the Cloud Storage FUSE mount. Once the server has loaded the model and completed compilation, you will see:

```text
(APIServer pid=1) INFO:     Started server process [1]
(APIServer pid=1) INFO:     Waiting for application startup.
(APIServer pid=1) INFO:     Application startup complete.
```

---

## Step 12: Interact with the Model

1. Port-forward the vLLM service to port `8000` on your local machine:

```shell
kubectl port-forward -n ${NAMESPACE} service/vllm-qwen3-32b-service 8000:8000
```

2. Send a test chat completion request. The server registers the model under `--served-model-name=Qwen/Qwen3-32B`:

```shell
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen3-32B",
        "messages": [
            {"role": "user", "content": "Explain how tensor parallelism works on TPU."}
        ],
        "max_tokens": 128,
        "temperature": 0.7
    }'
```

---

## Step 13: Show Rapid Cache in Action (Demo)

1. Show the cache and its settings:

```shell
gcloud storage buckets anywhere-caches describe ${CACHE_ID}
```

2. Restart the Deployment. The new pod reads the weights again, this time from the zonal SSD cache, and reuses the XLA compile cache that the first pod wrote to the bucket:

```shell
kubectl rollout restart deployment/vllm-qwen3-32b -n ${NAMESPACE}
kubectl get pods -n ${NAMESPACE} -w
```

3. Compare cold and warm start times (pod creation to `Ready`):

```shell
kubectl get pod -n ${NAMESPACE} -l app=vllm-qwen3-32b \
    -o jsonpath='{range .items[*]}{.metadata.name}{"  created="}{.metadata.creationTimestamp}{"  ready="}{.status.conditions[?(@.type=="Ready")].lastTransitionTime}{"\n"}{end}'
```

The weight-loading part of startup is visible in the `vllm-torchtpu` logs between the "Loading model from ..." line and the model-loading-complete message.

> [!TIP]
> To show that the cache is doing the work, compare against a cold read without Rapid Cache. For example, run the first deployment before creating the cache (Step 5), or use a second zone that has no cache. Don't disable the demo cache to make the comparison: a disabled cache is deleted after a 1-hour grace period.

---

## Step 14: Scale Out (Optional)

> [!NOTE]
> This step needs a second reserved `ct6e-standard-4t` host. With a single-host reservation, skip it. The warm restart in Step 13 already shows that new pods read their weights from Rapid Cache.

The bucket is mounted `ReadWriteMany`, so more replicas share the same weights and XLA cache. Every replica in `${ZONE}` reads through the same Rapid Cache. Add TPU nodes first (one `2x2` host per replica), then scale the Deployment. The extra nodes also come from `${RESERVATION_NAME}`, so it needs one unused VM per added node; otherwise the new node stays pending.

```shell
gcloud container clusters resize ${CLUSTER_NAME} \
    --node-pool=${NODEPOOL_NAME} \
    --num-nodes=2 \
    --location=${REGION} \
    --project=${PROJECT_ID}

kubectl scale deployment/vllm-qwen3-32b -n ${NAMESPACE} --replicas=2
```

The `vllm-qwen3-32b-service` Service load-balances requests across all ready replicas.

> [!IMPORTANT]
> Scale only after the first replica has finished compiling, so the XLA cache in the bucket is populated. A Rapid Cache serves only its own zone. If you add TPU nodes in another zone, create a cache there too: `gcloud storage buckets anywhere-caches create gs://${BUCKET_NAME} <OTHER_ZONE> --ttl=${CACHE_TTL}`.

---

## Step 15: Run Serving Benchmarks (Optional)

The namespace, Service name and served model name are the same as in the Hyperdisk recipe, so the three benchmark manifests from [Step 6 of that recipe](../single-host/README.md#step-6-run-serving-benchmarks) (`1k/1k`, `1k/8k`, `8k/1k`) work against this deployment unchanged. For example, for `1k/1k`, save the following manifest as `qwen3-32b-benchmark-1k1k.yaml`:

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: qwen3-32b-bench-1k1k
  namespace: vllm-qwen3-32b
spec:
  restartPolicy: Never
  terminationGracePeriodSeconds: 60
  containers:
    - name: vllm-bench
      image: vllm/vllm-torchtpu:v0.29.0
      command: ["/bin/bash", "-c"]
      args:
        - |
          set -euo pipefail
          apt-get update && apt-get install -y git curl
          while ! curl -sf http://vllm-qwen3-32b-service:8000/health; do
            sleep 15
            echo "Waiting for vllm-qwen3-32b-service:8000/health..."
          done
          git clone https://github.com/SemiAnalysisAI/InferenceX.git /workspace/inferencex && \
          cd /workspace/inferencex && \
          git checkout f6c1f5b5d122bc4a62b93c9bd2919dfef68ccbcd && \
          python3 /workspace/inferencex/utils/bench_serving/benchmark_serving.py \
            --backend=vllm \
            --request-rate=inf \
            --percentile-metrics='ttft,tpot,itl,e2el' \
            --host=vllm-qwen3-32b-service \
            --port=8000 \
            --model=Qwen/Qwen3-32B \
            --tokenizer=Qwen/Qwen3-32B \
            --dataset-name=random \
            --random-input-len=1024 \
            --random-output-len=1024 \
            --random-range-ratio=0.8 \
            --num-prompts=320 \
            --max-concurrency=64 \
            --num-warmups=16 \
            --ignore-eos
      env:
        - name: HUGGING_FACE_HUB_TOKEN
          valueFrom:
            secretKeyRef:
              key: hf_api_token
              name: hf-secret
              optional: true
```

Run it and follow the logs:

```shell
kubectl apply -f qwen3-32b-benchmark-1k1k.yaml
kubectl logs -n ${NAMESPACE} qwen3-32b-bench-1k1k -f
kubectl delete -f qwen3-32b-benchmark-1k1k.yaml
```

Serving throughput and latency should match the Hyperdisk recipe, because the weights are in HBM once loaded. The Rapid Cache benefit shows up in startup time (Step 13) and in scale-out (Step 14).

---

## Alternative: Let GKE Manage Rapid Cache (Cloud Storage FUSE Serving Profile)

On GKE `1.35.1-gke.1616000` or later, you can let the Cloud Storage FUSE CSI driver create and tune the Rapid Cache for you, instead of Steps 5 and 9. To do that, set `storageClassName: gcsfusecsi-serving` on the PV and PVC. The built-in serving profile applies model-serving mount options and creates Rapid Cache in the cluster's zones. It needs extra IAM for the GKE service agent and only works with PersistentVolumes, not ephemeral volumes. See [Automate performance tuning with Cloud Storage FUSE profiles](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/persistent-volumes/gcsfuse-profiles). This recipe creates the cache explicitly, so it works on any GKE version with the Cloud Storage FUSE CSI driver and the cache is visible in the demo.

---

## Step 16: Cleanup

1. Delete the Kubernetes resources:

```shell
kubectl delete -f qwen3-32b-server.yaml
kubectl delete -f model-download-job.yaml --ignore-not-found
sed "s|<BUCKET_NAME>|${BUCKET_NAME}|g" gcs_pv.yaml | kubectl delete -f -
```

2. Delete the GKE cluster (this also deletes the TPU node pool):

```shell
gcloud container clusters delete ${CLUSTER_NAME} \
    --location=${REGION} \
    --project=${PROJECT_ID}
```

3. Disable the Rapid Cache to stop cache charges. A disabled cache can still be resumed (`anywhere-caches resume`) during a 1-hour grace period, after which it is deleted.

```shell
gcloud storage buckets anywhere-caches disable ${CACHE_ID}
gcloud storage buckets anywhere-caches describe ${CACHE_ID} --format="value(state)"
```

4. (Optional) Delete the bucket and everything in it. **This permanently deletes the weights and the XLA cache.** A bucket can't be deleted while it still has a cache, so wait until the disabled cache has been removed (about an hour after step 3):

```shell
gcloud storage rm --recursive gs://${BUCKET_NAME}
```

5. Delete the demo VPC created in Step 3:

```shell
# Remove any leftover firewall rules (for example ones GKE created) before deleting the network
gcloud compute firewall-rules list --filter="network:${NETWORK}" --format="value(name)" --project=${PROJECT_ID}

gcloud compute networks subnets delete ${SUBNET} --region=${REGION} --project=${PROJECT_ID}
gcloud compute networks delete ${NETWORK} --project=${PROJECT_ID}
```
