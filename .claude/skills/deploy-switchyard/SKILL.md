---
name: deploy-switchyard
description: Build the Dynamo frontend Docker image with switchyard installed and generate K8s deployment YAMLs. Use this skill when asked to deploy switchyard, build the switchyard container, or create a K8s deployment for strong/weak model routing.
---

# Deploy Switchyard Skill

Build the switchyard Docker image and generate deployment manifests for K8s.

## Workflow

1. Gather deployment parameters from the user (or use defaults)
2. Build the Docker image from `dynamo-switchyard/`
3. Generate a customized `DynamoGraphDeployment` YAML
4. Validate the image by running `--help` inside the container

## Parameters

Prompt the user for any missing values. Defaults shown below:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `BASE_IMAGE` | `nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.9.0` | Dynamo base image |
| `IMAGE_TAG` | `dynamo-frontend-switchyard:latest` | Output image tag |
| `STRONG_MODEL` | `nvidia/Llama-3.1-Nemotron-70B-Instruct` | Strong pool model |
| `WEAK_MODEL` | `meta-llama/Llama-3.1-8B-Instruct` | Weak pool model |
| `STRONG_GPUS` | `4` | GPU count for strong worker |
| `WEAK_GPUS` | `1` | GPU count for weak worker |
| `ROUTELLM_ALGORITHM` | `bert` | RouteLLM algorithm |
| `ROUTELLM_THRESHOLD` | `0.5` | Classification threshold |

## Step 1: Build the Docker Image

```bash
cd /mnt/nfs/homes/zengyuanl/nemo-switchyard/dynamo-switchyard
docker build \
  --build-arg BASE_IMAGE=<BASE_IMAGE> \
  -f examples/k8s/Dockerfile.frontend-switchyard \
  -t <IMAGE_TAG> .
```

## Step 2: Validate the Image

Run `--help` inside the container to verify imports work:

```bash
docker run --rm <IMAGE_TAG> python3 -m dynamo.nemo_switchyard --help
```

Expected: should print help text or fail only with "Could not connect to etcd" (no import errors).

## Step 3: Generate Deployment YAML

Use `examples/k8s/switchyard-routellm.yaml` as a template. Customize:

- `Frontend.extraPodSpec.mainContainer.image` -> the built image tag
- `Frontend` args -> update `--model-path`, `--pool`, `--pool-model-path`, router flags
- `StrongWorker` -> update `--model`, `--tensor-parallel-size`, GPU count
- `WeakWorker` -> update `--model`, GPU count
- Worker `--served-model-name` must differ from switchyard `--model-name`

Write the customized YAML to `examples/k8s/` in the dynamo-switchyard directory.

## Step 4: Push (if registry provided)

If the user provides a registry URL:

```bash
docker push <IMAGE_TAG>
```

## Validation Checklist

After building, always:
1. Run `docker run --rm <IMAGE_TAG> python3 -m dynamo.nemo_switchyard --help` and confirm no import errors
2. Verify the generated YAML has correct model paths and pool names
3. Verify worker `--served-model-name` values differ from switchyard `--model-name`
4. Verify GPU counts match `--tensor-parallel-size` on workers
