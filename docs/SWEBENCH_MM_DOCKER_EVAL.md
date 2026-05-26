# SWE-bench Multimodal Docker Evaluation

This is the local path for getting a dev-set `% Resolved` score. It applies the
Agent Banana patches to the real repositories and runs the SWE-bench tests in
Docker.

## What Can Be Evaluated Locally

- `dev`: yes. The HF dev split has `patch` and `test_patch`.
- `test`: not locally in this workspace. The HF test split has empty `patch` and
  `test_patch`; use `sb-cli` for the paper-style test result.

## Current Workspace Status

SWE-bench is already cloned and installed here:

```bash
/home/ligengz/workspace/data/Heuristic_learning/tools/SWE-bench
/home/ligengz/workspace/data/Heuristic_learning/tools/.venv-swebench
```

The current machine does not have Docker/Podman/Singularity on PATH, and `sudo`
requires a password, so I cannot start the Docker daemon from this session.

I also tried a no-root conda container runtime:

```bash
conda create -p tools/conda-podman -c conda-forge -y podman python=3.11
```

Podman installs and `podman info` works when pointed at the conda runtime
binaries, but starting even `hello-world` fails with:

```text
error mounting "proc" to rootfs at "/proc": operation not permitted
```

A direct user-namespace mount test also fails:

```text
unshare -Urmp ... mount -t proc proc ... -> permission denied
```

So the blocker is not Python/conda packaging. The current host does not grant
the kernel/container permissions needed for rootless container execution.

## Install Docker On Linux

Run these commands with admin privileges:

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
  | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg

echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker "$USER"
newgrp docker
```

Verify Docker:

```bash
docker --version
docker run hello-world
docker system df
```

SWE-bench recommends at least 120GB free disk, 16GB RAM, and 8 CPU cores.

## Run Agent Banana Dev Evaluation

The harness-format dev prediction file is:

```bash
runs/swebench_multimodal_vanilla/predictions_dev_harness.jsonl
```

After Docker works, run:

```bash
cd /home/ligengz/workspace/data/Heuristic_learning/agent-banana
MAX_WORKERS=1 bash scripts/run_swebench_mm_dev_docker_eval.sh
```

The result will be written under:

```bash
runs/swebench_multimodal_vanilla/local_docker_eval/
```

For a faster machine, increase `MAX_WORKERS`, but keep it below roughly
`min(0.75 * CPU cores, 24)`.
