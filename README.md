# Thesis Demo

New project that uses [DepthSplat](https://github.com/cvg/depthsplat) as its backbone.

## Setup

Python 3.10, Poetry with an in-project venv (`.venv/`), torch 2.4.0 / CUDA 12.4.

```bash
poetry install
scripts/install_rasterizer.sh   # CUDA rasterizer, not a Poetry dependency (FORCE=1 to rebuild)
```

## GPU jobs

Run GPU jobs through the job handler: detached tmux session, GPU `flock`, log ending in `exit=<code>`.

```bash
scripts/gpu_job.sh <session> <log> <cmd> [args...]
```

The lock `/tmp/depthsplat_gpu.lock` is shared with the DepthSplat checkouts, so jobs from both projects queue on the same GPU.
