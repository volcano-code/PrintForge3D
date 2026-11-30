# CI architecture

## Jobs

- **Python:** editable install, full pytest suite, Ruff.
- **Geometry:** focused geometry metrics, weighted TSDF, depth integration, and mesh topology tests.
- **Model contracts:** shared geometry contracts and optional adapter import/mocking tests. No large checkpoints are downloaded.
- **C++:** CMake configure/build and CTest.
- **CPU container:** build the dependency-light development image.

## GPU tests

GPU checks are opt-in and must run only on a self-hosted or explicitly provisioned GPU runner. Standard GitHub-hosted runners do not establish CUDA correctness. GPU reports must include GPU model, driver, CUDA runtime, PyTorch version, peak VRAM, input resolution, view count, and warm/cold latency.

## Current limitations

- CPU geometry tests validate reference semantics, not production performance.
- Docker CI validates image construction, not GPU runtime.
- Model contract CI does not download weights or run inference.
- Dedicated GPU CI is not configured.
