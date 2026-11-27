# BONES-SEED retargeting deployment

This fork preserves upstream SOMA Retargeter and adds the configurations and
scheduler used for BONES-SEED on a multi-GPU Linux host.

## Setup

Install Git LFS before cloning, then run `git lfs pull` and `uv sync` following
the upstream README. The new MJCF descriptions are stored as reviewable XML;
the P2 and G1 mesh directories are relative symlinks to existing versioned mesh
assets. Do not replace them with LFS pointer files. The original
`assets/robotics/dobot/astro_p2` URDF target is preserved.

- `astro_p2_29dof`: the deployed reduced MJCF, actual saved mapping, scaler,
  smooth joint filter (5.5), and foot-contact / limb stabilization settings.
- `unitree_g1_23dof`: based on Unitree's
  [official G1 23-DOF MJCF](https://github.com/unitreerobotics/unitree_mujoco/blob/main/unitree_robots/g1/g1_23dof.xml).
  Six interface-placeholder joints are removed; wrist and torso mapping offsets
  are adapted from SOMA's G1 29-DOF target. The official G1 smooth weight (40)
  and contact correction remain unchanged. CPU smoke test: 60 frames at 120 Hz,
  23 actuated joints, 30 qpos coordinates, finite output. Visual validation pending.

The BONES-SEED data are not included. Obtain access to
[bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed) under its
license and extract `soma_uniform.tar.gz` into your dataset directory.
Full source dataset: 142220 BVH clips at 120 Hz.

## Batch retarget (P2)

From repository root, with the environment set up:

```bash
export SOMA_DATA_ROOT=/data/datasets/BONES-SEED
export SOMA_CPU_FRACTION=0.60
export SOMA_IO_PROCESSES=8
export SOMA_MAX_BATCH=512
.venv/bin/python local-tools/bones_p2_auto.py --check
mkdir -p local-runs/bones-p2-auto
nohup setsid .venv/bin/python -u local-tools/bones_p2_auto.py \
  >>local-runs/bones-p2-auto/supervisor.log 2>&1 </dev/null &
echo $! >local-runs/bones-p2-auto/supervisor.pid
```

The supervisor scans BVHs, checks the expected count, runs a one-clip numerical
smoke test, and dispatches one GPU worker per visible device. It reuses finished
CSV files by relative path, with atomic rename on each write. Keep mapping and
output directory fixed across resumes; do not mix configurations. A new run
with a changed mapping must use a fresh output directory.

Each GPU worker uses a spawn-based pool of eight CPU-only child processes for
official BVH parsing and CSV export. The parent owns the CUDA context and runs
Newton IK. CPU affinity is limited to at most 60% of available logical CPUs;
this is a cap on this task, not the entire host's workload. The GPU guard uses
1024 MiB target, 1536 MiB trip threshold and 2048 MiB launch/pre-batch threshold.
It can only monitor sampled free memory and stop its own worker, not guarantee
instantaneous VRAM availability. Batch size adapts to memory pressure, max 512.
The 32-clip CPU benchmark measured 4.04 s serial versus 0.75 s warm parallel;
end-to-end throughput depends on NFS and motion lengths.

Environment overrides: `SOMA_BVH_ROOT`, `SOMA_OUTPUT_ROOT`, `SOMA_RUN_DIR`,
`SOMA_EXPECTED_COUNT` (default 142220), `SOMA_REQUIRE_READY=1` if using the
deployment's optional migration.log DATASET_READY marker. Use separate output
and run directories for different datasets. The current automated supervisor
targets P2 only. G1 23-DOF is available through the official converter.

Monitor with `tail -f local-runs/bones-p2-auto/supervisor.log` and per-GPU logs.
`local-tools/bench_bones_p2_parallel_io.py` benchmarks the current GPU 6 work
list (requires an existing gpu6.json); it does not modify retargeted results.

## GUI

Edit `local-configs/bones_seed_p2.json` or
`local-configs/bones_seed_g1_23dof.json` to set input/output directories.
Use upstream configurator and converter; refresh or restart the configurator
after adding a robot.

For a headless Ubuntu host install `xvfb xauth x11-utils x11vnc openbox novnc
websockify` (plus the upstream OpenGL dependencies). Run:

```bash
scripts/remote-ui/serve.sh
# From your client (replace hostname):
ssh -N -L 16081:127.0.0.1:16080 user@hostname
# Open http://127.0.0.1:16081/vnc.html?autoconnect=true&resize=scale
```

The VNC and WebSocket listeners are loopback-only; no VNC password is configured,
so do not expose either port publicly. The Xauthority and runtime logs are
local-only. Optional environment variables: SOMA_DISPLAY, SOMA_VNC_PORT,
SOMA_WEB_PORT, SOMA_NOVNC_ROOT. To open the converter within the same desktop:
`scripts/remote-ui/open-converter.sh local-configs/bones_seed_g1_23dof.json`.

## T-pose trim

The separate [DollhouseRobotics/bones-seed-tpose-trims](https://github.com/DollhouseRobotics/bones-seed-tpose-trims)
repository contains the 774-clip manifest. Use its authoritative 120 Hz
keep_start_frame on the matching clip's full-rate CSV after retargeting; keep
the header and reindex the frame column, preserve the original data separately.
No trim has been applied to the active full dataset by this commit.

## Validation and limits

The active host used SOMA 0.2.1, Warp 1.16.0, Newton 1.3.0, and Python 3.12.
The parallel loader was validated against the serial CPU loader and its
CSV writer was byte-identical on a test input. The updated P2 solver smoke
test passed on the host. Full-dataset quality, visual G1 validation, and
performance across machines are not certified by these tests.
