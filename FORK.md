# This fork

Upstream Basalt (https://github.com/jesdga95/basalt, MIT) at main `c12e85b5` (the 0.7.1 line), plus these patches.
Everything else, and every upstream document, is upstream's.

| Patch | What it adds | Flag |
| --- | --- | --- |
| sm_86 peer | `-DPEER_ADA=ON` builds the peer kernels for sm_86 (RTX 30) as well as sm_89 (RTX 40), so an RTX 3070 Ti can be the second ("peer") card | `-DPEER_ADA=ON` (build), `--gpu 0,1 --gpu-mode peer` |
| Turing peer | the peer kernels also run on sm_75 (RTX 20); arch-guarded fallbacks for int8 MMA, cp.async and `__reduce_add_sync` | `-DPEER_ADA=ON` (build) |
| Phase temperature | a thinking reply samples its thinking and its answer at their own temperatures | `--think-temperature T`, `--answer-temperature T` (also per request: `think_temperature`, `answer_temperature`) |
| peer512 | in peer mode the device-planned MoE tail also takes 512-wide experts (Qwen4-35B-A3B), instead of falling back to host planning | none (peer mode) |
| R5 | the peer kernel's rings hold 16 rows (8 routed experts), so a peer round is no longer capped at 12 rows | none (peer mode) |
| Upstream PR #1681 (unmerged, head a6a616f2, by poakes28) | full draft windows give a round's spare rows out when every slot drafts (3 slots over 8 rows: 3, 3, 2 instead of 2, 2, 2); rounds that divide evenly are unchanged | none (always on) |
| Window rows floor | a floor under serve's batch-window rows when the experts do not all fit in VRAM (otherwise max(spec, slots) = 8 at 4 slots), at most 16 (the peer kernel's rings) and the slots' whole windows; the rows are logged at start. Absent or 0: unchanged | `--exp window_rows=N` (e.g. 16) |
| Concurrent reads (branch `exp/r071-cread` only; experimental) | while other slots decode, a prompt read of at least 2,048 tokens runs on a worker thread beside their windows instead of stopping them. Diagnostic log lines (`concurrent read: ...`) with the flag on: on the phase-temp base the engine stopped after the first such read with 2+ sessions; this branch returns the loan before the checkpoint (a candidate fix, not yet run) | `--exp concurrent_read=1` (off by default); `concurrent_read_min=N` (2048), `concurrent_read_layers=N` (2), `concurrent_read_slots=N` |
| Older main card | `-DMAIN_OLDER=86;89` lets an RTX 30/40 card be the main card (Qwen4 models, `serve` only, prompts through decode windows); no drafter by default | `-DMAIN_OLDER=89` (build), `--exp older_mtp=1` (MTP drafter, experimental), `--exp older_paths=1` (an sm_120 card takes the older card's paths, for testing) |

The model pack (`.basalt` file) is given separately; its path is the first argument of `bin/basalt serve`.

## Windows 10/11 (VS 2022, CUDA 13)

Needs: Visual Studio 2022 with the C++ workload (MSVC 19.44), CUDA Toolkit 13.0 (13.0.2 is what upstream's CI uses),
CMake 3.24+, Ninja (VS ships both), Python 3.12, Git, and a current NVIDIA driver (R580 or newer).

From an "x64 Native Tools Command Prompt for VS 2022":

```bat
git clone -b exp/rebase-071 https://github.com/DKoelzer01/basalt-dkoelzer-fork basalt
cd basalt
```

RTX 5070 (sm_120, the normal build):

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
cmake --build build -j
```

RTX 4070 (sm_89, the older-card build; the drafter is off by default there):

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DMAIN_OLDER=89
cmake --build build -j
```

The executables land in `bin\`. Then the server's Python environment, once:

```bat
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Serve on one 12 GB card (replace the path with the pack's):

```bat
rem RTX 5070
bin\basalt serve D:\models\Qwen4-35B-A3B-NVFP4.basalt --kv int8 --max-context 65536 --drafter dflash2
rem RTX 4070 (no drafter)
bin\basalt serve D:\models\Qwen4-35B-A3B-NVFP4.basalt --kv int8 --max-context 65536
```

Optional: `--think-temperature 0.9 --answer-temperature 0.6`. The server listens on 127.0.0.1:8080 (OpenAI-compatible API).
Windows notes (TDR on a card that drives the desktop, large pages): upstream's [docs/platforms.md](docs/platforms.md#windows-limitations).

## Linux

GCC 13+, CMake 3.24+, CUDA 13, Python 3.12:

```sh
git clone -b exp/rebase-071 https://github.com/DKoelzer01/basalt-dkoelzer-fork basalt && cd basalt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp          # RTX 50 main card
#   add -DMAIN_OLDER=89 (RTX 40) or -DMAIN_OLDER=86 (RTX 30) for an older main card
#   add -DPEER_ADA=ON for an RTX 20/30/40 second card beside an RTX 50 main card (--gpu 0,1 --gpu-mode peer)
cmake --build build -j
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
bin/basalt serve /path/to/model.basalt --kv int8 --max-context 65536 --drafter dflash2   # no --drafter on an older main card
```

## Checks

`.github/workflows/fork-windows.yml` builds the three Windows configurations above (sm_120, sm_120 + `PEER_ADA`,
`MAIN_OLDER=89`) for `qwen4exp` on every push to an `exp/*` branch and runs the CPU tests. No GPU runs in CI.
