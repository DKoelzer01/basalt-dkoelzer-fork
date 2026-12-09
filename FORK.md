# This fork

Upstream Basalt (https://github.com/jesdga95/basalt, MIT) at main `3ad16e701` (0.7.2 plus about 90 commits), plus these
patches. Everything else, and every upstream document, is upstream's.

| Patch | What it adds | Flag |
| --- | --- | --- |
| sm_86 peer | `-DPEER_ADA=ON` builds the peer kernels for sm_86 (RTX 30) as well as sm_89 (RTX 40), so an RTX 3070 Ti can be the second ("peer") card | `-DPEER_ADA=ON` (build), `--gpu 0,1 --gpu-mode peer` |
| R5 | the peer kernel's rings hold 16 rows at 8 routed experts (`kVerifyDmPeerRows`; upstream's one-card tail holds 32), so a peer round is no longer capped at 12 rows; serve's auto-sized windows take the same cap beside a peer. The startup line names the rows ("windows of up to N rows") | none (peer mode) |
| Turing peer | the peer kernels also run on sm_75 (RTX 20); arch-guarded fallbacks for int8 MMA, cp.async and `__reduce_add_sync`; one binary carries sm_75, sm_86 and sm_89 peer code | `-DPEER_ADA=ON` (build) |
| Window rows floor | a floor under serve's batch-window rows, at most the device-planned tail's rows (16 beside a peer) and the slots' whole windows; logged at start. Absent or 0: unchanged | `--exp window_rows=N` (e.g. 16) |
| Empty request / default max_tokens | serve: a request with no or empty `messages` is a 400; a request naming no max_tokens gets `BASALT_DEFAULT_MAX_TOKENS` | `BASALT_DEFAULT_MAX_TOKENS=N` (environment; 0/unset = the rest of the context) |
| Tests | gpu_select_test expects the fork's peer texts (an sm_86 peer in a `PEER_ADA` build) | none |

Dropped at the rebase onto `3ad16e701` (they were patches over 0.7.1):

| Patch | Why |
| --- | --- |
| Phase temperature (`--think-temperature`, `--answer-temperature`) | upstream has it: `thinking_temperature` / `--thinking-temperature`. Operators: `--think-temperature X --answer-temperature Y` becomes `--thinking-temperature X --temperature Y` (per request: `thinking_temperature`, `temperature`) |
| peer512 | upstream #1879 (cf3fcd85) does the same: the device-planned tail runs NVFP4 experts at 2048 x 512 with a peer |
| Upstream PR #1681 (full draft windows) | merged upstream (27a9127b) |
| Concurrent read (`--exp concurrent_read=1`) | upstream #1397 (8cb30752) reads prompts in 8,192-row chunks beside decoding slots; the flag is gone |
| Older main card (`-DMAIN_OLDER=86;89`, `--exp older_paths`, `--exp older_mtp`) | not carried: it conflicted with upstream's reworked Blackwell-only paths (tile experts, dense_tc, the fused GDN recurrence) and the live server does not use it. Its `__cluster_dims__` guard went with it |

The model pack (`.basalt` file) is given separately; its path is the first argument of `bin/basalt serve`.

## Windows 10/11 (VS 2022, CUDA 13)

Needs: Visual Studio 2022 with the C++ workload (MSVC 19.44), CUDA Toolkit 13.0 (13.0.2 is what upstream's CI uses),
CMake 3.24+, Ninja (VS ships both), Python 3.12, Git, and a current NVIDIA driver (R580 or newer).

From an "x64 Native Tools Command Prompt for VS 2022":

```bat
git clone -b exp/rebase-072 https://github.com/DKoelzer01/basalt-dkoelzer-fork basalt
cd basalt
```

RTX 5070 (sm_120, the normal build):

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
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
```

Optional: `--thinking-temperature 0.9 --temperature 0.6` (upstream's). The server listens on 127.0.0.1:8080 (OpenAI-compatible API).
Windows notes (TDR on a card that drives the desktop, large pages): upstream's [docs/platforms.md](docs/platforms.md#windows-limitations).

## Linux

GCC 13+, CMake 3.24+, CUDA 13, Python 3.12:

```sh
git clone -b exp/rebase-072 https://github.com/DKoelzer01/basalt-dkoelzer-fork basalt && cd basalt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp          # RTX 50 main card
#   add -DPEER_ADA=ON for an RTX 20/30/40 second card beside an RTX 50 main card (--gpu 0,1 --gpu-mode peer)
cmake --build build -j
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
bin/basalt serve /path/to/model.basalt --kv int8 --max-context 65536 --drafter dflash2
```

## Checks

`.github/workflows/fork-windows.yml` builds the two Windows configurations (sm_120, sm_120 + `PEER_ADA`) for `qwen4exp` on every push to an `exp/*` branch and runs the CPU tests. No GPU runs in CI.
