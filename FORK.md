# This fork

Upstream Basalt (https://github.com/jesdga95/basalt, MIT) at tag `v0.10.0` (`a4cfc94f7`, 2026-12-19), plus the patches below.
Everything else, and every upstream document, is upstream's. This is `p/rebase-0100`: `p/rebase-080` (v0.8.0 plus the patches)
moved onto v0.10.0; 622 upstream commits lie between. Upstream PR #2448 is still open and not in v0.10.0, so e24068be7 is still
not needed (see the last section).

## Kept and ported

| Patch | What it adds | Flag | Ported to |
| --- | --- | --- | --- |
| Turing peer | the peer kernels also run on an sm_75 card (RTX 20); arch-guarded fallbacks for int8 MMA, cp.async (and the L2 policy) and `__reduce_add_sync`; sm_80+ code unchanged | `-DPEER_TURING=ON` (build; new, was part of `-DPEER_ADA=ON`) | `cmake/core_libs.cmake` (appends sm_75 to `BASALT_PEER_ARCH_FLAGS`), `CMakeLists.txt` (the option), `include/basalt/core/cuda_cc.hpp` (`cuda_cc_peer_compiled`, which upstream made the one peer-arch check: `gpu_peer_supported` and the LM head split read it; re-ported at 0.10.0), `src/program/gpu_select.cpp` (the refusal hint), `src/prefill/mmq/mmq_common.cuh` (floor 7.5), the guarded kernels in `src/prefill/mmq/mma.cuh`, `src/models/qwen4exp/kernels/q80_vhead.cu`, `src/kernels/cuda/gdn_window.cu`, `src/kernels/cuda/expert_tile.cuh` |
| Window rows floor (live on the server since 12-08, `--exp window_rows=16`) | a floor under serve's batch-window rows, at most `kVerifyDmMaxRows`, `kDmCap / k` and the slots' whole windows; logged at start. Absent or 0: unchanged | `--exp window_rows=N` | `src/models/qwen4exp/load/cache_size.cpp` (re-ported at 0.8.0: the floor goes after `auto_window_rows` in the rewritten sizing; applies unchanged at 0.10.0) |
| Empty request / default max_tokens | serve: a request with no or empty `messages` is a 400 (`/v1/chat/completions`, `/v1/messages`); a request naming no max_tokens gets `BASALT_DEFAULT_MAX_TOKENS` (also `/v1/completions`) | `BASALT_DEFAULT_MAX_TOKENS=N` (environment; 0/unset = the rest of the context) | `serve/handler_body.py`, `serve/handler_chat.py` (upstream 0.10.0 still treats absent `messages` as an empty list) |
| Tests | `gpu_select_test` covers an sm_75 card: never main, never tensor, a peer only with `BASALT_PEER_TURING`; a split takes it at choose_gpus; Muse Glimmer refuses it before `p/dense-split-turing` and takes it there (`split_older_min` 75) | none | `tests/program/gpu_select_test.cpp` |
| Dense split on an older card (`p/dense-peer-split`, 12-19) | Muse Glimmer's `--gpu-mode split` takes an sm_89/86/80 card after the main card (5060 Ti + 3070 Ti): decode windows on cp.async twins of the NVFP4 window kernels, planned as the main card; prompt chunks A16 (bf16 rows, cuBLAS); layers divided by free VRAM. `p/dense-split-turing` (12-20) adds an sm_75 card (f16 k8 mma, synchronous copies, a software barrier, three-stage window products; f16 cuBLAS prompts; `split_older_min` 75) and the opt-in A8 prompt products on MMQ (`BASALT_GLIMMER_OLDER_A8=1`) | `GpuModes::split_older` (model); the peer build flags | `src/kernels/cuda/window_gemm*`, `include/basalt/kernels/narrow_bf16.cuh`, `src/models/museglimmer/{kernels/attn_prompt.cu,kernels/glue.cu,prompt.*,split*,adapter.cpp}`, `src/program/{gpu_select.cpp,cli/gpu.cpp}`, `cmake/{core_libs,cpu_prefill_libs}.cmake` (`BASALT_SPLIT_OLDER_ARCH_FLAGS`: the peer flags; sm_75 too on `p/dense-split-turing`); design: notes/llm/2026-12-19-basalt-dense-peer-split-design.md |

## Dropped at this rebase (v0.10.0)

None. v0.8.0 to v0.10.0 added no sm_75 peer, no floor under the window rows and no refusal of an empty request.

## Dropped at the rebase onto v0.8.0

| Patch | Why |
| --- | --- |
| sm_86 peer (`-DPEER_ADA=ON` built sm_86 instead of sm_89) | upstream e417b8c57 (#442) has `-DPEER_AMPERE=ON`: sm_86 and sm_80, independent of `-DPEER_ADA=ON`, one list of peer arch flags for every peer source, the peer's share of the LM head built for the peer, and the MMQ floor at 8.0. It is the same job. **Build flag change: `-DPEER_AMPERE=ON` for the RTX 3070 Ti** |
| sm_89 added to the fork's `PEER_ADA` | upstream's `-DPEER_ADA=ON` is sm_89 again, as upstream always had it |
| R5 (`kVerifyDmPeerRows`, 16-row peer rings) | upstream now gives a peer the same windows as one card: its expert groups run in tiles of `kDmTileEnt` entries, `kVerifyDmMaxRows` is 32 for both, and `auto_window_rows` has no peer special case. The 12-row cap R5 lifted is gone. Upstream PR #2448 (verify window takes 32 rows) is open and not taken. The startup line no longer says "windows of up to N rows" |
| tests: gpu_select_test expects the fork's peer texts, and the unused-cards warning | upstream's test already expects its own `PEER_ADA` / `PEER_AMPERE` texts; the fork's two test patches had followed the fork's sm_86-in-PEER_ADA build |

Operator-visible changes from `p/rebase-072` (still true at 0.10.0): build the 3070 Ti peer with `-DPEER_AMPERE=ON` (not `-DPEER_ADA=ON`; add
`-DPEER_ADA=ON` only for an sm_89 card, `-DPEER_TURING=ON` only for an sm_75 card). Upstream now keeps an older peer off the prompt
path: it takes the experts and no prompt layers (qwen4exp's prompt split is off with a reason on such a card; qwen35's refuses it).
Windows are as wide as one card's (up to 32 rows) beside a peer.

Dropped at the earlier rebase onto `3ad16e701` (patches over 0.7.1): phase temperature (upstream has `--thinking-temperature` /
`--temperature`), peer512 (upstream #1879), full draft windows (upstream #1681), concurrent read (upstream #1397), and the older
main card (`-DMAIN_OLDER=86;89`, `--exp older_paths`, `--exp older_mtp`; not carried).

The model pack (`.basalt` file) is given separately; its path is the first argument of `bin/basalt serve`.

## Windows 10/11 (VS 2022, CUDA 13)

Needs: Visual Studio 2022 with the C++ workload (MSVC 19.44), CUDA Toolkit 13.0 (13.0.2 is what upstream's CI uses),
CMake 3.24+, Ninja (VS ships both), Python 3.12, Git, and a current NVIDIA driver (R580 or newer).

From an "x64 Native Tools Command Prompt for VS 2022":

```bat
git clone -b p/rebase-0100 https://github.com/DKoelzer01/basalt-dkoelzer-fork basalt
cd basalt
```

RTX 5070 (sm_120, the normal build):

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
cmake --build build -j
```

The executables land in `bin\`. The build's `python_env` target makes `.venv` with `uv sync` (upstream's; no requirements.txt since 0.8). By hand, once:

```bat
uv sync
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
git clone -b p/rebase-0100 https://github.com/DKoelzer01/basalt-dkoelzer-fork basalt && cd basalt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp          # RTX 50 main card
#   second card beside an RTX 50 main card (--gpu 0,1 --gpu-mode peer): -DPEER_AMPERE=ON for an RTX 30 (sm_86; upstream's),
#   -DPEER_ADA=ON for an RTX 40 (sm_89; upstream's), -DPEER_TURING=ON for an RTX 20 (sm_75; the fork's). They combine.
cmake --build build -j
uv sync                                                          # .venv; the build's python_env target also runs it
bin/basalt serve /path/to/model.basalt --kv int8 --max-context 65536 --drafter dflash2
```

## Checks

No fork CI: the Windows build check (`.github/workflows/fork-windows.yml`) was not carried past `p/rebase-072`. Upstream's own
workflows are unchanged. Builds and the CPU tests are run by hand (`-DBUILD_TESTING=ON`, `ctest -L cpu`).

## At the next rebase: upstream PR #2448 (verify window 32 rows)
Still open on 12-19 (not in v0.10.0). As of 12-12, #2448 (head e022f2c9d) hangs every first verify window at layer 1 when the device-planned tail runs (experts
outside VRAM) with 3+ slots: e4ba2864f caps dm_rows_ at kDmMixMaxT (24) below the verifier's window (30-32 rows). Our fix is
e24068be7 on p/rebase-073-pr2448-dmrows (dm_rows_ = min(max_t_, rows); gs_init keeps the mixer whole past kDmMixMaxT),
posted upstream: https://github.com/jesdga95/basalt/pull/2448#issuecomment-7662198975. If #2448 is merged without it, carry
e24068be7 here, and gate the rebase with a 4-slot request on one card (--gpu 0), which hangs without it.
