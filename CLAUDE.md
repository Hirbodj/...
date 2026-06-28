# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Repository overview

This repository is an archive holding the **Goldberg Steam Emulator v0.2.5**,
distributed as two zip files at the repo root rather than as an extracted tree:

- `goldberg_emulator-0.2.5.zip` — the full **source code** (CMake/Makefile
  project, C++). This is the upstream project tree, including `README.md`,
  build scripts, `dll/` sources, `detours/`, protobuf definitions, and the
  various `Readme_*.txt` docs.
- `Goldberg_Lan_Steam_Emu_v0.2.5.zip` — a **prebuilt binary release** bundle
  (Windows `.dll`s and Linux `.so` libraries, the `lobby_connect` tools,
  experimental builds, and a `Readme.txt`).

The Goldberg Steam Emulator is an LGPLv3+ open-source reimplementation of the
Steam API that lets games run in single-player or over LAN without the Steam
client (for games with no DRM that use Steam only for online features).

## Working with this repo

Because the project ships as zip archives, you usually need to extract before
inspecting or building:

```sh
# Inspect contents without extracting
unzip -l goldberg_emulator-0.2.5.zip
unzip -p goldberg_emulator-0.2.5.zip goldberg_emulator-0.2.5/README.md

# Extract the source
unzip goldberg_emulator-0.2.5.zip
cd goldberg_emulator-0.2.5
```

If you extract an archive, do **not** commit the extracted tree unless asked —
the repo intentionally tracks only the zip files. Keep extracted output out of
version control (or work in a scratch directory).

## Building (from the extracted source)

Dependency: `protobuf-lite` (dev package) plus the protobuf compiler.

- **Linux:** install protobuf-lite + protoc, then run `make` (add `-jN` to
  parallelize). See `build_linux.sh` / `build_steamos.sh`.
- **Windows:** use the `build_win_*.bat` scripts (release, experimental,
  lobby_connect, find_interfaces) after setting up protobuf via
  `build_set_protobuf_directories.bat`.

See the in-archive `README.md`, `Readme_release.txt`, and
`Readme_experimental.txt` for full build and usage details.

## Conventions

- Contributions to the core (non-experimental) emulator must build and behave
  correctly on **both Linux and Windows**. Accurate Steam API behavior takes
  priority over making any single game work — inaccurate behavior may fix one
  game while breaking others.
- Upstream project license is **LGPLv3+**.

## Notes for Claude

- The active development branch for this work is
  `claude/install-superpowers-plugin-25hryp`. Develop, commit, and push there.
- Treat the two zips as binary artifacts; prefer `unzip -l` / `unzip -p` to
  peek inside rather than extracting into the tracked tree.
