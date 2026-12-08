# Demo 1 USB build contents

The table lists directories from the installed Demo 1 USB build. Paths are
relative to [the demo bundle](Make%20this%20into%20an%20IMG%20or%20paste%20to%20USB/).

| Directory | Contents in the installed build | Files in Git |
| --- | --- | --- |
| `airllm/` | Historical Python environment, caches, and model weights | — |
| `hermes/` | Hermes source, Python runtime, and installed dependencies | `installed.json` records the installed version and revision |
| `runtime/` | Local inference binaries and shared libraries | `ubuntu-libraries.json` records Ubuntu package versions and checksums |
| `toolkit/` | Installed command-line tools and their dependencies | [Portable diagnostics](Make%20this%20into%20an%20IMG%20or%20paste%20to%20USB/toolkit/portable-diagnostics/) and `licenses/` |
| `models/` | Directory for local model weights | — |
| `logs/`, `state/` | Session logs, job state, and generated files | — |
| `work/`, `workspace/` | Local working directories | — |
| `__pycache__/`, `System Volume Information/` | Python cache and volume metadata | — |

The dependency records describe the historical USB build. The active
application is maintained in [Source](../Source/) and [Source_ARM](../Source_ARM/).
