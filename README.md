# USBAI-Cyber-Capstone

Source is the x86-64 Linux tree. Source_ARM targets ARM64 and has an unresolved
dependency lock mismatch. The archived demo requires additional caches.
Only setup should download assets. Runtime menus use installed models.
This application can execute commands. Offline library flags do not prevent
network access or host writes by subprocesses.

```bash
# First preparation (internet required for missing assets):
bash Source/setup.sh
# Everyday use after setup:
bash Source/launch.sh
```

The startup menu offers offline GGUF fit selection, default/manual launch, and then opens
the original application menu. Choose its option 1 to begin chat. The configured default folder is `Source/models/3) medium/`.
See [application instructions](Source/README.md) and
[validation results and local runtime limitations](Source/VALIDATION.md).
