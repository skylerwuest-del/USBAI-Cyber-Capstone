"""Setup-only model downloads. Runtime menus use models_menu exclusively."""
import json
from pathlib import Path
import re
import shutil
import urllib.parse
import urllib.request

from models_menu import select, selectable_names, set_model, shard_group
from setup import download, tls_context
from usb_core import ROOT, atomic_json, instance_lock


def parse_url(url):
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme != "https" or parsed.hostname != "huggingface.co" or parsed.username or parsed.password:
        raise ValueError("Use an https://huggingface.co/owner/repository URL")
    parts = [urllib.parse.unquote(p) for p in parsed.path.strip("/").split("/")]
    if len(parts) < 2 or any(p in ("", ".", "..") or "/" in p for p in parts[:2]):
        raise ValueError("Missing or invalid repository owner/name")
    repo = "/".join(parts[:2])
    if len(parts) == 2:
        return repo, "main", ""
    if len(parts) >= 4 and parts[2] == "tree":
        return repo, parts[3], ""
    if len(parts) >= 5 and parts[2] in ("blob", "resolve"):
        filename = "/".join(parts[4:])
        if not filename.lower().endswith(".gguf") or any(p in (".", "..", "") for p in parts[4:]):
            raise ValueError("The file URL must point to a .gguf model")
        return repo, parts[3], filename
    raise ValueError("Use a repository URL or a direct GGUF blob/resolve URL")


def metadata(repo, revision):
    endpoint = "https://huggingface.co/api/models/" + urllib.parse.quote(repo, safe="/")
    endpoint += "/revision/" + urllib.parse.quote(revision, safe="") + "?blobs=true"
    with urllib.request.urlopen(endpoint, context=tls_context(), timeout=30) as response:
        return json.load(response)


def find_gguf_repositories(repo):
    """Find conversion candidates; the user explicitly chooses the publisher."""
    owner, name = repo.split("/", 1)
    query = urllib.parse.urlencode({"search": name, "filter": "gguf",
                                    "sort": "downloads", "direction": -1, "limit": 50})
    endpoint = "https://huggingface.co/api/models?" + query
    with urllib.request.urlopen(endpoint, context=tls_context(), timeout=30) as response:
        results = json.load(response)
    # Exclude similarly named larger models and fine-tunes. Search results are
    # candidates, not proof of provenance or runtime/tool compatibility.
    candidates = []
    for item in results:
        identifier = item.get("id", "")
        try:
            candidate, _, _ = parse_url("https://huggingface.co/" + identifier)
        except ValueError:
            continue
        if identifier != candidate:
            continue
        model_name = candidate.split("/", 1)[1].lower()
        if model_name in (name.lower(), name.lower() + "-gguf", name.lower() + "_gguf"):
            candidates.append(candidate)
    return sorted(set(candidates), key=lambda value: (value.split("/")[0] != owner,
                                                      candidates.index(value)))


def pull(url=None, *, discover=True):
    url = url or input("Hugging Face repository or GGUF URL: ").strip()
    repo, revision, filename = parse_url(url)
    print("Looking up public GGUF files in " + repo + "...", flush=True)
    info = metadata(repo, revision)
    files = {f["rfilename"]: f for f in info["siblings"] if f["rfilename"].lower().endswith(".gguf")}
    if not files:
        if filename:
            raise ValueError("GGUF file not found at this repository revision")
        if not discover:
            raise ValueError("The selected conversion repository has no GGUF files. Try another publisher.")
        print("This repository has no GGUF files. This download option needs a GGUF conversion.")
        print("Searching for matching GGUF repositories...", flush=True)
        candidates = find_gguf_repositories(repo)
        if not candidates:
            raise ValueError("No matching GGUF repositories found. Paste a GGUF repository or file URL instead.")
        print("Check the publisher/model card before choosing; conversions may be community uploads.")
        choice = select(candidates, "GGUF conversion candidates for " + repo)
        if choice is None:
            return
        return pull("https://huggingface.co/" + candidates[choice], discover=False)
    if not filename:
        names, labels = [], []
        for name in selectable_names(files):
            try:
                group = shard_group(name, files)
            except ValueError:
                print('Skipping incomplete split model: ' + name)
                continue
            names.append(name)
            size = sum(files[part].get("size", 0) for part in group)
            labels.append(name + " (" + format(size / 1e9, ".2f") + " GB total; " + str(len(group)) + " file(s))")
        if not names:
            raise ValueError("No complete GGUF files available")
        choice = select(labels, "Available GGUF models")
        if choice is None:
            return
        filename = names[choice]
    if filename not in files:
        raise ValueError("GGUF file not found at this repository revision")
    group = shard_group(filename, files)
    pinned = info["sha"]
    identifier = repo.replace("/", "--") + "--" + pinned[:12]
    dest = ROOT / "models" / identifier
    dest.mkdir(parents=True, exist_ok=True)
    required = sum(files[name].get("size", 0) for name in group)
    if shutil.disk_usage(ROOT).free < required + 100 * 1024 * 1024:
        raise RuntimeError("Not enough free USB space for this download")
    print("Downloading " + str(len(group)) + " file(s) onto USB. Revision: " + pinned, flush=True)
    receipts = []
    with instance_lock(ROOT / "state" / "runner.lock"):
        for name in group:
            f = files[name]
            lfs = f.get("lfs", {})
            digest = lfs.get("sha256")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Hugging Face did not provide a SHA-256 for " + name)
            # Preserve subdirectories and reject traversal supplied by repository metadata.
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid repository filename")
            asset = {"url": "https://huggingface.co/" + urllib.parse.quote(repo, safe="/") + "/resolve/" + pinned + "/" + urllib.parse.quote(name, safe="/"),
                     "sha256": digest, "size": f["size"]}
            download(asset, dest / relative)
            receipts.append(dict(asset, file=name))
        atomic_json(dest / "source.json", {"repository": repo, "revision": pinned, "files": receipts})
        set_model(dest / group[0])
    print("Model downloaded and selected. Its license is on the Hugging Face repository page.")
    return dest / group[0]


if __name__ == '__main__':
    try:
        pull()
    except (OSError, ValueError, RuntimeError, EOFError) as exc:
        raise SystemExit('Model setup failed: ' + str(exc))
