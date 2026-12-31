"""Download fixed local checkpoints. No dependency on the robot runtime."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MDM_REVISION = "f3a237e434ae987bc38281476d6cfb5df3e4d739"
MODELS = {
    "lingbot-depth": (
        "robbyant/lingbot-depth-pretrain-vitl-14", "8a4b1682b966eced55a0edf5d2d8ac9b0db50740",
        "6ab1da5822e4fea712202616d1f3b683ce4b2f7f82ea58fb3f5ebd7cfae9c0e0",
        ("model.pt",),
    ),
    "sam3": (
        "facebook/sam3", "3c879f39826c281e95690f02c7821c4de09afae7",
        "6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a",
        ("model.safetensors", "config.json", "processor_config.json", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"),
    ),
}

# Companion files of the pinned facebook/sam3 revision.
SAM3_FILES = {
    "config.json": "4616385e4b21f2e5e22c875b65679185cbccfa95de42542b9166f7dc3d57160f",
    "processor_config.json": "6420cf2671fa9309ea95bc0144a8b9861666d1c5f43c8db09e410dacda974fce",
    "tokenizer_config.json": "39670ad98457fe8f14ca59f6bb74591e9fc850974380a63993e5b8ffc865baa2",
    "special_tokens_map.json": "2cdb3b8331a60c92fc1e55a13e9fd61fd2293c5a51275fdcccd62b780052530e",
    "merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    "vocab.json": "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
    "tokenizer.json": "6d9109cc838977f3ca94a379eec36aecc7c807e1785cd729660ca2fc0171fb35",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check(name, root):
    """Report missing files without touching network, cache or devices."""
    _, _, expected, files = MODELS[name]
    folder = root / name
    missing = [f for f in files if not (folder / f).is_file() or not (folder / f).stat().st_size]
    bad_hash = [f for f in files if f not in missing
                and sha256(folder / f) != (expected if f == files[0] else SAM3_FILES[f])]
    if missing:
        print(name, "missing", ", ".join(missing), file=sys.stderr)
    if bad_hash:
        print(name, "SHA-256 mismatch", ", ".join(bad_hash), file=sys.stderr)
    if missing or bad_hash:
        return False
    print(f"{name}  SHA-256 OK  {folder / files[0]}")
    return True


def import_file(source, dest, expected):
    """Copy only explicitly selected files. A browser download may still be partial."""
    if not source.is_file():
        raise FileNotFoundError(source.name)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / dest.name
        shutil.copyfile(source, staged)
        if sha256(staged) != expected:
            raise ValueError(f"SHA-256 mismatch for {dest.name}")
        staged.replace(dest)


def install_mdm(archive, vendor):
    """Extract the official pinned source ZIP without overwriting an existing checkout."""
    dest = vendor / "lingbot-depth"
    if dest.exists():
        raise FileExistsError("MDM source directory already exists")
    vendor.mkdir(parents=True, exist_ok=True)
    prefix = f"lingbot-depth-{MDM_REVISION}/"
    with ZipFile(archive) as src, tempfile.TemporaryDirectory(dir=vendor) as tmp:
        stage = Path(tmp) / "source"
        for member in src.infolist():
            if not member.filename.startswith(prefix) or member.is_dir():
                continue
            name = member.filename[len(prefix):]
            if name not in ("LICENSE", "LEGAL.md", "README.md", "examples/0/rgb.png",
                            "examples/0/intrinsics.txt", "examples/0/raw_depth.png") and not name.startswith("mdm/"):
                continue
            if ".." in Path(name).parts or "\\" in name:
                raise ValueError("Invalid ZIP path")
            target = stage / name
            target.parent.mkdir(exist_ok=True, parents=True)
            with src.open(member) as stream, target.open("xb") as handle:
                shutil.copyfileobj(stream, handle)
        if not (stage / "mdm/model/v2.py").is_file() or not (stage / "LICENSE").is_file():
            raise ValueError("Expected pinned LingBot-Depth source archive")
        stage.rename(dest)
    print("MDM", dest)


def download(name, root, source=None):
    repo, revision, expected, files = MODELS[name]
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    for filename in files:
        dest = folder / filename
        digest = expected if filename == files[0] else SAM3_FILES[filename]
        if dest.is_file() and sha256(dest) == digest:
            continue
        if source is not None:
            base = source / name if (source / name).is_dir() else source
            import_file(base / filename, dest, digest)
            continue
        from huggingface_hub import hf_hub_download

        # Keep interrupted downloads out of the model loader's search path.
        staging = folder / ".download"
        src = Path(hf_hub_download(repo_id=repo, filename=filename, revision=revision,
                                    local_dir=staging, force_download=(staging / filename).exists()))
        if sha256(src) != digest:
            raise ValueError(f"SHA-256 mismatch for {name}/{filename}")
        src.replace(dest)
    print(f"{name}  SHA-256 OK  {folder / files[0]}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download vision models and reuse verified local weights.")
    parser.add_argument("--model", choices=(*MODELS, "both"), default="both")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify SHA-256 hashes of local weights and supporting files offline")
    mode.add_argument("--from-dir", type=Path, help="Import from a local directory without downloading missing files")
    parser.add_argument("--mdm-zip", type=Path, help="Also install the pinned version of LingBot-Depth from its official source ZIP")
    options = parser.parse_args(argv)
    if options.check and options.mdm_zip:
        parser.error("--check cannot install MDM")
    choice = options.model
    root = Path(os.environ.get("HARNESS_MODEL_ROOT", ROOT / "models"))
    failed = False
    if options.mdm_zip:
        try:
            install_mdm(options.mdm_zip, ROOT / ".vendor")
        except Exception as exc:
            failed = True
            print(f"MDM installation failed ({type(exc).__name__}). Check the source version and existing installation directory.", file=sys.stderr)
    for name in MODELS if choice == "both" else [choice]:
        try:
            if options.check:
                if not check(name, root):
                    failed = True
            else:
                download(name, root, options.from_dir)
        except Exception as exc:
            failed = True
            if isinstance(exc, ModuleNotFoundError):
                message = f"missing dependency {exc.name}"
            elif options.from_dir and isinstance(exc, FileNotFoundError):
                message = f"missing local file {exc}"
            elif type(exc).__name__ == "GatedRepoError":
                message = "confirm Hugging Face access for this model and run hf auth login"
            elif type(exc).__name__ == "LocalEntryNotFoundError":
                message = "file unavailable remotely and in the local cache. Check connectivity and model access."
            elif isinstance(exc, ValueError) and str(exc).startswith("SHA-256 mismatch"):
                message = "SHA-256 mismatch. Downloaded files were not installed."
            else:
                message = type(exc).__name__
            print(f"Could not download {name}. {message}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
