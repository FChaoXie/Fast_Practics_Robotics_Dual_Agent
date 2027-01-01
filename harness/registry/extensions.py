"""Fourth extension level. Only inert data crosses the isolated package boundary."""
from __future__ import annotations

from email.parser import BytesParser
import hashlib
from zipfile import ZipFile
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from harness.runtime.cell import ROOT


def _normalize(req):
    # No URLs, pip options, VCS sources, environment markers or source builds.
    if not isinstance(req, str) or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9_.-]*(?:==[a-zA-Z0-9][a-zA-Z0-9_.+!-]*)?", req):
        raise ValueError("Use distribution or distribution==version")
    return req


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(cmd, directory, env, timeout):
    result = subprocess.run(cmd, cwd=directory, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout)
    if result.returncode:
        raise RuntimeError("Wheel resolution failed. Check compatibility, version and availability.")


def _stage(packages, folder, env, source, offline, hashes):
    wheels, target = folder / "wheels", folder / "modules"
    wheels.mkdir()
    pip = [sys.executable, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check",
           "--no-input", "--no-cache-dir"]
    # Resolve with --no-deps so a transitive URL or sdist is never followed by pip.
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name, parse_wheel_filename
    download = pip + ["download", "--no-deps", "--only-binary=:all:", "--dest", str(wheels)]
    queue = [Requirement(p) for p in packages]
    versions, selected = {}, {}
    if hashes:
        for filename in hashes:
            name, version, *_ = parse_wheel_filename(filename)
            versions[name] = version
    while queue:
        req = queue.pop(0)
        if req.url or req.extras:
            raise ValueError("Package URL and extra dependencies are unsupported")
        key = canonicalize_name(req.name)
        if key in selected:
            if selected[key] not in req.specifier:
                raise ValueError(f"Conflicting dependency for {key}. Specify compatible versions explicitly.")
            continue
        if len(selected) >= 64:
            raise ValueError("Too many dependencies for a package worker")
        if key in versions:
            if versions[key] not in req.specifier:
                raise ValueError(f"Locked version mismatch for {key}")
            req = Requirement(f"{key}=={versions[key]}")
        before = set(wheels.iterdir())
        if source.is_dir():
            try:
                _run(download + ["--no-index", "--find-links", str(source), str(req)], folder, env, 60)
            except RuntimeError:
                if offline:
                    raise
        if set(wheels.iterdir()) == before:
            if offline:
                raise RuntimeError("No compatible offline wheel")
            _run(download + ["--index-url", "https://pypi.org/simple", str(req)], folder, env, 120)
        wheel, = set(wheels.iterdir()) - before
        name, version, *_ = parse_wheel_filename(wheel.name)
        if name != key or version not in req.specifier:
            raise ValueError("Unexpected wheel identity")
        selected[key] = version
        with ZipFile(wheel) as archive:
            metadata, = [i for i in archive.infolist() if i.filename.endswith(".dist-info/METADATA")]
            if metadata.file_size > 2**22:
                raise ValueError("Wheel metadata too large")
            info = BytesParser().parsebytes(archive.read(metadata))
            for entry in info.get_all("Requires-Dist", []):
                child = Requirement(entry)
                if child.marker is None or child.marker.evaluate({"extra": ""}):
                    child.marker = None
                    queue.append(child)
    locked = {p.name: _digest(p) for p in sorted(wheels.glob("*.whl"))}
    if not locked or (hashes is not None and locked != hashes):
        raise ValueError("Wheel set does not match supplied SHA-256 digests")
    _run(pip + ["install", "--no-index", "--only-binary=:all:", "--no-deps", "--no-compile",
                "--target", str(target), *[str(wheels / file) for file in locked]], folder, env, 60)
    return target, locked


def invoke_package(packages, entrypoint, args=(), kwargs=None, *, hashes=None, source=None, offline=False):
    if isinstance(packages, str):
        packages = [packages]
    if not isinstance(packages, list) or not packages:
        raise ValueError("Specify at least one distribution")
    packages = [_normalize(item) for item in packages]
    if not isinstance(entrypoint, str) or not re.fullmatch(
            r"[A-Za-z]\w*(?:\.[A-Za-z]\w*)*:[A-Za-z]\w*", entrypoint):
        raise ValueError("Expected module:public_function")
    if not isinstance(args, (list, tuple)) or (kwargs is not None and not isinstance(kwargs, dict)):
        raise ValueError("Use positional args and keyword kwargs")
    # Known dense resize requests can exceed the isolated worker's 1 MiB file
    # limit even with single-digit channels. Do this before resolving packages.
    if entrypoint in ("scipy.ndimage:zoom", "scipy.ndimage.interpolation:zoom"):
        import numpy as np
        source_data = args[0] if args else (kwargs or {}).get("input")
        factor = args[1] if len(args) > 1 else (kwargs or {}).get("zoom")
        if source_data is not None and factor is not None:
            shape = np.shape(source_data)
            if len(shape) == 3 and shape[-1] == 3:
                scales = [factor] * len(shape) if isinstance(factor, (int, float)) else factor
                if isinstance(scales, (tuple, list)) and len(scales) == len(shape):
                    import math
                    projected = math.prod(round(n * f) for n, f in zip(shape, scales))
                    if projected * 3 > 1024 ** 2:
                        raise ValueError("package_output_too_large: use inspect_image crop_xyxy and scale")
    if entrypoint in ("scipy.ndimage:affine_transform", "scipy.ndimage.interpolation:affine_transform"):
        import math
        shape = args[3] if len(args) > 3 else (kwargs or {}).get("output_shape")
        if (isinstance(shape, (list, tuple)) and all(isinstance(n, int) and n > 0 for n in shape)
                and math.prod(shape) * 2 > 1024 ** 2):
            raise ValueError("package_output_too_large: use inspect_image crop_xyxy and scale")
    request = dict(entrypoint=entrypoint, args=args, kwargs=kwargs or {})
    raw = json.dumps(request, default=lambda x: x.tolist(), allow_nan=False).encode()
    source = Path(source or ROOT / ".vendor" / "wheels").resolve()
    with tempfile.TemporaryDirectory(prefix="fpma-wheel-") as temp:
        folder = Path(temp)
        env = dict(HOME=temp, PATH=os.defpath, PIP_CONFIG_FILE=os.devnull, TMPDIR=temp,
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        modules, lock = _stage(packages, folder, env, source, offline, hashes)
        cmd = [sys.executable, "-I", "-S", str(Path(__file__).with_name("_wheel_worker.py")), str(modules)]
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            result = subprocess.run(cmd, input=raw, cwd=temp, env=env, timeout=15, stdout=out, stderr=err)
            if result.returncode:
                err.seek(0)
                detail = err.read(4096).decode(errors="replace")[-450:]
                if "File too large" in detail or out.tell() >= 1024 ** 2:
                    raise ValueError("package_output_too_large: reduce output or use inspect_image")
                raise RuntimeError("Package worker failed: " + detail)
            out.seek(0)
            value = json.load(out)
            json.dumps(value, allow_nan=False)
    return dict(result=value, entrypoint=entrypoint, wheels=lock, gaps=[])


def register(catalog):
    @catalog.register("package_call", context=True)
    def package_call(ctx, packages, entrypoint, args=(), kwargs=None, hashes=None):
        """Resolve binary packages, run module:public_function once in isolation. JSON args/kwargs, returns result and SHA-256 wheel lock. Output limit 1 MiB. Use inspect_image for zoom. No device operations."""
        cfg = ctx.cell.config.get("packages", {})
        source = cfg.get("wheelhouse")
        if source:
            source = Path(ctx.cell.config.get("directory", ROOT)) / source
        result = invoke_package(packages, entrypoint, args, kwargs, hashes=hashes,
                                source=source, offline=cfg.get("offline", False))
        ctx.event("package_result", entrypoint=entrypoint, wheels=result["wheels"])
        return result
