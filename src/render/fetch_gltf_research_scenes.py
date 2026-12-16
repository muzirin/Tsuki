"""Fetch open-source glTF 2.0 research indoor scenes from ErfanMo77/gltf-research-scenes.

Downloads `<sc>_core.gltf` (or `<sc>_extended.gltf`), LICENSE.txt, and every
referenced buffer/image asset via `media.githubusercontent.com` + `aria2c` while
preserving exact repository relative paths (`scenes/...`) so Blender imports clean.

Usage:
  python -m src.render.fetch_gltf_research_scenes --out-dir assets/scenes/gltf_research \
      --scenes bathroom bathroom2 breakfast-room kitchen living-room living-room-2 modern-hall staircase veach-ajar
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import subprocess
import urllib.parse
import urllib.request

REPO = "ErfanMo77/gltf-research-scenes"
RAW_BASE = f"https://raw.githubusercontent.com/{REPO}/main"
MEDIA_BASE = f"https://media.githubusercontent.com/media/{REPO}/main"
API_BASE = f"https://api.github.com/repos/{REPO}/contents"


def _fetch_bytes(url: str, timeout: int = 20) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": "HiT-NeuralGI-Fetcher/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except Exception:
        return None


def _resolve_gltf_repo_path(scene_name: str) -> str:
    stem = scene_name.replace("-", "_")
    candidates = [
        f"scenes/{scene_name}/gltf/{stem}_core.gltf",
        f"scenes/{scene_name}/gltf/{scene_name}_core.gltf",
        f"scenes/{scene_name}/gltf/{stem}_extended.gltf",
        f"scenes/{scene_name}/gltf/{scene_name}_extended.gltf",
    ]
    for c in candidates:
        data = _fetch_bytes(f"{RAW_BASE}/{c}")
        if data is not None and data.lstrip().startswith(b"{"):
            return c
    api_raw = _fetch_bytes(f"{API_BASE}/scenes/{scene_name}/gltf")
    if api_raw:
        items = json.loads(api_raw.decode("utf-8"))
        for suffix in ("_core.gltf", "_extended.gltf", ".gltf"):
            for it in items:
                name = it.get("name", "")
                if name.endswith(suffix):
                    return it["path"]
    raise RuntimeError(f"Could not locate .gltf for scene {scene_name}")


def fetch_scene(scene_name: str, out_dir: str) -> str:
    out_abs = os.path.abspath(out_dir)
    gltf_rel = _resolve_gltf_repo_path(scene_name)
    gltf_abs = os.path.join(out_abs, gltf_rel)
    os.makedirs(os.path.dirname(gltf_abs), exist_ok=True)

    gltf_bytes = _fetch_bytes(f"{RAW_BASE}/{gltf_rel}", timeout=30)
    if gltf_bytes is None:
        raise RuntimeError(f"Failed downloading {gltf_rel}")
    with open(gltf_abs, "wb") as f:
        f.write(gltf_bytes)

    lic_rel = f"scenes/{scene_name}/source/LICENSE.txt"
    lic_bytes = _fetch_bytes(f"{RAW_BASE}/{lic_rel}")
    if lic_bytes:
        lic_abs = os.path.join(out_abs, lic_rel)
        os.makedirs(os.path.dirname(lic_abs), exist_ok=True)
        with open(lic_abs, "wb") as f:
            f.write(lic_bytes)

    gltf_doc = json.loads(gltf_bytes.decode("utf-8"))
    gltf_dir_rel = posixpath.dirname(gltf_rel)
    raw_uris = [b.get("uri", "") for b in gltf_doc.get("buffers", [])] + [
        i.get("uri", "") for i in gltf_doc.get("images", [])
    ]

    asset_rels: list[str] = []
    seen = set()
    for u in raw_uris:
        if not u or u.startswith("data:"):
            continue
        u_dec = urllib.parse.unquote(u)
        rel = posixpath.normpath(posixpath.join(gltf_dir_rel, u_dec))
        if rel not in seen:
            seen.add(rel)
            asset_rels.append(rel)

    list_path = os.path.join(out_abs, f"_urls_{scene_name}.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        for rel in asset_rels:
            target_abs = os.path.join(out_abs, rel)
            if os.path.exists(target_abs) and os.path.getsize(target_abs) > 256:
                continue
            os.makedirs(os.path.dirname(target_abs), exist_ok=True)
            url = f"{MEDIA_BASE}/" + urllib.parse.quote(rel, safe="/")
            f.write(f"{url}\n  dir={out_abs}\n  out={rel}\n")

    if os.path.getsize(list_path) > 0:
        cmd = [
            "aria2c",
            "-j",
            "8",
            "-x",
            "4",
            "--max-tries=5",
            "--retry-wait=2",
            "--connect-timeout=15",
            "--timeout=60",
            "--allow-overwrite=true",
            "--auto-file-renaming=false",
            "--summary-interval=15",
            "-i",
            list_path,
        ]
        subprocess.run(cmd, check=True)
    print(f"[fetch_gltf_research] {scene_name}: gltf={gltf_abs} (assets={len(asset_rels)})")
    return gltf_abs


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--scenes", nargs="+", required=True)
    args = p.parse_args()

    manifest = {}
    for sc in args.scenes:
        try:
            gltf_path = fetch_scene(sc, args.out_dir)
            manifest[sc] = {"status": "ok", "gltf": gltf_path}
        except Exception as exc:
            print(f"[ERROR] {sc}: {exc}")
            manifest[sc] = {"status": "error", "error": str(exc)}

    out_manifest = os.path.join(os.path.abspath(args.out_dir), "fetch_manifest.json")
    with open(out_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("[fetch_gltf_research] Summary saved ->", out_manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
