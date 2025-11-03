#!/usr/bin/env python3
"""
Reconstruct a 3D scene from a recorded session using the pycolmap bindings.

- Extracts still frames from the session video.
- Runs COLMAP sparse reconstruction via pycolmap.
- Optionally runs dense MVS (undistort -> PatchMatch -> fusion) and meshing.
- Emits a single canonical output file: result.ply

Adds Blender Photogrammetry Importer compatible workspace/model directories.

Examples:
  python tools/run_colmap_reconstruction.py /path/to/session --fps 2 --max-frames 600
  python tools/run_colmap_reconstruction.py /path/to/session --stage sparse
  python tools/run_colmap_reconstruction.py /path/to/session --stage fused
  python tools/run_colmap_reconstruction.py /path/to/session --gpus 0,1,2
  python tools/run_colmap_reconstruction.py /root/ --fps 10 --max-frames 60000 --single-camera
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import tempfile
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

try:  # pragma: no cover
    import pycolmap  # type: ignore
except ImportError:  # pragma: no cover
    pycolmap = None


# ------------------------------- small utilities -------------------------------

def set_if_has(obj, attr: str, value) -> None:
    if obj is None:
        return
    if hasattr(obj, attr):
        try:
            setattr(obj, attr, value)
        except Exception:
            pass


def find_video(session: Path) -> Path:
    video_ts = session / "video.ts"
    video_mp4 = session / "video.mp4"
    if video_ts.exists():
        return video_ts
    if video_mp4.exists():
        return video_mp4
    raise FileNotFoundError(f"No video.ts or video.mp4 in {session}")


def load_metadata(session: Path) -> Dict[str, object]:
    metadata_path = session / "metadata.json"
    if not metadata_path.exists():
        return {}
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def extract_intrinsics(metadata: Dict[str, object]) -> Optional[Tuple[float, float, float, float]]:
    """Return (fx, fy, cx, cy) if present."""
    matrix = metadata.get("camera_matrix")
    if isinstance(matrix, (list, tuple)):
        flat = [float(v) for v in matrix]
        if len(flat) == 9:
            fx, fy = flat[0], flat[4]
            cx, cy = flat[2], flat[5]
            return fx, fy, cx, cy
    if isinstance(matrix, dict):
        values = matrix.get("data") or matrix.get("values")
        if isinstance(values, (list, tuple)) and len(values) == 9:
            fx, fy = float(values[0]), float(values[4])
            cx, cy = float(values[2]), float(values[5])
            return fx, fy, cx, cy
    return None


def run_command(cmd: Sequence[str], cwd: Optional[Path] = None) -> None:
    printable = " ".join(str(c) for c in cmd)
    print(f"[run] {printable}")
    subprocess.run(cmd, cwd=cwd, check=True)


def run_command_capture(cmd: Sequence[str]) -> subprocess.CompletedProcess:
    printable = " ".join(str(c) for c in cmd)
    print(f"[run] {printable}")
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def ensure_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"Required tool '{name}' not found on PATH.")


def initialize_database(database_path: Path) -> None:
    if database_path.exists():
        database_path.unlink()
    if database_path.parent != Path("/tmp"):
        database_path.parent.mkdir(parents=True, exist_ok=True)
    database_path.touch()


def extract_frames(video: Path, images_dir: Path, fps: float, max_frames: Optional[int], quality: int) -> None:
    ensure_tool("ffmpeg")
    images_dir.mkdir(parents=True, exist_ok=True)
    frame_pattern = images_dir / "frame_%06d.jpg"
    cmd = [
        "ffmpeg",
        "-hide_banner", "-loglevel", "warning",
        "-i", str(video),
        "-vf", f"fps={fps:.4f}",
        "-qscale:v", str(quality),
        "-pix_fmt", "yuv420p",
    ]
    if max_frames is not None:
        cmd += ["-vframes", str(max_frames)]
    cmd.append(str(frame_pattern))
    run_command(cmd)
    images = sorted(images_dir.glob("frame_*.jpg"))
    if len(images) < 2:
        raise RuntimeError("Not enough frames extracted for COLMAP (need at least 2).")
    print(f"Extracted {len(images)} frames to {images_dir}")


# ------------------------------- GPU helpers -------------------------------

def _gpu_list_from_env() -> Optional[str]:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not vis:
        return None
    tokens = [t.strip() for t in vis.split(",") if t.strip() != ""]
    if not tokens:
        return "0"
    return ",".join(str(i) for i in range(len(tokens)))


def _gpu_list_from_nvidia_smi() -> Optional[str]:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = run_command_capture(["nvidia-smi", "-L"]).stdout.strip().splitlines()
        gpus = [i for i, _ in enumerate(out)]
        return ",".join(str(i) for i in gpus) if gpus else None
    except Exception:
        return None


def resolve_gpu_indices(user_gpus: Optional[str], use_gpu: bool) -> Optional[str]:
    if not use_gpu:
        return None
    if user_gpus:
        return user_gpus
    return _gpu_list_from_env() or _gpu_list_from_nvidia_smi() or "0"


# ------------------------------- COLMAP pipeline -------------------------------

def format_camera_params(camera_model: str, intrinsics: Optional[Tuple[float, float, float, float]]):
    """Return both string and list encodings to cover pycolmap variants."""
    if intrinsics is None or camera_model.upper() != "PINHOLE":
        return None, None
    fx, fy, cx, cy = intrinsics
    return f"{fx},{fy},{cx},{cy}", [fx, fy, cx, cy]


def _safe_extract_features(
    database_path: Path,
    images_dir: Path,
    camera_mode,
    camera_model: str,
    reader_opts,
    device,
    sift_max_features: int,
    sift_peak_threshold: float,
    sift_edge_threshold: float,
    sift_first_octave: int,
    sift_upright: bool,
) -> None:
    # Build options
    extraction_kwargs = {}
    if hasattr(pycolmap, "FeatureExtractionOptions"):
        feat_opts = pycolmap.FeatureExtractionOptions()
        if hasattr(feat_opts, "sift") and feat_opts.sift is not None:
            set_if_has(feat_opts.sift, "max_num_features", sift_max_features)
            set_if_has(feat_opts.sift, "peak_threshold", sift_peak_threshold)
            set_if_has(feat_opts.sift, "edge_threshold", sift_edge_threshold)
            set_if_has(feat_opts.sift, "first_octave", sift_first_octave)
            set_if_has(feat_opts.sift, "upright", sift_upright)
        set_if_has(feat_opts, "max_num_features", sift_max_features)
        set_if_has(feat_opts, "peak_threshold", sift_peak_threshold)
        set_if_has(feat_opts, "edge_threshold", sift_edge_threshold)
        set_if_has(feat_opts, "first_octave", sift_first_octave)
        set_if_has(feat_opts, "upright", sift_upright)
        extraction_kwargs["extraction_options"] = feat_opts
    else:
        sift_opts = pycolmap.SiftExtractionOptions()
        set_if_has(sift_opts, "max_num_features", sift_max_features)
        set_if_has(sift_opts, "peak_threshold", sift_peak_threshold)
        set_if_has(sift_opts, "edge_threshold", sift_edge_threshold)
        set_if_has(sift_opts, "first_octave", sift_first_octave)
        set_if_has(sift_opts, "upright", sift_upright)
        extraction_kwargs["sift_options"] = sift_opts

    base = dict(
        database_path=str(database_path),
        image_path=str(images_dir),
        camera_model=camera_model,
        reader_options=reader_opts,
        device=device,
    )
    try:
        pycolmap.extract_features(**base, image_names=[], camera_mode=camera_mode, **extraction_kwargs)
    except TypeError:
        try:
            pycolmap.extract_features(**base, image_names=[], **extraction_kwargs)
        except TypeError:
            pycolmap.extract_features(**base, **extraction_kwargs)


# --- New-style matching helpers (FeatureMatchingOptions) with legacy fallback ---

def _build_feature_matching_options(use_gpu: bool, gpus: Optional[str]):
    if hasattr(pycolmap, "FeatureMatchingOptions"):
        m = pycolmap.FeatureMatchingOptions()
        # Optional multi-GPU index
        set_if_has(m, "gpu_index", gpus if (use_gpu and gpus) else None)
        return m
    return None  # triggers legacy pathway


def _build_two_view_geom_options():
    if hasattr(pycolmap, "TwoViewGeometryOptions"):
        return pycolmap.TwoViewGeometryOptions()
    return None


def _call_match_exhaustive(database_path: Path, device, use_gpu: bool, gpus: Optional[str]):
    # Prefer new signature
    m = _build_feature_matching_options(use_gpu, gpus)
    if m is not None and hasattr(pycolmap, "ExhaustivePairingOptions"):
        pairing = pycolmap.ExhaustivePairingOptions()
        tvg = _build_two_view_geom_options()
        try:
            pycolmap.match_exhaustive(
                database_path=str(database_path),
                matching_options=m,
                pairing_options=pairing,
                verification_options=tvg if tvg is not None else pycolmap.TwoViewGeometryOptions(),
                device=device,
            )
            return
        except TypeError:
            # Try without device kwarg
            pycolmap.match_exhaustive(
                database_path=str(database_path),
                matching_options=m,
                pairing_options=pairing,
                verification_options=tvg if tvg is not None else None,
            )
            return

    # Legacy fallback (older pycolmap): SiftMatchingOptions + matching_options/exhaustive
    if hasattr(pycolmap, "SiftMatchingOptions"):
        sift_match_opts = pycolmap.SiftMatchingOptions()
        set_if_has(sift_match_opts, "gpu_index", gpus if (use_gpu and gpus and hasattr(sift_match_opts, "gpu_index")) else None)
        try:
            # Older signatures usually accept 'sift_options' + 'matching_options'
            if hasattr(pycolmap, "ExhaustiveMatchingOptions"):
                ex_opts = pycolmap.ExhaustiveMatchingOptions()
                pycolmap.match_exhaustive(
                    database_path=str(database_path),
                    sift_options=sift_match_opts,
                    matching_options=ex_opts,
                    device=device,
                )
            else:
                pycolmap.match_exhaustive(
                    database_path=str(database_path),
                    sift_options=sift_match_opts,
                    device=device,
                )
        except TypeError:
            # Oldest: without device
            if hasattr(pycolmap, "ExhaustiveMatchingOptions"):
                ex_opts = pycolmap.ExhaustiveMatchingOptions()
                pycolmap.match_exhaustive(
                    database_path=str(database_path),
                    sift_options=sift_match_opts,
                    matching_options=ex_opts,
                )
            else:
                pycolmap.match_exhaustive(
                    database_path=str(database_path),
                    sift_options=sift_match_opts,
                )
        return

    # If neither new nor legacy options exist, last attempt with bare minimum
    pycolmap.match_exhaustive(database_path=str(database_path), device=device)


def _call_match_sequential(database_path: Path, device, use_gpu: bool, gpus: Optional[str]):
    # Prefer new signature
    m = _build_feature_matching_options(use_gpu, gpus)
    if m is not None and hasattr(pycolmap, "SequentialPairingOptions"):
        pairing = pycolmap.SequentialPairingOptions()
        # sensible default overlap for video if available
        set_if_has(pairing, "overlap", max(getattr(pairing, "overlap", 0), 5))
        tvg = _build_two_view_geom_options()
        try:
            pycolmap.match_sequential(
                database_path=str(database_path),
                matching_options=m,
                pairing_options=pairing,
                verification_options=tvg if tvg is not None else pycolmap.TwoViewGeometryOptions(),
                device=device,
            )
            return
        except TypeError:
            pycolmap.match_sequential(
                database_path=str(database_path),
                matching_options=m,
                pairing_options=pairing,
                verification_options=tvg if tvg is not None else None,
            )
            return

    # Legacy fallback
    if hasattr(pycolmap, "SiftMatchingOptions"):
        sift_match_opts = pycolmap.SiftMatchingOptions()
        set_if_has(sift_match_opts, "gpu_index", gpus if (use_gpu and gpus and hasattr(sift_match_opts, "gpu_index")) else None)
        try:
            if hasattr(pycolmap, "SequentialMatchingOptions"):
                seq_opts = pycolmap.SequentialMatchingOptions()
                set_if_has(seq_opts, "overlap", max(getattr(seq_opts, "overlap", 0), 5))
                pycolmap.match_sequential(
                    database_path=str(database_path),
                    sift_options=sift_match_opts,
                    matching_options=seq_opts,
                    device=device,
                )
            else:
                pycolmap.match_sequential(
                    database_path=str(database_path),
                    sift_options=sift_match_opts,
                    device=device,
                )
        except TypeError:
            if hasattr(pycolmap, "SequentialMatchingOptions"):
                seq_opts = pycolmap.SequentialMatchingOptions()
                set_if_has(seq_opts, "overlap", max(getattr(seq_opts, "overlap", 0), 5))
                pycolmap.match_sequential(
                    database_path=str(database_path),
                    sift_options=sift_match_opts,
                    matching_options=seq_opts,
                )
            else:
                pycolmap.match_sequential(
                    database_path=str(database_path),
                    sift_options=sift_match_opts,
                )
        return

    # Last resort
    pycolmap.match_sequential(database_path=str(database_path), device=device)


def run_pycolmap_pipeline_sparse(
    images_dir: Path,
    database_path: Path,
    sparse_dir: Path,
    camera_model: str,
    intrinsics: Optional[Tuple[float, float, float, float]],
    single_camera: bool,
    use_gpu: bool,
    gpus: Optional[str],
    matcher: str,
    sift_max_features: int,
    sift_peak_threshold: float,
    sift_edge_threshold: float,
    sift_first_octave: int,
    sift_upright: bool,
) -> Tuple[Path, "pycolmap.Reconstruction"]:
    if pycolmap is None:
        raise RuntimeError("pycolmap is required. Install it via 'pip install pycolmap'.")

    if not hasattr(pycolmap, "extract_features") or not hasattr(pycolmap, "incremental_mapping"):
        raise RuntimeError("Your pycolmap build lacks required bindings (extract_features/incremental_mapping).")

    sparse_dir.mkdir(parents=True, exist_ok=True)
    initialize_database(database_path)

    # --- Reader options ---
    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = camera_model
    cam_params_str, cam_params_list = format_camera_params(camera_model, intrinsics)
    tried_list = False
    if cam_params_str is not None:
        try:
            reader_opts.camera_params = cam_params_str
        except Exception:
            tried_list = True
    if cam_params_list is not None and (tried_list or not hasattr(reader_opts, "camera_params")):
        try:
            reader_opts.camera_params = cam_params_list
        except Exception:
            pass

    device = pycolmap.Device.cuda if use_gpu else pycolmap.Device.cpu
    camera_mode = getattr(pycolmap, "CameraMode", None)
    if camera_mode is not None:
        camera_mode = pycolmap.CameraMode.SINGLE if single_camera else pycolmap.CameraMode.AUTO

    # --- Feature extraction ---
    _safe_extract_features(
        database_path=database_path,
        images_dir=images_dir,
        camera_mode=camera_mode,
        camera_model=camera_model,
        reader_opts=reader_opts,
        device=device,
        sift_max_features=sift_max_features,
        sift_peak_threshold=sift_peak_threshold,
        sift_edge_threshold=sift_edge_threshold,
        sift_first_octave=sift_first_octave,
        sift_upright=sift_upright,
    )

    # --- Matching ---
    if matcher == "exhaustive" and hasattr(pycolmap, "match_exhaustive"):
        _call_match_exhaustive(database_path, device, use_gpu, gpus)
    elif hasattr(pycolmap, "match_sequential"):
        _call_match_sequential(database_path, device, use_gpu, gpus)
    else:
        raise RuntimeError("pycolmap build does not provide a matching routine (sequential/exhaustive).")

    # --- Mapping ---
    mapper_opts = pycolmap.IncrementalPipelineOptions()
    reconstructions = pycolmap.incremental_mapping(
        database_path=str(database_path),
        image_path=str(images_dir),
        output_path=str(sparse_dir),
        options=mapper_opts,
    )
    if not reconstructions:
        raise RuntimeError("pycolmap produced no sparse reconstructions.")

    # Best reconstruction by #registered images
    items = reconstructions.items() if isinstance(reconstructions, dict) else enumerate(reconstructions)
    best_id, best_recon = max(items, key=lambda it: len(it[1].reg_image_ids()))

    model_dir = sparse_dir / (f"{int(best_id):02d}" if isinstance(best_id, int) else str(best_id))
    model_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(best_recon, "write"):
        best_recon.write(str(model_dir))
    print(f"Mapper created {len(reconstructions)} reconstruction(s). Using {model_dir}.")
    try:
        reg_images = len(best_recon.reg_image_ids())
        total_images = len(getattr(best_recon, "images", {}))
        if total_images:
            print(f"Registered images: {reg_images}/{total_images}")
        else:
            print(f"Registered images: {reg_images}")
    except Exception:
        pass
    return model_dir, best_recon


def _safe_undistort_images(model_dir: Path, images_dir: Path, dense_dir: Path, mvs_num_src: int) -> None:
    undistort_opts = None
    try:
        undistort_opts = pycolmap.UndistortCameraOptions()
    except Exception:
        pass
    try:
        pycolmap.undistort_images(
            output_path=str(dense_dir),
            input_path=str(model_dir),
            image_path=str(images_dir),
            image_names=[],
            output_type="COLMAP",
            num_patch_match_src_images=int(mvs_num_src),
            undistort_options=undistort_opts if undistort_opts is not None else None,
        )
        return
    except TypeError:
        pass
    pycolmap.undistort_images(str(dense_dir), str(model_dir), str(images_dir))


def run_pycolmap_pipeline_dense(
    model_dir: Path,
    images_dir: Path,
    dense_dir: Path,
    use_gpu: bool,
    gpus: Optional[str],
    mvs_cache_gb: float,
    mvs_max_image_size: int,
    mvs_num_src: int,
) -> Tuple[Path, Optional[Path]]:
    dense_dir.mkdir(parents=True, exist_ok=True)
    _safe_undistort_images(model_dir, images_dir, dense_dir, mvs_num_src)

    if not hasattr(pycolmap, "patch_match_stereo"):
        raise RuntimeError("pycolmap build does not include patch_match_stereo (dense reconstruction unavailable).")

    pm_opts = pycolmap.PatchMatchOptions()
    set_if_has(pm_opts, "max_image_size", int(mvs_max_image_size) if mvs_max_image_size > 0 else getattr(pm_opts, "max_image_size", None))
    set_if_has(pm_opts, "cache_size", float(mvs_cache_gb))
    set_if_has(pm_opts, "gpu_index", gpus if (use_gpu and gpus and hasattr(pm_opts, "gpu_index")) else None)

    try:
        pycolmap.patch_match_stereo(
            workspace_path=str(dense_dir),
            workspace_format="COLMAP",
            options=pm_opts,
        )
    except TypeError:
        pycolmap.patch_match_stereo(str(dense_dir))

    if not hasattr(pycolmap, "stereo_fusion"):
        raise RuntimeError("pycolmap build does not include stereo_fusion (dense fusion unavailable).")

    fused_ply = dense_dir / "fused.ply"
    sf_opts = pycolmap.StereoFusionOptions() if hasattr(pycolmap, "StereoFusionOptions") else None
    try:
        pycolmap.stereo_fusion(
            output_path=str(fused_ply),
            workspace_path=str(dense_dir),
            workspace_format="COLMAP",
            input_type="geometric",
            options=sf_opts if sf_opts is not None else None,
        )
    except TypeError:
        pycolmap.stereo_fusion(str(fused_ply), str(dense_dir))
    return fused_ply, None


def run_meshing(fused_ply: Path, mesh_dir: Path, mesher: str = "poisson") -> Path:
    mesh_dir.mkdir(parents=True, exist_ok=True)
    if mesher == "poisson" and hasattr(pycolmap, "poisson_meshing"):
        mesh_path = mesh_dir / "mesh_poisson.ply"
        pm_opts = pycolmap.PoissonMeshingOptions() if hasattr(pycolmap, "PoissonMeshingOptions") else None
        try:
            pycolmap.poisson_meshing(
                input_path=str(fused_ply),
                output_path=str(mesh_path),
                options=pm_opts if pm_opts is not None else None,
            )
        except TypeError:
            pycolmap.poisson_meshing(str(fused_ply), str(mesh_path))
        return mesh_path
    if mesher == "delaunay" and hasattr(pycolmap, "dense_delaunay_meshing"):
        dense_workspace = fused_ply.parent
        mesh_path = mesh_dir / "mesh_delaunay.ply"
        dm_opts = pycolmap.DelaunayMeshingOptions() if hasattr(pycolmap, "DelaunayMeshingOptions") else None
        try:
            pycolmap.dense_delaunay_meshing(
                input_path=str(dense_workspace),
                output_path=str(mesh_path),
                options=dm_opts if dm_opts is not None else None,
            )
        except TypeError:
            pycolmap.dense_delaunay_meshing(str(dense_workspace), str(mesh_path))
        return mesh_path
    print("Meshing function not available; returning fused point cloud instead.")
    return fused_ply


def export_sparse_as_ply(reconstruction: "pycolmap.Reconstruction", output_ply: Path) -> None:
    if hasattr(reconstruction, "export_PLY"):
        reconstruction.export_PLY(str(output_ply))
        return
    if hasattr(reconstruction, "write_ply"):
        reconstruction.write_ply(str(output_ply))
        return
    raise RuntimeError("pycolmap Reconstruction lacks export_PLY()/write_ply().")


def export_model_text(reconstruction: "pycolmap.Reconstruction", destination: Path) -> None:
    """Export reconstruction to COLMAP text model format for Blender importer."""

    if destination.exists():
        for entry in destination.glob("*.txt"):
            try:
                entry.unlink()
            except Exception:
                pass

    try:
        if hasattr(pycolmap, "write_model"):
            pycolmap.write_model(reconstruction, str(destination), ext=".txt")
            return
    except Exception:
        pass

    try:
        io_module = getattr(pycolmap, "io", None)
        if io_module is not None and hasattr(io_module, "write_model"):
            io_module.write_model(reconstruction, str(destination), ext=".txt")
            return
    except Exception:
        pass

    try:
        if hasattr(reconstruction, "write_text"):
            reconstruction.write_text(str(destination))
    except Exception:
        pass


def prepare_bpi_workspace(
    output_dir: Path,
    model_dir: Path,
    images_dir: Path,
    database_path: Path,
    reconstruction: "pycolmap.Reconstruction",
    sparse_dir: Path,
    dense_dir: Path,
    result_path: Path,
) -> Path:
    """Create Blender Photogrammetry Importer compatible workspace/model layout."""

    workspace_dir = output_dir / "workspace"
    workspace_images = workspace_dir / "images"
    workspace_database = workspace_dir / "database.db"
    model_text_dir = workspace_dir / "model"
    model_bin_dir = workspace_dir / "model_bin"
    sparse_copy_dir = workspace_dir / "sparse"
    dense_copy_dir = workspace_dir / "dense"
    results_dir = workspace_dir / "results"

    workspace_dir.mkdir(parents=True, exist_ok=True)

    # Images
    if images_dir.exists():
        if workspace_images.exists():
            shutil.rmtree(workspace_images)
        shutil.copytree(images_dir, workspace_images)

    # Database copy
    if database_path.exists():
        shutil.copyfile(database_path, workspace_database)

    # Sparse model binaries
    if model_bin_dir.exists():
        shutil.rmtree(model_bin_dir)
    shutil.copytree(model_dir, model_bin_dir)

    # Text export for importer at workspace/model
    if model_text_dir.exists():
        shutil.rmtree(model_text_dir)
    shutil.copytree(model_dir, model_text_dir)
    export_model_text(reconstruction, model_text_dir)

    # Copy entire sparse directory for reference
    if sparse_dir.exists():
        if sparse_copy_dir.exists():
            shutil.rmtree(sparse_copy_dir)
        shutil.copytree(sparse_dir, sparse_copy_dir)

    # Copy dense artifacts if present
    if dense_dir.exists():
        try:
            has_dense = any(dense_dir.iterdir())
        except Exception:
            has_dense = False
        if has_dense:
            if dense_copy_dir.exists():
                shutil.rmtree(dense_copy_dir)
            shutil.copytree(dense_dir, dense_copy_dir)

    # Copy final result for convenience
    if result_path.exists():
        results_dir.mkdir(parents=True, exist_ok=True)
        dest = results_dir / result_path.name
        if dest.exists():
            dest.unlink()
        shutil.copyfile(result_path, dest)

    return workspace_dir


# ------------------------------- CLI -------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run COLMAP reconstruction (via pycolmap) on a recorded session video.")
    parser.add_argument("session_folder", type=Path, help="Path to session folder containing video.ts or video.mp4.")
    parser.add_argument("--fps", type=float, default=2.0, help="Frame extraction rate (default: 2.0).")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional limit on extracted frames.")
    parser.add_argument("--quality", type=int, default=2, help="JPEG quality factor for ffmpeg (default: 2).")
    parser.add_argument("--matcher", type=str, choices=["sequential", "exhaustive"], default="exhaustive",
                        help="Feature matching strategy (default: exhaustive).")
    parser.add_argument("--sift-max-features", type=int, default=8000, help="Max SIFT features per image (default: 8000).")
    parser.add_argument("--sift-peak-threshold", type=float, default=0.006, help="SIFT peak threshold (default: 0.006).")
    parser.add_argument("--sift-edge-threshold", type=float, default=10.0, help="SIFT edge threshold (default: 10).")
    parser.add_argument("--sift-first-octave", type=int, default=-1, help="SIFT first octave (default: -1).")
    parser.add_argument("--sift-upright", action="store_true", help="Use upright SIFT (no orientation).")
    parser.add_argument("--camera-model", type=str, default="PINHOLE", choices=["PINHOLE", "SIMPLE_RADIAL", "OPENCV"],
                        help="Camera model for feature extraction (default: PINHOLE).")
    parser.add_argument("--single-camera", action="store_true", help="Treat all frames as a single camera.")
    parser.add_argument("--cpu", action="store_true", help="Disable GPU for SIFT/matching and MVS (use CPU).")
    parser.add_argument("--keep-frames", action="store_true", help="Keep extracted frames on disk.")
    parser.add_argument("--keep-db", action="store_true", help="Keep the COLMAP database.db file.")
    parser.add_argument("--output-root", type=Path, default=None,
                        help="Directory to place reconstruction output (default: session_folder).")

    # New but optional:
    parser.add_argument("--stage", choices=["sparse", "fused", "mesh"], default="mesh",
                        help="Final output stage: sparse PLY, fused dense, or meshed model (default).")
    parser.add_argument("--gpus", type=str, default=None,
                        help="Comma-separated GPU indices, e.g., '0,1,2'. Auto-detected if omitted.")
    parser.add_argument("--mvs-cache-gb", type=float, default=16.0,
                        help="PatchMatch cache size in GB (default: 16).")
    parser.add_argument("--mvs-max-image-size", type=int, default=-1,
                        help="Downscale images for PatchMatch to this max size (-1 keeps original).")
    parser.add_argument("--mvs-num-src", type=int, default=20,
                        help="Num source images per reference image for MVS (default: 20).")
    parser.add_argument("--mesher", choices=["poisson", "delaunay"], default="poisson",
                        help="Mesher for --stage=mesh (default: poisson).")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    session = args.session_folder.resolve()
    if not session.exists():
        print(f"Session folder {session} does not exist.", file=sys.stderr)
        return 1

    try:
        video_path = find_video(session)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Using video file {video_path.name}")

    output_root = args.output_root.resolve() if args.output_root is not None else session
    timestamp = time.strftime("%Y%m%dT%H%M%S", time.localtime())
    output_dir = output_root / f"colmap_{timestamp}"
    images_dir = output_dir / "images"
    sparse_dir = output_dir / "sparse"
    dense_dir = output_dir / "dense"
    mesh_dir = output_dir / "mesh"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.keep_db:
        database_path = output_dir / "database.db"
    else:
        temp_db = tempfile.NamedTemporaryFile(prefix="colmap_db_", suffix=".db", delete=False)
        database_path = Path(temp_db.name)
        temp_db.close()

    metadata = load_metadata(session)
    intrinsics = extract_intrinsics(metadata)
    if intrinsics is not None:
        fx, fy, cx, cy = intrinsics
        print(f"Using intrinsics from metadata: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
    else:
        print("No camera intrinsics found; pycolmap will estimate them.")

    if pycolmap is None:
        print("pycolmap is required. Install via 'pip install pycolmap'.", file=sys.stderr)
        return 1

    use_gpu = not args.cpu
    gpu_indices = resolve_gpu_indices(args.gpus, use_gpu)
    if use_gpu:
        print(f"GPU mode enabled. Using GPU index string: {gpu_indices}")
    else:
        print("CPU mode enabled.")

    reconstruction = None
    result_path: Optional[Path] = None
    fused_ply: Optional[Path] = None
    workspace_dir: Optional[Path] = None

    effective_matcher = args.matcher
    if effective_matcher == "exhaustive" and args.max_frames and args.max_frames > 2000:
        print("High frame count detected; switching matcher to sequential for efficiency.")
        effective_matcher = "sequential"

    try:
        extract_frames(video_path, images_dir, fps=args.fps, max_frames=args.max_frames, quality=args.quality)

        model_dir, reconstruction = run_pycolmap_pipeline_sparse(
            images_dir=images_dir,
            database_path=database_path,
            sparse_dir=sparse_dir,
            camera_model=args.camera_model,
            intrinsics=intrinsics,
            single_camera=args.single_camera,
            use_gpu=use_gpu,
            gpus=gpu_indices,
            matcher=effective_matcher,
            sift_max_features=args.sift_max_features,
            sift_peak_threshold=args.sift_peak_threshold,
            sift_edge_threshold=args.sift_edge_threshold,
            sift_first_octave=args.sift_first_octave,
            sift_upright=args.sift_upright,
        )

        sparse_ply = output_dir / "sparse_points.ply"
        export_sparse_as_ply(reconstruction, sparse_ply)

        if args.stage in ("fused", "mesh"):
            fused_ply, _ = run_pycolmap_pipeline_dense(
                model_dir=model_dir,
                images_dir=images_dir,
                dense_dir=dense_dir,
                use_gpu=use_gpu,
                gpus=gpu_indices,
                mvs_cache_gb=args.mvs_cache_gb,
                mvs_max_image_size=args.mvs_max_image_size,
                mvs_num_src=args.mvs_num_src,
            )

        if args.stage == "mesh":
            if fused_ply is None or not fused_ply.exists():
                raise RuntimeError("Dense fusion did not produce fused.ply; cannot mesh.")
            mesh_ply = run_meshing(fused_ply=fused_ply, mesh_dir=mesh_dir, mesher=args.mesher)
            result_path = mesh_ply
        elif args.stage == "fused":
            result_path = fused_ply
        else:
            result_path = sparse_ply

        try:
            assert result_path is not None
            workspace_dir = prepare_bpi_workspace(
                output_dir=output_dir,
                model_dir=model_dir,
                images_dir=images_dir,
                database_path=database_path,
                reconstruction=reconstruction,
                sparse_dir=sparse_dir,
                dense_dir=dense_dir,
                result_path=result_path,
            )
        except Exception as workspace_exc:
            print(f"Warning: Unable to prepare Blender workspace ({workspace_exc})", file=sys.stderr)
            workspace_dir = None

    except subprocess.CalledProcessError as exc:
        print(f"Command failed with exit code {exc.returncode}.", file=sys.stderr)
        return exc.returncode
    except Exception as exc:
        print(f"Failed to reconstruct scene: {exc}", file=sys.stderr)
        return 1

    assert result_path is not None and result_path.exists(), "No result produced."
    canonical = output_dir / "result.ply"
    if canonical.resolve() != result_path.resolve():
        shutil.copyfile(result_path, canonical)

    print("pycolmap reconstruction complete.")
    print(f"Output directory: {output_dir}")
    print(f"Result file: {canonical}")
    if args.stage != "sparse":
        print(f"(Dense artifacts: fused={dense_dir / 'fused.ply'}, mesh_dir={mesh_dir} if meshed)")
    if workspace_dir is not None:
        print("Blender Photogrammetry Importer compatibility:")
        print(f"  Workspace path: {workspace_dir}")
        print(f"  Images path: {workspace_dir / 'images'}")
        print(f"  Model (text): {workspace_dir / 'model'}")
        print(f"  Model (binary copy): {workspace_dir / 'model_bin'}")
        dense_workspace = workspace_dir / "dense"
        if dense_workspace.exists():
            print(f"  Dense outputs: {dense_workspace}")
        results_workspace = workspace_dir / "results"
        if results_workspace.exists():
            print(f"  Result artifacts: {results_workspace}")

    if args.keep_frames:
        print("Extracted frames preserved.")
    else:
        shutil.rmtree(images_dir, ignore_errors=True)
        print("Extracted frames removed (re-run with --keep-frames to retain them).")
    if args.keep_db:
        print(f"Database: {database_path}")
    elif database_path.exists():
        database_path.unlink()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
