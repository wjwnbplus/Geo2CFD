"""Command-line interface for Geo2CFD.

CLI surface follows the decoupled offline-reproducible workflow:
  geo2cfd fetch <project.yaml>
  geo2cfd build <project.yaml> --offline
  geo2cfd verify <output_dir> [--quick | --full | --profile NAME]
  geo2cfd export <output_dir> --format ...
"""
from __future__ import annotations

import json
import pathlib
import sys

import click

from geo2cfd import __version__
from geo2cfd.contracts.audit import VerificationLevel, VerificationStatus
from geo2cfd.verify.runner import UnknownVerificationProfileError, verify_artifact_directory


@click.group()
@click.version_option(version=__version__, prog_name="geo2cfd")
def main() -> None:
    """Geo2CFD — Open geodata to verified watertight building shells and terrain-aware CFD geometry."""


@main.command("verify")
@click.argument("output_dir", type=click.Path(exists=True, file_okay=False, path_type=pathlib.Path))
@click.option("--quick", "mode_flag", flag_value="quick", help="Run structural checks, hashes, and explicitly flagged sampling.")
@click.option("--full", "mode_flag", flag_value="full", default=True, help="Run exhaustive independent geometry verification.")
@click.option("--profile", type=str, default=None, help="Run profile-specific acceptance checks (e.g., shenzhen-v31).")
@click.option("--out", "out_json", type=click.Path(dir_okay=False, path_type=pathlib.Path), default=None, help="Write JSON verification report to path.")
@click.option("--check-trimesh/--no-check-trimesh", default=False, help="Enable optional trimesh cross-check when trimesh is installed.")
def verify_cmd(
    output_dir: pathlib.Path,
    mode_flag: str,
    profile: str | None,
    out_json: pathlib.Path | None,
    check_trimesh: bool,
) -> None:
    """Independently verify serialized Geo2CFD output artifacts."""
    if profile is not None:
        level = VerificationLevel.PROFILE
    elif mode_flag == "quick":
        level = VerificationLevel.QUICK
    else:
        level = VerificationLevel.FULL

    try:
        report = verify_artifact_directory(
            output_dir,
            level=level,
            profile=profile,
            check_trimesh=check_trimesh,
        )
    except UnknownVerificationProfileError as exc:
        raise click.BadParameter(str(exc), param_hint="--profile") from exc
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    payload = report.to_dict()
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(text + "\n", encoding="utf-8")
        click.echo(f"Wrote verification report to {out_json}")
    else:
        click.echo(text)

    if report.overall_acceptance != VerificationStatus.PASS:
        sys.exit(1)


@main.command("fetch")
@click.argument("project_yaml", type=click.Path(exists=True, dir_okay=False, path_type=pathlib.Path))
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=pathlib.Path), default=None, help="Override local cache directory.")
@click.option("--lockfile", type=click.Path(dir_okay=False, path_type=pathlib.Path), default=None, help="Override inputs.lock.json path.")
def fetch_cmd(
    project_yaml: pathlib.Path,
    cache_dir: pathlib.Path | None,
    lockfile: pathlib.Path | None,
) -> None:
    """Acquire remote open geodata into immutable cached inputs + inputs.lock.json."""
    from geo2cfd.config import ProjectConfig
    from geo2cfd.fetch import fetch_project_inputs

    try:
        cfg = ProjectConfig.from_yaml(project_yaml)
        payload = fetch_project_inputs(cfg, cache_dir_override=cache_dir, lock_path_override=lockfile)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps({"project": payload["project_name"], "inputs": list(payload["inputs"].keys())}, indent=2))


@main.command("build")
@click.argument("project_yaml", type=click.Path(exists=True, dir_okay=False, path_type=pathlib.Path))
@click.option("--offline/--no-offline", default=True, help="Strictly forbid implicit network access during build.")
@click.option("--out", "out_dir", type=click.Path(file_okay=False, path_type=pathlib.Path), default=None, help="Override output directory.")
@click.option("--allow-empty-build", is_flag=True, default=False, help="Allow committing a 0-building diagnostic bundle instead of aborting.")
def build_cmd(project_yaml: pathlib.Path, offline: bool, out_dir: pathlib.Path | None, allow_empty_build: bool) -> None:
    """Build verified watertight building shells and terrain-aware CFD geometry from cached local inputs."""
    from geo2cfd.config import ProjectConfig
    from geo2cfd.pipeline import build_project

    try:
        cfg = ProjectConfig.from_yaml(project_yaml)
        res = build_project(cfg, offline=offline, output_dir_override=out_dir, allow_empty_build=allow_empty_build)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(
        json.dumps(
            {
                "output_dir": str(res.output_dir),
                "groups_built": res.groups_built,
                "groups_quarantined": res.groups_quarantined,
                "total_triangles": res.total_triangles,
                "elapsed_s": res.elapsed_s,
            },
            indent=2,
        )
    )


@main.command("export")
@click.argument("output_dir", type=click.Path(exists=True, file_okay=False, path_type=pathlib.Path))
@click.option("--format", "fmt", type=click.Choice(["ascii-stl"]), required=True, help="Target compatibility export format.")
@click.option("--out", "out_path", type=click.Path(dir_okay=False, path_type=pathlib.Path), default=None, help="Output file path.")
@click.option("--split-by-role/--single-solid", default=True, help="Emit semantic role solid blocks (roof, facade, foundation_bottom, soffit).")
def export_cmd(
    output_dir: pathlib.Path,
    fmt: str,
    out_path: pathlib.Path | None,
    split_by_role: bool,
) -> None:
    """Export canonical artifacts to optional compatibility formats."""
    from geo2cfd.export import export_named_ascii_stl

    target = out_path or (output_dir / "buildings_named.ascii.stl")
    try:
        counts = export_named_ascii_stl(output_dir, target, split_by_role=split_by_role)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps({"format": fmt, "output": str(target), "solids": counts}, indent=2))
