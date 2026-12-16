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
from geo2cfd.contracts.audit import AssessmentCategory, VerificationLevel, VerificationStatus
from geo2cfd.verify.runner import verify_artifact_directory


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

    report = verify_artifact_directory(
        output_dir,
        level=level,
        profile=profile,
        check_trimesh=check_trimesh,
    )
    payload = report.to_dict()
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(text + "\n", encoding="utf-8")
        click.echo(f"Wrote verification report to {out_json}")
    else:
        click.echo(text)

    geom_status = report.assessments.get(AssessmentCategory.GEOMETRY_VALIDITY)
    if geom_status != VerificationStatus.PASS:
        sys.exit(1)


@main.command("fetch")
@click.argument("project_yaml", type=click.Path(exists=True, dir_okay=False, path_type=pathlib.Path))
def fetch_cmd(project_yaml: pathlib.Path) -> None:
    """Acquire remote open geodata into immutable cached inputs + inputs.lock.json (R6)."""
    raise click.ClickException(
        f"`geo2cfd fetch` for {project_yaml} is scheduled for phase R6."
    )


@main.command("build")
@click.argument("project_yaml", type=click.Path(exists=True, dir_okay=False, path_type=pathlib.Path))
@click.option("--offline/--no-offline", default=True, help="Strictly forbid implicit network access during build.")
@click.option("--out", "out_dir", type=click.Path(file_okay=False, path_type=pathlib.Path), default=None, help="Override output directory.")
def build_cmd(project_yaml: pathlib.Path, offline: bool, out_dir: pathlib.Path | None) -> None:
    """Build verified watertight building shells and terrain-aware CFD geometry from cached local inputs."""
    from geo2cfd.config import ProjectConfig
    from geo2cfd.pipeline import build_project

    cfg = ProjectConfig.from_yaml(project_yaml)
    try:
        res = build_project(cfg, offline=offline, output_dir_override=out_dir)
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
def export_cmd(output_dir: pathlib.Path, fmt: str) -> None:
    """Export canonical artifacts to optional compatibility formats (R6)."""
    raise click.ClickException(
        f"`geo2cfd export --format {fmt}` for {output_dir} is scheduled for phase R6."
    )
