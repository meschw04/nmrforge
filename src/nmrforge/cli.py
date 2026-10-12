"""Command-line interface.

    nmrforge predict "CCO" --experiment hsqc --out hsqc.png
    nmrforge experiments
    nmrforge params "c1ccccc1O" --level dft
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    add_completion=False,
    help="Simulate 1D and multidimensional NMR spectra from molecular structure.",
)
console = Console()


@app.command()
def predict(
    structure: str = typer.Argument(..., help="SMILES, InChI, or a path to XYZ/SDF/MOL/PDB"),
    experiment: str = typer.Option("1h", "--experiment", "-e", help="experiment name"),
    level: str = typer.Option("fast", "--level", "-l", help="fast | xtb | dft-fast | dft | dft-high"),
    field: float = typer.Option(400.0, "--field", "-f", help="1H frequency, MHz"),
    out: Path | None = typer.Option(None, "--out", "-o", help="write a plot here"),
    peaks: Path | None = typer.Option(None, "--peaks", help="write the peak list as CSV"),
    conformers: int = typer.Option(1, "--conformers", "-c", help="conformers to average"),
    solvent: str | None = typer.Option(None, "--solvent"),
    linewidth: float | None = typer.Option(None, "--linewidth", help="Hz"),
    top: int = typer.Option(25, "--top", help="rows of peak table to print"),
    nprocs: int = typer.Option(8, "--nprocs"),
):
    """Predict a spectrum and print its peak table."""
    import nmrforge as nf

    with console.status(f"predicting {experiment} at level {level} ..."):
        result = nf.predict(
            structure, experiment, level=level, field=field,
            conformers=conformers, solvent=solvent, nprocs=nprocs,
            linewidth=linewidth,
        )
    console.print(result.summary())
    console.print()
    console.print(result.peak_table(top=top))

    if peaks:
        _write_csv(result, peaks)
        console.print(f"\n[green]peak list written to {peaks}[/green]")
    if out:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        result.plot()
        plt.tight_layout()
        plt.savefig(out, dpi=150)
        console.print(f"[green]plot written to {out}[/green]")


@app.command()
def params(
    structure: str = typer.Argument(...),
    level: str = typer.Option("fast", "--level", "-l"),
    conformers: int = typer.Option(1, "--conformers", "-c"),
    solvent: str | None = typer.Option(None, "--solvent"),
    nprocs: int = typer.Option(8, "--nprocs"),
):
    """Compute NMR parameters (shifts and couplings) without simulating."""
    import nmrforge as nf

    with console.status(f"computing parameters at level {level} ..."):
        p = nf.parameters(structure, level, conformers=conformers,
                          solvent=solvent, nprocs=nprocs)
    t = Table(title=f"{p.molecule.formula}   {p.level}")
    for col in ("atom", "element", "shift / ppm", "shielding / ppm", "uncertainty"):
        t.add_column(col, justify="right")
    for a in sorted(p.shifts):
        t.add_row(
            str(a), p.molecule.symbols[a], f"{p.shifts[a]:.3f}",
            f"{p.shieldings[a]:.3f}" if a in p.shieldings else "-",
            f"{p.uncertainties[a]:.2f}" if a in p.uncertainties else "-",
        )
    console.print(t)

    import numpy as np

    j = p.j_matrix
    big = [(i, k, j[i, k]) for i, k in zip(*np.triu_indices(len(j), 1), strict=True)
           if abs(j[i, k]) > 1.0]
    big.sort(key=lambda x: -abs(x[2]))
    jt = Table(title="couplings above 1 Hz")
    for col in ("i", "j", "pair", "J / Hz"):
        jt.add_column(col, justify="right")
    for i, k, v in big[:40]:
        jt.add_row(str(i), str(k),
                   f"{p.molecule.symbols[i]}-{p.molecule.symbols[k]}", f"{v:.2f}")
    console.print(jt)


@app.command()
def experiments(
    category: str | None = typer.Option(None, "--category", "-c",
                                        help="1D | 2D-homo | 2D-hetero | 3D | 4D"),
):
    """List the available experiments."""
    from nmrforge.experiments.library import CATEGORIES, REGISTRY
    from nmrforge.experiments.library import get as get_exp

    t = Table(title="nmrforge experiment library")
    for col in ("name", "category", "dim", "nuclei", "description"):
        t.add_column(col)
    for name in sorted(REGISTRY, key=lambda n: (CATEGORIES.get(n, ""), n)):
        cat = CATEGORIES.get(name, "")
        if category and cat != category:
            continue
        try:
            s = get_exp(name)
            t.add_row(name, cat, f"{s.ndim}D",
                      "/".join(d.nucleus for d in reversed(s.dimensions)), s.description)
        except Exception:  # pragma: no cover
            t.add_row(name, cat, "?", "?", "")
    console.print(t)


@app.command()
def levels():
    """Show the fidelity ladder."""
    from nmrforge.api import LEVELS

    t = Table(title="fidelity ladder")
    for col in ("level", "engine", "cost", "1H / ppm", "13C / ppm", "J / Hz", "description"):
        t.add_column(col)
    for name, m in LEVELS.items():
        t.add_row(name, m["engine"], m["cost"], str(m.get("error_1h_ppm", "--")),
                  str(m.get("error_13c_ppm", "--")), str(m.get("error_j_hz", "--")),
                  m.get("description", ""))
    console.print(t)
    console.print(
        "\n[dim]Errors are typical, not guaranteed, and for flexible molecules are "
        "usually dominated by conformational averaging rather than by the level "
        "of theory: try --conformers before moving up a rung.[/dim]"
    )


@app.command()
def validate(
    entry: str | None = typer.Argument(None, help="a GISSMO id, e.g. bmse000001"),
    limit: int = typer.Option(20, "--limit", "-n", help="entries when none is named"),
    max_spins: int = typer.Option(11, "--max-spins"),
    jobs: int = typer.Option(4, "--jobs", "-j"),
):
    """Score the spin-dynamics engine against GISSMO's refined spin systems.

    GISSMO's Hamiltonians are fitted to experiment, so simulating them and
    comparing with GISSMO's own spectrum tests the engine with the
    parameter problem taken out of the picture.
    """
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    from nmrforge.validate import gissmo

    ids = [entry] if entry else gissmo.fetch_index()[:limit]
    with console.status(f"validating {len(ids)} GISSMO entries ..."):
        def run(i):
            try:
                return gissmo.compare(gissmo.fetch(i), max_spins=max_spins)
            except Exception as exc:
                c = gissmo.Comparison(i, "", 0, 0, 0.0)
                c.error = f"{type(exc).__name__}: {exc}"
                return c

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(run, ids))

    t = Table(title="GISSMO validation")
    for col, just in (("entry", "left"), ("compound", "left"), ("spins", "right"),
                      ("largest", "right"), ("r vs GISSMO", "right"),
                      ("r vs exp", "right"), ("peak err / Hz", "right"),
                      ("s", "right")):
        t.add_column(col, justify=just)
    for r in results:
        if r.error:
            t.add_row(r.entry_id, f"[red]{r.error[:40]}[/red]", "", "", "", "", "", "")
            continue
        colour = "green" if (r.correlation_reference or 0) > 0.99 else "yellow"
        t.add_row(
            r.entry_id, r.name[:30], str(r.n_spins), str(r.largest_system),
            f"[{colour}]{r.correlation_reference:.4f}[/{colour}]",
            "-" if r.correlation_experimental is None else f"{r.correlation_experimental:.4f}",
            "-" if r.peak_position_mae_hz is None else f"{r.peak_position_mae_hz:.3f}",
            f"{r.seconds:.1f}",
        )
    console.print(t)
    ok = [r.correlation_reference for r in results
          if not r.error and r.correlation_reference is not None]
    if ok:
        console.print(
            f"\nmedian r = [bold]{np.median(ok):.4f}[/bold]   "
            f"{np.mean(np.array(ok) > 0.99):.0%} above 0.99   "
            f"({len(ok)}/{len(results)} scored)"
        )


@app.command()
def data(
    fetch: bool = typer.Option(False, "--fetch", help="download what is reachable"),
    init: bool = typer.Option(False, "--init", help="create the directory tree"),
    key: str | None = typer.Argument(None, help="limit to one dataset"),
):
    """Show which external datasets are present, and where the rest go."""
    from nmrforge.validate import datasets as ds

    if init:
        made = ds.write_placeholders()
        console.print(f"[green]created {len(made)} dataset directories "
                      f"under {ds.data_root()}[/green]\n")

    rows = [(d, st) for d, st in ds.status() if key is None or d.key == key]
    t = Table(title=f"datasets  ({ds.data_root()})")
    for col in ("dataset", "state", "licence", "used for"):
        t.add_column(col, overflow="fold")
    colours = {"present": "green", "on demand": "green", "partial": "yellow",
               "missing": "red", "no local files expected": "dim"}
    for d, st in rows:
        t.add_row(d.title, f"[{colours.get(st, 'white')}]{st}[/]",
                  d.license.split(".")[0][:40], d.use)
    console.print(t)

    todo = [d for d, st in rows if st in ("missing", "partial") and d.access == "manual"]
    if todo:
        console.print("\n[bold]To fetch by hand[/bold]")
        for d in todo:
            console.print(f"\n  [bold]{d.title}[/bold]  - {d.blocked_reason}")
            console.print(f"    from  [link]{d.page}[/link]")
            for f in d.missing():
                console.print(f"    into  {d.directory / f}")

    if fetch:
        for d, _state in rows:
            if d.access != "auto" or not d.files:
                continue
            with console.status(f"fetching {d.title} ..."):
                try:
                    got = ds.fetch(d.key)
                    console.print(f"[green]{d.title}: {len(got)} file(s)[/green]")
                except Exception as exc:
                    console.print(f"[red]{d.title}: {exc}[/red]")


@app.command()
def doctor():
    """Report which external programs are available."""
    from nmrforge.core.conformers import _find
    from nmrforge.engines.orca import find_orca

    t = Table(title="external software")
    for col in ("program", "status", "path"):
        t.add_column(col)
    orca = find_orca()
    t.add_row("ORCA", "[green]found[/green]" if orca else "[yellow]missing[/yellow]",
              str(orca or "set $NMRFORGE_ORCA"))
    for name, var in (("xtb", "NMRFORGE_XTB"), ("crest", "NMRFORGE_CREST")):
        p = _find(name, var)
        t.add_row(name, "[green]found[/green]" if p else "[yellow]missing[/yellow]",
                  str(p or f"set ${var}"))
    try:
        import pyscf

        t.add_row("pyscf", "[green]found[/green]", pyscf.__version__)
    except ImportError:
        t.add_row("pyscf", "[yellow]missing[/yellow]", "pip install pyscf")
    console.print(t)
    console.print(
        "\n[dim]Nothing here is required: level='fast' runs with no external "
        "software at all.[/dim]"
    )


def _write_csv(result, path: Path) -> None:
    import csv

    ppm = result.peaks.ppm_all()
    with Path(path).open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([f"F{d}_{n}_ppm" for d, n in enumerate(result.peaks.nuclei)]
                   + ["intensity", "phase_deg"])
        import numpy as np

        for i in range(len(result.peaks)):
            w.writerow([f"{ppm[i, d]:.5f}" for d in range(result.ndim)]
                       + [f"{result.peaks.intensities[i]:.6g}",
                          f"{np.degrees(np.angle(result.peaks.amplitudes[i])):.2f}"])


if __name__ == "__main__":  # pragma: no cover
    app()
