"""Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import typer
from rich.console import Console

from rfm.runner import run

app = typer.Typer(no_args_is_help=True, help="RFM customer-segmentation toolkit.")
console = Console()


@app.command()
def info() -> None:
    console.print("rfm-customer-segmentation-toolkit: see `rfm bench --help`.")


@app.command()
def bench(
    out_dir: Path = typer.Option(Path("runs/latest")),
    n_customers: int = typer.Option(60_000),
    n_transactions: int = typer.Option(750_000),
    k: int = typer.Option(6),
    skip_dbscan: bool = typer.Option(False),
    seed: int = typer.Option(67),
) -> None:
    res = run(
        out_dir,
        n_customers=n_customers,
        n_transactions=n_transactions,
        k=k,
        skip_dbscan=skip_dbscan,
        seed=seed,
    )
    rows = cast(list[dict[str, Any]], res["results"])
    n_seg = len({str(r["segmenter"]) for r in rows})
    console.print_json(
        json.dumps(
            {
                "n_customers": res["n_customers"],
                "n_transactions": res["n_transactions"],
                "n_segmenters": n_seg,
            },
            default=str,
        )
    )


if __name__ == "__main__":
    app()
