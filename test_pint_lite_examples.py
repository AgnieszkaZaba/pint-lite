"""Test execution of Jupyter notebooks examples."""

import os
from pathlib import Path

os.environ["JUPYTER_PLATFORM_DIRS"] = "1"  # pylint: disable=wrong-import-position
import nbclient
import nbformat


def test_run_example_notebook():
    """Execute example notebook."""
    with Path("example.ipynb").open(encoding="utf8") as notebook_file:
        notebook = nbformat.read(notebook_file, as_version=4)

        nbclient.NotebookClient(
            notebook,
            timeout=120,
            kernel_name="python3",
        ).execute()
