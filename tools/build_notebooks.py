"""Build and execute every lecture notebook from its percent-format source.

Each lecture folder keeps `solved_problems.py` (the editable source, jupytext
"percent" format) and the generated `solved_problems.ipynb` (with outputs).

Usage:  python tools/build_notebooks.py [lecture-folder-substring ...]
"""
import sys, pathlib, jupytext, nbformat
from nbclient import NotebookClient

root = pathlib.Path(__file__).resolve().parents[1] / "lectures"
filters = sys.argv[1:]
for src in sorted(root.glob("*/solved_problems.py")):
    if filters and not any(f in str(src) for f in filters):
        continue
    nb = jupytext.read(src)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(src.parent)}}).execute()
    out = src.with_suffix(".ipynb")
    nbformat.write(nb, out)
    print("built", out.relative_to(root.parent))
