"""Convert recipe scripts to notebooks for nbsphinx."""

import jupytext
from nbformat.v4 import new_code_cell


def read_recipe(source, *, python, opendp):
    """Check the downloaded notebook's kernel before running any recipe code."""
    notebook = jupytext.reads(source, fmt="py:light")
    check = f"""# Check the environment before running this recipe.
def _check_versions():
    from importlib.metadata import PackageNotFoundError, version
    from platform import python_version
    from warnings import warn

    from packaging.specifiers import SpecifierSet

    if python_version() not in SpecifierSet({python!r}):
        warn(f"This recipe requires Python {python}. This kernel runs Python {{python_version()}}.")
    try:
        installed = version("opendp")
    except PackageNotFoundError:
        warn("OpenDP isn't installed in this kernel. This recipe uses OpenDP {opendp}.")
    else:
        if installed != {opendp!r}:
            warn(f"This recipe uses OpenDP {opendp}. This kernel has OpenDP {{installed}}.")


_check_versions()"""

    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            # Keep the check out of the rendered page.
            notebook.cells.insert(
                index, new_code_cell(check, metadata={"nbsphinx": "hidden"})
            )
            break
    return notebook
