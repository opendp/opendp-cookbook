# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html


# -- Project information --
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "OpenDP Cookbook"
copyright = "2026, OpenDP Project"
author = "OpenDP Project"
release = "0.16.0"  # Match the library version.


# -- General configuration --
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = ["nbsphinx", "myst_parser"]
templates_path = ["_templates"]
exclude_patterns = [
    "conf.py"
]  # Other .py files WILL BE converted to notebooks and executed.
nitpicky = True
nbsphinx_allow_errors = True  # All errors and warnings caught in scan after build.


# -- Options for HTML output --
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_logo = "_static/images/opendp-cookbook-logo.svg"
html_favicon = "favicon.ico"
html_css_files = ["css/custom.css"]
html_theme_options = {
    "github_url": "https://github.com/opendp/opendp-cookbook",
    "announcement": "https://raw.githubusercontent.com/opendp/opendp/refs/heads/main/docs/source/announcement.html",
}
html_show_sourcelink = False


# -- Options for nbsphinx output --
# https://nbsphinx.readthedocs.io/en/0.9.8/configuration.html


def recipe_format():
    """Pass version requirements to nbsphinx as cacheable converter options."""
    import sys
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    with (root / "pyproject.toml").open("rb") as f:
        python = tomllib.load(f)["project"]["requires-python"]
    return ["cookbook_notebook.read_recipe", {"python": python, "opendp": release}]


nbsphinx_custom_formats = {".py": recipe_format()}

nbsphinx_prolog = r"""
{% set github_url = 'https://github.com/opendp/opendp-cookbook/blob/main/source/' + env.doc2path(env.docname, base=False)|string %}
{% set ipynb_url = env.docname.split('/')|last|e + '.ipynb' %}

.. raw:: html

    <div class="admonition note">
        Edit the
        <a href="{{ github_url|e }}">python source</a>
        for this recipe, or download the generated
        <a href="{{ ipynb_url|e }}" download>.ipynb notebook</a>.
    </div>
"""

# -- Options for Myst-Parser --
# https://myst-parser.readthedocs.io/en/latest/syntax/optional.html

myst_enable_extensions = ["gfm_autolink"]
