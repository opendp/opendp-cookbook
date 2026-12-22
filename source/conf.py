# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import tomllib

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

nbsphinx_custom_formats = {
    # TODO: Use dp-wizard-templates for more control.
    ".py": ["jupytext.reads", {"fmt": "py:light"}],
}


def add_requirements(app, docname, source):
    """Put the shared requirements in both the page and the downloaded notebook."""
    title, _, body = source[0].partition("\n")
    if app.env.doc2path(docname).suffix != ".py" or not title.startswith("# # "):
        return

    pyproject = app.srcdir.parent / "pyproject.toml"
    app.env.note_dependency(pyproject)
    with pyproject.open("rb") as f:
        project = tomllib.load(f)["project"]
    packages = [f"Python {project['requires-python']}", *project["dependencies"]]
    requirements = ", ".join(f"`{package}`" for package in packages)

    source[0] = f"{title}\n#\n# **Cookbook requirements** {requirements}\n#\n{body}"


def setup(app):
    app.connect("source-read", add_requirements)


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
