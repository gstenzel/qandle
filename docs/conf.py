"""Sphinx configuration for the QANDLE 0.2 API guides."""

from importlib.metadata import version as distribution_version

project = "QANDLE"
author = "Gerhard Stenzel"
copyright = "2026, Gerhard Stenzel"
release = distribution_version("qandle")
version = release

extensions = ["sphinx.ext.autodoc", "sphinx.ext.viewcode", "myst_parser"]
root_doc = "index"
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "build", "Thumbs.db", ".DS_Store"]
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_logo = "_static/qandle_logo.jpg"
autodoc_member_order = "bysource"
