# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys
sys.path.insert(0, os.path.abspath('../src'))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'MM OpenFGL'
copyright = '2026, Yuming Ai'
author = 'Yuming Ai'
release = '1'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.autosummary',
]

templates_path = ['_templates']
exclude_patterns = []

autodoc_default_options = {
    'members': True,
    'undoc-members': False,
    'no-inherited-members': True,
    'show-inheritance': True,
    'property-doc-from-class': True
}
autodoc_mock_imports = [
    "torch", 
    "torch_scatter", 
    "cupy", 
    "torch_sparse", 
    "torch_geometric", 
    "cupy",  
    "torchvision",
    "lightgbm",
    "deeprobust",
    "memory_profiler",
    "dgl",
    "sympy",
    "transformers",
    "einops",
    "sknetwork",
    "numpy",
    "scipy",
    "sklearn",
    "torchmetrics",
    "peft",
    "pymetis",
    "ray",
    "ogb",
    "networkx",
    "pandas",
    "PIL",
    "cvxpy",
    "omegaconf"
]


html_show_sourcelink = False

html_context = {
    "display_github": False,
    "github_user": "",
    "github_repo": "",
    "github_version": "",
    "conf_py_path": "",
}

# Napoleon
napoleon_google_docstring = True
napoleon_numpy_docstring = False

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'sphinx_rtd_theme'
html_title = "MM OpenFGL Documentation"

