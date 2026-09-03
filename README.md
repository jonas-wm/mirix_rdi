mirix_rdi
=========

mirix_rdi is a small toolkit for point-source detection and high-contrast imaging analysis, with a focus on MIRI/JWST data and exoplanet workflows.

It is meant to support the full reduction and analysis chain, but the notebook examples are the best place to see the package in action and understand the intended workflow. 

It is part of the series of `mirix` packages.

Installation
------------

The project can be installed from source after cloning the repository:

```bash
git clone https://github.com/ProfesseurShadoko/mirix.git
cd mirix/mirix_rdi
pip install -e .
```

For a standard non-editable install from the local source tree, use:

```bash
pip install .
```

If you want to install directly from GitHub, clone the repository first and then install from the `mirix_rdi` subdirectory as shown above.

Package variants
----------------

The default install includes the core scientific stack and the package's internal helpers. It is enough for basic functionality, but it is very limited.

For the full feature set, install the optional extras:

```bash
pip install -e .[full]
```

The `full` extra is **strongly recommended**. It adds the optional dependencies used for JWST pipeline processing, PSF generation, background handling, archive queries, and PCA tuning.

Some full-featured workflows require environment variables to be set:

- `STPSF_PATH` for PSF generation
- `CRDS_PATH` for JWST pipeline reference files
- `CRDS_SERVER_URL` for JWST pipeline reference file access
- `MIRIX_RDI` for locating and saving MIRIX/JWST data products, for instance `.mirix/rdi_data`
- `MIRIX_MAST` for MAST download and query outputs, for instance `.mirix/mast_data`

The code currently checks these variables where they are needed, and forbids you from using function that require them if they are not set.

Examples
--------

A series of notebooks are there to show the intended workflow for data processing:
- [example_TWA7.ipynb](notebooks/example_TWA7.ipynb) for the reduction of the coronagraphic data that lead to the discovery of the first exoplanet by JWST.
- [example_LHS1140.ipynb](notebooks/example_LHS1140.ipynb) for the reduction of direct imaging data from the Hot Rocks transit survey.




TODO
results => gaiapmex
faire une table avec la significance pour toutes les sources
identifier celles ou ya qq chose
faire emcee sur celles ou il y a des données