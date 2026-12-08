<p align="center">
  <img src="src/blowing_bubbles/ui/assets/icon.svg" width="140" alt="BlowingBubbles icon">
</p>

# BlowingBubbles

<p align="center">
  <img src="https://img.shields.io/badge/python-3.14%2B-blue" alt="Python 3.14+">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT">
  <a href="https://blowingbubbles.readthedocs.io/en/latest/"><img src="https://readthedocs.org/projects/blowingbubbles/badge/?version=latest" alt="Documentation Status"></a>
  <a href="https://doi.org/10.5281/zenodo.24272629"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24272629.svg" alt="DOI"></a>
</p>

Python tools for electrochemical impedance spectroscopy (EIS): load spectra, evaluate
the R–CPE equivalent circuit, and fit branch parameters.

## Installation

```bash
pip install blowing-bubbles
```

## License

Released under the [MIT License](LICENSE): free use, modification, and redistribution.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup (uv, ruff, ty,
deptry, pytest). To report a security issue, see [SECURITY.md](SECURITY.md).

## Citation (published scientific work)

If you use BlowingBubbles in **published** scientific work (papers, theses, preprints,
citable reports), please cite the entry in [`CITATION.bib`](CITATION.bib) or
[`CITATION.cff`](CITATION.cff). Private or internal use does not require a citation.
See [`ACADEMIC_CITATION.md`](ACADEMIC_CITATION.md).

Each release is archived on [Zenodo](https://doi.org/10.5281/zenodo.24272629)
(concept DOI; v0.2.1: [10.5281/zenodo.24272630](https://doi.org/10.5281/zenodo.24272630))
— cite the exact version you used.

## Interactive UI

An optional Streamlit UI (single-spectrum fitting, batch folder fitting, and a
live-tune mode) is included. Install the extra group and launch it:

```bash
uv sync --group ui
uv run streamlit run src/blowing_bubbles/ui/app.py   # or: uv run python -m blowing_bubbles.ui
```

### Windows desktop app

The same UI can be packaged as a standalone desktop app (native window via
Edge WebView2, no browser chrome):

```bash
uv sync --group desktop
uv run pyinstaller desktop.spec --clean
# produces dist/BlowingBubbles/ with the launcher BlowingBubbles.exe inside
# (onedir build: starts much faster than onefile; ship the whole folder)
```

The exe needs the WebView2 runtime on the target machine (preinstalled on
Windows 11; a bootstrapper is available for Windows 10).

## Documentation

Read the documentation on [Read the Docs](https://blowingbubbles.readthedocs.io/en/latest/).

The documentation is built with [Sphinx](https://www.sphinx-doc.org/). The
Sphinx dependencies are in the `docs` dependency group, which `uv sync`
installs by default. From the project root:

```bash
uv sync
uv run sphinx-build -W -b html docs/source docs/build/html
```

Then open `docs/build/html/index.html` in a browser.

The build also runs the scripts in `examples/` to generate the example gallery.
That takes a few minutes the first time; after that, only changed examples are
re-run. To re-read all source files, add `-E`; to start completely fresh, delete
`docs/build/`. See `docs/source/getting_started.rst` for more details.
