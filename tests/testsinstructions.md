# Tests instructions

The tests use [pytest](https://docs.pytest.org). They run automatically on GitHub Actions
(see `.github/workflows/tests.yml`) for every pull request and every push to `main`.

### Creating a clean environment

From the root directory, run

    python -m venv ../venv-testppd
    source ../venv-testppd/bin/activate
    pip install -e ".[full,test]"

The `-e` (editable) option makes the tests use the source code of the repository, so that
changes are tested without reinstalling the package.

### Running the tests

From the root directory, run

    python -m pytest

Useful options: `-v` lists the tests one by one, `-x` stops at the first failure,
`-k cli` only runs the tests whose name contains `cli`.

The GUI tests run without opening any window (`QT_QPA_PLATFORM=offscreen`, set in `tests/conftest.py`).
They are skipped if `pyqtgraph` or a Qt binding is not installed.

### What is tested

| File                       | Content                                                                                        |
|----------------------------|------------------------------------------------------------------------------------------------|
| `test_fetchimage.py`       | Image import: colour, palette, transparency and 16-bit images, import failures                 |
| `test_getcontour.py`       | Region Of Interest, thresholds, contour detection                                              |
| `test_parameters.py`       | The `Parameters` class: unit conversions, Bond number, surface tension                         |
| `test_findparameters.py`   | Drop profile integration, parameters estimation and optimization, on synthetic drops of known parameters |
| `test_reference_images.py` | Regression tests on the images in `tests/testdata`                                             |
| `test_cli.py`              | The command-line interface (`ppd-cli`)                                                         |
| `test_gui.py`              | The graphical interface (`ppd-gui`)                                                            |
| `test_logfacility.py`      | Console output and verbosity                                                                   |
| `test_examplescript.py`    | `examplescript.py` runs, whether the optimization succeeds or not                              |
| `test_docs.py`             | The commands mentioned in the README and the documentation exist                               |

The synthetic drops (`make_synthetic_drop` in `conftest.py`) are anti-aliased images of a drop computed from
known parameters: the tests check that these parameters are recovered by the whole analysis.
The expected values in `test_reference_images.py` are the results of the current implementation:
if a change of the method modifies them on purpose, update them.
