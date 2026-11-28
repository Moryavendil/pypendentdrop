"""The example script mentioned in the README runs, whether the optimization succeeds or not."""
import re
import runpy
from pathlib import Path

import pytest

import pypendentdrop as ppd

pytest.importorskip('matplotlib')

ROOT = Path(__file__).parent.parent


@pytest.fixture
def run_example(monkeypatch, tmp_path):
    """Runs examplescript.py in tmp_path, where it saves its figure, reading the test image from the repository."""
    real_import_image = ppd.import_image
    # the script uses a path relative to the root of the repository
    monkeypatch.setattr(ppd, 'import_image', lambda path: real_import_image(str(ROOT / path)))
    monkeypatch.chdir(tmp_path)

    def run():
        import matplotlib.pyplot as plt
        try:
            runpy.run_path(str(ROOT / 'examplescript.py'), run_name='__main__')
        finally:
            plt.close('all')
    return run


def test_example_script(run_example, tmp_path, capsys):
    run_example()
    output = capsys.readouterr().out
    gamma = float(re.search(r'Surface tension gamma: ([\d.]+) mN/m', output).group(1))
    assert gamma == pytest.approx(70.6, rel=1e-2)
    assert (tmp_path / 'deleteme_comparison.png').stat().st_size > 0


def test_example_script_when_the_optimization_fails(run_example, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ppd, 'optimize_profile', lambda contour, parameters, **kwargs: (False, parameters))
    run_example()
    assert 'Optimization failed' in capsys.readouterr().out
    assert (tmp_path / 'deleteme_estimatedparameters.png').stat().st_size > 0
