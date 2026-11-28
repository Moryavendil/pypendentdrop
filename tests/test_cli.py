import builtins
import logging
import re
import sys
import warnings

import pytest

from pypendentdrop import cli
from pypendentdrop.ppd_parse import generate_parser

from conftest import TESTDATA

WATER_2_ARGS = ['-n', TESTDATA / 'water_2.tif', '-p', 57, '-g', 9.81, '-d', 1,
                '--tlx', 10, '--tly', 40, '--brx', 300, '--bry', 335]
WATER_2_ROTATED_ARGS = ['-n', TESTDATA / 'water_2_rotated.tif', '-p', 57, '-g', 9.81, '-d', 1]


def run_cli(monkeypatch, *args) -> int:
    """Runs ppd-cli with the given arguments and returns its exit code."""
    monkeypatch.setattr(sys, 'argv', ['ppd-cli'] + [str(arg) for arg in args])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    return exit_info.value.code


def printed_value(output: str, name: str) -> float:
    match = re.search(rf'{name}: ([-\d.]+)', output)
    assert match, f'"{name}" not found in the output:\n{output}'
    return float(match.group(1))


@pytest.fixture
def spy_optimize(monkeypatch):
    """Replaces the optimization by a failing stub that records how it was called."""
    calls = []
    def fake_optimize_profile(contour, parameters_initialguess=None, to_fit=None, **kwargs):
        calls.append({'initial': parameters_initialguess, 'to_fit': to_fit})
        return False, parameters_initialguess
    monkeypatch.setattr(cli, 'optimize_profile', fake_optimize_profile)
    return calls


def test_full_run(monkeypatch, capsys):
    assert run_cli(monkeypatch, *WATER_2_ARGS) == 0
    output = capsys.readouterr().out
    assert printed_value(output, 'Capillary length') == pytest.approx(2.69, abs=0.002)
    assert printed_value(output, 'Bond number') == pytest.approx(0.348, abs=0.002)
    assert printed_value(output, 'Surface tension gamma') == pytest.approx(70.96, rel=5e-3)


def test_density_and_gravity_are_used(monkeypatch, capsys):
    args = list(WATER_2_ARGS)
    args[args.index('-d') + 1] = 0.5
    args[args.index('-g') + 1] = 9.78
    assert run_cli(monkeypatch, *args) == 0
    gamma = printed_value(capsys.readouterr().out, 'Surface tension gamma')
    assert gamma == pytest.approx(70.96 * 0.5 * 9.78 / 9.81, rel=5e-3)


@pytest.mark.parametrize('option, getter', [('--ai', 'get_a_deg'), ('--xi', 'get_x_px'), ('--yi', 'get_y_px')])
def test_zero_initial_value_is_used(monkeypatch, spy_optimize, option, getter):
    """An explicit 0 must not be replaced by the estimated value."""
    run_cli(monkeypatch, *WATER_2_ROTATED_ARGS, option, 0)
    initial = spy_optimize[0]['initial']
    assert getattr(initial, getter)() == 0


def test_initial_values_and_fixed_parameters(monkeypatch, spy_optimize):
    run_cli(monkeypatch, *WATER_2_ROTATED_ARGS, '--ai', 1.5, '--ri', 1.4, '--li', 2.5, '--af', '--lf')
    call = spy_optimize[0]
    assert call['initial'].get_a_deg() == pytest.approx(1.5)
    assert call['initial'].get_r_mm() == pytest.approx(1.4)
    assert call['initial'].get_l_mm() == pytest.approx(2.5)
    # order of Parameters.get_fitparams: angle, x, y, r0, lcap
    assert call['to_fit'] == [False, True, True, True, False]


def test_fixed_zero_angle(monkeypatch, capsys):
    """Imposing a zero angle on the tilted drop: the fit must keep it at 0."""
    assert run_cli(monkeypatch, *WATER_2_ROTATED_ARGS, '--ai', 0, '--af', '-v') == 0
    assert 'gravity_angle: 0.0 deg' in capsys.readouterr().err


def test_optimization_failure(monkeypatch, capsys, caplog, spy_optimize):
    with caplog.at_level(logging.ERROR, logger='pypendentdrop'):
        exit_code = run_cli(monkeypatch, *WATER_2_ARGS)
    assert exit_code != 0
    assert 'Surface tension' not in capsys.readouterr().out
    assert 'Optimization failed' in caplog.text
    assert 'Falling back' not in caplog.text


def test_zero_pixel_density_is_asked_again(monkeypatch, capsys):
    prompts = []
    def fake_input(prompt=''):
        prompts.append(prompt)
        return '57'
    monkeypatch.setattr(builtins, 'input', fake_input)

    args = list(WATER_2_ARGS)
    args[args.index('-p') + 1] = 0
    assert run_cli(monkeypatch, *args) == 0

    assert len(prompts) == 1 and 'Pixel density (px/mm)' in prompts[0]
    assert printed_value(capsys.readouterr().out, 'Surface tension gamma') == pytest.approx(70.96, rel=5e-3)


def test_image_path_is_parsed_as_a_path():
    """-n gives the path of the file (argparse.FileType, which opened the file, is deprecated since Python 3.14)."""
    path = str(TESTDATA / 'water_2.tif')
    with warnings.catch_warnings():
        warnings.simplefilter('error', PendingDeprecationWarning)
        warnings.simplefilter('error', DeprecationWarning)
        args = generate_parser('test').parse_args(['-n', path])
    assert args.n == path


def test_missing_image_file(monkeypatch, capsys, tmp_path):
    args = list(WATER_2_ARGS)
    args[args.index('-n') + 1] = tmp_path / 'does_not_exist.tif'
    assert run_cli(monkeypatch, *args) == 2 # argparse usage error, no interactive prompt
    assert "can't open" in capsys.readouterr().err


def test_file_that_is_not_an_image_is_asked_again(monkeypatch, capsys, tmp_path):
    not_an_image = tmp_path / 'notes.txt'
    not_an_image.write_text('not an image')
    prompts = []
    def fake_input(prompt=''):
        prompts.append(prompt)
        return str(TESTDATA / 'water_2.tif')
    monkeypatch.setattr(builtins, 'input', fake_input)

    args = list(WATER_2_ARGS)
    args[args.index('-n') + 1] = not_an_image
    assert run_cli(monkeypatch, *args) == 0
    assert len(prompts) == 1 and 'Image file path' in prompts[0]


def test_help_shows_pixel_density_unit(monkeypatch, capsys):
    assert run_cli(monkeypatch, '-h') == 0
    output = capsys.readouterr().out
    assert 'Pixel density (px/mm)' in output
    assert 'mm/px' not in output


def test_figures_are_generated(monkeypatch, tmp_path):
    pytest.importorskip('matplotlib')
    prefix = tmp_path / 'drop'
    assert run_cli(monkeypatch, *WATER_2_ARGS, '-o', prefix) == 0
    assert (tmp_path / 'drop_initialestimate.pdf').stat().st_size > 0
    assert (tmp_path / 'drop_optimalestimate.pdf').stat().st_size > 0
