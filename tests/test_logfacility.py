import io
import logging
import sys

import pypendentdrop as ppd
from pypendentdrop import logfacility


def console_handlers():
    return [h for h in ppd.logger.handlers if isinstance(h, logging.StreamHandler)]


def test_set_verbose_twice_does_not_duplicate_messages(capsys):
    logfacility.set_verbose(1)
    logfacility.set_verbose(1)
    assert len(console_handlers()) == 1
    ppd.info('a message')
    assert capsys.readouterr().err.count('a message') == 1


def test_verbosity_levels(capsys):
    logfacility.set_verbose(0)
    ppd.info('hidden info')
    ppd.warning('shown warning')
    logfacility.set_verbose(2)
    ppd.debug('shown debug')
    ppd.trace('hidden trace')
    err = capsys.readouterr().err
    assert 'hidden' not in err
    assert 'shown warning' in err and 'shown debug' in err


def test_set_verbose_after_stderr_was_closed(monkeypatch):
    """sys.stderr may be replaced (and the old one closed) between two calls."""
    first = io.StringIO()
    monkeypatch.setattr(sys, 'stderr', first)
    logfacility.set_verbose(1)
    first.close()

    second = io.StringIO()
    monkeypatch.setattr(sys, 'stderr', second)
    logfacility.set_verbose(1) # must not try to flush the closed stream
    ppd.info('after replacement')
    assert 'after replacement' in second.getvalue()
