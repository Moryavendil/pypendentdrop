"""Consistency checks between the documentation and the package."""
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent


def declared_commands():
    pyproject = (ROOT / 'pyproject.toml').read_text()
    return set(re.findall(r'^([\w-]+)\s*=\s*"pypendentdrop\.', pyproject, flags=re.MULTILINE))


def test_commands_are_declared():
    assert {'ppd-cli', 'ppd-gui', 'pypendentdrop-cli', 'pypendentdrop-gui'} <= declared_commands()


def test_readme_and_docs_use_existing_commands():
    commands = declared_commands()
    for path in [ROOT / 'README.md'] + sorted((ROOT / 'docs' / 'source').glob('*.rst')):
        # indented or console lines that run a command, e.g. "    ppd-gui" or "   $ ppd-cli -h"
        for command in re.findall(r'^\s+(?:\$ )?(p\w*-(?:cli|gui))\b', path.read_text(), flags=re.MULTILINE):
            assert command in commands, f'{path.name} mentions the command {command}, which does not exist'
