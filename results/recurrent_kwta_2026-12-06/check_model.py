"""Run all model checks, adapting only Python 3.11 test syntax on Python 3.10."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import types
import unittest

OUTPUT = Path(__file__).resolve().parent
REPOSITORY = OUTPUT.parents[1]
sys.path.insert(0, str(REPOSITORY))


def main():
    """Save the complete test log and an explicit compatibility receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    suite = unittest.TestSuite()
    adaptations = []
    hashes = {}
    for path in sorted((REPOSITORY / "tests").glob("test_*.py")):
        hashes[path.relative_to(REPOSITORY).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        source = path.read_text(encoding="utf-8")
        if sys.version_info < (3, 11) and path.name == "test_conditions.py":
            for condition in ("baseline", "interference"):
                original = f'lookup[*key, "{condition}"]'
                replacement = f'lookup[key + ("{condition}",)]'
                assert source.count(original) == 1
                source = source.replace(original, replacement)
                adaptations.append(dict(file=path.name, original=original,
                                        replacement=replacement))
        module = types.ModuleType(path.stem)
        module.__file__ = str(path)
        exec(compile(source, str(path), "exec"), module.__dict__)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    with (output / "model_checks.log").open("w", encoding="utf-8") as handle:
        result = unittest.TextTestRunner(stream=handle, verbosity=2).run(suite)
    receipt = dict(passed=result.wasSuccessful(), tests=result.testsRun,
                   failures=len(result.failures), errors=len(result.errors),
                   python_version=sys.version, test_sha256=hashes,
                   syntax_adaptations_in_memory=adaptations)
    (output / "model_checks.json").write_text(json.dumps(receipt, indent=2) + "\n",
                                             encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
