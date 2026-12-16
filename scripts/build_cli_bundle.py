#!/usr/bin/env python3
"""Assemble already-built native and media CLI executables without installing them."""

import argparse
import os
from pathlib import Path
import shutil
import tempfile


def publish(native: Path, media: Path, destination: Path) -> None:
    parent = destination.parent.resolve()
    destination = parent / destination.name
    parent.mkdir(parents=True, exist_ok=True)
    generations = parent / '.mforge-cli-bundles'
    generations.mkdir(exist_ok=True)
    if destination.is_symlink():
        previous = destination.resolve()
        if previous.parent != generations.resolve() or not previous.name.startswith('bundle-'):
            raise FileExistsError(f'output points outside the managed bundles: {destination}')
    elif destination.exists():
        raise FileExistsError(f'output is not a managed bundle link: {destination}')

    suffix = '.exe' if os.name == 'nt' else ''
    generation = Path(tempfile.mkdtemp(prefix='bundle-', dir=generations))
    try:
        shutil.copy2(native, generation / f'mforge{suffix}')
        shutil.copy2(media, generation / f'mforge-media{suffix}')
        generation.chmod(0o755)
        if os.name == 'nt' and not destination.is_symlink():
            generation.rename(destination)
        else:
            link = generation / '.publish'
            link.symlink_to(os.path.relpath(generation, parent), target_is_directory=True)
            link.replace(destination)
    except Exception:
        shutil.rmtree(generation)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--media', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    options = parser.parse_args()
    publish(options.native, options.media, options.destination)
    suffix = '.exe' if os.name == 'nt' else ''
    print(options.destination / f'mforge{suffix}')


if __name__ == '__main__':
    main()
