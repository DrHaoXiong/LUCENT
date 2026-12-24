"""Create a tiny source and two targets, one with a deliberately missing label."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from lucent.spatial import directed_knn


def create(folder):
    folder.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).parent
    for file in [here/'project.toml', *here.glob('*.tsv')]:
        shutil.copyfile(file, folder/file.name)
    for i, name in enumerate(('source', 'target1', 'target2')):
        rng = np.random.default_rng(42+i)
        xy = rng.uniform(size=(48, 2))
        labels = np.where(xy[:, 0] < .5, 'Stroma', 'Epithelium')
        if i == 1:
            labels = np.where(labels == 'Stroma', 'Connective', labels)
        if i == 2:
            labels[:] = 'Stroma'
        counts = rng.poisson(np.exp(1.2 * xy[:, 1, None]) * np.array([1., .8]), size=(48, 2))
        opposite = int(counts[:, 0].max()) + 1 - counts[:, 0]
        counts = np.column_stack((counts, opposite, np.zeros(48, dtype=int)))
        sender, receiver = directed_knn(xy)
        np.savez_compressed(folder/(name+'.npz'), counts=counts, genes=['L', 'R', 'N', 'Z'],
                            labels=labels, coordinates=xy, sender=sender, receiver=receiver)
    return folder/'project.toml'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs/demo'))
    print(create(parser.parse_args().out))
