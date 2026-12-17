#!/usr/bin/env python3
"""Detect proton transfer in a DWFF water trajectory (Dynemol frames.pdb).

Each HX hydrogen is assigned to its nearest OX oxygen (minimum image, box from
the CRYST1 record of each frame). Residue numbers are not used: Dynemol
reassigns ownership only internally, so frames.pdb keeps the original numbering.

Reports, per frame, how many hydrogens sit on a different oxygen than in the
first frame, and how many oxygens carry 1 (OH-) or 3 (H3O+) hydrogens.

usage: python3 proton_transfer_check.py frames.pdb [more frames.pdb ...]
"""
import sys
import numpy as np


def frames(path):
    box, atoms = None, []
    for line in open(path):
        rec = line[:6]
        if rec == 'CRYST1':
            box = np.array([float(line[6:15]), float(line[15:24]), float(line[24:33])])
        elif rec in ('ATOM  ', 'HETATM'):
            atoms.append((line[12:16].strip(), [float(line[30:38]), float(line[38:46]),
                                                 float(line[46:54])]))
        elif rec.startswith('END'):          # ENDMDL or END closes a frame
            if atoms:
                yield box, atoms
            atoms = []
    if atoms:
        yield box, atoms


def owners(box, atoms):
    types = np.array([t for t, _ in atoms])
    xyz = np.array([x for _, x in atoms])
    O, H = xyz[types == 'OX'], xyz[types == 'HX']
    if box is None:
        raise SystemExit('no CRYST1 record: cannot apply periodic boundaries')
    d = H[:, None, :] - O[None, :, :]
    d -= box * np.round(d / box)
    r = np.linalg.norm(d, axis=2)
    nearest = r.argmin(axis=1)
    return nearest, r[np.arange(len(H)), nearest], len(O)


def main(paths):
    reference, n = None, 0
    total_moves, max_ions = 0, 0
    frames_with_moves, moved_last = [], 0
    print(f'{"frame":>6} {"moved H":>8} {"OH-":>5} {"H3O+":>5} {"max O-H (A)":>12}')
    for path in paths:
        for box, atoms in frames(path):
            nearest, dist, n_o = owners(box, atoms)
            if reference is None:
                reference = nearest.copy()
            count = np.bincount(nearest, minlength=n_o)
            moved = int((nearest != reference).sum())
            oh, h3o = int((count == 1).sum()), int((count == 3).sum())
            total_moves = max(total_moves, moved)
            if moved:
                frames_with_moves.append(n)
            moved_last = moved
            max_ions = max(max_ions, oh + h3o)
            print(f'{n:6d} {moved:8d} {oh:5d} {h3o:5d} {dist.max():12.3f}')
            n += 1
    print(f'\n{n} frames; at most {total_moves} hydrogen(s) away from their first-frame oxygen; '
          f'at most {max_ions} ion(s) (OH- + H3O+) in one frame.')
    if not frames_with_moves:
        print('proton transfer: none detected')
    elif moved_last == 0:
        print(f'proton transfer: transient only, in frame(s) {frames_with_moves}; every '
              'hydrogen is back on its original oxygen in the last frame')
    else:
        print(f'proton transfer: YES, {moved_last} hydrogen(s) on a different oxygen in the '
              f'last frame (moves seen in {len(frames_with_moves)} frame(s))')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
