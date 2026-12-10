#!/usr/bin/env python3
"""
Generate the frozen case list for the kit inspection acceptance test.

The structure is fixed by design (how many faults of each kind). The content
is drawn by a seeded generator (which slots get the faults), so nobody chooses
which slot is tested.

Slots are dealt from a shuffled deck without replacement, so every slot is
used before any slot repeats.

Run once and keep the output. Do not regenerate after testing begins.

    python3 generate_uat_cases.py            # uses SEED below
    python3 generate_uat_cases.py --seed 7   # a replication set
"""

import argparse
import csv
import datetime
import hashlib
import random

SEED = 20261026          # published; changing it changes the whole case list
N_SLOTS = 26
G1 = [f'p{i}' for i in range(1, 7)]           # the six invertible parts
ALL = [f'p{i}' for i in range(1, N_SLOTS + 1)]
LIGHTING = 'lab_normal'        # single condition; see UAT Plan section 3.1

# stratum -> (count, n_missing, n_inverted)
STRATA = [
    ('N',  3, 0, 0),      # nominal
    ('M', 10, 1, 0),      # single missing
    ('D2', 5, 2, 0),      # double missing
    ('D3', 3, 3, 0),      # triple missing
    ('D5', 2, 5, 0),      # five missing
    ('O1', 6, 0, 1),      # single inverted
    ('O2', 2, 0, None),   # multi inverted: 2 then 6
    ('C',  6, None, None),# combined
    ('RT', 3, None, 0),   # rotated kit, carrying faults
    ('U',  3, 0, 0),      # ambiguity probe
]


class Deck:
    """Deals without replacement; reshuffles only when exhausted."""

    def __init__(self, items, rng):
        self.items, self.rng = list(items), rng
        self.pile = []
        self.cycles = 0
        self._refill()

    def _refill(self):
        self.pile = list(self.items)
        self.rng.shuffle(self.pile)
        self.cycles += 1

    def draw(self, n=1, exclude=()):
        out = []
        tries = 0
        while len(out) < n:
            if not self.pile:
                self._refill()
            card = self.pile.pop()
            if card in exclude or card in out:
                # Put the excluded card at the bottom of the pile instead of discarding it,
                # so it is still dealt within the same cycle and no slot falls a draw behind.
                self.pile.insert(0, card)
                tries += 1
                if tries > 4 * len(self.items):
                    raise RuntimeError('deck exhausted under exclusion')
                continue
            out.append(card)

        def _k(s):
            return int(s[1:]) if s[:1] == 'p' and s[1:].isdigit() else 0

        return sorted(out, key=_k)


def build(seed):
    rng = random.Random(seed)
    missing_deck = Deck(ALL, rng)
    invert_deck = Deck(G1, rng)

    cases = []
    n = 0

    def add(stratum, missing=(), inverted=(), note=''):
        nonlocal n
        n += 1
        cases.append(dict(
            case_id=f'C{n:03d}',
            stratum=stratum,
            missing=' '.join(missing),
            inverted=' '.join(inverted),
            n_missing=len(missing),
            n_inverted=len(inverted),
            lighting=LIGHTING,
            condition=note,
            expected='GOOD' if not (missing or inverted or stratum == 'U') else 'BAD',
        ))

    for stratum, count, n_miss, n_inv in STRATA:
        if stratum in ('N', 'U'):
            for _ in range(count):
                if stratum == 'U':
                    slot = invert_deck.draw(1)[0]
                    add('U', note=f'{slot} seated ambiguously: half-seated, '
                                  f'offset across the slot edge, or a foreign object')
                else:
                    add('N')
        elif stratum in ('M', 'D2', 'D3', 'D5'):
            for _ in range(count):
                add(stratum, missing=missing_deck.draw(n_miss))
        elif stratum == 'O1':
            for _ in range(count):
                add(stratum, inverted=invert_deck.draw(1))
        elif stratum == 'O2':
            add('O2', inverted=invert_deck.draw(2))
            add('O2', inverted=sorted(G1, key=lambda s: int(s[1:])))
        elif stratum == 'C':
            for n_i, n_m in ((1, 2), (1, 3), (2, 2), (2, 3), (1, 2), (2, 3)):
                inv = invert_deck.draw(n_i)
                add('C', missing=missing_deck.draw(n_m, exclude=inv), inverted=inv)
        elif stratum == 'RT':
            # rotated kit carrying faults, so geometry and classification are tested
            # together. Direction is drawn; magnitude is not measured.
            dir_deck = Deck(['clockwise', 'counter-clockwise'], rng)
            for n_m in (1, 2, 2):
                d = dir_deck.draw(1)[0]
                add('RT', missing=missing_deck.draw(n_m),
                    note=f'kit rotated {d} by roughly 20-30 degrees, '
                         f'by eye, not measured; camera unmoved')

    order = list(range(len(cases)))
    rng.shuffle(order)
    for pos, idx in enumerate(order, start=1):
        cases[idx]['order'] = pos
    cases.sort(key=lambda c: c['order'])

    return cases, missing_deck, invert_deck


def coverage(cases):
    miss, inv = {}, {}
    for c in cases:
        for s in c['missing'].split():
            miss[s] = miss.get(s, 0) + 1
        for s in c['inverted'].split():
            inv[s] = inv.get(s, 0) + 1
    return miss, inv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--out', default='uat_cases.csv')
    args = ap.parse_args()

    cases, _, _ = build(args.seed)
    miss, inv = coverage(cases)

    cols = ['order', 'case_id', 'stratum', 'missing', 'inverted', 'n_missing',
            'n_inverted', 'lighting', 'condition', 'expected',
            'session', 'run_at', 'operator']
    for c in cases:
        c.setdefault('session', '')
        c.setdefault('run_at', '')
        c.setdefault('operator', '')

    with open(args.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(cases)

    digest = hashlib.sha256(open(args.out, 'rb').read()).hexdigest()[:16]

    print(f'seed            {args.seed}')
    print(f'generated       {datetime.datetime.now().isoformat(timespec="seconds")}')
    print(f'cases           {len(cases)}')
    print(f'live Pi runs    {len(cases) * 4}   (four configurations per state)')
    print(f'written to      {args.out}')
    print(f'sha256[:16]     {digest}        <- record this; it freezes the list')

    print('\nmissing coverage (every slot must be >= 1):')
    print('  ' + '  '.join(f'{s}:{miss.get(s, 0)}' for s in ALL))
    gaps = [s for s in ALL if miss.get(s, 0) == 0]
    print(f'  uncovered: {gaps if gaps else "none"}')

    print('\ninverted coverage (every Group 1 slot must be >= 1):')
    print('  ' + '  '.join(f'{s}:{inv.get(s, 0)}' for s in G1))

    print('\nwork order, first 10 by execution order:')
    print(f'  {"ord":>4s} {"case":6s} {"str":4s} {"missing":22s} {"inverted":14s} lighting')
    for c in cases[:10]:
        print(f'  {c["order"]:4d} {c["case_id"]:6s} {c["stratum"]:4s} '
              f'{c["missing"][:22]:22s} {c["inverted"][:14]:14s} {c["lighting"]}')


if __name__ == '__main__':
    main()
