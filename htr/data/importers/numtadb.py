"""NumtaDB (handwritten Bangla digits, CC BY-SA - record that licence in the dataset_version manifest's `sources`). Already used:
`studio/synthgen.py.load_pool()` reads it from `data/bangla_digits/numtaX_train.npy` + `numtaY_train.npy` to drive the existing
number/date/bp card-cell compositor. This module does not reimplement that loader - it is a one-line pointer so dataset tooling
that enumerates "what public sources feed the synthetic generators" finds NumtaDB listed next to BanglaLekha, BanglaWriting and
BN-HTRd, with its own licence string, instead of this one being invisible because it predates the `htr.data` package."""
SOURCE = "numtadb"
LICENCE = "CC BY-SA"
NOTE = "already wired in via studio/synthgen.py's digit pool (htr.data.synth.generate_digit_cells delegates to it); no separate loader here."
