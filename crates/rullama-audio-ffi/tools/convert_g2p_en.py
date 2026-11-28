#!/usr/bin/env python3
"""Convert g2p_en's seq2seq weights to the flat file src/tts/lts.rs embeds.

g2p_en (https://github.com/Kyubyong/g2p, Apache-2.0) ships a small GRU
encoder/decoder trained on CMUdict that predicts ARPAbet for words outside
the dictionary. This script reads its `checkpoint20.npz` (from the g2p_en
2.1.0 wheel on PyPI, SHA-256
2a7aabf1fc7f270fcc3349881407988c9245173c2413debbe5432f4a4f31319f) and writes
`data/g2p_en.f16`:

    magic  b"RLG2P\\x01\\0\\0"
    u32 LE  embedding size, u32 LE  hidden size
    then, as IEEE half floats (LE), row-major:
      enc_emb  (29, emb)      enc_w_ih (3*hid, emb)  enc_w_hh (3*hid, hid)
      enc_b_ih (3*hid)        enc_b_hh (3*hid)
      dec_emb  (74, emb)      dec_w_ih (3*hid, emb)  dec_w_hh (3*hid, hid)
      dec_b_ih (3*hid)        dec_b_hh (3*hid)
      fc_w     (74, hid)      fc_b     (74)

Usage: convert_g2p_en.py checkpoint20.npz out.f16
"""
import struct
import sys

import numpy as np

ORDER = [
    "enc_emb", "enc_w_ih", "enc_w_hh", "enc_b_ih", "enc_b_hh",
    "dec_emb", "dec_w_ih", "dec_w_hh", "dec_b_ih", "dec_b_hh",
    "fc_w", "fc_b",
]


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    v = np.load(src)  # allow_pickle stays False
    emb = v["enc_emb"].shape[1]
    hid = v["enc_w_hh"].shape[1]
    assert v["enc_emb"].shape == (29, emb)
    assert v["dec_emb"].shape == (74, emb)
    assert v["enc_w_ih"].shape == (3 * hid, emb)
    assert v["fc_w"].shape == (74, hid)
    with open(dst, "wb") as f:
        f.write(b"RLG2P\x01\0\0")
        f.write(struct.pack("<II", emb, hid))
        for name in ORDER:
            f.write(np.ascontiguousarray(v[name], dtype="<f4").astype("<f2").tobytes())


if __name__ == "__main__":
    main()
