# Third-party data in rullama-audio-ffi

The crate's own code is MIT OR Apache-2.0. With the `tts-kokoro` feature the
built library also contains the following data. None of it is GPL.

## In this repository

- `data/g2p_en.f16`: the weights of the grapheme-to-phoneme model of
  [g2p_en](https://github.com/Kyubyong/g2p) 2.1.0 by Kyubyong Park and
  Jongseok Kim, converted to half floats by `tools/convert_g2p_en.py` (the
  values are otherwise unchanged). Licensed under the Apache License 2.0. The
  model was trained on [CMUdict](https://github.com/cmusphinx/cmudict)
  (Copyright Carnegie Mellon University, BSD-2-Clause).
- `src/tts/vocab.rs`: the symbol table (`vocab`) of
  [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)'s `config.json`
  (revision `f3ff3571791e39611d31c381e3a41a3af07b4987`) by hexgrad. Licensed
  under the Apache License 2.0.

## Compiled in from dependencies

- [misaki-rs](https://github.com/MicheleYin/misaki-rs) 0.11.0 (MIT,
  Copyright 2026 Michele Yin) embeds:
  - the English pronunciation dictionaries of
    [misaki](https://github.com/hexgrad/misaki) (`us_gold.json`,
    `us_silver.json`, `gb_gold.json`, `gb_silver.json`; byte-identical to
    misaki revision `fba1236595f2d2bf21d414ba6e57d25256afada3`). Apache
    License 2.0;
  - part-of-speech tagger weights and tokenizer rules extracted from
    [spaCy](https://github.com/explosion/spaCy)'s `en_core_web_sm` model.
    MIT (Copyright ExplosionAI GmbH).
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) 1.22.0 (MIT,
  Copyright Microsoft Corporation), linked statically from the build that
  [ort](https://github.com/pykeio/ort) 2.0.0-rc.10 downloads. ONNX Runtime's
  own third-party notices are in its repository (`ThirdPartyNotices.txt`).

## Not included

Model files are provided by the host at run time and are not part of this
crate or of the built library: Whisper ggml models (MIT), the Kokoro-82M ONNX
model and its voices (Apache-2.0).

espeak-ng (GPL-3.0) is not used, linked or bundled.
