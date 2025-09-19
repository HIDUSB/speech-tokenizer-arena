# speech-tokenizer-arena

A small benchmark for neural speech tokenizers / codecs on the same audio,
same metrics. Supports **Encodec**, **DAC**, and **WavTokenizer** so far.

## What it does

For every (codec, audio clip) pair, it:

1. Resamples the clip to the codec's native rate
2. Encodes → tokens
3. Decodes → reconstruction
4. Scores reconstruction quality (SI-SDR, LSD, MCD, optional PESQ/STOI)
5. Logs codebook usage (entropy, utilization)

Outputs a single markdown table so you can actually compare codecs.

## Install

```bash
pip install -e .
# codec backends are optional:
pip install transformers descript-audio-codec wavtokenizer
# perceptual metric extras:
pip install pesq pystoi
```

## Quickstart

```bash
python examples/quickstart.py path/to/some/wavs/
```

## License

MIT.
