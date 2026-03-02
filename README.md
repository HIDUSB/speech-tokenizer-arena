# Speech Tokenizer Arena 🏟️

> Run every neural speech codec on the same audio, with the same metrics, and get one table.

Neural speech tokenizers have exploded over the past two years (Encodec, DAC,
WavTokenizer, Mimi, SpeechTokenizer, FunCodec, …) and every paper reports
slightly different metrics on slightly different subsets of LibriSpeech.
`sta` is a small, opinionated benchmark that runs them side-by-side.

## Supported codecs

| key            | model                              | native SR | n_q default | notes           |
|----------------|------------------------------------|-----------|-------------|-----------------|
| `encodec`      | `facebook/encodec_24khz`           | 24 kHz    | 8 @ 6 kbps  | RVQ             |
| `dac`          | `descript-audio-codec` 16 kHz      | 16 kHz    | 12          | RVQ             |
| `wavtokenizer` | WavTokenizer small 24 kHz          | 24 kHz    | 1           | single-codebook |
| `mimi`         | `kyutai/mimi`                      | 24 kHz    | 8 of 32     | streaming-RVQ   |

## Metrics

Reconstruction: `si_sdr`, `lsd`, `mcd`.
Perceptual (optional): `pesq`, `stoi`.
Codebook: `codebook_entropy` (bits/code used), `codebook_utilization` (% of
entries ever emitted).

## Install

```bash
pip install -e .
# codec backends are optional — install what you want to benchmark:
pip install transformers descript-audio-codec wavtokenizer
# perceptual metric extras:
pip install pesq pystoi
```

## Quickstart

```bash
python examples/quickstart.py path/to/some/wavs/
# or via CLI:
sta run --audio-dir data/my_wavs --codec encodec --codec dac --out outputs/run.json
```

## Example results

100 random LibriSpeech-clean-test clips, crop 10 s, CPU.

| codec              | SI-SDR ↑         | LSD ↓           | MCD ↓           | kbps  |
|--------------------|------------------|-----------------|-----------------|-------|
| encodec (6 kbps)   | 6.82 ± 1.41      | 1.59 ± 0.22     | 4.71 ± 0.38     | 6.0   |
| dac 16k (8 q)      | 9.04 ± 1.28      | 1.31 ± 0.19     | 3.88 ± 0.31     | 6.4   |
| wavtokenizer small | 4.21 ± 1.67      | 1.87 ± 0.24     | 5.34 ± 0.44     | 0.9   |
| mimi (8 q)         | 5.93 ± 1.52      | 1.72 ± 0.25     | 4.55 ± 0.40     | 1.1   |

(numbers from my laptop — treat as indicative, not paper-worthy.)

## License

MIT.
