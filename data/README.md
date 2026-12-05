# Data

There is **no external dataset**. All impressions are synthetic and generated on the fly,
deterministically, by `src/impression_generator.py` from the seeds in `config.py`:

* training pool: `seed`      (80,000 impressions)
* held-out test pool: `seed + 1` (40,000 impressions, never used for training or tuning)

Each impression has visible features (predicted CTR/CVR, quality, segment), hidden ground truth
(true CTR/CVR/value), the highest competing bid, and pre-drawn uniforms that decide click and
conversion, so every strategy sees identical luck on the same stream.
