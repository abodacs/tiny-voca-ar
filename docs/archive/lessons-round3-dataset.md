# Lessons from the round-3 dataset run

## Budget

The $8 cap covered the render, not the scoring. The render cost $2.56. The first
score run cost $3.45 and crashed. The retry needs about $4.60. The dataset work
therefore costs about $10.60, not $8.

The cause is simple. One T4 cannot score 15,344 clips in an hour. Scoring needed
eight T4 shards. The first score run also paid for model loads and a long partial
pass before the crash.

Next time, price the scorer before the render. Reserve one cap for render and one
cap for score. Run a 200-clip score smoke before the full pass. Check that the
score stage can finish before it starts.

## Crash guard

`_spell_percent` called `cardinal` on a number from a Whisper transcript. One
transcript held a number past `cardinal`'s range. The scorer died after 11,388
clips. The fix returns the original text when `cardinal` raises `ValueError`.
`tests/test_numbers.py` now covers that case.

A judge must not be able to kill a long run on one bad input. Catch the known
range error at the judge boundary. Keep the score sheet frozen.

## GPU memory

`gpu_memory_utilization=0.9` OOMed on an A10G at 64 concurrent requests. The
nanovllm prefill graph needs more memory than its KV-cache budget reserves.
`0.7` works. The value is now `NANO_GPU_MEMORY_UTILIZATION`.

## Speed

The full render used eight A10G shards. It made 15,343 clips in 936 seconds of
wall time. Generation RTF was 0.0082, or 89× the PyTorch Way 2 baseline.
End-to-end RTF was 0.0090, or 81×. The 100× target was not reached on this
setup. One dropped clip failed its pace gate after the retry.

Eight shards was the right batch size for this run. More shards on a small pilot
gave fewer requests per shard, so batching got weaker and model load dominated.

## Quality

The 120-clip pilot passed the frozen v3.2 sheet at 77/120. On the 80 rows with a
PyTorch twin, the batch engine accepted 56 and PyTorch accepted 34. Abdullah
listened to 80 blind pairs and called every pair a tie. The batch engine keeps
the quality bar.

## Publish

Card counts come from `publish_corpus_v2.fill_card`. No count is typed in the
card. `scripts/combine_score_shards.py` fails loud on duplicate clip keys so the
card cannot double-count a clip.
