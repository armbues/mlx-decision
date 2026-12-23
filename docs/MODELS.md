# Models

The model families mlx-decision runs, what each reads and how much
memory it needs. The README has a short version of this table.

- [Which model to start with](#which-model-to-start-with)
- [How they read a request](#how-they-read-a-request)
- [Memory](#memory)
- [Clef](#clef), [pplx](#pplx), [d3](#d3), [GLiDE](#glide), [Base Labs](#base-labs),
  [Nemotron](#nemotron), [H2O-Lightning](#h2o-lightning), [d1 LFM3](#d1-lfm3), [d1](#d1), [Laya](#laya),
  [Julia](#julia)

| Model | Size | Input | Limit | Memory | Short request | Speedup | Good at |
|---|---|---|---|---|---|---|---|
| Cloudflare's [clef-flash](https://huggingface.co/Cloudflare/clef-flash) | 9B | text, images | 16,384 tokens | 19 GB (8-bit: 11 GB) | 0.25 s | 3.5x | knowledge, classification, many options, images |
| Cloudflare's [clef](https://huggingface.co/Cloudflare/clef) | 27B | text, images | 16,384 tokens | 54 GB (8-bit: 32 GB, 4-bit: 19 GB) | 1.1 s (8-bit) | 3.7x (bf16) | as clef-flash, a little better on entailment (8-bit) |
| Perplexity's [pplx-decider-flash-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) | 4B | text, images | 32,768 tokens per question (up to 262,144) | 11 GB (8-bit: 7.5 GB) | 0.23 s (M2 Ultra) | - | sentiment, answer type, images up to 1.6 MP; each question read on its own; distilled from the 27B |
| Perplexity's [pplx-decider-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-v1.3) | 27B | text, images | 32,768 tokens per question (up to 262,144) | 52 GB (8-bit: 29 GB, 4-bit: 17 GB) | - | - | as flash, and more accurate; not run here |
| vLLM Semantic Router's [d3-flash](https://huggingface.co/vllm-sr/d3-flash) | 9B | text, images | 32,768 tokens per question (up to 262,144) | 19 GB (8-bit: 12 GB) | 0.23 s | - | entailment, knowledge, images, calibrated scores; five more sizes from 0.6B to 27B |
| vLLM Semantic Router's [d3.1-nano](https://huggingface.co/vllm-sr/d3.1-nano) | 2B | text, images | 32,768 tokens per question (up to 262,144) | 6.3 GB | 0.14 s (M2 Ultra) | - | small and fast, many questions on one state (the state read once); the best 2B on answer type and entailment |
| Fastino's [GLiDE-9B](https://huggingface.co/fastino/GLiDE-9B) | 9B | text | 40,000 tokens per question (up to 262,144) | 21 GB (8-bit: 12 GB) | 0.29 s | - | entailment and science questions, calibrated; commercial use limited by its licence |
| Fastino's [GLiDE-2B](https://huggingface.co/fastino/GLiDE-2B) | 2B | text | 40,000 tokens per question (up to 262,144) | 6.3 GB | 0.05 s | - | small and fast, level with the 9B on answer type and offensive tweets; commercial use limited by its licence |
| Fastino's [GLiDE-0.8B](https://huggingface.co/fastino/GLiDE-0.8B) | 0.8B | text | 40,000 tokens per question (up to 262,144) | 3.7 GB | 0.03 s | - | the smallest GLiDE, not on the benchmarks; commercial use limited by its licence |
| Base Labs' [elephant-1](https://huggingface.co/baselabs/elephant-1) | 9B | text, images | 16,384 tokens per question (up to 262,144) | 18 GB (8-bit: 11 GB) | 0.29 s | - | entailment and science questions, calibrated; a request's questions share one pass over the state |
| Base Labs' [mammoth-1](https://huggingface.co/baselabs/mammoth-1) | 27B | text, images | 16,384 tokens per question (up to 262,144) | 8-bit: 33 GB | - | - | as elephant-1; checked only as an 8-bit copy |
| Base Labs' [joey-1](https://huggingface.co/baselabs/joey-1) | 2B | text, images | 16,384 tokens per question (up to 262,144) | 5.0 GB (8-bit: 3.4 GB) | 0.07 s | - | small and fast, as elephant-1 in its reading; offensive tweets, weaker on answer type and sentiment |
| NVIDIA's [Nemotron 3.5 Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) | 8B | text | 32,768 tokens per question (up to 131,072) | 18 GB (read for throughput: 23 GB; 8-bit: 11 GB) | 0.44 s (M2 Ultra) | - | entailment, answer type, sentiment, though overconfident; up to 256 options; reads the state with each question or once for all of them |
| H2O.ai's [H2O-Lightning-4B](https://huggingface.co/h2oai/h2o-lightning-4b) | 4B | text, images | 131,072 tokens per question | 9 GB up to 4,000 tokens, 23 GB at 114,250 | 0.61 s (M2 Ultra) | - | answer type, entailment, science questions, images, long states; calibrated, unsure answers read twice |
| LiquidAI's [d1-2B](https://huggingface.co/LiquidAI/d1-2B) | 1.9B | text, images, many languages | 32,768 tokens per set of 16 questions (up to 128,000) | 5.3 GB | 0.04 s | 1.4x | small and fast, images; answers depend on which questions are asked together; commercial use limited by its licence |
| LiquidAI's [d1-3B](https://huggingface.co/LiquidAI/d1-3B) | 3B | text, many languages | 32,768 tokens per question | 12 GB | 0.06 s | 1.1x | small and fast, many questions on one state; commercial use limited by its licence |
| [laya](https://huggingface.co/convaiinnovations/laya) | 421M | English text | 512 tokens per question | 1.8 GB | 16 ms | 3.0x | topic classification of English text |
| [laya-typed-decisions](https://huggingface.co/convaiinnovations/laya-typed-decisions) | 421M | English text | 1,024 tokens per question | 1.7 GB | 16 ms | 2.9x | as laya, tuned for typed decision workflows |
| [laya-multilingual](https://huggingface.co/convaiinnovations/laya-multilingual) | 322M | text, 100+ languages | 1,024 tokens per question | 1.6 GB | 8 ms | 2.5x | topic classification in many languages |
| Supersonic Labs' [Julia-1](https://huggingface.co/SupersonicLabs/Julia-1) | 144M | text, many languages | 8,192 tokens per question | 1.4 GB | 6 ms | 2.0x | emotion and routing with 2 to 20 options, long states |

"Short request": one question about a state of about 250 tokens, on an
Apple M5 Pro, or an M2 Ultra where marked (not measured on the M5 Pro;
the two Macs' times are not directly comparable). "Speedup": the same request against the model's own PyTorch
code on the same Mac (MPS), with the same answers; across all measured
requests it ranges from 1.4 to 6 times ([Speed](BENCHMARKS.md#speed-compared-with-pytorch)), except for
d1-3B, whose own code is about as fast (0.9 to 1.2 times). Clef 27B's
reference does not fit that Mac in bf16, so its speedup was measured on
an M2 Ultra; pplx's was not measured, nor H2O-Lightning's, whose release runs on vLLM with CUDA. d3-flash's own runtime was compared over a whole
test set, not per request: it took 2.9 times as long; GLiDE's code,
with GLiDE-9B, 3.2 times (with GLiDE-0.8B, 7.1 times); Base Labs'
engine, with elephant-1, 3.6 times as long. How the models
differ is [below](#how-they-read-a-request).

## Which model to start with

By your Mac's memory, among the models measured on the
[benchmarks](BENCHMARKS.md#accuracy):

- **16 GB**: pplx-decider-flash-v1.3 or H2O-Lightning-4B, both 4B with
  images: pplx flash the best of all on sentiment (SST-5 61.7%) and
  ahead of Jev on answer type (TREC 94.6%), H2O-Lightning ahead of it
  on entailment (62.3% against 60.6%) and science questions (95.6%
  against 94.4%), with states up to 131,072 tokens on a larger Mac (23 GB
  at 114,250 tokens, 9 GB up to 4,000). For many questions
  about one state, d3.1-nano (2B) reads the state once and is the best
  of the 2B models on answer type, entailment and science questions;
  d1-3B is small and fast (0.06 s a question), and d1-2B smaller and
  faster still (0.04 s), with pictures, level with d1-3B; check
  their licence before commercial use. For entailment, an 8-bit copy
  of GLiDE-9B (9.3 GB to load, 11.9 GB at its peak on 40,000-token
  questions, at the edge of a 16 GB Mac's GPU working set): the full
  model scores 74.2% on ANLI round 3, and the copy stays within 0.045
  of it on the test set (it was not run on the benchmarks itself);
  text only, and its licence also limits commercial use.
- **32 GB or more**: clef-flash, the most accurate on classification
  (TREC 96.8%), with images; elephant-1 when entailment matters (ANLI
  round 3: 74.5% against clef-flash's 50.8%, ahead of Jev) and for
  science questions (OpenBookQA 96.8%), with images too; GLiDE-9B,
  level with it on entailment (74.2%) and better calibrated, for text;
  Nemotron 3.5 Decision next (69.8%, text only, overconfident), then
  d3-flash (64.3%).
- **48 GB or more**: an 8-bit copy of Clef 27B (a little ahead of
  clef-flash on entailment and calibration) or of pplx-decider-v1.3
  (not measured yet; its v1.1 was close to Jev on entailment).
- **Any Mac, many short texts**: laya for English topics,
  laya-multilingual for other languages (89.8% on TREC, in
  milliseconds); both are weak at entailment and science questions.

pplx-decider-flash-v1.2, the model in the Studio's screenshots, is
flash's previous release: it asks all questions of a request in one
pass, where v1.3 reads each question on its own, a pass each; on the
benchmarks v1.3 is level with it or a little ahead on all but
entailment. d3-mini (4B, 9.1
GB) is level with d3-flash at under half its size (ahead on answer type
and sentiment, 5 points behind on entailment). Compare
in the Studio, on your own examples, says more than any benchmark.

## How they read a request

The models differ in size and in how they read a request. Clef reads the
state once and answers all questions together; pplx v1.2 reads the state
and all questions as one sequence, so the questions see each other and
its input limit applies to the whole request; d3, GLiDE, Laya, Julia
and pplx v1.1 read each question on its own, with the whole state, so their input
limit applies per question and their time grows with the number of
questions. pplx v1.3 does too, with attention looking both ways over
each question's sequence.
d1 also reads each question on its own, but after the state, which it
computes once per request, so more questions cost little; H2O-Lightning
does the same when read one-way. Read two-way, its release's default,
H2O-Lightning reads each question's whole prompt, state included, with
attention looking both ways over it, so its time grows with the number
of questions; v2.0 also reads an unsure answer a second time. Base Labs
and d3.1-nano compute the state once too, reading it both ways, and then
run the questions together in one batch: each sees the state and
itself, never the other questions. Nemotron can do either: by default it
reads the state again with each question, and in its throughput reading
once per request; in both, a question never sees the others. d1 LFM3 reads the questions in sets of
16, each set one sequence with the whole state, in which the state's
tokens also see the set's questions; so its answers depend on which
questions share a set and in what order.

## Memory

Before reading the weights, loading checks that the model fits: its
weights plus 10% must be within the GPU's recommended working set
(macOS swaps beyond it). A model that does not fit is refused with both
sizes and, for Clef, pplx, d3, GLiDE, Base Labs, Nemotron and H2O-Lightning, the `convert` command for a
smaller copy that fits.
`--no-memory-check` loads it anyway.

## Clef

Cloudflare's clef-flash (9B) and clef (27B) take text and images (videos
are rejected) up to 16,384 tokens; a longer state is cut to fit.

### Which copy fits

Each Clef model runs in bf16 as released or as a quantized copy. The fit
check asks for the weights plus 10% within the GPU's working set, which
is about three quarters of a Mac's memory on a 16 GB Mac (12.7 GB) and
four fifths on a 64 GB Mac (55.7 GB) (`mlx-decision benchmark` prints
it):

| Copy | clef-flash needs | Clef 27B needs |
|---|---|---|
| bf16 (as released) | 21.0 GB: 32 GB Macs and up | 60.5 GB: 96 GB Macs and up |
| 8-bit | 11.7 GB: 16 GB Macs and up | 32.7 GB: 48 GB Macs and up |
| 4-bit | 6.8 GB: 16 GB Macs and up | 17.9 GB: 32 GB Macs and up |

Peak memory at the full 16,384 tokens: clef-flash 19.0 GB in bf16 and
11.2 GB in 8-bit; Clef 27B 32 GB in 8-bit and 19.5 GB in 4-bit.
[`download --bits`](CLI.md#getting-a-model-download) stores a quantized copy directly;
[convert](CLI.md#quantizing-convert) makes one from a full download and
offers mixed precision, which changes fewer answers than uniform 4-bit.

Clef 27B is three to four times slower than clef-flash and only a little
more accurate on our benchmarks, mainly on entailment, with better
calibrated probabilities (8-bit, see the table above). In bf16 it
matches Cloudflare's reference within 0.031 per probability (measured
on an M2 Ultra, where it is 3.7 times faster than the reference); the
8-bit copy changed one of 177 answers, the 4-bit copy three.

### Images

The Python API takes images as file paths,
bytes, PIL images or data URLs; `run` and `chat` take files (`--image`,
`/image`); the server takes data URLs only. They must be PNG, JPEG or WebP,
at most about 89 million pixels. Each image is resized the way Cloudflare's
processor does it and costs one token per 32x32 pixels. Images larger than
2 megapixels (about 2,048 tokens) are shrunk to that size, which changed no
answer in our tests, even on screenshots with small text; `--max-image-mp`
(Python: `max_image_pixels`) sets another cap, and `0` lifts it to the
processor's own maximum (16.7 MP), as Cloudflare's reference does. A
1024x768 image (768 tokens) with a short state and three questions takes
0.84 s on clef-flash ([more sizes](BENCHMARKS.md#images)).

Images count against the input limit together with the questions: the
state is cut first, and a request whose images and questions alone do not
fit fails with an error on `images`. The vision tower (0.85 GB) loads with
the first image request.

### Reusing a state

Clef keeps what it computed for recent states (up
to 2 GB per model), so a request with the same state and images as a
recent one, and other questions, computes only the new questions: on
clef-flash, a 16,384-token state takes about 10 s the first time and
0.2 s for one new question after that (1.5 s for twenty). The answers
are the same as without reuse, within the parity tolerance.
`--prefix-cache GB` on `run`, `chat`, `server` and `mcp` (Python:
`prefix_cache_gb`) changes the amount; 0 turns it off. Base Labs,
H2O-Lightning read one-way and d1 keep recent states the same way (d1 only states long enough to be
worth it). pplx, d3, H2O-Lightning read two-way, d1 LFM3, Laya and Julia
read the state together with the questions, so they have nothing to
reuse. Nemotron keeps nothing between requests either: its throughput
reading shares the state within one request only.

## pplx

Perplexity's pplx-decider-v1.3 (27B, fine-tuned from Qwen3.8-27B, the
same architecture as Clef 27B) and pplx-decider-flash-v1.3 (4B, on
Qwen3.5-4B, distilled from the 27B) answer each question in its own
sequence: the state (and its images), then that question with its
options, followed by a marker where its answer is read out. The
full-attention layers read the sequence both ways, so the state is read
with the question in view. Questions do not see each other: an answer
does not change when other questions are added, removed or reordered,
and five questions take five times as long as one. Both take text and
images and up to 255 options or score levels. This is the release's
default reading (`separate`); its `isolated` reading, which shares the
state between a request's questions at the cost of answers that shift
with them, is not offered, nor its Locate questions (verbatim spans,
from a separate adapter that `download` leaves out; a `locate` question
is refused as an unknown type).

The input limit applies to each question's sequence: 32,768 tokens by
default, and up to 262,144 (the backbone's context) with
`--max-input-tokens` (Python: `max_input_tokens`). A question over the
limit is refused, naming it and its token count; input is never cut.
The input tokens of an answer count the state once per question. Text
in the request that looks like the prompt's special tokens is
neutralized, as in the release, so a state cannot fake a marker.

| Copy | Disk | The fit check needs |
|---|---|---|
| flash, bf16 (as released) | 9.1 GB | 10.0 GB: 16 GB Macs and up |
| flash, 8-bit | 5.1 GB | 5.7 GB: 16 GB Macs and up |
| flash, 4-bit | 3.0 GB | 3.4 GB: 16 GB Macs and up |
| 27B, bf16 (as released) | 52.2 GB | 57.4 GB: 96 GB Macs and up |
| 27B, 8-bit | 28.2 GB | 31.0 GB: 48 GB Macs and up |
| 27B, 4-bit | 15.3 GB | 16.9 GB: 32 GB Macs and up |

flash v1.3 peaks at 11.1 GB in bf16 and 7.5 GB in 8-bit on the default
`benchmark` lengths (up to 29,450 tokens). On an M2 Ultra one question
about a 250-token state takes 0.23 s, about a 4,000-token state 2.3 s
(8-bit 2.9 s), and five questions about a 15,000-token state 50 s
(8-bit 62 s); the 8-bit copy saves memory, not time
([Latency](BENCHMARKS.md#latency-benchmark)).

`download --bits 8` or `--bits 4` stores a copy without keeping the
full-size files, and [convert](CLI.md#quantizing-convert) writes one from a
full download (also mixed precision); the decision head and the vision
tower stay as released. Each image is scaled
to at most 1.6 megapixels (about 1,600 tokens), the release's maximum,
which `--max-image-mp` lowers. The vision tower loads with the first
image request, and a request's images are encoded once for all its
questions.

flash v1.3 matches the release's code token for token on a fixed test
set, and its probabilities were compared with that code on small random
models in both sizes' layouts and on its weights: in bf16 against the
release's code in bf16, over 317 questions, the largest difference was
0.082 per probability (mean 0.0017), on a question where the release's
own code moves 0.040 between two ways of running it, and one near tie
changed. The 27B v1.3 was not run. On the
[accuracy benchmarks](BENCHMARKS.md#accuracy) flash v1.3 (bf16) is the
best of all models on sentiment (SST-5 61.7%) and ahead of the 27B pplx
v1.1 on answer type (TREC 94.6% against 94.0%), behind it on entailment
(ANLI round 3 60.6% against 66.8%) and science questions (OpenBookQA
94.4% against 96.8%). Against flash v1.2 it gains about a point on
answer type and sentiment, loses 1.2 on entailment, and its
probabilities are better calibrated.

### pplx v1.2

pplx-decider-v1.2 and pplx-decider-flash-v1.2, the previous release,
still load (by repo id, at the commit they were checked against, or a
folder or converted copy) and answer a whole request in one sequence:
the state, then every question with its options, each followed by a
marker where its answer is read out. Asking five questions costs about
as much as asking one.

Because they share one sequence, the questions see each other, and an
answer can change when other questions are in the same request.
Perplexity's cards say this helps when the questions are facets of one
decision (select-all-that-apply options, steps of one routing decision)
and hurts when they are independent candidates (documents, tools,
function calls), more so for flash, which scores 60.1 on their Decision
Index with one question per request and 58.9 with joint requests (the
27B: 68.1 joint). For independent answers, send one question per
request, or use v1.3.

The input limit applies to the sequence of a request: 32,768 tokens by
default, the length the models were trained on, and up to 262,144 with
`--max-input-tokens`. A request over the limit is answered in parts, as
the release does: its questions are halved until each part fits, every
part with the whole state and images. A question that does not fit
alone is refused, naming it. Copies, images and their sizes are as for
v1.3.

Both match the release's code token for token, request parts included,
on a fixed test set; flash in bf16 was within 0.058 per probability
(mean 0.002) of the release's code in bf16, and its 8-bit copy chose
the same answer for 296 of 299 questions (the other three near ties).
On the [accuracy benchmarks](BENCHMARKS.md#accuracy) flash v1.2 (bf16)
is close to the 27B pplx v1.1 on answer type (TREC 93.6% against 94.0%)
and second of all models on sentiment (SST-5 60.6%), behind it on
entailment (61.8% against 66.8%) and science questions (93.8% against
96.8%). The v1.2 27B has not been measured on the benchmarks.

### pplx v1.1

pplx-decider-v1.1-27b, the earlier version, still loads (by repo id,
or a folder or converted copy) and answers with its own prompt: every
question as its own sequence with the whole state and its images, so its
input limit, 8,192 tokens, applies per question (it can be lowered, not
raised); images take 64 to 4,096 tokens each (up to 2048 x 2048
pixels worth, as its release since 2026-10-09; 256 before). Its copies have the 27B's
sizes above (8-bit: 29.1 GB peak memory at 7,350 tokens). One question
about a 250-token state takes 0.83 s (8-bit); five questions take five
times as long (4,000-token state: 9.5 s for one question, 49 s for
five). On the [accuracy benchmarks](BENCHMARKS.md#accuracy) its 8-bit copy is the most
accurate local model overall, well ahead on entailment (ANLI round 3:
66.8% against 55.2% for Clef 27B; Jev 70.2%). Perplexity reports a
Decision Index of 61.6 for it (Jev: 57.9). By repo id it loads the
commit mlx-decision was checked against, the release's tokenizer fix of
2026-11-25.

## d3

vLLM Semantic Router's Decision 3.0 models come in six sizes, all
built on Qwen3.5 with text and images, with pplx v1.1's design and their own
prompt: each question is its own sequence with the whole state and its
images, and the answer is read out under letter codes. d3.1-nano, a
newer 2B, reads the same prompt differently ([below](#d31-nano)). They
answer up to 255 options and 2 to 10 score levels. The input limit applies per
question: 32,768 tokens by default. The release sets no limit, so
`--max-input-tokens` (Python: `max_input_tokens`) can raise it up to
262,144, the backbone's context. Longer input is refused, never cut.
Memory grows with the input: d3-flash needs about 4.3 GB more at 32,768
tokens and 17 GB more at 131,072, where one question takes about 5
minutes.

| Model | Disk (bf16) | The fit check needs | One question, 250-token state |
|---|---|---|---|
| [d3](https://huggingface.co/vllm-sr/d3) (27B) | 52 GB | as pplx: 96 GB Macs in bf16, 48 GB in 8-bit, 32 GB in 4-bit | - |
| [d3-flash](https://huggingface.co/vllm-sr/d3-flash) (9B) | 16.8 GB | 18.5 GB: 32 GB Macs and up (8-bit 10.3 GB, 4-bit 5.9 GB: 16 GB Macs) | 0.23 s |
| [d3-mini](https://huggingface.co/vllm-sr/d3-mini) (4B) | 9.1 GB | 10.0 GB: 16 GB Macs and up | 0.12 s |
| [d3.1-nano](https://huggingface.co/vllm-sr/d3.1-nano) (2B) | 4.4 GB | 4.9 GB: 16 GB Macs and up | 0.14 s (M2 Ultra) |
| [d3-nano](https://huggingface.co/vllm-sr/d3-nano) (2B) | 4.5 GB | 4.9 GB: 16 GB Macs and up | - |
| [d3-lite](https://huggingface.co/vllm-sr/d3-lite) (0.8B) | 1.7 GB | 1.9 GB: 16 GB Macs and up | - |
| [d3-edge](https://huggingface.co/vllm-sr/d3-edge) (0.6B) | 1.2 GB | 1.3 GB: 16 GB Macs and up | - |

d3-flash peaks at 18.7 GB in bf16 and 11.7 GB in 8-bit on the default
`benchmark` lengths (up to 29,450 tokens). The fit check counts the
weights, not the input: on a 16 GB Mac the 8-bit copy passes it but
long inputs take it close to the GPU's working set (12.7 GB there), so
the 4-bit copy is the safer choice for long inputs (about 10 GB at the
full 32,768 tokens). Five questions take five
times as long as one: 12.6 s for five about a 4,000-token state. The
8-bit copy saves memory, not time (up to 30% slower). `download --bits`
and [convert](CLI.md#quantizing-convert) write quantized copies, mixed
precision included; prefer 8-bit for the smallest models.

Images, as for Clef: any number per request,
each scaled to between 65,536 and 1,638,400 pixels (64 to 1,600 tokens)
as in the release; `--max-image-mp` (Python: `max_image_pixels`) lowers
the maximum. Videos, which the release also reads, are refused. The
vision tower loads with the first image request.

On the [accuracy benchmarks](BENCHMARKS.md#accuracy) d3-flash comes close to pplx
v1.1 on entailment (ANLI round 3: 64.3% against 66.8%) and science
questions, at a third of its size, with well calibrated probabilities.
d3-mini (4B) is level with d3-flash (TREC 86.2%, ANLI round 3 59.2%,
OpenBookQA 93.8%, SST-5 58.5%); d3-nano (2B) keeps most of it on answer
type and science questions (80.4%, 88.2%) but not on entailment (48.1%);
d3-lite and d3-edge are near chance on entailment
([all sizes](BENCHMARKS.md#accuracy)).
vLLM Semantic Router reports a Jev Decision Index of 55.8 for d3-flash
(text board 0.3.2). Its prompt and token ids match the release's runtime
for every question of the test set; in bf16 its probabilities are within
0.038 of that runtime run in bf16 on the same Mac (mean 0.0016), with no
changed answer where the release's top two are more than 0.04 apart. The
smaller sizes agree with their releases on a sample of 26 questions
(within 0.011 to 0.030; d3-nano 0.058 on one 255-option question, where
its own release moves 0.026 between the Mac's GPU and CPU). d3 27B was
not run.

### d3.1-nano

d3.1-nano has d3-nano's shape, tokenizer and prompt with new weights,
and reads a request differently: the state (with its images) is
computed once per request, the full-attention layers reading it both
ways but never a question, and each question then continues from it,
reading the state and itself both ways. So questions do not see each
other, and more questions cost little: on an M2 Ultra five questions
about a 15,000-token state take 4.4 s, one 4.2 s, where d3's other sizes
read the state again for each question. The input limit, 32,768 tokens
by default and up to 262,144, applies to the state plus each question;
a token that joins the state's last character with the question's text
counts as the question's, as in the release. It peaks at 6.3 GB in bf16
on the default `benchmark` lengths. Images as for the other sizes;
videos are refused.

vLLM Semantic Router reports a Jev Decision Index of 62.96 for it (d3-nano:
42.22), measured with an engine that reads each choice question in two
option orders, the given one and its reverse, and averages them.
mlx-decision reads one order, as the release's own runtime does by
default, so that score is not quite what it answers here. Its prompt,
the state's end and token ids match the release's runtime for every
question of the test set; in bf16 its probabilities are within 0.018 of
that runtime run in bf16 (mean 0.0010, 257 questions), with no changed
answer. On the
[accuracy benchmarks](BENCHMARKS.md#accuracy) it is far ahead of d3-nano
on answer type (TREC 89.0% against 80.4%) and entailment (ANLI round 3
58.5% against 48.1%), and of the 2B models the best on both and on
science questions (OpenBookQA 89.0%); on sentiment (SST-5 51.4%) it
stays at d3-nano's level, behind d1-2B and GLiDE-2B.

## GLiDE

Fastino's GLiDE models are built on Qwen3.5 and read text only, with
pplx v1.1's design and their own prompt: each question is its own
sequence with the whole state, and the answer is read out under letter
codes. GLiDE-9B runs two blocks of six middle layers twice in every
pass (its "midloop"), 44 layer runs for 32 layers. They answer up to
255 options and 2 to 255 score levels; images are refused. The input
limit applies per question: 40,000 tokens by default, as in the release;
`--max-input-tokens` (Python: `max_input_tokens`) raises it up to
262,144, the backbone's context. Longer input is refused, never cut.
The fourth size, GLiDE-0.4B, is an encoder and is not supported yet.

| Model | Disk (bf16) | The fit check needs | One question, 250-token state |
|---|---|---|---|
| [GLiDE-9B](https://huggingface.co/fastino/GLiDE-9B) | 15.9 GB | 17.5 GB: 32 GB Macs and up (8-bit 9.3 GB, 4-bit 4.9 GB: 16 GB Macs) | 0.29 s |
| [GLiDE-2B](https://huggingface.co/fastino/GLiDE-2B) | 3.8 GB | 4.1 GB: 16 GB Macs and up | 0.05 s |
| [GLiDE-0.8B](https://huggingface.co/fastino/GLiDE-0.8B) | 1.5 GB | 1.7 GB: 16 GB Macs and up | 0.03 s |

GLiDE-9B peaks at 20.8 GB in bf16 on the default `benchmark` lengths
(up to 36,000 tokens); its 8-bit copy at 11.9 GB on questions of up to
40,000 tokens, close to a 16 GB Mac's working set (12.7 GB). Five
questions take five times as long as one: 16.7 s for five about a
4,000-token state. The midloop makes the 9B about 1.4 times as slow as
d3-flash, which has the same backbone. GLiDE-2B answers one question
about a 15,000-token state in 3.6 s (peak 6.3 GB), GLiDE-0.8B in 2.0 s
(3.7 GB). `download --bits` and [convert](CLI.md#quantizing-convert)
write quantized copies, mixed precision included; the readout stays as
released. Against the release's code on the test set, GLiDE-9B's 8-bit
copy changed 2 of 278 answers, both near ties, and uniform 4-bit 14, 13
of them clear ones: prefer 8-bit. `readout` and `lora` fits work as for
d3, the midloop part of every trained pass ([Training](TRAINING.md)).

The models are under the Fastino Community License: free, but
production use by a company with more than $10 million in annual
revenue needs an agreement with Fastino, commercial use shows "Built
with Fastino GLiDE", and fine-tuned or quantized copies carry the same
terms (`convert` copies the licence files along). `download` and the
Studio show this before downloading. mlx-decision's GLiDE prompt was
written from the releases' documented and observed behaviour, not from
their code.

On the [accuracy benchmarks](BENCHMARKS.md#accuracy) GLiDE-9B is level
with elephant-1 on entailment, ahead of Jev (ANLI round 3: 74.2%
against 70.2%), close to Jev on science questions (OpenBookQA 95.6%)
and second on sentiment levels (SST-5 60.1%), with well calibrated
probabilities (calibration error 2.3 to 5.5); it is ahead of d3-flash,
on the same backbone, on all five. Its model card does not name its
training data. GLiDE-2B is level with the 9B on answer type and
offensive tweets (TREC 87.8%, TweetEval Offensive 85.2%) but not on
entailment (56.2%); it is ahead of d3-nano, d3's 2B, on all but science
questions. GLiDE-0.8B is not on the benchmarks. Their prompt and token
ids match the release's code for every question of the test set; in
bf16 the probabilities are within 0.018 (9B) and 0.039 (2B) of that
code run in bf16 on the same Mac, with no changed answer. The 0.8B is
within 0.081, with one changed answer, on a yes/no question where bf16
rounding moves the two in opposite directions (in float32 they agree).
mlx-decision answers the test set 3.2 times as fast as the release's
code with the 9B, 4.8 times with the 2B and 7.1 times with the 0.8B.

## Base Labs

Base Labs (Baseten) post-trained three Qwen3.5 models for decisions,
with text and images; their changes are under the MIT licence, the Qwen3.5
base under Apache-2.0, and both apply. Their makers serve them with
[OneJev](https://github.com/OmniJev/OneJev)'s runtime, whose prompt
mlx-decision uses. A request's prompt starts with the state, which the
model reads once, its full-attention layers looking both ways over it;
the questions then run together off that state, each reading the state
and itself both ways but never the other questions, and the answer is
read out under letter codes. They answer up to 255 options and 2 to 10
score levels. The input limit applies per question, the state included:
16,384 tokens by default, the length the models were trained on;
`--max-input-tokens` (Python: `max_input_tokens`) raises it up to
262,144. Longer input is refused, never cut.

| Model | Disk (bf16) | The fit check needs | One question, 250-token state |
|---|---|---|---|
| [elephant-1](https://huggingface.co/baselabs/elephant-1) (9B) | 18.8 GB | 20.7 GB: 32 GB Macs and up (8-bit 10.3 GB: 16 GB Macs) | 0.29 s |
| [mammoth-1](https://huggingface.co/baselabs/mammoth-1) (27B) | 54.7 GB | as pplx: 96 GB Macs in bf16, 48 GB in 8-bit | - |
| [joey-1](https://huggingface.co/baselabs/joey-1) (2B) | 5.5 GB | 6.0 GB: 16 GB Macs and up (8-bit 2.9 GB) | 0.07 s |

elephant-1 peaks at 17.6 GB in bf16 and 10.7 GB in 8-bit on the default
`benchmark` lengths (up to 15,000 tokens), 20.0 and 13.3 GB at 32,768.
More questions cost little: five about a 15,000-token state take 11.4 s,
one 10.6 s, and with the state kept from an earlier request 0.57 s.
joey-1 peaks at 5.0 GB in bf16 and 3.4 GB in 8-bit on the same lengths
and is about four times as fast: 2.63 s for five questions about a
15,000-token state, 0.25 s with the state kept. On
a 16 GB Mac the 8-bit copy fits the GPU's working set (12.7 GB there)
up to the default limit, not at 32,768 tokens. The 8-bit copy saves
memory, not time (7 to 24% slower); it answers as bf16 does (no changed
answer on the test set), the 4-bit copy changed 9 of 166 (joey-1: 8-bit
none, 4-bit 5), so prefer 8-bit. `download --bits` and [convert](CLI.md#quantizing-convert) write
quantized copies; the answer codes' rows of the LM head (all the
readout uses of it) stay in float32. Storing mammoth-1 quantized reads
its 49.8 GB first weight file at once, about 57 GB of memory, so on
Macs with less it does not finish; its 8-bit copy itself needs 33 GB.

Images, as for Clef: any number per request, each scaled to between
65,536 and 16,777,216 pixels (64 to 16,384 tokens) as in the releases, so
one full-size image fills the default input limit; `--max-image-mp`
(Python: `max_image_pixels`) lowers the maximum. An image inside the
state is read in its place, top-level images at the start of the state.
Videos are refused. The vision tower loads with the first image
request. The releases' serving runtime reads images with another
attention than the models were trained with, so mlx-decision reads them
as their training code does: on the image test requests (22 requests,
53 questions) elephant-1 and joey-1 in bf16 are within 0.017 and 0.021
of that code run in bf16 (mean 0.0018), with no changed answer.

On the [accuracy benchmarks](BENCHMARKS.md#accuracy) elephant-1 is the
best of the local models on entailment, ahead of Jev (ANLI round 3:
74.5% against 70.2%), and level with pplx v1.1 27B on science questions
(OpenBookQA 96.8%), with well calibrated probabilities; it is weaker on
sentiment levels (SST-5: 53.9%). Its model card lists public decision
data among the training data without naming the datasets. Its prompt
and token ids match the release's runtime for every question of the
test set; in bf16 its probabilities are within 0.039 of that runtime
run in bf16 on the same Mac (mean 0.0010), with no changed answer, and
mlx-decision answers the test set 3.6 times as fast. joey-1 is close to
the best on offensive tweets (TweetEval Offensive: 85.6% accuracy, the
highest of all, macro-F1 80.5) and level with d1-3B on entailment (ANLI
round 3: 56.5%), but weak on answer type (TREC 80.0%, with poorly
calibrated probabilities) and sentiment levels (SST-5: 43.7%); in bf16
it is within 0.010 of the release's runtime (mean 0.0007), with no
changed answer. mammoth-1 was only
checked as an 8-bit copy: it agrees with elephant-1 on 153 of the 166
top answers; it is not on the benchmarks.

## Nemotron

NVIDIA's [Nemotron 3.5 Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)
is an 8B model on the Ministral 3 architecture, with attention looking
both ways in every layer. It reads text only; images are refused. Its
weights and code are under OpenMDW-1.1, a permissive licence; pass the
folder's `LICENSE` and `NOTICE` on with the model (`download` and
`convert` keep them). `download` and loading by repo id take the commit
mlx-decision was checked against.

A question's prompt is one JSON object, the state first and then the
question with its options under answer codes, and the answer is read at
the prompt's last token. A choice takes 2 to 256 options, none with an
empty name, and a score 2 to 256 levels. Tokens with a role in the
prompt are read as plain text wherever they stand in a request, so a
state cannot end the user's turn. A question without instructions is
asked by its id, so give it a telling one (the release refuses such a
question).

The release reads a request in one of two ways, and so does mlx-decision
(`--reading accuracy|throughput` on `run`, `chat`, `server`, `web`,
`mcp`, `benchmark`, `training fit` and `training eval`; Python:
`reading=`):

- **accuracy**, the release's default and mlx-decision's: each question
  is read in its own sequence with the whole state, so the model reads
  the state with the question in view. The time grows with the number of
  questions, and the state counts once per question in the input tokens.
- **throughput**: the state is read once per request, without the
  questions in view, and each question continues from it. More questions
  about a long state cost little, and the state counts once.

In both, a question never sees the others, so its answer does not depend
on what else is asked. The two readings do answer differently: in the
release's own answers they give another top answer for 35 of the 341
questions of the test set (a question's largest difference
in probability is 0.016 at the median, 0.79 at most). On the [benchmarks](BENCHMARKS.md#accuracy),
with one question per request, throughput is level on entailment and
offensive language and 0.8 to 2.4 points lower on answer type, science
questions and sentiment. For one question keep accuracy: throughput is no
faster there. With more questions throughput gains with the state's
length: on an M2 Ultra five questions take 1.1 s instead of 2.4 s about
250 tokens, 5.8 s instead of 24.6 s about 4,000 and 110 s instead of
534 s about 29,450 ([Latency](BENCHMARKS.md#latency-benchmark)). So keep
accuracy when a wrong answer costs more than the time, and take
throughput for several questions about one long state, after comparing the two on your own
examples ([`training eval --reading`](TRAINING.md#evaluating) scores
either). NVIDIA's card says that accuracy can drop in throughput mode,
depending on the task; the benchmark scores it lists are for the 4-bit
copy (NVFP4) read that way, so they do not describe the default here.

The input limit applies per question, the state included: 32,768 tokens
by default, up to 131,072 with `--max-input-tokens` (Python:
`max_input_tokens`). Longer input is refused, naming the question, never
cut. Long states are slow in either reading: every layer attends over
the whole input, so one question takes 4.9 s about 4,000 tokens, 30 s
about 15,000 and 107 s about 29,450 (M2 Ultra).

| Copy | Disk | The fit check needs |
|---|---|---|
| bf16 (as released) | 17.0 GB | 18.7 GB: 32 GB Macs and up |
| 8-bit | 8.5 GB | 9.3 GB: 16 GB Macs and up |
| 4-bit | 4.5 GB | 4.9 GB: 16 GB Macs and up |

Prefer the 8-bit copy: against the release's code on the test set it
changed one of 338 answers, an exact tie, where 4-bit changed 15, 11 of
them clear ones ([Quantization](BENCHMARKS.md#quantization)). In bf16 the
model peaked at 16.1 GB on short messages; with states up to 29,450 tokens at
18.4 GB read for accuracy and 22.5 GB for throughput, which keeps the
state's keys and values for all layers: about 4 GB at that length, which
comes on top of a quantized copy's memory too.
[`convert`](CLI.md#quantizing-convert) and `download --bits` write the
copies; the answer codes' rows of the LM head (all the readout uses of
it) stay in float32 and the rest of the head is left out, 1.1 GB in
bf16. NVIDIA's own 4-bit release (NVFP4) does not load: use the BF16
release and convert it.

[`training fit`](TRAINING.md#kinds) takes a readout fit, a LoRA fit and a
calibration, each in either reading. A fitted model answers only in the
reading it was fitted in.

The prompt and token ids match the release's code for every question of
the test set. In bf16 on an M2 Ultra the probabilities are within 0.031
of that code run in bf16 on the same Mac read for accuracy (mean 0.0007)
and within 0.037 read for throughput (mean 0.0008), over 338 questions
of up to 24,336 tokens; one top answer changed in each, an exact tie.

## H2O-Lightning

H2O.ai's H2O-Lightning-4B, built on Qwen3.5-4B, takes text and images and
answers 1 to 255 options. `download` and loading by repo id take its
release v2.0.6, the one mlx-decision was checked against, so a later
release reaches you only with an mlx-decision that has checked it.
Folders of the earlier v1.4.2 and v1.2.3 still load and answer with
their releases' settings ([below](#h2o-lightning-v142-and-v123)). Text
is tokenized as H2O.ai trained the model, for every release.

v2.0 asks each question in its own sequence, read two-way (as v1.4.2's
default, below): the system prompt, the images, the state, then the
question with its options under letters, and the answer is read at the
letter. Tokens with a role in the prompt (`<|im_end|>`, `<|im_start|>`,
`<|vision_start|>` and the other 30 the release lists) are written
quoted (`\u003c|im_end|\u003e`) where they appear in the state, the
instructions or the options, so a state cannot end the user's turn or
add an image, as in the release since v2.0.3. Then, as in the release:

- Each answer is scaled by a temperature for its type (choices by their
  number of options, yes/no, scores; with images, every question by its
  number of options).
- **Re-reads.** A choice or yes/no answer whose top is under 0.90 is
  read a second time with the input given twice, and the two reads are
  averaged, but only when the whole request is at most 2,000 tokens.
  An image question whose top is under 0.80 is read again with its
  images at up to 3.3 megapixels, and averaged.
- **Calibration head.** A small model that H2O.ai fitted on about
  500,000 answers reads four layers' hidden states and the answer's own
  shape, and sharpens or flattens each choice and yes/no answer with up
  to 26 options; it never changes which option is on top.
- A yes/no answer less sure than 0.801 is reported at 0.801, the answer
  unchanged.

So an unsure answer on a short request costs a second pass, and an
answer can change with the request's other questions: whether a text
re-read happens depends on the whole request's length, and the head
reads the request's input tokens. The input tokens of a response do not
count the re-reads, as the release reports them. The head's training
data includes Decision Index items, so H2O.ai's own Decision Index
numbers for v2.0 are not a held-out measure.

The release can also answer "I don't know": when a choice question has
exactly one option meaning that ("I don't know", "not sure", "no idea"
and the like) and the other options' top share is under 0.8, that
option gets 0.8. The model's own probability for it is ignored. It is
off by default; `--idk-below 0.8` (on `run`, `chat`, `server`, `web` and
`mcp`; Python: `idk_below=0.8`) turns it on, with another cutoff if
you like. Other models refuse the option.

The input limit is 131,072 tokens per question. A state over 126,976
tokens keeps its start and end, as in the release; a question still
over the limit is refused. `--max-input-tokens` lowers the limit. Up to
8 images per request (4 in a folder of v2.0.2 or earlier), each scaled
to at most 1,638,400 pixels; videos are refused. Each image keeps 3,202
tokens free of the state, so with images a long state is cut shorter,
and under a lowered limit a request can be refused for its images. `--reading one-way` works as for v1.4.2, with the type
temperatures and without the head, as the release answers from a
one-way read. `training fit` refuses v2.0: its calibration head was
fitted on the released model and would not match a fitted one. Its
copies have v1.4.2's sizes; `convert` keeps the head's files.

Its prompt, the letters it reads and the whole path above match the
release's code (its shim, with transformers in place of vLLM) on small
random models in its shape, every read of the test set within 0.000004.
In bf16 on an M2 Ultra the released weights answer within 0.043 of that
code (mean 0.0015, 293 questions of 116 requests), with two changed top
answers, both near ties. One question about a 4,000-token state takes
2.3 s there, about 15,000 tokens 9.9 s, and about 114,250 tokens four
minutes at a peak of 23 GB; each further question takes as long again.
On the
[accuracy benchmarks](BENCHMARKS.md#accuracy) v2.0 is ahead of v1.4.2 on
answer type (TREC 93.6% against 89.0%), entailment (ANLI round 3 62.3%
against 60.4%, with less than half the calibration error) and science
questions (OpenBookQA 95.6% against 93.0%), and behind it on sentiment
(SST-5 59.1% against 61.4%).

### H2O-Lightning v1.4.2 and v1.2.3

v1.4.2 has v2.0's shape and none of its re-reads or head; v1.2.3 reads
one-way only. Each question is its own sequence, the system prompt, the state and its
images first. The release reads it in one of two ways, and so does
mlx-decision (`--reading two-way|one-way` on `run`, `chat`, `server`,
`web`, `mcp` and `benchmark`; Python: `reading=`):

- **two-way**, the release's default and mlx-decision's: the
  full-attention layers look both ways over the whole prompt, images
  included (the linear-attention layers stay causal). Each question's
  prompt is read whole, so nothing is shared between questions and the
  time grows with their number.
- **one-way**: the system prompt and the state are computed once per
  request and shared by its questions, and kept for later requests on
  the same state as for Clef ([reusing a state](#reusing-a-state)). For
  many questions about one long state: five questions about a
  15,000-token state take 36.7 s two-way, where one-way reads the state
  once (5.8 s for one question) and each further question costs little.

H2O.ai trained the model for both and reports it more accurate two-way
(Decision Index 63.2 against 60.9, 206 against 202 of the 231 public
JevBench items). A fitted model answers in the reading it was fitted in.

The input limit, 40,960 tokens, applies per question. A state is read
whole while the question's prompt fits; over that, as in the release,
each question keeps the parts of the state most relevant to it and its
options (ranked by BM25, with their headings), or the state's start and
end when nothing matches, and its own text is cut last; no request is
refused for its length, and `truncated` is set. `--max-input-tokens`
lowers the limit, not raises it, and the cut follows it. A v1.2.3 folder
keeps that release's cut: a state over 32,000 tokens keeps its first and
last 16,000 around a `...` line, and a question still over the limit is
refused.

The settings are the release's (`serve_config.json`): its temperatures
per question type and reading, and no floor for yes/no answers, which
keep the model's own probability. A v1.2.3 folder keeps that release's
floor: a yes/no answer less sure than 0.801 is reported at 0.801, the
answer unchanged. `--noul-floor` (Python: `noul_floor`, also for
`server` and `mcp`) sets a floor between 0.5 and 1, or `0` for none.
Other families refuse the option.

| Copy | Disk | The fit check needs | Peak memory (longest states) |
|---|---|---|---|
| bf16 (as released) | 9.3 GB | 10.3 GB: 16 GB Macs and up | 11.2 GB two-way, 12.6 GB one-way |
| 8-bit | 5.1 GB | 5.7 GB: 16 GB Macs and up | 8.9 GB one-way |
| 4-bit | 3.0 GB | 3.3 GB: 16 GB Macs and up | 7.0 GB one-way |

The peaks are on states of 28,800 tokens; the one-way ones were measured
with v1.2.3, which has the same shape. On a 16 GB Mac the full-size
model fits, but long states read one-way take it to the edge of the
GPU's working set (12.6 of 12.7 GB); use the 8-bit copy there. The 8-bit
copy answers as bf16 does (one changed answer of 276, a near tie); the
4-bit copy changed 29, so prefer 8-bit. `download --bits` and
[convert](CLI.md#quantizing-convert) write the copies; the vision tower
stays as released.

Read two-way, one question about a 250-token state takes 0.12 s; one
about a 28,800-token state 17.7 s, five 90.9 s. Read one-way, one
question takes about as long at 4,000 tokens and 23% less at 28,800
(13.6 s), and new questions on a kept state take a fraction of a second.
As for Clef, the quantized copies save memory, not time.

Images, as for Clef: up to 4 per request, each
scaled to at most 1,638,400 pixels as in the release (v1.2.3: 1,048,576;
`--max-image-mp` does not apply), placed ahead of the text. The vision
tower loads with the first image request.

On the [accuracy benchmarks](BENCHMARKS.md#accuracy), read two-way,
v1.4.2 scores 61.4% on sentiment levels (SST-5), second only to
pplx-decider-flash-v1.3, and is ahead of clef-flash on entailment (ANLI
round 3: 60.4% against 50.8%); it is ahead of v1.2.3 on all five
(science questions: 93.0% against 84.6%).
Its prompt and token ids match the release's code (its shim, with
transformers in place of vLLM) for every question of the test set in
both readings, long states included; in bf16 its probabilities are
within 0.031 of that code run in bf16 on the same Mac (mean 0.0016;
one-way 0.030), and the 4 answers that changed of 276 were near ties. Its
release's own three check requests are answered within 0.0032 of the
answers it ships with.

## d1 LFM3

LiquidAI's d1-2B (1.9B), built on LFM3-VL-2B (LFM3: gated short
convolutions with sliding-window and full attention layers), reads text
in many languages and pictures (videos are refused). It answers up to 255
options and 2 to 10 score levels.

It reads a request's questions in their order in sets of 16 (the size it
was trained with; the last set may be smaller). Each set is one sequence:
the pictures and the state, then the set's questions. On the full
attention layers the state's tokens see every question of the set, and
each question sees the state and itself, not the other questions. So:

- answers depend on which questions share a set and on their order: the
  same question asked alone or after other questions can get a somewhat
  different answer (in LiquidAI's release too: on our test set, alone
  against within a set, by 0.07 per probability on average);
- with more than 16 questions the state is read once per set (twenty
  questions read it twice);
- nothing is kept between requests: the state's computed form depends on
  its set's questions, so there is no state reuse (`--prefix-cache` is
  refused).

The input limit applies per set (the state, its pictures and the set's
questions): 32,768 tokens by default, up to 128,000 (the model's context)
with `--max-input-tokens`. A state too long for the request's largest
set is cut, keeping its start and end around a `...` line (`truncated` is
set); a set whose questions and pictures alone do not fit is refused,
naming its first question. LiquidAI's card finds answers less reliable
past about 64,000 tokens of state. A question without instructions (or
with empty ones) uses its id, and score levels given as objects are read
as their text, as for d1; the release itself refuses both.

Pictures (in `images` or inside the state) larger than 1.6 megapixels
are shrunk to that size, as the release does (`--max-image-mp`, Python:
`max_image_pixels`, lowers the cap); each costs one token per 32x32
pixels, so a 1 MP picture is about 1,024 tokens. The vision tower (0.2B)
loads with the first picture and runs once per request; every set reads
the pictures as part of the state. A 384 x 384 picture with one question
takes 44 ms.

Its weights are under the LFM Open License v1.0, as d1-3B's, which
licenses commercial use only to organisations with less than $10 million
in annual revenue; read it before using the model. `download` shows this
and asks before downloading (`--yes` skips the question), and loading by
repo id notes it on stderr when it downloads.

It runs in bf16 as released (3.8 GB): the fit check needs 4.2 GB, so 16
GB Macs and up; there are no quantized copies. Its peak is 5.3 GB at
29,450 tokens with twenty questions, and 11.8 GB for one question on a
128,000-token state (123 s). One question about a 250-token state takes
43 ms, twenty 202 ms; a 4,000-token state takes 0.51 s with one question
and 1.15 s with twenty. That is 1.4 to 1.9 times as fast as its release's
own PyTorch code on the same Mac (not compiled), with probabilities
within 0.010.

On the [accuracy benchmarks](BENCHMARKS.md#accuracy) it is level with d1-3B at under
two thirds of its size: ahead on answer type (TREC 88.2% against 86.6%)
and offensive language, level on science questions and sentiment, behind
on entailment (ANLI round 3: 52.2% against 55.7%). Its prompts, the
packed sets and token ids match the release's code for every request of
the test set (pictures included); in bf16 its probabilities are within
0.035 of that code run in bf16 on the same Mac (mean 0.0030), with no
clear answer changed. The prompt and answer reading were written in a
clean room from the release's documented and observed behaviour; the
release's own code (under the LFM licence) is not part of mlx-decision.
The readout fit and calibration (`training fit`) work as for d1, on text.

## d1

LiquidAI's d1-3B, built on LFM2.5-VL-3B (LFM2: mostly short convolutions
with a few attention layers), reads text in many languages; the release
also reads images, which mlx-decision does not support for it yet
(`images` are refused). It answers up to 255 options and 2 to 10 score
levels (the model card's range). Each question is its own prompt with the
state first: a request's questions run together in one pass, and a long
state is computed once and kept for later requests, as for Clef
([reusing a state](#reusing-a-state)). The input limit, 32,768 tokens
(the model's context), applies per question; a longer state is cut,
keeping its start and end around a `...` line (`truncated` is set), and
only a question too long on its own is refused. `--max-input-tokens`
lowers the limit. A question without instructions uses its id, as for
Laya and Julia.

Its weights are not under Apache-2.0 but the LFM Open License v1.0,
which licenses commercial use only to organisations with less than $10
million in annual revenue; read it before using the model. `download`
shows this and asks before downloading (`--yes` skips the question), and
loading by repo id notes it on stderr when it downloads.

It runs in bf16 as released (6.2 GB): the fit check needs 6.9 GB, so 16
GB Macs and up, though its peak of 11.6 GB (29,450 tokens, twenty
questions) comes close to a 16 GB Mac's working set (12.7 GB). There are no quantized copies: they would save memory but no
time. One question about a 250-token state takes 62 ms, five 125 ms,
twenty 245 ms; a 4,000-token state takes 0.77 s with one question and
1.0 s with twenty, and twenty new questions on a kept state take 0.2 to
1.0 s. Its release's own PyTorch code is about as fast on the same Mac
(mlx-decision 0.9 to 1.2 times as fast): it reads the state once for all
questions too.

On the [accuracy benchmarks](BENCHMARKS.md#accuracy) it is behind
H2O-Lightning-4B on all five, most on science questions (OpenBookQA:
86.2% against 93.0%) and entailment (ANLI round 3: 55.7% against
60.4%). LiquidAI reports it as the best decision model under 10B on the
Decision Index 0.2.1 (scored by themselves). Its prompt and token ids
match the release's code for every question of the test set (22
languages included); in bf16 its probabilities are within 0.030 of that
code run in bf16 on the same Mac (mean 0.0054), with no clear answer
changed. The prompt and answer reading were written from the release's
documented and observed behaviour; the release's own code (under the LFM
licence) is not part of mlx-decision.

## Laya

Encoder models from Convai Innovations: laya and laya-typed-decisions
(ModernBERT-large, English; non-Latin scripts fail, per Laya's README) and
laya-multilingual (mmBERT-base). A state that does not fit is cut, keeping
the end of a list such as a conversation, and long option lists are
shortened to fit the model's question budget (which costs accuracy when
there are many options). `--max-input-tokens` raises the limit up to 8,192.
Probabilities use Laya's calibrated temperatures, as its own package
applies them.

## Julia

Supersonic Labs' encoder model (mmBERT-small). It answers 2 to 20 options
per question and, as its release recommends, refuses what it would have to
cut: a state that does not fit, an option over 48 tokens, its marker token
`<mask>` in the text. In Python, `strict_encoding=False` cuts instead.

Laya and Julia need instructions for every question, and Julia a
description for every option. Where a question leaves them out (as the
short forms `--choice` and `--noul` do), the question id stands in for the
instructions and the option id for the description. Both run in float16.

Julia reads an option only through its description, and how that is
worded matters a lot. Describe each option in a short phrase of what it
covers: on 11 support tickets routed to billing, technical or sales,
Julia got 8 to 11 right with phrases such as "Billing and payment
disputes", but 4 to 6 with the bare ids and 1 to 3 with one-word labels
such as "Billing" (Laya: 9 to 10 with any of them). Check the wording on
a few of your own cases before relying on it. `run` and `chat` print a
hint when Julia gets choice options without descriptions.
