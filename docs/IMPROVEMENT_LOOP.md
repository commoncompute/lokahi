# Improvement loop

Lōkahi gets faster through one repeated loop. It starts at a kernel on one Mac
and ends in the Common Compute fleet. Every iteration has the same shape, and
each level only promotes a change that survives the level above it. This page
says how an iteration runs, which tools measure it, and what counts as a win.
Claims still follow [`PERFORMANCE_CONTRACT.md`](PERFORMANCE_CONTRACT.md).

## One iteration

1. **Measure** the fixed matrix on the current head:
   - Qwen3 0.6B, Llama 3.2 1B and Gemma 3 1B;
   - 512 prompt tokens and 128 generated, greedy, batch 1;
   - a fresh MLX-LM control on the same run.
2. **Attribute** decode time to sections (embed, qkv, attention, mlp, lm_head,
   and so on). Each section gets the bandwidth it achieved against the chip's
   published peak.
3. **Rank** the candidates by time share × distance from the bandwidth floor
   ÷ effort. The first number comes for free: `recoverable_seconds` is the
   time a section spends above `bytes / peak`.
4. **Change one thing**, aimed at the top of the ranking.
5. **Verify correctness.** Oracle parity on generated fixtures, then exact
   greedy tokens against the previous head and against MLX-LM.
6. **A/B on hardware.** Use warm, serialized runs with the same workload and
   OS build.
7. **Promote or reject.**
   - A change is kept only if it wins beyond noise at its own level and still
     wins one level up: kernel → phase program → end-to-end model →
     Common Compute canary.
   - Rejections are recorded too, so the same idea is not tried twice.

A ≥10% end-to-end win with exact tokens is the bar for an MVP claim against
MLX-LM. Smaller verified wins still move the recorded best.

## Levels and speeds

| Level | Evidence ([ladder](PERFORMANCE_CONTRACT.md#evidence-ladder)) | Where it runs | Speed |
|---|---|---|---|
| Kernel | L1 correctness, then L2 kernel hardware | Cloud and Linux CI for L1; self-hosted Mac for L2 | Inner: minutes |
| Phase program | L3: a whole prefill or decode step | Self-hosted Mac (`lokahi profile`, `lokahi bench`) | Middle: one push |
| Standalone model | L4: the scoreboard matrix vs MLX-LM | Self-hosted Mac (scoreboard) | Middle: one push |
| Common Compute canary | L5, then [gates](COMMON_COMPUTE_RUNTIME.md#acceptance-ladder) E–G | Fleet `lokahi_bench` workload on every chip family | Outer: days |

The middle loop is closed. Each push to a `claude/**` branch goes through
these steps:

1. The self-hosted Mac builds the head and runs the parity suites.
2. It runs the scoreboard.
3. The scoreboard is posted as one sticky comment on the branch's pull
   request, and a regression fails the check.
4. The comment and the check wake the agent session that owns the PR, which
   picks the next change from the ranking.

## Tools

| Tool | What it produces | Evidence kind |
|---|---|---|
| `lokahi profile` ([native/engine](../native/engine/README.md#profiling)) | Per-section time, calls and minimum traffic for prefill and decode | Attribution only |
| [`benchmarks/attribution.py`](../benchmarks/attribution.py) | Sections ranked by recoverable time, with achieved GB/s against the chip's peak ([bandwidth table](../benchmarks/targets/apple_silicon_memory_bandwidth_v1.json)) | Attribution only |
| [`benchmarks/scoreboard.py`](../benchmarks/scoreboard.py) | The matrix vs MLX-LM and vs the recorded best; promotion records; the PR comment | Hardware |
| [`apple-silicon` workflow](../.github/workflows/apple-silicon.yml) | Runs all of it on the self-hosted Mac and posts the comment | Hardware |
| `python -m lokahi.lab tune` ([`src/lokahi/lab/tune.py`](../src/lokahi/lab/tune.py)) | This chip's Metal dispatch thresholds for one model and workload, judged with the lab protocol | Hardware |
| [Lōkahi lab](design/MIKI_EMPIRICAL_LOOP.md) (`src/lokahi/lab`) | Paired interleaved statistics, integrity snapshots, candidate worktrees and append-only history for any A/B | Hardware |

**Profiling changes the timing.** In profiling mode the Metal backend ends,
commits and waits for a command buffer after every section. It reads that
buffer's GPU start and end times. Each section's time therefore includes one
command buffer's launch cost, and wall time includes every synchronization.
So:

- use shares and recoverable time from `profile` to decide what to work on;
- use `bench` and the scoreboard to decide whether a change won.

Section traffic estimates count operand bytes for the modeled work. For
conventional attention the estimate counts K and V once per KV head for
each visible key. Cache reuse and extra loads can change DRAM traffic.
The reported GB/s divides estimated operand bytes by section time.
For packed attention the profiler records time and marks the byte estimate
incomplete, including when a hybrid model also accumulates recurrence bytes
in that section. Attribution then ranks sections by elapsed time.

## Phase 1 code, OCR, and video baseline

The Phase 1 suite runs five MLX controls using the Common Compute ladder.
The M1 ladder pins Gemma 3 1B for code, Qwen3 4B for tool calls, and Qwen3-VL 2B
for OCR and video. Use an internal SSD model root and a fresh local output
directory. The runner checks the Lōkahi SSD
reserve and memory pressure before dispatching. It uses local files only.
The structured row also requires `llguidance` in the MLX environment.

```sh
PYTHONPATH=src ~/lokahi-ssd/venvs/mlx/bin/python benchmarks/scoreboard.py \
  --suite phase1 --model-root ~/lokahi-ssd/models \
  --output-dir ~/lokahi-ssd/lab/phase1-mlx-baseline
```

| Workload | Default shape and score |
|---|---|
| Shared-prefix repo edit | 16,384 shared tokens and a 512-token decode. Compare cold and reused prefix TTFT, check exact greedy token parity and the reference diff, and count draft acceptance in an untimed prompt-lookup replay. |
| Parallel best-of-four | Four phrasings of one edit over a shared 4,096-token prefix and 512 output tokens per lane. Score whether any lane matches the reference diff. |
| Structured tool call | MLX-LM logits masked with a JSON schema. Check both schema validity and the expected tool name and arguments. |
| Document OCR | A generated 1,400 × 1,000 page. Score Markdown table cells and complete tables. |
| Video timestamp grounding | 64 RGB frames at 2 fps, with 2-frame temporal patches and two conversational turns. Score each time against the known event onset with a one-second tolerance. |

Use `--prefix-tokens 32768` or `65536` with a ladder snapshot that covers
the larger context and `--frames 128` or `256` for longer video inputs. The default is three
warmups and five measured repetitions per row. Code rows alternate cold
and reused prefix runs. The reused prefix is exported at a prefill segment
boundary using the same MLX-LM batch scheduler as the cold run. Cold time
to first token includes prefix prefill. Reused-prefix setup and cache
cloning are recorded separately from the timed request. The video fixture
starts at decoded frames, and the measured path includes vision preprocessing
and model generation.

For a dense Qwen3-VL video control on a memory-constrained host, add
`--video-pairs-per-batch 2` to the Phase 1 video command. Each vision
tower call then covers up to four sampled frames. The worker concatenates
the output features and every deepstack layer in temporal order before
language prefill. The receipt records the batch size. Use the same
setting when comparing timings. Omitting the option runs the stock tower
on the whole clip.

`scoreboard.json` and `scoreboard.md` report all requested rows, including
blocked workloads. Each completed worker writes a JSON receipt with exact
snapshot and weight identities, software versions, workload parameters,
timing boundaries, raw repetitions and task scores. These controls establish
a host baseline for generated workloads. Fleet qualification and native
promotion use their own matched hardware comparisons.

## Phase 2 decode at 32K and above

Build the optional worker and pass an input file of whitespace-separated
token IDs for the pinned checkpoint. A 32K run consumes the first 32,860
IDs. Each mode prefills 32,768, warms up for 12 steps, then decodes the
same 80 tokens. Each process holds FP16 and one packed model and alternates
their order across ten blocks. Each bit width gets two fresh processes
with opposite initial orders.

```sh
cmake --build "$NATIVE_BUILD" --target lokahi_kv_decode_bench
PYTHONPATH=src python -m benchmarks.benchmark_native_kv_decode \
  --worker "$NATIVE_BUILD/lokahi_kv_decode_bench" --model "$MODEL_SNAPSHOT" \
  --tokens-file "$TOKENS" --prefill 32768 --output-dir "$RESULT_DIR"
```

On a memory-constrained Mac, add `--share-weights` to upload each immutable
Metal weight allocation once. The two comparison arms own separate KV and
scratch storage. The worker compares each region byte for byte before timing
and records the number of shared device bytes. `--packed-mode tq2_5` selects a
single precision for both fresh-process replicas.

Pass `--paged-matrix` to exercise the experimental eight-query Metal
matrix kernel in packed modes. The worker records matrix dispatches during
the 80 timed decode steps. The scorer requires a positive dispatch count.
For individual native CLI commands, select it with a tuning JSON file
containing `{"paged_matrix_attention": 1}`. Only splits made entirely
of cold packed pages qualify. Mixed splits still use scalar attention.

Pass `--paired-heads` to the Python benchmark above to test two-query
reuse on packed Metal pages in both replica orders. The native worker
also accepts this flag after its six positional arguments.
Add `--kv-page-layout channel-keys-corrected-values` to
test shared reads of channel-key bounds and corrected values.
Its final record reports `timed_paired_head_dispatches`
over the 80 timed decode steps. The worker fails if the requested kernel
never dispatches. The scorer checks the dispatch count and verifies the
reported token agreement against both arms' saved predictions when the
worker supplies them. The native CLI tuning flag is `{"paged_paired_heads": 1}`.
[M1 8K screen and 32K comparisons](evidence/apple_m1_paired_head_decode_20261206.json)

To test paired reads during causal prefill, pass the native CLI a tuning
file containing `{"paged_paired_prefill": 1}`. Run the
`test_paired_heads_prefill` generated decoder cases with the Metal backend
first. For a checkpoint comparison, use the same executable, prompt IDs,
page layout and prefill chunk for both settings. Compare the reported
dispatch count, the output tokens and `prefill_seconds`.

The report preserves the consumed IDs, model and executable hashes,
macOS build, per-token times, FP16 top-token agreement, numerical error,
and a paired confidence interval per replica. The timed boundary runs
from the call to decode through readable logits. The fixed continuation
keeps the input to every cache mode identical. Use the retrieval, edit,
and video workloads to score generated answers.

Use `--prefill-f32-inputs` to match a dense Metal retrieval or edit run
that kept projection inputs in FP32 during prefill. Both cache modes use
the setting. The manifest and each replica summary record it, and the
reader checks it against the worker protocol before comparing rates.

For an orthogonal residual experiment, pass `--kv-orthogonal-sketch`.
The worker applies it only to the centered packed arm. The reader also
checks the sketch reported by each live cache after prefill.

Pass `--profile-next` to profile one additional fixed input in both modes.
At 32K, supply 32,861 token IDs. The final ID is consumed at position
32,860, after the ten timing pairs and the process peak-memory reading.
Each replica records that input, both predictions, wall time and per-section
times in `post_timing_profile`. Metal synchronizes each section and reports
GPU command-buffer time. CPU reports host time. On hybrid models,
`attention` covers KV attention and `gdn_recurrence` covers recurrent
state updates. Packed KV attention has an incomplete operand-byte estimate.

To measure the three packed stages on that exact fixed input, invoke the
native worker with both profiling flags. For example, the first 2.5-bit
replica uses

```sh
"$NATIVE_BUILD/lokahi_kv_decode_bench" "$MODEL_SNAPSHOT" "$TOKENS" \
  32768 0 metal tq2_5 --prefill-f32-inputs --profile-next --packed-stages
```

The packed profile row records `packed_stages: true`. Where a layer
attends to compressed pages, its time appears under `packed_query`,
`packed_page_scan` and `packed_combine`. Layers with only FP16 pages
retain the `attention` section. The contiguous arm keeps its usual
attention section. Both arms finish the interleaved timing blocks before
the worker enables either profiler.

For a separate greedy decode profile, pass `--packed-stages` to native
`lokahi profile` with `--backend metal`, a TurboQuant KV mode and the same
centering setting as the measured run. The decoder records GPU time for
query preparation, scanning visible pages, and the final reduction. Compare
the emitted token IDs when comparing runs with different cache settings.

The packed rows list each timed top-token disagreement. `input_position`
is the zero-based position just consumed. `f16_id` and `packed_id` are the
two predictions for the following token. `f16_gap` is FP16's logit for
its winner minus its logit for the packed winner. `packed_gap` measures
the reverse preference under the packed model. The worker computes these
from both sets of logits after the timed blocks. For older records with
only counts, the summary bounds the first disagreement using its block's
start and match count. A null bound means all 80 timed predictions matched.

The current native worker also writes `top1_ids` to the raw decode rows
for both arms. Entry zero is the predicted next token after consuming the
input at `start`. Concatenating each arm's ten rows in pair order gives
its 80 predictions on the fixed continuation. Use the full lists to
compare page orders, including positions where both arms agreed in each
run. Earlier worker records contain only counts or disagreements.

Each replica summary also reports `prefill_seconds` and `prefill_tok_s`
for FP16 and the packed mode. The worker sums wall time inside the prefill
calls over the requested prefix, before the first warmup token. Model
loading and the subsequent decode steps have separate timing boundaries.

After prefill, the worker also records the packed cache's logical FP16
size, aligned page allocations and private rows. These byte counts exclude
Metal scratch buffers, weights and hybrid recurrent state. The process RSS
sample covers both models. Bandwidth requires a separate measurement.

## Phase 2 needle retrieval

The native retrieval runner generates an exact-length prompt around a unique
four-digit code at early, middle, and late positions. Each KV mode decodes
the same prompt on Metal. The report records exact answer accuracy, token
parity with contiguous FP16, and the number of correct FP16 cases recovered
by each candidate. A matching incorrect answer earns no retrieval credit.

To split an opt-in text retrieval row across work windows, build
`lokahi_kv_checkpoint_bench`. Supply the same local model, token file and
private result directory at every invocation. The runner
uses corrected channel keys and values, a 128-token FP16 tail and a
512-token prefill chunk. Run small generated CPU fixtures first.

```sh
PYTHONPATH=.:src python -m benchmarks.benchmark_checkpointed_retrieval \
  --worker "$BUILD_DIR/lokahi_kv_checkpoint_bench" --model "$MODEL_DIR" \
  --tokens-file "$PROMPT_IDS" --output-dir "$RESULT_DIR" \
  --backend cpu --mode tq2_5 --time-budget 600 --pages-per-checkpoint 16
```

The first possible save is at 196 tokens. Every subsequent 64-token
boundary is eligible. `--until 196` stops after the first save. On a
timeout, the next invocation resumes at the last published boundary and
recomputes any unfinished interval. Set `--pages-per-checkpoint` low
enough for one interval to finish in the allotted time. Each interval
starts a fresh process and verifies the local model, worker and page
hashes. A finished row records greedy IDs and a SHA-256 of the entire
first-token logit vector in `result.json`. With a local tokenizer,
`--expected-answer UNKNOWN` also scores the text. Keep these files on
the internal SSD. `--cpu-threads` sets the CPU worker's pool size and
forms part of the checkpoint identity. The runner freezes the prompt
bytes in `input.ids` and verifies the model's stop-token configuration.
A `stop-*.json` receipt records the last committed token and attempted
boundary when an interval hits its time or resource limit. CPU comparisons
and Metal comparisons are separate.

For a present/absent pair, save the last eligible boundary before the
changed token with `--until`. Run the other prompt with its own output
directory and `--branch-from "$PRESENT_DIR/segment-016324.json"` for
the frozen 32K midpoint case. Both invocations must use matching backend,
weights, worker, precision, context length and prefix token IDs. The two
result directories share the source's object store and byte ceiling.
Use the same branch argument when resuming the second row. Qwen3.5,
Qwen3.5 MoE and Qwen3-Next also save their recurrent state on CPU.

For Qwen3 4B at the default 16-page interval, allow up to 1.36 GiB of
page payload at 32K or 5.58 GiB at 128K for corrected 2.5-bit. The
corresponding 3.5-bit estimates are 1.63 and 6.69 GiB. These figures
include older FP16 tails retained for restart and branching. Add space
for descriptors, filesystem overhead and the internal SSD reserve. The
estimate uses observed page sizes and one prompt per store.
[Page sizes and generated storage checks](evidence/cpu_sealed_prefix_checkpoint_and_spill_budget_20261207.json)

The CPU first-layer comparison accepts the archived projections and both
token files. It runs a generated contrast first, then checks the complete
final attention against uninterrupted native execution and independent
NumPy attention on each real prompt. The 32K and 128K register inputs
use the same layer-zero projection for each vocabulary ID.

```sh
cmake --build "$BUILD_DIR" --target lokahi_kv_checkpoint_attention
PYTHONPATH=.:src python -m benchmarks.benchmark_checkpoint_attention \
  --worker "$BUILD_DIR/lokahi_kv_checkpoint_attention" \
  --unique-ids "$ARCHIVE/original-32k.ids" --projections "$ARCHIVE/original-32k.projections" \
  --present-ids "$PRESENT_IDS" --absent-ids "$ABSENT_IDS" --output-dir "$RESULT_DIR"
```

`record_tokens_on_cold_pages` counts how many tokens of the planted record
(or its renamed counterpart on absent trials) occupied packed pages in
the quantized layers when the decoder computed the first answer token.
The native decoder reports the half-open token interval in
`last_prefill_packed_token_range` before committing the final prefill
pass. Layers retained in FP16 still read that interval in FP16. FP16
controls have zero cold record tokens. Runs using older packed binaries
report a null count.

Add `--mlx-fp16-control` to a run starting with `--modes f16` to compare
the native FP16 answer with upstream MLX-LM on the same token file. The
reference loads the local checkpoint in a fresh process, casts its floating
parameters to FP16, and verifies its attention KV buffers are FP16. Raw output
includes the greedy tokens and first-token log probabilities for the winner,
the expected answer's first token and the native first token. Each scored row
records exact answer accuracy separately from token agreement with native FP16.

For progress during a long contiguous Metal FP16 control, use
`--trace-prefill --fp16-passes-per-buffer 1`. The trace then records the
completed token position and process memory after each prefill chunk.
The default contiguous path can place the entire prompt in one command
buffer, so its first observation can arrive at the end of prefill. Use the
same grouping on the present and absent FP16 controls when comparing them.

For a dense Qwen3 MLX FP16 control on a memory-limited Mac, run
`benchmarks/mlx_retrieval_reference.py` with `--layerwise-qwen3`.
The verifier processes the complete prompt through one layer at a time.
It retains chunk activations and frees each layer's KV before the next
layer. Supply optional whitespace-separated token IDs with
`--draft-tokens-file` to reduce prompt replays. Every returned token
must win a full-vocabulary greedy step on its accepted prefix. A wrong
proposal triggers a replay. Use `--progress-file` with a fresh filename
to save completed layers, wall time and peak MLX allocation. Compare
tokens and first-token scores with ordinary MLX on a short matched prompt
before using this reference on a larger input.

Add `--first-token-scores` to compare how strongly the code and `UNKNOWN`
compete on each prompt. Both members of a present/absent pair use the same
two token IDs, including when rerunning one member with `--only-presence`.
Each native mode and the optional MLX control report
`first_token_margin.log_odds_code_over_unknown` in natural-log units.
A positive value favors starting the code. A negative value favors
starting `UNKNOWN`. The full decoded answer still determines the score.

The memory report lists `quantized_kv_layers` and `fp16_kv_layers` for
physical KV owners. Recurrent layers own no attention KV, and shared layers
use their owner's storage. If `--kv-fp16-layers` covers every KV owner,
the quantized prompt range is empty even when a later recurrent layer
leaves the requested count below the model's total layer count. Older
binaries could report a nonempty range for that configuration.

Use `--modes paged-f16 tq2_5 tq3_5` for a run with paged FP16 as the
control. The manifest, rows and summary identify the control in
`reference_kv_cache`. The summary counts exact token matches and recovered
correct answers against that control. Fields specific to contiguous FP16
are null when that mode did not run.

For the memory-limited paged-FP16 control, pass `--kv-backing-dir DIR` to
the retrieval runner or native CLI. Use an existing, owner-only directory
on the internal SSD. Full committed 64-token FP16 blocks use unlinked
scratch files. The four-token sink and partial rows use heap memory.
`mapped_fp16_page_bytes` counts aligned logical mappings. Compare process
footprint and system pressure separately to measure physical memory use.

The retrieval and edit runners accept `--paged-flash-prefill` on Metal.
This enables tiled attention for prefill chunks when every visible page uses
the FP16 layout. A packed cache can use it before the first compressed page
becomes visible. The native CLI accepts the same setting through
`--tuning` with `{"paged_flash_prefill": 1}`. Check
`paged_flash_dispatches` in each result row to see whether the kernel ran.
The contiguous control uses its usual prefill path.

For retrieval with grouped-query Metal attention, add `--paged-matrix`.
The runner applies this tuning to TurboQuant modes and records the native
single-row and multi-row dispatch counts. Zero counts mean the comparison
did not exercise the matrix kernel. The two tuning flags can be combined.

```sh
python3 benchmarks/benchmark_native_retrieval.py \
  --native-cli "$HOME/lokahi-ssd/build/engine/lokahi" \
  --model "$MODEL_SNAPSHOT" --output-dir "$RESULT_DIR" \
  --lengths 8192 --depths 10 50 90 --modes f16 tq2_5 tq3_5
```

Select a pinned local model and a fresh result directory on the approved SSD.
The manifest records model, runner, and fixture hashes. Each case records
the prompt hash and needle position, and retains every raw generation.
For the saved 128K Qwen3.5 midpoint pair, use `--lengths 131072 --depths 10 50 90
--only-depths 50 --include-absent --disable-thinking --prefill-chunk 128`.
This generates the original three-depth sweep and scores only its middle pair.
The planted answer is `5193` and the absent answer is `UNKNOWN`. Generating
the midpoint alone with `--depths 50` produces a different register.
To retry an interrupted row, use the same arguments in a fresh output directory
and add `--only-presence absent` or `--only-presence present`. This preserves
the paired prompt bytes and case indices and runs only the selected generation.
The local Qwen3.5 0.8B OptiQ checkpoint at `ef605869` and Qwen3.5 4B
at `32f3e8ec` reproduce both frozen midpoint files byte for byte with
this command. They also reproduce the 256-token controls with
`--lengths 256 --depths 50 --include-absent --disable-thinking`.
The checkpoint must accommodate the prompt and 16 additional answer positions.
Add `--kv-fp16-layers N` to preserve the keys and values owned by the first
`N` layers in cold TurboQuant pages. The manifest and each row record the
count. To replay a single saved case with `lokahi generate`, use its token
file, original context limit and answer length, and the same precision flag.
Pass `--kv-center-keys` to either the retrieval or video runner to compare
centered TurboQuant with contiguous FP16 on identical inputs. Add
`--kv-orthogonal-sketch` to substitute orthogonal directions in the one-bit
key residual. Each runner records both settings per row and checks that the
native decoder reports the requested sketch for each packed run. For the
saved 32K midpoint use `--lengths 32768 --depths 50`. The expected code
is `1883`. For the saved early-needle case use
`--lengths 8192 --depths 10` by itself. The generator draws its distractors
from a seeded sequence that depends on the full list of cases.
By default, the runner inserts the named record at the requested token
depth, which can split another depot's line. Add `--align-needle` to
move it to the nearest complete register-line boundary. Ties go to the
earlier boundary. The aligned case records both the nominal and actual
token positions. Its answer, distractor tokens and prompt length are
identical to the corresponding default case. The final distractor can
still end partway through a line at the fixed prompt length.
With `--include-absent`, each positive is followed by the same question
on a register where only the depot name on the planted record changes.
Both prompts have the same token count and record position. The absent
case requires the exact response `UNKNOWN`. The summary reports present
and absent scores separately. In `paired_retrieval`, a cache mode earns
one `both_correct` only when it answers both members correctly.
`reference_correct_pairs_recovered` counts those successes on pairs the
selected FP16 reference also passed. A one-sided retry counts as incomplete.
On macOS each generation checks the lab's SSD and memory-pressure limits
at launch and every eight seconds while the native process is running.
Earlier rows and their prompt hashes remain available if a later row stops.
For a packed-only retry, pass `--modes tq2_5` or `--modes tq2_5 tq3_5`
with the original prompt settings. The runner still scores the expected
answer and the present/absent pair. Its FP16 comparison fields stay null.
After the matching FP16 row finishes, compare the saved token streams offline.

```sh
python -m benchmarks.compare_native_retrieval --tokenizer "$MODEL/tokenizer.json" \
  "$CONTROL/case-00.f16.json" "$RETRY/case-00.tq2_5.json"
```

For a matched present/absent comparison, append
`--absent-rows "$CONTROL/case-01.f16.json" "$RETRY/case-01.tq2_5.json"`.
List the absent arms in the same order as the present arms. The comparison
checks that the renamed record retains its four-digit code and every token
outside the record is identical. It reports the positions that changed and
whether each cache mode answered both questions correctly.

The comparison decodes the question and the planted record at its saved token
offset. It derives the expected answer from the register, decodes each
generation, and checks the recorded score. When the decoder records its
packed range, the comparison reports how many record tokens were on cold
pages at the final prompt query. For a sequence with no spilled pages, it
divides logical FP16 KV bytes by the aligned resident page allocations plus
private row bytes after generation. Missing historical counters leave that
ratio unknown. Independent runs must also
record matching backend, prefill precision, chunk size and CPU thread settings.
A timeout or failed resource check records the mode, prompt hash and error
in `case-*.failure.json`.
Long-context generation runs to model termination or the 16-token answer
limit. Supply `--generation-timeout SECONDS` to set a host-specific wall
clock budget per row. For either retrieval or editing, `--prefill-chunk 128`
limits each prefill pass to 128 tokens in every cache mode. The manifest records
the requested chunk size. The full prompt and answer budget still apply.
This runner measures retrieval quality. Real code edits, video timestamp
parity, and 32K performance have separate gates.

For a model-independent 128K CPU attention check, build the optional
`lokahi_kv_retrieval_probe` target. The probe puts three identifiable
values among distractors in one 64-wide head. It queries each planted key
and one absent key. Each output row reports the highest-scoring position,
the softmax weights of all three targets and the resulting value channels.

```sh
cmake --build "$NATIVE_BUILD" --target lokahi_kv_retrieval_probe
"$NATIVE_BUILD/lokahi_kv_retrieval_probe" paged-f16 31
"$NATIVE_BUILD/lokahi_kv_retrieval_probe" tq3_5 31
"$NATIVE_BUILD/lokahi_kv_retrieval_probe" tq2_5 31
```

The second argument sets the codec seed. An optional third argument sets the
fixture data seed (default 711). Use the same data seed across modes to match
the keys, values and queries. To generate disjoint distractors across trials,
space the data seeds by at least 262,144 without wrapping a 64-bit counter.
The generator consumes one contiguous 131,072-word range for keys and the
next range for values. Packed modes use per-page key centering.
The probe exits 1 if a target loses the highest score, its value channel
fails to win above 0.5, or an absent query activates a value channel at
0.1 or above. Seed 31 reproduces the observed 2.5-bit miss.

## Phase 2 historical code edit

Replay the one-line Metal vision constructor edit from `0fd8aae` against the
exact parent file. The prompt starts with the target file excerpt and includes
real decoder source from the same revision. Each response must supply a diff
that applies cleanly to an isolated copy and produces the exact historical
file. The scorer also checks an applicable incorrect edit.

```sh
PYTHONPATH=src python -m benchmarks.benchmark_native_edit \
  --native-cli "$HOME/lokahi-ssd/build/engine/lokahi" \
  --model "$MODEL_SNAPSHOT" --output-dir "$RESULT_DIR" \
  --length 16384 --modes f16 tq2_5 tq3_5 --kv-center-keys
```

For a Qwen3.5 answer-only replay, pass `--disable-thinking` to render the
checkpoint template with `enable_thinking=false`. The manifest records the
template setting and the hash of the actual input token file.
Add `--speculate 4` to replay each mode with prompt lookup and record exact
token parity with its own greedy output alongside patch correctness. Each
invocation writes a new result directory. The source revisions must be
available in the local Git checkout.

When contiguous FP16 exceeds the memory budget, `--modes paged-f16 tq2_5
tq3_5` selects paged FP16 as the comparison. First run the short control
with `--modes f16 paged-f16` and check both the generated tokens and the
patched file. Each result names its `reference_kv_cache` and reports
`exact_tokens_with_reference`. The contiguous-only field
`exact_tokens_with_f16` is null when that run did not evaluate contiguous
FP16. The file score always compares against the historical Git revision.

When a memory stop interrupts a long comparison, run each missing packed
mode in a fresh result directory with the same prompt and decoder settings.
For example, `--modes tq3_5 --kv-center-keys` generates and scores the patch
independently. Its FP16 token-comparison fields stay null until a separate
comparison is available. To compare completed rows, run

```sh
python -m benchmarks.compare_native_edit \
  --tokenizer "$MODEL_SNAPSHOT/tokenizer.json" \
  "$FP16_RESULTS/paged-f16-draft0.json" \
  "$PACKED_RESULTS/tq3_5-draft0.json"
```

This command verifies the input hashes and run settings, decodes the raw IDs
with the recorded checkpoint tokenizer, and checks them against the saved
patch text. It applies each decoded diff to the pinned parent and compares
the output IDs through termination. Omitting the tokenizer records
`verified_decoded_responses: false` and uses the saved patch text.
An exact edit must preserve the target's non-executable Git file mode.

With a tokenizer, the comparison locates the six unchanged lines around
the historical insertion in the saved prompt. Each packed row reports how
many tokens of that context were compressed when the decoder predicted
the first answer token. Coverage is null if the context is missing or
ambiguous, or the runtime did not record its page range. The comparison
also checks the row's page layout against the manifest and native output.
Recent native generations report the selected cache mode directly.

For 64K and 128K, prepare token files from additional distinct source files
in the same parent revision. The target excerpt stays at the original token
position. The manifest records each source file's token range and the SHA-256
of each prompt. Pass the desired token file to the native CLI with
`--tokens-file`.

```sh
PYTHONPATH=src python -m benchmarks.prepare_native_edit \
  --native-cli "$HOME/lokahi-ssd/build/engine/lokahi" \
  --model "$MODEL_SNAPSHOT" --output-dir "$PROMPT_DIR" \
  --lengths 16384 65536 131072
```

For the example-assisted control, add `--format-example --disable-thinking`
with the pinned Qwen3.5 4B tokenizer. The builder saves the short input as
`control.tokens` alongside the long prompts. The short case has 399 tokens.
Contiguous CPU FP16 generated a patch that applied cleanly and reproduced
the historical file. The example shows a one-line change in an unrelated
logging file. The longer prompts keep the same target excerpt early and
place the repository context before the user request.

Pass `--prepared-dir "$PROMPT_DIR" --length 399` to
`benchmarks.benchmark_native_edit` to replay the short control. Select
`16384` or `131072` for the prepared long inputs. The runner checks the
model revision, tokenizer and token-file hashes, and copies the verified
IDs into its result directory. To run the 128K edit with mapped FP16 as
the reference, use `--modes paged-f16 tq3_5 tq2_5 --kv-center-keys`
with `--kv-backing-dir` pointing to an existing private internal SSD
directory. Each result includes the logical byte count of its FP16
mappings. For CPU comparisons add `--backend cpu`
and the chosen `--threads` count. Metal is the default.

## Phase 2 video timestamp replay

Replay a saved Phase 1 video row with its pinned local Qwen3-VL checkpoint
and the same generated frames. The runner checks weight, RGB and token
hashes before generation. Each mode receives the MLX transcript for the
second question so its prompt is identical across modes.

Use `--history native` to score a conversation in which each mode receives
its own first answer. Every scored row records its prompt hash and whether
the input token IDs match the MLX and contiguous FP16 controls. Check those
fields when interpreting second-turn token agreement. The default
`--history mlx` preserves the original fixed-transcript comparison.

```sh
PYTHONPATH=src python -m benchmarks.benchmark_native_video \
  --native-cli "$HOME/lokahi-ssd/build/engine/lokahi" \
  --model "$MODEL_SNAPSHOT" --mlx-control "$VIDEO_CONTROL_JSON" \
  --output-dir "$RESULT_DIR"
```

To replay a saved clip on another local checkpoint, pass its receipt with
`--timeline-control`. The runner checks the RGB digest and event times,
hashes the target checkpoint, and uses that checkpoint's contiguous FP16
reply as the conversation history for all modes. The packed rows report
token agreement with this FP16 run and the original one-second timestamp
score. Source-model token comparisons are left empty. For Qwen2.5-VL
the runner expands one contiguous video placeholder and passes the sampled
frame-pair interval to the decoder. A 64-frame clip spanning 900 seconds
uses 28.125 seconds per pair. Use `--backend cpu` for generated fixtures.

Each answer's `video_page_coverage` counts visual feature tokens on packed
pages at the last prompt query, including the subset for the pair containing
the exact source onset. Timestamp text and prompt delimiters are excluded.
A null onset count means the source frame was skipped or the decoder did
not report a prompt-time packed range. Key-center bytes are measured after
generation.

```sh
PYTHONPATH=src python -m benchmarks.benchmark_native_video \
  --native-cli "$HOME/lokahi-ssd/build/engine/lokahi" \
  --model "$QWEN25_VL_SNAPSHOT" --timeline-control "$VIDEO_CONTROL_JSON" \
  --modes f16 tq3_5 tq2_5 --kv-center-keys --output-dir "$RESULT_DIR"
```

For an independent Gemma 4 E2B reference, run the following command once
per original video receipt. It encodes every sampled frame, inserts its
source timestamp into Gemma's chat template, and passes the first answer
to the second turn. The runner keeps floating-point weights, activations
and KV in FP16 where supported and preserves the checkpoint's packed
weights. It checks the actual KV dtype. The output contains the full
prompt IDs, generated token IDs and timestamp score for each turn.

```sh
PYTHONPATH=src python -m benchmarks.benchmark_mlx_gemma4_video \
  --model "$GEMMA4_E2B_SNAPSHOT" --timeline-control "$VIDEO_CONTROL_JSON" \
  --output-dir "$RESULT_DIR"
```

On the M1, the installed MLX attention kernel for 512-wide heads requested
1,024 threads and reported a limit of 832. Add `--wide-attention matmul`
to run those heads with grouped matrix multiplication and FP32 accumulation
on the selected device. KV storage stays FP16. The manifest records the
attention implementation for comparisons.

To score native Gemma 4 on the same prompts, pass that completed reference
directory and its original timeline receipt. The replay verifies checkpoint
hashes, reconstructs each frame from the processor's unpadded RGB patches
and checks both prompts token for token. It uses the MLX first reply for
every second turn. On E2B, opt into 512-wide packing for the global heads.

```sh
PYTHONPATH=src python -m benchmarks.benchmark_native_gemma4_video \
  --native-cli "$NATIVE_CLI" --model "$GEMMA4_E2B_SNAPSHOT" \
  --timeline-control "$VIDEO_CONTROL_JSON" --mlx-reference "$MLX_RESULT_DIR" \
  --modes f16 tq3_5 tq2_5 --kv-center-keys --kv-pack-512 --output-dir "$RESULT_DIR"
```

For the uncentered control, omit `--kv-center-keys` and use a fresh output
directory. Each score records the timestamp error, exact token agreement
with both references, and how many feature tokens for the event's onset
were on packed pages when the first answer token was predicted.

For the corrected-value comparison, replace `--kv-center-keys` with
`--kv-page-layout channel-keys-corrected-values` and keep `--kv-pack-512`.
The FP16 arm uses the ordinary cache. Each packed score records the
decoder-confirmed layout and the bytes allocated for page-value corrections.

Both the native video and retrieval replays accept `--kv-fp16-tail N`.
Use 32–256 tokens to vary the recent FP16 window in packed modes. The
scored rows record its effective length and use the ordinary FP16 run as
the paired control.

Use a new internal-SSD result directory. The summary reports timestamp
error, exact token agreement with native FP16, and content-token agreement
with MLX. Add `--kv-fp16-layers 1` to check the mixed-precision setting
used in the retrieval experiment. The native prefill timer starts after
vision encoding. This replay measures answer quality.

For a longer generated timeline, use the Phase 1 scoreboard with
`--suite phase1 --workloads video-timestamp-grounding --frames 64
--video-duration-seconds 900` (or `1800`). Frame counts of 128 and 256
are also supported. The fixture samples adjacent pairs from a 2 fps source
timeline and records their original indices in the MLX receipt. The native
runner regenerates the same pairs and checks the event times before replay.
These rows test grounding on sampled frames. The fixture generates only the
sampled RGB frames, so this timing excludes full-clip decoding.

## Phase 3 standalone governor checks

Build and run the generated fixtures on each target host before using real
checkpoints. Run an explicit CPU-only build to exercise the same service
without linking the Metal backend. Use a second build with Metal enabled on
Apple Silicon and include the `metal` backend in the fixture matrix.

```sh
cmake -S native/engine -B "$NATIVE_BUILD" -DLOKAHI_METAL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$NATIVE_BUILD" --parallel 2
ctest --test-dir "$NATIVE_BUILD" --output-on-failure -j1
PYTHONPATH=src LOKAHI_NATIVE_BUILD_DIR="$NATIVE_BUILD" LOKAHI_TEST_BACKENDS=cpu \
  python -m pytest -q tests/test_service.py tests/test_c_abi.py
```

On macOS set `LOKAHI_KV_SPILL_TEST_DIR` to an existing private directory on
the approved internal SSD to include file-backed fixtures. The generated
tests check startup and prefill refusals, a wire ceiling below the resident
KV allocation, recovery on a subsequent request, and two stores sharing one
scratch budget. They run without model downloads.

For an offline model replay, record the model and prompt hashes, backend,
macOS build, and the limits in the service config. Use
`lokahi serve --config CONFIG --memory-report MEMORY < STARTS > EVENTS`
and check the terminal receipts against the independent reference. Record
peak tracked inference allocations, peak SSD scratch bytes, and process
RSS separately. A generated or local run qualifies only that execution
path on the host that ran it. Keep SSD backing opt-in for standalone
experiments. The signed provider wire still requires disabled SSD offload.

## Phase 3 returning-prefix restore

Applications can set an SSD directory's durable packed-payload limit with
`lokahi_kv_set_spill_budget_v1` and read its used and allowed bytes with
`lokahi_kv_get_spill_budget_v1`. The checkpoint runner exposes the same
limit as `--store-budget-bytes`. The ceiling counts unique logical payloads,
including checkpoint descriptors. It persists across processes sharing that
private directory. Zero admits only existing objects. A reduction below
stored bytes fails and preserves the previous ceiling. `UINT64_MAX`
removes the ceiling. The 40 GiB reserve also applies. FP16 scratch
mappings, filesystem allocation overhead and model weights have separate
accounting. A quota change retains previously published objects.

To measure prefix restore under peer load, run the following command with
a local dense or hybrid checkpoint, prompt IDs and a fresh internal SSD
directory. Each arm checks its entire vocabulary output against the resident
run. An arrival after three of the peer's four steps leaves one decode
available to overlap the read. Use `--arrival-after 4` for immediate service
and `--correctness-only` for the three-arm check on generated weights.

```sh
PYTHONPATH=.:src python -m benchmarks.benchmark_prefix_restore \
  --worker "$BUILD_DIR/lokahi_kv_restore_bench" --model "$MODEL_DIR" \
  --tokens-file "$PROMPT_IDS" --output-dir "$RESULT_DIR" --arrival-after 3
```

## Scoreboard rules

- **Comparable or not compared.** A run is compared with the recorded best
  only for the same chip, memory size, model revision, workload and backend.
  Otherwise the verdict is "no baseline", with the reason.
- **Noise threshold.** A change counts only beyond
  `max(3%, 2·√(cv_candidate² + cv_best²))`. Here `cv` is a run's coefficient
  of variation across its repetitions. A noisy run widens its own threshold
  rather than producing a false win.
- **Gating metrics.** Decode tok/s (higher is better) and time to first token
  (lower). Prompt tok/s and peak memory are reported but do not gate.
- **Statuses.**

  | Status | Meaning |
  |---|---|
  | improved | Some gating metric is better beyond noise and none is worse |
  | regressed | A gating metric is worse beyond noise, or tokens changed between repetitions |
  | unchanged | Neither of the above |
  | no baseline | No comparable best is recorded |
  | not staged | The pinned snapshot is not on the runner |
  | failed | The engine did not produce a report |

  The run exits non-zero on "regressed" or "failed".
- **Bests are committed, not inferred.** Recorded bests live in
  [`benchmarks/results/scoreboard/<hardware>/<model>.json`](../benchmarks/results/scoreboard/README.md).
  For deterministic runs that improved or had no baseline, the scoreboard
  writes a compact record under `promote/` in the evidence artifact and in the
  comment. Committing that record is the promotion. Review sees the change and
  `git log` keeps the history.

## Ranking in practice

Decode at batch 1 reads every weight once per token, so the floor for a step
is about `weight_bytes / peak`. The table below sets the recorded MLX-LM M1
baselines (hardware evidence, August 2026, 512/128 greedy) against that
floor. The floor is arithmetic from Apple's published 68.25 GB/s, not a
measurement.

| Model | Weights | Floor | Floor tok/s | MLX-LM tok/s | MLX-LM share of floor |
|---|---:|---:|---:|---:|---:|
| Qwen3 0.6B 4-bit | 335 MB | 4.9 ms | 203 | 81.4 | 40% |
| Llama 3.2 1B 4-bit | 695 MB | 10.2 ms | 98 | 69.9 | 71% |
| Gemma 3 1B QAT 4-bit | 733 MB | 10.7 ms | 93 | 58.2 | 62% |

The smallest model is furthest from its floor, which points at fixed
per-token costs (dispatches, host round trips) rather than bandwidth. The
scoreboard shows how far each section is from its own floor.

Expected order of work once the Metal path is verified on hardware
([roadmap G1–G2](ROADMAP.md#gpu-metal-primary-engine)):

1. **Gaps between dispatches.** If the decode wall time is well above the
   sum of the fast-path section times, the GPU is idle between dispatches.
   The fixes are fewer dispatches, persistent encoders and indirect command
   buffers.
2. **Matrix–vector kernels below about 70% of peak** (qkv, mlp, lm_head).
   The fixes are rows per SIMD group, vectorized unpacking and better weight
   layout.
3. **Attention at long context.** The fix is half-precision KV, which halves
   attention traffic.

## Tuning per chip

The Common Compute fleet runs every Apple Silicon generation, and a
threshold measured on an M1 is not the best one on an M4 Max: core counts,
caches and the M3+ GPU's dynamic caching move where a kernel wins. So the
Metal backend's dispatch thresholds are data, not constants
([engine README](../native/engine/README.md#tuning-per-chip)), and the lab
searches them per chip:

```sh
PYTHONPATH=src python -m lokahi.lab tune --engine BUILD/lokahi --model SNAPSHOT \
  --objective decode --prompt-tokens 512 --max-new 128 --out tuning.json
```

To screen contiguous prefill submission on a long prompt, select
`--fields prefill_passes_per_buffer --objective prefill --prompt-tokens 32768`.
The screen compares one, eight and 32 passes per command buffer with the
default full-prompt submission. The report records the native context
capacity used for the prompt and its continuation.

- **Search.** Coordinate descent over the fields the architecture uses. Each
  field's grid is screened in one fresh process per value. The best value is
  then judged against the current tuning.
- **Judge.** The lab protocol:
  - fresh processes with 3 warmups;
  - 10 interleaved pairs in alternating order, and an independent
    replication of them;
  - a paired log-ratio bootstrap.

  A value is kept only when both replications clear 2% on the objective, the
  other phase does not regress past 2%, and greedy tokens are identical.
- **Safety.** Every value in range is correct: the parity suite runs each
  range's ends against the oracle. A tuning can only change speed.
- **Output.** A report (hardware evidence for that chip, model, workload and
  engine build) and its raw records. The tuning object goes into the
  service config's `"tuning"` for that machine class.

## The loop improves itself

Some findings are about the loop rather than the engine. These are worked on
like any other ranked item:

- **Unexplained time.** Section times that sum well below the measured wall
  time mean a missing section.
- **Too much noise.** A noise threshold above about 5% means runs are too
  noisy to resolve the wins being chased. The fixes are more repetitions, an
  idle machine, or a pinned power state.
- **A fault that got through.** A regression that the scoreboard passed but
  the fleet caught means the matrix is missing a shape. Add it.
- **No proof yet.** Any claim the scoreboard cannot yet check (ANE
  participation, SSD paging, batching) gets a correctness oracle and a
  hardware record before it gets an optimization.

## Ledger

Promoted and rejected changes, newest first. Every row names the commit, the
level reached and the evidence.

| Date | Change | Level reached | Result | Kept |
|---|---|---|---|---|
| — | First entries follow the first self-hosted scoreboard run | — | — | — |
