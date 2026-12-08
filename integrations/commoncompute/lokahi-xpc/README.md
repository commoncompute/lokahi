# Lōkahi XPC service (Common Compute)

The Swift side of the Common Compute boundary. The XPC service links the
native engine's C ABI and exports `LokahiNativeService`, which implements the
frozen `LokahiComputeServiceV1` protocol
([`../lokahi-wire-v1/swift/LokahiXPCV1.swift`](../lokahi-wire-v1/swift/LokahiXPCV1.swift)).
Requests, controls and envelopes cross as bytes. The engine owns the
protocol:

- it decodes `start` and `control` documents strictly;
- it validates every event and receipt before sending it;
- it sends exactly one receipt per admitted request.

The host keeps validating everything it relays, as
[`INTEGRATION.md`](../lokahi-wire-v1/INTEGRATION.md) requires.

| Piece | Where |
|---|---|
| Wire v1 reference types (unmodified, one source of truth) | `../lokahi-wire-v1/swift` → `LokahiWireV1` |
| C ABI module | `CLokahi/module.modulemap` → `native/engine/include/lokahi/lokahi.h` |
| `LokahiNativeService`, `LokahiXPCInterfaceV1`, `LokahiServiceListenerDelegate` | `Sources/LokahiXPC` |
| Gate B tests across a real XPC connection | `Tests/LokahiXPCTests` |

## Using it in the XPC service

```swift
import LokahiXPC

let service = try LokahiNativeService(configuration: configJSON)  // loads the pinned model once
let delegate = LokahiServiceListenerDelegate(service: service)
let listener = NSXPCListener.service()
listener.delegate = delegate
listener.resume()
```

On the host side, set the connection's `remoteObjectInterface` to
`LokahiXPCInterfaceV1.service()`, so the event sink argument travels by
proxy.

For a `vlm.generate` request, use `LokahiXPCInterfaceV1.imageService()` and
`startLokahiImage`. Set `accepts_rgb_images` on the exact configured model.
The host resizes the image using the snapshot's processor settings and
passes tightly packed RGB8 bytes separately from the JSON descriptor. The
engine validates the byte count and includes the expanded image tokens in
the context check and the receipt's prompt usage.

`configJSON` lists the models the service may run, by the exact identity a
request must name: `id`, `revision`, `artifact_digest`, and optionally
`adapter_id`. It also gives each model's snapshot directory. Set the optional
per-model boolean `enable_thinking` when the host needs to match its MLX chat
template policy. An omitted setting uses the snapshot's template default.
Enable `match_mlx_eos` to stop at the tokenizer or model EOS token and omit
that terminal token from completion usage. Hosts that require these two
settings can require `lokahi_service_mlx_policy_version()` to return `1`. See
`native/engine/include/lokahi/lokahi.h`. The service compares the digest it
is given; verifying the artifact against it is still the host's job.

## Behaviour

| Situation | What the host receives |
|---|---|
| Undecodable `start` or `control`, or a `request_id` still in flight | The XPC reply carries an error; no envelope |
| Unknown model, revision or digest; another runtime revision | `rejected` receipt, `unsupported-model-revision` / `runtime-revision-mismatch`, retryable |
| Deadline already passed, prompt plus output over the context, chat template error | `rejected` receipt, `deadline-exceeded` / `context-exceeded` / `template-error`, not retryable |
| Weights over the request's memory ceiling; queue full; draining | `rejected` receipt, `memory-limit` / `overloaded` / `service-draining`, retryable |
| Admitted | `accepted` (sequence 0), then `queue_state` if waiting, then coalesced `text_delta` events (one per `text_flush_ms`), then one receipt |
| Several admitted at once, with `"max_sequences": N` in the config | Up to N run together per model, each in its own KV cache, decoded in one batched pass per step with contiguous Metal KV or in serial lane order with paged Metal KV; later ones wait (`queue_state`) and start as sequences free up. Each streams what it would alone; receipts carry route `batch_generator` and the largest batch it ran in (`maximum_batch_size`) |
| Stop string or EOS / `max_output_tokens` reached | `completed`, `stop` / `length` |
| Cancel while queued / while running | `cancelled`, stage `not_started` / `running` or `partial_output`. Running requests stop at the next token |
| Deadline passes while queued or running | `failed`, `deadline-exceeded` |
| Cancel for an unknown or finished request | Nothing (idempotent) |
| `drain` | New requests are rejected; admitted ones finish |

A completed Metal receipt appends `:<kv_cache>:channel-keys-corrected-values:prefill`
to `execution.plan_id` when that request's prompt dispatched attention over
visible packed pages with value correction. A provider can match the full ID,
backend and pinned runtime revision in its canary. A short prompt can still
use FP16 for every prefill pass with the corrected cache selected. Its receipt
carries the base plan ID. The suffix covers prefill only.

## Testing

```sh
cmake -S native/engine -B build/engine && cmake --build build/engine
PYTHONPATH=src python3 -m lokahi.fixtures.chat_model build/xpc-model
# write build/xpc-config.json listing build/xpc-model (see .github/workflows/ci.yml)
LOKAHI_XPC_TEST_CONFIG=$PWD/build/xpc-config.json swift test --package-path integrations/commoncompute \
  -Xlinker -L$PWD/build/engine -Xlinker -rpath -Xlinker $PWD/build/engine
```

The hosted macOS CI job runs these tests with the CPU backend. The same
behaviour is also tested without Swift, through `lokahi serve` and the C ABI
(`tests/test_service.py`). Every document there is checked by the kit's
reference verifier.

On an Apple Silicon test Mac, use the same generated chat fixture and make a
second service config for the corrected Metal path. Preserve the model
identity and runtime revision from the fixture config.

```sh
jq '. + {backend:"metal", kv_cache:"tq2_5", kv_page_layout:"channel-keys-corrected-values", kv_fp16_tail:32}' \
  build/xpc-config.json > build/xpc-corrected-metal.json
LOKAHI_XPC_TEST_CONFIG="$PWD/build/xpc-corrected-metal.json" \
  swift test --package-path integrations/commoncompute \
  -Xlinker "-L$PWD/build/engine" -Xlinker -rpath -Xlinker "$PWD/build/engine" \
  --filter LokahiXPCTests.testCorrectedMetalPrefillReceiptOverXPC
```

The longer request should receive the corrected prefill plan and the shorter
request should receive the base plan. The test checks both terminal receipts
against their streamed text over the same XPC connection.

The local lifecycle fixture streams 100 requests across five XPC connections, injects a malformed start on each connection, and checks every stream against its terminal receipt. It uses generated weights and the CPU backend.
