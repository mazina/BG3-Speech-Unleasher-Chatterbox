# Native Chatterbox API

The v34 build requires SE native API 1.0 (introduced in commit `43ee0399`). Client bindings use native Lua lifecycle callbacks and are recreated after Lua resets; no initializer hook chaining is used.

The separate v33 build uses the established client initializer hook and exposes the same speech and background-conditioning API. Use the build matching the installed Script Extender major version. Both builds include persistent conditioning and bounded resident voice preparation.

Vulkan is the default provider for both versions. Its `Status().backend` is `ggml-vulkan-language-vulkan-decoder`; CUDA and DirectML are alternate builds, not automatic fallbacks.

`Mazzle_Speech_Unleasher_Chatterbox.dll` adds `Ext.Chatterbox` to the client Lua VM. Requires NativeModLoader and a Script Extender ABI accepted by its instruction resolver. It runs English Chatterbox Turbo in-process and sends mono audio directly to the default Windows output device through XAudio2. No Python process or speech server is used.

## Example

```lua
local id, err = Ext.Chatterbox.Speak(Ext.Json.Stringify({
    text = "Hello. This voice is generated locally.",
    volume = 0.7,
    -- voice = "D:/Voices/reference.wav", -- optional absolute reference WAV
}))
if not id then error(err) end
-- Poll from a client tick or timer callback.
local result = Ext.Json.Parse(Ext.Chatterbox.Poll(id))
```

## Functions

| Function | Contract |
|---|---|
| `Speak(requestJSON)` | Returns a positive request ID, or `nil, error`. Accepts at most four outstanding requests. Requests synthesize and play sequentially. |
| `Poll(id, afterRevision=0)` | Returns JSON with `id`, `state`, `detail`, `position`, `duration`, `samples`, and `generation_ms`. States: `queued`, `preparing`, `synthesizing`, `ready`, `playing`, `paused`, `completed`, `cancelled`, `failed`, `missing`. Polling does not consume results. With an acknowledged chunk revision, `cues` contains only subsequent cues; omit/pass zero for the full history. `cue_count` is cumulative, and `lip_sync` reports the actual request selection. Retains at most 32 recent requests; oldest terminal results are evicted. |
| `Clock(id)` | Returns `position_seconds, state, starved` directly, or `nil, error`; no JSON or cue serialization. |
| `Configure(stream)` | Boolean persistent preferred mode. Starts model loading on first selection, including when called with the default false. Asynchronously prepares the selected decoder path. CUDA releases the unused decoder. Vulkan shares its model weights across modes. Queued requests retain their captured modes. Returns no values, or `nil, error`. |
| `Status()` | Returns JSON with `api_version=4`, boolean `capable`, capability `reason` (empty if capable), model `state` (`unavailable`, `idle`, `loading`, `warming`, `ready`, `failed`), `detail`, `backend`, `threads`, `warmup_ms`, `model_load_ms`, `warmup_phase`, `decoder_mode` (`full`/`stream`, empty before preparation), `preferred_stream`, `decoder_prepare_ms` (last switch), and `outstanding`. CUDA capability checks the driver, device 0, runtime file presence and common model assets. Vulkan capability checks the selected Vulkan 1.2 loader, compatible physical GPU and GGUF assets. Inference loads after the first Configure or Speak. CUDA readiness follows reference preparation and representative language/decoder inference warmup. `warmup_ms` includes model loading and inference warmup; `model_load_ms` isolates shared model loading; decoder loading is included in preparation/warmup. `warmup_phase` reports progress. Requests queue during warmup. First installation can take several minutes to populate the CUDA compilation cache. Warmup is silent and does not guarantee all possible text lengths or new reference voices are already cached. |
| `Cancel(id)` | Cancels queued work or signals active work. Stops full-line playback immediately; streaming observes its existing cancellation signal. Synthesis cancellation is checked between inference operations; a currently executing call or model construction may finish first. No cancelled output is subsequently played. Unknown IDs are ignored. |
| `Pause(id)` / `Resume(id)` | Pause/resume an active request. Pausing before playback holds the completed audio until resumed. Returns `nil, error` for missing or terminal requests. |
| `StopAll()` | Cancels active and queued work and forgets all request IDs. The warmed model and up to four reference-voice conditionings remain reusable. |

All API failures return `nil, error`; successful control functions return no values. IDs are process-monotonic, not reused on Lua reset.

`Speak` options:

| Field | Contract/default |
|---|---|
| `text` | Required UTF-8 string, 1–2000 bytes, no embedded NUL. English Turbo model. |
| `voice` | Optional absolute PCM WAV path, at most 16 MiB and 30 seconds. Omit to use the model bundle's reference voice. |
| `volume` | 0–1, default 1. Per-request source volume; does not alter system volume. |
| `cinematic_slot` | Optional integer 1–130 when `Status().cinematic_wem` is true. Requires `await_start=true` and `stream=false`. `Poll(id).cinematic_file` gives the relative `Data` path of the published Wwise PCM recording while ready, empty otherwise. Publication failure fails the request. A slot survives `Release` and is overwritten on its next successful use. Reserve different slots for pending or overlapping lines. |
| `max_tokens` | Integer 1–1000, default 400. Reaching the limit without an end token fails the request and stops any active streaming playback. |
| `temperature` | 0.05–2, default 0.8. |
| `exaggeration` | Turbo requires 0, which is the default. |
| `cfg_weight` | Turbo requires 0, which is the default. |
| `seed` | Integer 0–4294967295, default 0. |

`position` and `duration` are seconds. Position comes from XAudio2's processed-sample counter, sampled by native playback, and stops during pause; it is not elapsed synthesis time. Device/output latency is not subtracted. This plugin does not spatialize sound, apply BG3 mixer volume, or animate faces. Audio2Face can remain installed alongside it, but this API does not automatically submit facial inference.

The plugin cancels external audio on client Lua shutdown, reinitialization, `UnloadLevel`, and `Disconnect`. Native workers never call Lua or access BG3 entities. Consumer cancellation remains appropriate for replaced dialogue or other feature-specific ownership changes.

The standalone CUDA build uses FP16 language and waveform models on CUDA device zero, with CPU reference encoding and two CPU inference threads. Warmup exercises prefill lengths 32, 128, 256, and 512, single-token decoding through attention length 1025, and waveform decoding for 8, 32, 64, 128, 256, 400, and 1000 generated tokens. The older CPU/DirectML build retains its original backend.

Assets and the pinned ONNX Runtime dependency live under `NativeMods/MazzleChatterboxCuda` for CUDA (`NativeMods/MazzleChatterbox` for the CPU/DirectML build). The plugin owns its resolver; no Camera Unleasher or custom Script Extender build is required. On SE v33, the client initialization hook preserves the existing Audio2Face callback and rejects unknown hooks. The native DLL is process-lifetime; updates require BG3 to be closed. Diagnostics are written to `Script Extender/MazzleNativeChatterbox.log` under the game's LocalAppData directory.

## Speech-replacement integration (API version 2)

API version 3 introduced these additions and includes the version 2 APIs. These additions preserve direct-play `Speak` behavior when `await_start` is omitted.

| API | Contract |
|---|---|
| `Speak({..., await_start=true, lip_sync="Audio2Face" or "OVR2Viseme"})` | Generates audio but holds it silently in `ready` until `Resume(id)`. `Poll(id).audio_path` exposes its retained PCM16 WAV once ready. OVR requests additionally compute timing using the OVRLipSync SDK. |
| `Timeline(id)` | Returns the completed OVR timeline JSON (`version=1`, `mapping=sapi-22`, `ovr_viseme` labels, milliseconds), or `nil, error` if unavailable. Read separately from ordinary clock polls. |
| `Release(id)` | Cancels and releases a request. Its temporary analysis WAV is removed after the worker relinquishes it. Terminal eviction/reset also releases files. Consumers must finish/cancel facial inference before releasing analysis audio. |
| `InstallVoice(voiceID, audioBytes)` | Asynchronously decodes a WAV/OGG/supported BG3 WEM into a persistent PCM16 voice reference. Returns an integer setup ID. IDs permit lowercase ASCII letters, digits, hyphen and underscore, 1 to 100 characters. Audio is limited to 16 MiB and 30 seconds. At most four setup jobs may be outstanding. |
| `PollVoice(setupID)` | Returns JSON with `state` (`queued`, `decoding`, `ready`, `failed`, `cancelled`, `missing`), `voice`, `path`, and `detail`. Retains up to 32 setup receipts. |
| `Voices()` | Returns JSON mapping installed voice IDs to absolute reference WAV paths. |
| `CancelVoiceSetup()` | Cancels queued/current setup publication; completed references remain. |

Voice conversion runs on a separate worker and never accesses BG3/SE from that worker. The Lua caller supplies bytes from the game's Data filesystem. References are published atomically under LocalAppData's Script Extender `Mazzle_Lib/ScriptExtender/chatterbox/voices`; they persist across game launches. Generated analysis WAVs use its `audio` directory and are transient. The standalone runtime includes its own `packed_codebooks.bin`, WEM decoder and `ovrlipsync` dependencies; it requires no AILFIRA paths, Python, extraction service, or Hub.

MazzleLib owns head preparation and facial inference, then resumes the native audio and samples its real playback clock. Direct native `Speak` calls without that coordinator still do not animate a face automatically.

## Incremental streaming (API version 4)

`Speak` accepts optional boolean `stream` (default false). Streaming retains one autoregressive sequence for the entire text and decodes growing speech-token prefixes. It does not split text. Each hop advances 25 speech tokens, with 3 lookahead tokens, 8 cached mel frames, and 3840 cached source/waveform samples with Hamming overlap. The end token flushes the final tail. `max_tokens` applies to the whole utterance; exceeding it fails and stops any partial playback.

Streaming buffers at least 1.8 seconds before becoming ready, or the complete shorter utterance. `await_start=true` then holds audio in `ready` while the consumer prepares its face. `Poll` adds `streaming`, `stream_identity`, `revision` (published chunks), `finished` (synthesis finished), `starved`, `first_audio_ms`, and cumulative `cues` (`ovr:` labels, `value`, `start_sample`, `end_sample` at 48000 Hz). Sample count/duration grow. `generation_ms` is finalized at synthesis completion. Position remains the continuous XAudio2 processed-sample counter.

When `Status().optional_stream_audio_file` is true, an audio-only caller can pass `stream_audio_file=false` to skip the PCM and metadata files. Playback and the sample clock continue normally, and `audio_path` is empty. The default is true.

Streaming `audio_path` is mono PCM16 at 48000 Hz. Its `.json` sidecar atomically publishes matching `identity`, committed `samples`, and `finished` for Audio2Face `InferStream`. Consumers must read only committed samples and finish/cancel facial inference before `Release`. Release/reset/eviction remove PCM and metadata after worker ownership ends. `Timeline` remains the nonstreaming API; streaming timing is in `Poll.cues`.

CUDA streaming requires `model/onnx/stream_decoder.onnx` and `stream_decoder_final.onnx`. These composed graphs retain the existing flow/vocoder computations and keep intermediate mel/source caches on the GPU. Reference tensors are uploaded once per utterance. Graphs use FP16 internally with float32 API boundaries. Only the selected decoder path is loaded and warmed. Full processing remains available without the streaming graphs. Streaming still evaluates growing token prefixes; context is preserved. Native preferences are stored in `runtime.json` in the Chatterbox user data directory, with full processing as the initial default. No Python, WSL, AILFIRA or Hub is used at runtime.

## Full-line preparation overlap

`Status().full_line_lookahead` is `true` when full-line generation can overlap an earlier line's playback. With `await_start=true, stream=false`, `ready` means the complete waveform and requested OVR timeline are available while playback remains held. `Resume(id)` admits playback; full-line and streaming requests share one playback slot. A held full-line request leaves playback available. Once either mode starts, it holds the slot through pause until playback completes, fails, or is cancelled. Other resumed requests wait for the slot.

Full-line audio uses a shared XAudio2 engine and its existing completion callbacks. `Poll`, `Clock`, and completion callback wakeups update playback state. Completed PCM buffers are released promptly; analysis WAVs remain until request release. The engine stops when idle. Cancellation stops active full-line audio immediately. This is an additive API v4 capability; consumers needing overlap must check the capability instead of assuming v4 alone guarantees it.

## Vulkan provider (default)

The Vulkan build of `Mazzle_Speech_Unleasher_Chatterbox.dll` registers the same `Ext.Chatterbox` API. Install a single DLL variant. Vulkan assets live in `NativeMods/MazzleChatterboxVulkan` and contain the Turbo T3 and S3Gen GGUFs, the default reference WAV and the voice-import codebooks. OVR timing also requires the OVRLipSync runtime. Capability requires a discrete or integrated Vulkan 1.2 GPU with a compute queue and 16-bit storage-buffer access, plus all three model assets. `Status().backend` is `ggml-vulkan-language-vulkan-decoder`. With the BG3 Vulkan renderer, in-process speech uses the bundled MazzleChatterboxVulkanLoader.dll in the Vulkan assets directory. Status() reports an unavailable provider if this loader cannot load. With the DX11 renderer speech uses the system Vulkan loader. Inference loads on first Configure or Speak.

The Vulkan build shares one model pair between full and streaming generation. Mode preparation warms the selected path on the speech worker. Streaming runs one autoregressive sequence and publishes PCM for 25-token hops with three lookahead tokens and the same final-tail, sample-clock and lip-sync contract. The decoder keeps STFT and HiFT in one Vulkan graph and reuses device scratch buffers. It retains mel and source overlap in host memory between graph stages. Reference conditioning is cached across requests. Turbo accepts zero for `cfg_weight` and `exaggeration` and these are the defaults in this variant. Audio2Face is independently installed and consumes the same held WAV or committed PCM and metadata.

## Background voice conditioning (Vulkan)

`Ext.Chatterbox.PrepareVoices(json)` replaces the pending background queue and resident set. Pass `{"voices":["D:/voices/example.wav"],"resident":["D:/voices/example.wav"]}`. `voices` accepts at most 256 absolute WAV paths in priority order; `resident` accepts at most 64 paths, each also present in `voices`. Duplicates are collapsed. Empty arrays cancel background preparation and clear residency. Returns no values on success or `nil, error`. This does not create speech requests or play audio. Check `Status().voice_preparation.supported` first; CUDA does not support this operation.

Foreground speech reuses in-flight preparation of the same reference and preempts unrelated background preparation. Replacing the preparation queue preserves an active reference if it is still included; newly available references therefore do not restart it. Reset and shutdown cancel it. Status includes `voice_preparation` with `supported`, `pending`, `active`, cumulative `completed`, `failed`, `disk_hits`, and latest error `detail`. A bad reference fails that preparation without disabling the provider. Preparation stops polling when no work remains.

Vulkan retains at most 64 non-default conditioning records in CPU memory. Resident paths are protected from eviction; other entries use least-recently-used eviction. If all entries are resident, other references remain usable through transient conditioning. The default reference is retained separately. This adds no persistent GPU allocation per voice.

Conditioning survives process restarts in the provider user-data directory's `conditioning-v1` folder. Disk keys include the sample bytes' SHA-256, conditioning format revision, and model filenames, sizes and modification timestamps. Normal model replacements invalidate prior entries; replacing model bytes while preserving both size and timestamp is not detected. Memory entries use sample path, size and timestamp. Disk records validate dimensions, values and checksum; missing or invalid records are recomputed. Writes are atomic and cache-write failures do not prevent speech. No lossy conversion is applied to conditioning.

`Poll(id)` additionally returns `voice_prepare_ms` and `voice_cache` (`computed`, `disk`, or `memory` after voice preparation). These isolate reference preparation from `generation_ms`.

## Model lifetime

`Unload()` queues asynchronous model release on the synthesis worker. It clears pending background voice preparation and warmup. Accepted speech finishes synthesis and retains playback, clocks and held audio until normal release. Disk caches and streaming preferences survive. `Status().unload_pending` in the decoded JSON remains true through teardown, including the `unloading` state. Once idle, `Configure(stream)` or a new speech request can reload the model. Calling Configure during teardown requests a reload. Older API v4 builds may omit Unload and the status field.

## Vulkan device status

After first model selection, `Status()` reports `gpu_index` (the GGML Vulkan index), `gpu_name` and `gpu_selection`. Before selection the index is -1 and the method is `uninitialized`. The method is `single_gpu` for a single visible device. With several devices, the worker matches Windows adapter LUIDs using BG3 process 3D activity (`bg3_3d_time`), then process memory use (`process_memory`), Windows preference (`high_performance`), or the first visible Vulkan device (`vulkan_default`). The selection persists across model unloads.

Memory-related worker failures include the reported allocation type, original error, selected GPU, local process usage/budget and available commit when available. The native log and normal failure details carry this information. Device loss with at least 95% of the local budget in use is flagged as possible GPU memory pressure. A device allocation failure alone does not prove that physical VRAM was exhausted.

## Optional native diagnostics

Client Lua can check for `Ext.Chatterbox.Diagnostics` and call it with no arguments.
It returns a JSON string or `nil, error`. Earlier releases omit this method.
Read it when opening a support report. It does not start a model or request audio.

Schema 1 includes `schema`, `version`, `se_target` and `state`. The boolean
`capable` reports whether the provider can accept work. The speech API remains v4.

After device selection, `gpu_index`, `gpu_name`, `gpu_selection` and
`gpu_luid` are available when known. Compare only the 16-digit hexadecimal LUID
within the same Windows session. Backend device indices are unrelated.

The optional `last_failure` object is historical across retries and Lua resets.
It includes `stage`, `code`, `age_ms` and `restart_required` at the time of failure.
An optional `asset` identifies a package file. Missing fields mean unknown.
No line text, voice paths or raw driver messages are included.
When available, `used_bytes` and `budget_bytes` describe local GPU memory for the
process at failure. `pressure` indicates usage at or above 95% of that budget.
Pressure alone does not establish the cause of a device failure.
`commit_free_bytes` reports available commit at failure.
The Vulkan backend can also supply `vk_result` and the requested buffer size in `request_bytes`.
