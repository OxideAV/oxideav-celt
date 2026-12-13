# Changelog

All notable changes to `oxideav-celt` are recorded here.

## [Unreleased]

## [0.3.0](https://github.com/OxideAV/oxideav-celt/compare/v0.2.0...v0.3.0) - 2026-12-13

### Other

- release v0.2.0 ([#20](https://github.com/OxideAV/oxideav-celt/pull/20))
- Repair rustdoc links and mark literal notation as code
- release v0.1.16 ([#19](https://github.com/OxideAV/oxideav-celt/pull/19))
- clippy 1.100: rewrite index loops flagged by needless_range_loop
- clippy 1.100: walk the per-channel energy rows instead of indexing them
- parse only this decoder's own option keys
- API hygiene: non_exhaustive Error, option records and CeltCustomMode
- release v0.1.15 ([#18](https://github.com/OxideAV/oxideav-celt/pull/18))
- edition 2024, MSRV 1.95
- release v0.1.14 ([#17](https://github.com/OxideAV/oxideav-celt/pull/17))
- release v0.1.13 ([#16](https://github.com/OxideAV/oxideav-celt/pull/16))
- §A.1 transient analysis; prefilter period x gain grid; half-strength boost candidate
- search_effort encoder option (measured-cost election effort 0..=2)
- r458 status — prefilter election, measured-cost election, equal-rate matrix, corrupt-frame semantics; the §4.3.4.4 split / joint-stereo / §4.3.3 boundaries now point at the reference-exact layer
- encode_roundtrip drives the measured-cost election effort (0..=2) from the input
- corrupt-frame semantics match the listing — Error::CorruptFrame, no NotImplemented on the exact decode path
- measured-cost election of boosts / trim / dual-stereo / intensity on a coder snapshot
- §A.1 pitch estimator elected against the in-crate search by residual energy; equal-rate oracle matrix
- release v0.1.12 ([#15](https://github.com/OxideAV/oxideav-celt/pull/15))
- rewrite the status prose — current-state README + crate docs, Fuzzing section
- cache the standard-mode IMDCT cosine basis — bit-identical, ~5.8x throughput
- criterion decode-throughput baseline (depth-mode tail)
- RFC 8251 sec 8 cap on band energy — hostile streams stay NaN-free (fuzz finding)
- stand up the cargo-fuzz harness — five coverage-guided targets + daily workflow
- r451 status — reduced-rate I/O, CELT-mode bandwidths, loss concealment
- end-band configurations: the RFC 6716 CELT-mode bandwidths on both sides
- empty packets conceal through decode_lost
- packet-loss concealment — the reference celt_decode_lost walk
- clippy 1.98: needless_late_init + manual_slice_fill sweep
- reduced-rate oracle A/B — decode lockstep 108 dB, encode parity within 0.1 dB
- resample option — standard-mode reduced-rate PCM I/O through both factories
- RFC 6716 reduced input rates (24/16/12/8 kHz into the standard mode)
- RFC 6716 downsampled output rates (24/16/12/8 kHz from the standard mode)
- re-measured self round-trip SNR range after the pitch fix
- README/CHANGELOG — pitch fix + cvbr byte-parity in the r442 record
- pitch search — demote high-order multiples; amplitude-aware comb gain
- README + CHANGELOG — r442 custom modes: the last 'lacks' closes
- non-48 kHz sample rates through the codec factories
- custom-mode black-box oracle A/B — symbol-exact interop at 8-96 kHz
- custom-mode encode + decode — non-48 kHz operating points end to end
- thread the mode through the exact allocation + band walk; MAX_BANDS state
- custom-mode construction — full mode geometry from (rate, frame size)
- release v0.1.11 ([#14](https://github.com/OxideAV/oxideav-celt/pull/14))
- README + CHANGELOG — r434 VBR oracle validation, hybrid layer, high-rate
- multi-rate VBR oracle A/B — 32/96/128 kb/s, both modes
- registry vbr_constrained + start_band options
- high-rate coverage — 192/384 kb/s sweep, oracle A/B beats reference
- Hybrid-mode CELT layer — start=17 encode + decode, oracle-exact
- $A.1-exact silence detection + VBR oracle A/B regression
- decode the staged VBR/CVBR oracle sets in the raw-frame regression
- r419 README/CHANGELOG — encoder beats the listing at every measured rate
- $A.1 VBR controller — encode_frame_vbr + registry 'vbr' option
- $A.1 stereo_analysis dual/MS verdict + consec-transient anti-collapse
- signal the §5.3.1 pitch prefilter — the reference encoder's tonal RD lever
- clippy fixes for the coarse-RD commit (iterator loops, dead tell)
- two-pass badness-driven coarse-energy RD ($A.1 quant_coarse_energy)
- listing-exact alloc-trim analysis + stereo-averaged dynalloc contrast
- lambda-priced Viterbi TF analysis on long and transient frames
- request §4.3.5 anti-collapse on transient frames
- raw-frame fixture regression — reference-exact decode gated on the staged listing-encoded sets
- r417 README/lib.rs/decision-docs — encoder arc + registry status
- per-band §4.3.4.5 TF encode machinery + transient TF decision + budget-gate sweep
- §5.3.5 stereo decisions — Table-66 intensity threshold + L1 mid/side-vs-dual verdict
- oxideav-core registry wiring — Decoder + Encoder registration with dual-API factories
- reference-compatible encoder arc — exact Table-56 encode walk + §A.1-listing cross-decode validation
- mark internal §4.3 chain + ref-decode plumbing #[doc(hidden)]
- r414 README/CHANGELOG/status — reference-exact decode milestone
- deduplicate the black-box stream plumbing into tests/common
- black-box reference-decode sweep — 133-137 dB float SNR at every frame size, mono and stereo
- reference-exact end-to-end frame decoder — real reference streams decode at the comparison floor
- reference-exact §4.3.4 band-quantization loop (splits, itheta, folding, collapse masks)
- reference-exact §4.3.3 allocation walk from the normative Appendix A listing
- r408 README/status — reallocation walk + interop energy convention
- wire-interop absolute energy convention + black-box reference harness
- wire the §4.3.3 reallocation walk into every frame driver
- §4.3.3 reallocation walk per the staged behavioral spec
- §4.3.3 static allocation takes base-width N — fix the 2^LM inflation
- decode_stereo_frame doc — coarse-only prediction on the input-boundary variant
- §4.3.2.1 fine-energy feedback into the inter-frame prediction + RFC 8251 §8 energy cap
- r406 docs — README/CHANGELOG/lib.rs for the transient + anti-collapse + finalize round
- §4.3.2.2 final fine-energy backfill wired through the codec loops
- transient frame encode — the PCM codec loop closes over short-block frames
- transient frame decode + §4.3.5 anti-collapse wired through every decode driver
- §4.3.5 anti-collapse injection primitive
- §4.3.4.5 inverse TF transform for the encode direction
- transient frame spines — synthesize_frame / analyze_frame over one shared overlap state
- §4.3.1/§4.3.7 transient short-block WOLA primitives
- README — r393 §5.3.1 pitch pre-filter section + stale post-filter-rejection claims updated
- §5.3.1 pitch pre-filter wired into the mono PCM loop + §4.3.7.1 history fixes
- §5.3.1 pitch pre-filter inverse + pitch search
- r393 docs — README/CHANGELOG for the corrected-cache allocation round + tightened fidelity assertions
- in-crate fine/shape split — derived fine-energy bits in the auto codec loops
- §4.3.3 hard-minimum skip floor in the pulse derivation
- bit-exact cache pricing in the pulse derivation + rigorous budget fit
- corrected LM-major pulse-cache mapping (docs #184) + combinatoric validation
- add CI / crates.io / docs.rs / MIT-license badges
- stereo-loop depth coverage — narrow band window + mixed sound/silence stream
- README + crate docs — document the r389 stereo codec loop subsystem
- §5.3.5 stereo decisions — mid/side-vs-dual L1 rule + Table 66 intensity thresholds
- §5.3.4.2 allocation-trim decision, wired through the auto encoders
- stereo PCM codec loop (StereoCeltEncodeState + encode_stereo_celt_frame_pcm[_auto])
- dual-stereo frame codec + §4.3.4.1 balance-conservation fix
- dual-stereo residual walk + shared per-band pulse derivation
- release v0.1.10 ([#13](https://github.com/OxideAV/oxideav-celt/pull/13))
- §5.3.3 intra/inter coarse-mode decision (choose_intra_mode)
- README — document the r385 PCM analysis front end + PCM codec loop subsystem
- stereo PCM analysis front end (StereoPcmAnalysis)
- silence-frame encode/decode through the self-contained loop
- §5.3.4.1 encoder band-boost decision (encoder_decisions), wired through the auto encoders
- end-to-end PCM codec-loop integration tests (tests/pcm_codec_loop.rs)
- PCM-consuming frame encoder (CeltEncodeState + encode_celt_frame_pcm[_auto])
- long-MDCT analysis spine (LongMdctAnalysis + extract_coded_spectrum)
- streaming windowed forward-MDCT analysis (MdctAnalysis, mirror of MdctSynthesis)
- §4.3.7.2 encoder-side pre-emphasis (Preemphasis, FIR inverse of Deemphasis)
- README — document the r382 end-to-end mono frame encode subsystem
- caller-input-free encode (encode_celt_frame_auto) — self-contained codec loop
- full mono CELT frame encoder (encode_celt_frame) + end-to-end round-trip
- Table-56 frame-prefix encode driver + §5.1 fixed-size frame assembly
- §4.3.3 band-boost (dynalloc) encode (encode_band_boosts)
- §4.3.2.2 fine-energy quantization from an f32 residual
- energy encode->decode pipeline integration test
- §4.3.6 band energy analysis (encode front-end)
- coarse-energy encode in the Table-56 frame chain (integration test)
- §4.3.2.1 coarse-energy encode (encode_coarse_energy)
- §4.3.2.1 Laplace-symbol encode (ec_laplace_encode)
- assembled control-symbol encode chain integration test
- §4.3.3 band-allocation field encode — inverse of decode_band_allocation
- §4.3.4.3 spread encode — inverse of decode_spread
- §4.3.4.5 TF-parameter encode — inverse of decode_tf_parameters
- §4.3 frame-prefix encode — inverse of decode_prefix
- §4.3.4.2 PVQ shape encode into the range coder
- §4.3.2.2 fine-energy encode — inverse of decode_fine_energy
- §5.1 range encoder — exact inverse of the §4.1 range decoder
- extend §4.3.7.1 post-filter transition to the stereo path
- wire §4.3.7.1 post-filter transition into decode_celt_frame
- §4.3.7.1 post-filter cross-frame gain-transition crossfade
- caller-input-free mono decode — derive_band_pulses + decode_celt_frame_auto
- paraphrase two residual reference-code mentions in doc comments
- fix laplace_constants test for standalone CI (no docs/ include_str!)
- stereo frame-decode integration test (tests/stereo_decode.rs)
- stereo frame-decode driver (bitstream prefix + coarse energy -> interleaved PCM)
- re-anchor §4.3.2.1 Laplace/coarse-energy provenance to clean-room narrative
- PVQ encode→decode round-trip integration test
- PVQ encoder codeword search (§5.3.8.1) + encode_unit_shape
- PVQ codeword index encode — inverse of §4.3.4.2 decode loop
- pin documented allocation→pulses→synthesis seam (r348)
- README — document the stereo synthesis path + sharpen the gap list
- stereo synthesis-chain integration test (energy → denorm → PCM)
- stereo long-MDCT synthesis spine (§4.3.6→§4.3.7 per channel)
- neutralise enumerated-denial prose in e_prob_model provenance doc-comment
- end-to-end frame decode → PCM orchestrator (RFC 6716 §4.3 Table 56 → §4.3.7)
- §4.3.6→§4.3.7 long-MDCT synthesis spine (place_residual_spectrum + LongMdctSynthesis)
- §4.3.3 combined-candidate quality-column search (find_combined_alloc)
- §4.3.3 per-band shape-allocation assembly at a quality column (alloc_combine)
- §4.3.4 multi-band residual decode loop (residual)
- §4.3.4.1 bit-exact pulse-cost cache (cache_index50/cache_bits50)
- refresh to current status, drop per-round changelog cruft
- release v0.1.9 ([#12](https://github.com/OxideAV/oxideav-celt/pull/12))
- round-29 §4.3 MDCT band-layout module (RFC 6716 Table 55)
- §4.3 frame-prefix decode driver (Table 56 integration spine)
- celt r297: bump README status header to round-27
- celt r297: §4.3.3 per-band interpolated allocation vector (window_static_alloc_per_band_1_8th)
- §4.3.2 final per-band log-energy assembly + Q8 bridge
- release v0.1.8 ([#11](https://github.com/OxideAV/oxideav-celt/pull/11))
- round-25 §4.3.2.1 ec_laplace_decode + coarse-energy decode (RFC 6716 Appendix A)
- round-24 §4.3.7 inverse MDCT + low-overlap window (RFC 6716)
- round-23 §4.3.4 → §4.3.6 single-band shape-decode orchestrator (RFC 6716)
- round-22 §4.3.6 band denormalization (RFC 6716)
- round-21 §4.3.2.1 e_prob_model Laplace-parameter table (RFC 6716)
- scrub pre-existing enumerated denial in hadamard.rs + CHANGELOG
- round-20 §4.3.4.4 PVQ band-split gating + recursion geometry (RFC 6716)
- drop release-plz.toml — use release-plz defaults across the workspace
- round-19 §4.3.4.3 spreading rotation chain (RFC 6716)
- round-18 §4.3.4.1 bits-to-pulses search + balance accumulator (RFC 6716)
- round-17 §4.3.4.2 PVQ codebook + per-band shape decoder (RFC 6716)
- round-16 §4.3.3 static-allocation search (RFC 6716)
- round-15 §4.3.3 Table 57 static-allocation table (RFC 6716)
- round-14 §4.3.3 §2.6 minimums + trim_offsets + Table 55 (RFC 6716)
- round-13 §4.3.3 initial-reservations budget walk (RFC 6716)
- round-12 §4.3.3 cache_caps50 + band-boost decode (RFC 6716)
- round-11 §4.3.4.5 Hadamard transform primitives (RFC 6716)
- release v0.1.7 ([#10](https://github.com/OxideAV/oxideav-celt/pull/10))
- round-10 §4.3.3 stereo reservation: LOG2_FRAC_TABLE + intensity_rsv + reserve_stereo (RFC 6716)
- round-9 §4.3.7.1 post-filter + §4.3.7.2 de-emphasis (RFC 6716)
- release v0.1.6 ([#9](https://github.com/OxideAV/oxideav-celt/pull/9))
- round-8 §4.3.4.3 spreading parameter + Table 56 / Table 59 (RFC 6716)
- round-7 §4.3.2.2 fine-energy refinement + finalize step (RFC 6716)
- scrub external-name disclaimer (clean-room hygiene)
- round-6 §4.3.4.5 time-frequency change: per-band tf_change + gated tf_select + Tables 60–63 (RFC 6716)
- round-5 §4.3.3 bit-allocation fields: alloc.trim / skip / intensity / dual (RFC 6716)
- round-4 coarse-energy scaffold: 21-band layout + intra prediction filter + DOCS GAP (RFC 6716 §4.3.2.1)
- round-3 frame header: silence/post-filter/transient/intra prefix + deferred anti-collapse (RFC 6716 §4.3, §4.3.5, §4.3.7.1)
- round-2 entropy primitives: ec_decode_bin / ec_dec_icdf / ec_tell_frac (RFC 6716 §4.1.3.1, §4.1.3.3, §4.1.6.2)
- round-1 bootstrap: bit-exact CELT/SILK range decoder (RFC 6716 §4.1)
- orphan rebuild: clean-room scaffold post 2026-05-20 audit

## [0.2.0](https://github.com/OxideAV/oxideav-celt/compare/v0.1.16...v0.2.0) - 2026-12-13

### Other

- Repair rustdoc links and mark literal notation as code

## [0.1.16](https://github.com/OxideAV/oxideav-celt/compare/v0.1.15...v0.1.16) - 2026-11-21

### Other

- clippy 1.100: rewrite index loops flagged by needless_range_loop
- clippy 1.100: walk the per-channel energy rows instead of indexing them
- parse only this decoder's own option keys
- API hygiene: non_exhaustive Error, option records and CeltCustomMode

### Fixed

- decoder: option keys this decoder does not define (a container's track records such as the MP4 edit-list entries, or the producing encoder's options) no longer fail the decoder factory; only its own keys are parsed, and a malformed value of one of them is still an error. Such streams could not be opened through the registry at all.

### Added

- `CeltCodecOptions::new` / `CeltEncoderOptions::new` plus a `with_<field>` builder for every option field.

### Changed

- `#[non_exhaustive]` on `Error` and on the `CeltCodecOptions`, `CeltEncoderOptions` and `CeltCustomMode` records. Build the options with `Default` / `new()` and the `with_*` builders; a mode comes from `CeltCustomMode::new` / `CeltCustomMode::standard`.
- `#[doc(hidden)]` on the internal `custom_mode::log2_frac` helper.

## [0.1.15](https://github.com/OxideAV/oxideav-celt/compare/v0.1.14...v0.1.15) - 2026-10-23

### Other

- edition 2024, MSRV 1.95

### Changed

- edition 2024, MSRV 1.95.

## [0.1.14](https://github.com/OxideAV/oxideav-celt/compare/v0.1.13...v0.1.14) - 2026-09-12

### Other

- release v0.1.13 ([#16](https://github.com/OxideAV/oxideav-celt/pull/16))
- §A.1 transient analysis; prefilter period x gain grid; half-strength boost candidate
- search_effort encoder option (measured-cost election effort 0..=2)
- r458 status — prefilter election, measured-cost election, equal-rate matrix, corrupt-frame semantics; the §4.3.4.4 split / joint-stereo / §4.3.3 boundaries now point at the reference-exact layer
- encode_roundtrip drives the measured-cost election effort (0..=2) from the input
- corrupt-frame semantics match the listing — Error::CorruptFrame, no NotImplemented on the exact decode path
- measured-cost election of boosts / trim / dual-stereo / intensity on a coder snapshot
- §A.1 pitch estimator elected against the in-crate search by residual energy; equal-rate oracle matrix
- release v0.1.12 ([#15](https://github.com/OxideAV/oxideav-celt/pull/15))
- rewrite the status prose — current-state README + crate docs, Fuzzing section
- cache the standard-mode IMDCT cosine basis — bit-identical, ~5.8x throughput
- criterion decode-throughput baseline (depth-mode tail)
- RFC 8251 sec 8 cap on band energy — hostile streams stay NaN-free (fuzz finding)
- stand up the cargo-fuzz harness — five coverage-guided targets + daily workflow
- r451 status — reduced-rate I/O, CELT-mode bandwidths, loss concealment
- end-band configurations: the RFC 6716 CELT-mode bandwidths on both sides
- empty packets conceal through decode_lost
- packet-loss concealment — the reference celt_decode_lost walk
- clippy 1.98: needless_late_init + manual_slice_fill sweep
- reduced-rate oracle A/B — decode lockstep 108 dB, encode parity within 0.1 dB
- resample option — standard-mode reduced-rate PCM I/O through both factories
- RFC 6716 reduced input rates (24/16/12/8 kHz into the standard mode)
- RFC 6716 downsampled output rates (24/16/12/8 kHz from the standard mode)
- re-measured self round-trip SNR range after the pitch fix
- README/CHANGELOG — pitch fix + cvbr byte-parity in the r442 record
- pitch search — demote high-order multiples; amplitude-aware comb gain
- README + CHANGELOG — r442 custom modes: the last 'lacks' closes
- non-48 kHz sample rates through the codec factories
- custom-mode black-box oracle A/B — symbol-exact interop at 8-96 kHz
- custom-mode encode + decode — non-48 kHz operating points end to end
- thread the mode through the exact allocation + band walk; MAX_BANDS state
- custom-mode construction — full mode geometry from (rate, frame size)
- release v0.1.11 ([#14](https://github.com/OxideAV/oxideav-celt/pull/14))
- README + CHANGELOG — r434 VBR oracle validation, hybrid layer, high-rate
- multi-rate VBR oracle A/B — 32/96/128 kb/s, both modes
- registry vbr_constrained + start_band options
- high-rate coverage — 192/384 kb/s sweep, oracle A/B beats reference
- Hybrid-mode CELT layer — start=17 encode + decode, oracle-exact
- $A.1-exact silence detection + VBR oracle A/B regression
- decode the staged VBR/CVBR oracle sets in the raw-frame regression
- r419 README/CHANGELOG — encoder beats the listing at every measured rate
- $A.1 VBR controller — encode_frame_vbr + registry 'vbr' option
- $A.1 stereo_analysis dual/MS verdict + consec-transient anti-collapse
- signal the §5.3.1 pitch prefilter — the reference encoder's tonal RD lever
- clippy fixes for the coarse-RD commit (iterator loops, dead tell)
- two-pass badness-driven coarse-energy RD ($A.1 quant_coarse_energy)
- listing-exact alloc-trim analysis + stereo-averaged dynalloc contrast
- lambda-priced Viterbi TF analysis on long and transient frames
- request §4.3.5 anti-collapse on transient frames
- raw-frame fixture regression — reference-exact decode gated on the staged listing-encoded sets
- r417 README/lib.rs/decision-docs — encoder arc + registry status
- per-band §4.3.4.5 TF encode machinery + transient TF decision + budget-gate sweep
- §5.3.5 stereo decisions — Table-66 intensity threshold + L1 mid/side-vs-dual verdict
- oxideav-core registry wiring — Decoder + Encoder registration with dual-API factories
- reference-compatible encoder arc — exact Table-56 encode walk + §A.1-listing cross-decode validation
- mark internal §4.3 chain + ref-decode plumbing #[doc(hidden)]
- r414 README/CHANGELOG/status — reference-exact decode milestone
- deduplicate the black-box stream plumbing into tests/common
- black-box reference-decode sweep — 133-137 dB float SNR at every frame size, mono and stereo
- reference-exact end-to-end frame decoder — real reference streams decode at the comparison floor
- reference-exact §4.3.4 band-quantization loop (splits, itheta, folding, collapse masks)
- reference-exact §4.3.3 allocation walk from the normative Appendix A listing
- r408 README/status — reallocation walk + interop energy convention
- wire-interop absolute energy convention + black-box reference harness
- wire the §4.3.3 reallocation walk into every frame driver
- §4.3.3 reallocation walk per the staged behavioral spec
- §4.3.3 static allocation takes base-width N — fix the 2^LM inflation
- decode_stereo_frame doc — coarse-only prediction on the input-boundary variant
- §4.3.2.1 fine-energy feedback into the inter-frame prediction + RFC 8251 §8 energy cap
- r406 docs — README/CHANGELOG/lib.rs for the transient + anti-collapse + finalize round
- §4.3.2.2 final fine-energy backfill wired through the codec loops
- transient frame encode — the PCM codec loop closes over short-block frames
- transient frame decode + §4.3.5 anti-collapse wired through every decode driver
- §4.3.5 anti-collapse injection primitive
- §4.3.4.5 inverse TF transform for the encode direction
- transient frame spines — synthesize_frame / analyze_frame over one shared overlap state
- §4.3.1/§4.3.7 transient short-block WOLA primitives
- README — r393 §5.3.1 pitch pre-filter section + stale post-filter-rejection claims updated
- §5.3.1 pitch pre-filter wired into the mono PCM loop + §4.3.7.1 history fixes
- §5.3.1 pitch pre-filter inverse + pitch search
- r393 docs — README/CHANGELOG for the corrected-cache allocation round + tightened fidelity assertions
- in-crate fine/shape split — derived fine-energy bits in the auto codec loops
- §4.3.3 hard-minimum skip floor in the pulse derivation
- bit-exact cache pricing in the pulse derivation + rigorous budget fit
- corrected LM-major pulse-cache mapping (docs #184) + combinatoric validation
- add CI / crates.io / docs.rs / MIT-license badges
- stereo-loop depth coverage — narrow band window + mixed sound/silence stream
- README + crate docs — document the r389 stereo codec loop subsystem
- §5.3.5 stereo decisions — mid/side-vs-dual L1 rule + Table 66 intensity thresholds
- §5.3.4.2 allocation-trim decision, wired through the auto encoders
- stereo PCM codec loop (StereoCeltEncodeState + encode_stereo_celt_frame_pcm[_auto])
- dual-stereo frame codec + §4.3.4.1 balance-conservation fix
- dual-stereo residual walk + shared per-band pulse derivation
- release v0.1.10 ([#13](https://github.com/OxideAV/oxideav-celt/pull/13))
- §5.3.3 intra/inter coarse-mode decision (choose_intra_mode)
- README — document the r385 PCM analysis front end + PCM codec loop subsystem
- stereo PCM analysis front end (StereoPcmAnalysis)
- silence-frame encode/decode through the self-contained loop
- §5.3.4.1 encoder band-boost decision (encoder_decisions), wired through the auto encoders
- end-to-end PCM codec-loop integration tests (tests/pcm_codec_loop.rs)
- PCM-consuming frame encoder (CeltEncodeState + encode_celt_frame_pcm[_auto])
- long-MDCT analysis spine (LongMdctAnalysis + extract_coded_spectrum)
- streaming windowed forward-MDCT analysis (MdctAnalysis, mirror of MdctSynthesis)
- §4.3.7.2 encoder-side pre-emphasis (Preemphasis, FIR inverse of Deemphasis)
- README — document the r382 end-to-end mono frame encode subsystem
- caller-input-free encode (encode_celt_frame_auto) — self-contained codec loop
- full mono CELT frame encoder (encode_celt_frame) + end-to-end round-trip
- Table-56 frame-prefix encode driver + §5.1 fixed-size frame assembly
- §4.3.3 band-boost (dynalloc) encode (encode_band_boosts)
- §4.3.2.2 fine-energy quantization from an f32 residual
- energy encode->decode pipeline integration test
- §4.3.6 band energy analysis (encode front-end)
- coarse-energy encode in the Table-56 frame chain (integration test)
- §4.3.2.1 coarse-energy encode (encode_coarse_energy)
- §4.3.2.1 Laplace-symbol encode (ec_laplace_encode)
- assembled control-symbol encode chain integration test
- §4.3.3 band-allocation field encode — inverse of decode_band_allocation
- §4.3.4.3 spread encode — inverse of decode_spread
- §4.3.4.5 TF-parameter encode — inverse of decode_tf_parameters
- §4.3 frame-prefix encode — inverse of decode_prefix
- §4.3.4.2 PVQ shape encode into the range coder
- §4.3.2.2 fine-energy encode — inverse of decode_fine_energy
- §5.1 range encoder — exact inverse of the §4.1 range decoder
- extend §4.3.7.1 post-filter transition to the stereo path
- wire §4.3.7.1 post-filter transition into decode_celt_frame
- §4.3.7.1 post-filter cross-frame gain-transition crossfade
- caller-input-free mono decode — derive_band_pulses + decode_celt_frame_auto
- paraphrase two residual reference-code mentions in doc comments
- fix laplace_constants test for standalone CI (no docs/ include_str!)
- stereo frame-decode integration test (tests/stereo_decode.rs)
- stereo frame-decode driver (bitstream prefix + coarse energy -> interleaved PCM)
- re-anchor §4.3.2.1 Laplace/coarse-energy provenance to clean-room narrative
- PVQ encode→decode round-trip integration test
- PVQ encoder codeword search (§5.3.8.1) + encode_unit_shape
- PVQ codeword index encode — inverse of §4.3.4.2 decode loop
- pin documented allocation→pulses→synthesis seam (r348)
- README — document the stereo synthesis path + sharpen the gap list
- stereo synthesis-chain integration test (energy → denorm → PCM)
- stereo long-MDCT synthesis spine (§4.3.6→§4.3.7 per channel)
- neutralise enumerated-denial prose in e_prob_model provenance doc-comment
- end-to-end frame decode → PCM orchestrator (RFC 6716 §4.3 Table 56 → §4.3.7)
- §4.3.6→§4.3.7 long-MDCT synthesis spine (place_residual_spectrum + LongMdctSynthesis)
- §4.3.3 combined-candidate quality-column search (find_combined_alloc)
- §4.3.3 per-band shape-allocation assembly at a quality column (alloc_combine)
- §4.3.4 multi-band residual decode loop (residual)
- §4.3.4.1 bit-exact pulse-cost cache (cache_index50/cache_bits50)
- refresh to current status, drop per-round changelog cruft
- release v0.1.9 ([#12](https://github.com/OxideAV/oxideav-celt/pull/12))
- round-29 §4.3 MDCT band-layout module (RFC 6716 Table 55)
- §4.3 frame-prefix decode driver (Table 56 integration spine)
- celt r297: bump README status header to round-27
- celt r297: §4.3.3 per-band interpolated allocation vector (window_static_alloc_per_band_1_8th)
- §4.3.2 final per-band log-energy assembly + Q8 bridge
- release v0.1.8 ([#11](https://github.com/OxideAV/oxideav-celt/pull/11))
- round-25 §4.3.2.1 ec_laplace_decode + coarse-energy decode (RFC 6716 Appendix A)
- round-24 §4.3.7 inverse MDCT + low-overlap window (RFC 6716)
- round-23 §4.3.4 → §4.3.6 single-band shape-decode orchestrator (RFC 6716)
- round-22 §4.3.6 band denormalization (RFC 6716)
- round-21 §4.3.2.1 e_prob_model Laplace-parameter table (RFC 6716)
- scrub pre-existing enumerated denial in hadamard.rs + CHANGELOG
- round-20 §4.3.4.4 PVQ band-split gating + recursion geometry (RFC 6716)
- drop release-plz.toml — use release-plz defaults across the workspace
- round-19 §4.3.4.3 spreading rotation chain (RFC 6716)
- round-18 §4.3.4.1 bits-to-pulses search + balance accumulator (RFC 6716)
- round-17 §4.3.4.2 PVQ codebook + per-band shape decoder (RFC 6716)
- round-16 §4.3.3 static-allocation search (RFC 6716)
- round-15 §4.3.3 Table 57 static-allocation table (RFC 6716)
- round-14 §4.3.3 §2.6 minimums + trim_offsets + Table 55 (RFC 6716)
- round-13 §4.3.3 initial-reservations budget walk (RFC 6716)
- round-12 §4.3.3 cache_caps50 + band-boost decode (RFC 6716)
- round-11 §4.3.4.5 Hadamard transform primitives (RFC 6716)
- release v0.1.7 ([#10](https://github.com/OxideAV/oxideav-celt/pull/10))
- round-10 §4.3.3 stereo reservation: LOG2_FRAC_TABLE + intensity_rsv + reserve_stereo (RFC 6716)
- round-9 §4.3.7.1 post-filter + §4.3.7.2 de-emphasis (RFC 6716)
- release v0.1.6 ([#9](https://github.com/OxideAV/oxideav-celt/pull/9))
- round-8 §4.3.4.3 spreading parameter + Table 56 / Table 59 (RFC 6716)
- round-7 §4.3.2.2 fine-energy refinement + finalize step (RFC 6716)
- scrub external-name disclaimer (clean-room hygiene)
- round-6 §4.3.4.5 time-frequency change: per-band tf_change + gated tf_select + Tables 60–63 (RFC 6716)
- round-5 §4.3.3 bit-allocation fields: alloc.trim / skip / intensity / dual (RFC 6716)
- round-4 coarse-energy scaffold: 21-band layout + intra prediction filter + DOCS GAP (RFC 6716 §4.3.2.1)
- round-3 frame header: silence/post-filter/transient/intra prefix + deferred anti-collapse (RFC 6716 §4.3, §4.3.5, §4.3.7.1)
- round-2 entropy primitives: ec_decode_bin / ec_dec_icdf / ec_tell_frac (RFC 6716 §4.1.3.1, §4.1.3.3, §4.1.6.2)
- round-1 bootstrap: bit-exact CELT/SILK range decoder (RFC 6716 §4.1)
- orphan rebuild: clean-room scaffold post 2026-05-20 audit

## [0.1.13](https://github.com/OxideAV/oxideav-celt/compare/v0.1.12...v0.1.13) - 2026-09-11

### Other

- §A.1 transient analysis; prefilter period x gain grid; half-strength boost candidate
- search_effort encoder option (measured-cost election effort 0..=2)
- r458 status — prefilter election, measured-cost election, equal-rate matrix, corrupt-frame semantics; the §4.3.4.4 split / joint-stereo / §4.3.3 boundaries now point at the reference-exact layer
- encode_roundtrip drives the measured-cost election effort (0..=2) from the input
- corrupt-frame semantics match the listing — Error::CorruptFrame, no NotImplemented on the exact decode path
- measured-cost election of boosts / trim / dual-stereo / intensity on a coder snapshot
- §A.1 pitch estimator elected against the in-crate search by residual energy; equal-rate oracle matrix

### Added

* **Round-458 — §A.1 transient analysis; prefilter period x gain
  grid; half-strength boost candidate**: the in-crate energy-ratio
  transient detector is replaced by the listing's
  `transient_analysis` (high-pass, per-half-overlap-block peaks,
  the consecutive-quiet-block tests) — on the custom-mode A/B the
  in-crate detector never flagged the burst/silence edges the
  listing flags; the prefilter election now scores every period
  candidate (both estimators' plus the previous frame's) against
  both estimators' gated gains and their grid neighbours; and the
  measured-cost election gains a half-strength boost vector.
  Custom-mode oracle A/B: decoded quality ahead of or equal to the
  listing at **18 of 18** points (was 10 of 18 at r442, 14 of 18
  after the r458 election alone; the three mono long-frame points
  that trailed by 0.7-1.3 dB now lead by +0.4 to +2.1). Equal-rate
  matrix: no point more than 0.4 dB behind the listing, mean lead
  +1.0 / +1.3 / +1.5 / +1.6 dB at 2.5 / 5 / 10 / 20 ms.

### Added

* **Round-458 — registry `search_effort` encoder option** (0..=2,
  default 2): the measured-cost election effort through
  `make_encoder` / the registry (`CeltEncoderOptions::search_effort`),
  validated at construction; registry test pins that every level
  encodes and decodes and that effort 0 and 2 actually diverge.

### Changed

* **Round-458 — decoder corrupt-frame semantics match the listing;
  `Error::CorruptFrame`**: the reference-exact decode walk no longer
  bails out mid-frame with `Error::NotImplemented` when the range
  decoder latches its sticky error — `pvq::decode_pulses` keeps
  decoding with the clamped `V(N, K) - 1` index exactly as the
  listing's `ec_dec_uint` does, the frame's energies / overlap /
  post-filter state advance as in the reference, and the over-read
  is reported at the end of the frame (RFC 6716 §4.1.5, the
  listing's `ec_tell > 8 * len` check) as the new
  `Error::CorruptFrame`, so the next frame or `decode_lost`
  continues from a consistent state. `Error::NotImplemented` is now
  reachable only from the earlier in-crate-wire building blocks
  (`frame_synthesis` / `residual` / `frame_encode` / `pcm_encode`),
  never from `CeltRefDecoder` / `CeltRefEncoder`; a saturating
  `V(N, K)` on the decode path (only a corrupt allocation can
  produce one) is `CorruptFrame`, and geometry failures inside the
  band walk are `InvalidParameter`. The `Error` docs are rewritten
  to the current state (they still described the pre-r414 crate).

### Added

* **Round-458 — measured-cost election of the post-spread decisions**
  (`CeltRefEncoder::set_search_effort`, default 2): the §5.3.4.1
  boost vector, the alloc-trim analysis (±1), and on stereo the
  §5.3.5 dual-stereo verdict (flipped) and the Table-66 intensity
  band (±2) are no longer coded as analysed — each candidate is
  carried through boosts / trim / VBR / the exact allocation / fine
  energy / the band walk on a snapshot of the coder state, and the
  candidate whose resynthesis is closest to the analysed spectrum
  (MDCT-domain squared error, rate-normalized by the Gaussian
  `2^(2R/N)` slope so a VBR candidate that spends more bytes must
  earn them) is the one written. Encoder freedom on the unchanged
  wire; effort 0 reproduces the single-walk encode. Measured on the
  equal-rate oracle matrix (mono/stereo x LM 0-3 x 6-128 kb/s x
  three materials): the 5 ms low-rate deficit the dynalloc-at-every-
  rate rule left (5 ms mono tonal 24 kb/s 14.5 vs the listing's
  20.4 dB; 5 ms stereo 24-32 kb/s -1.7..-2.6 dB) closes to within
  0.6 dB, every other point is at or ahead of the listing, and the
  mean lead over the listing rises from +0.9/+1.0/+1.2 dB (LM 2/3/1,
  boost election only) to +1.7/+1.5/+1.5 dB with the trim/stereo
  candidates.

### Added

* **Round-458 — §5.3.1 prefilter: the §A.1 pitch estimator, elected
  against the in-crate search by measured residual**: the listing's
  encoder-side pitch pipeline lands (`plc::remove_doubling`
  transcribed from the in-RFC listing next to the r451
  `pitch_downsample` / `pitch_search`; channel-summed 2:1
  downsampled LPC-whitened comb source, coarse cross-correlation
  search, the sub-harmonic check with the previous frame's
  continuity credit) and runs alongside this crate's documented
  full-rate normalized-autocorrelation search. Both candidates pass
  the §A.1 threshold / continuity snap / 3-bit grid
  (`gate_prefilter_gain`), and the one whose quantized comb leaves
  the least residual energy in the frame is coded. Measured on the
  new equal-rate oracle matrix: the listing's estimator alone
  closes a 0.6–0.8 dB deficit on partially correlated stereo (the
  in-crate search jittered the period 435/436/437 and under-shot
  the gain by one grid step, costing a crossfade every frame) but
  gives up 2.6 dB on sparse tonal mono; the election keeps both
  (20 ms stereo pair 16.06 -> 16.88 dB at 64 kb/s vs the listing's
  16.89; 20 ms tonal mono stays +2.6 dB ahead). Prefilter
  period/gain/tapset symbols now match the listing frame-for-frame
  on the stereo pair.
* **Round-458 — equal-rate quality matrix vs the listing encoder**
  (`tests/rate_matrix_oracle.rs`, runtime-gated on
  `OXIDEAV_CELT_LISTING_ORACLE`): mono/stereo x 2.5/5/10/20 ms x
  6–128 kb/s CBR on three materials (steady tones, a harmonic
  "music-like" signal with vibrato, noise floor and hits, and a
  partially correlated panning stereo pair), both encoders' streams
  decoded through the listing decoder; `CELT_MATRIX_FULL=1` /
  `CELT_MATRIX_LM=n` / `CELT_MATRIX_MATERIAL=name` scope the sweep.
  The gate fails when this encoder trails the listing by more than
  0.5 dB at any point.

## [0.1.12](https://github.com/OxideAV/oxideav-celt/compare/v0.1.11...v0.1.12) - 2026-08-31

### Other

- rewrite the status prose — current-state README + crate docs, Fuzzing section
- cache the standard-mode IMDCT cosine basis — bit-identical, ~5.8x throughput
- criterion decode-throughput baseline (depth-mode tail)
- RFC 8251 sec 8 cap on band energy — hostile streams stay NaN-free (fuzz finding)
- stand up the cargo-fuzz harness — five coverage-guided targets + daily workflow
- r451 status — reduced-rate I/O, CELT-mode bandwidths, loss concealment
- end-band configurations: the RFC 6716 CELT-mode bandwidths on both sides
- empty packets conceal through decode_lost
- packet-loss concealment — the reference celt_decode_lost walk
- clippy 1.98: needless_late_init + manual_slice_fill sweep
- reduced-rate oracle A/B — decode lockstep 108 dB, encode parity within 0.1 dB
- resample option — standard-mode reduced-rate PCM I/O through both factories
- RFC 6716 reduced input rates (24/16/12/8 kHz into the standard mode)
- RFC 6716 downsampled output rates (24/16/12/8 kHz from the standard mode)
- re-measured self round-trip SNR range after the pitch fix
- README/CHANGELOG — pitch fix + cvbr byte-parity in the r442 record
- pitch search — demote high-order multiples; amplitude-aware comb gain
- README + CHANGELOG — r442 custom modes: the last 'lacks' closes
- non-48 kHz sample rates through the codec factories
- custom-mode black-box oracle A/B — symbol-exact interop at 8-96 kHz
- custom-mode encode + decode — non-48 kHz operating points end to end
- thread the mode through the exact allocation + band walk; MAX_BANDS state
- custom-mode construction — full mode geometry from (rate, frame size)

### Fixed

* **Round-454 — RFC 8251 sec 8 "Cap on Band Energy" on the float
  decode path (fuzz finding)**: `ref_decode` applied no cap on the
  log-domain band energy, so a hostile coarse-energy walk overflowed
  the linear conversion to inf and the synthesis emitted NaN (0 x
  inf), poisoning the decoder state for every later frame (the Q8
  path in `denormalization` already carried the cap). All three
  exp2 sites — frame decode and both concealment arms — now clamp
  the log-domain value at 32.0 base-2 steps; the minimized fuzz
  artifact is pinned in `tests/hostile_streams.rs`.

* **Round-442 — §5.3.1 pitch search**: the sub-period demotion now
  walks every legal divisor (2..=16, was 2..=4) so a raw correlation
  argmax many octaves up demotes to the fundamental, and the reported
  correlation scales by the least-squares comb-coefficient bound
  `min(1, sqrt(E_frame / E_lagged))` so a frame much quieter than its
  tapped history collapses the comb gain (a tone-to-silence edge kept
  a strong comb whose decoder fade-out replayed the louder past —
  measured as −7.4 dB aggregate vs the oracle at the (32 kHz, 160)
  max_lm=1 point, now exact parity at 34.6/34.6 dB). In-crate encoder
  freedom; the 48 kHz oracle battery re-measures green.

### Added

* **Round-454 — decode hot spot: cached IMDCT cosine basis
  (bit-identical, ~5.8x)**: the direct-form inverse MDCT re-derived
  its `f64` cosine factors on every frame — the trig evaluation
  dominated the whole decoder. `mdct::imdct_cached_f32` now shares a
  lazily-built process-wide basis for the standard-mode sizes
  (bounded allowlist; ~14.7 MB at LM 3, built once — custom-mode
  geometries keep the direct loop), preserving the exact factors and
  accumulation order, so the output is bit-identical
  (`tests/imdct_basis.rs` pins it bitwise). Measured
  (`benches/decode.rs`): 20 ms mono 168 K -> 971 K samples/s
  (~3.5x -> ~20x realtime), stereo 86 K -> 499 K/s, 2.5 ms mono
  1.34 M -> 8.08 M/s, decode/conceal walk 331 K -> 1.89 M/s.

* **Round-454 — decode benchmark baseline** (`benches/decode.rs`,
  criterion): decode throughput on the crate's own CBR streams
  (20 ms mono/stereo, 2.5 ms mono) plus an alternating
  decode/conceal walk — the A/B baseline for future decoder speed
  work.

* **Round-454 — cargo-fuzz harness** (`fuzz/`, daily `Fuzz`
  workflow): five coverage-guided targets — raw-frame decode across
  the band windows (fullband / NB / WB / SWB / Hybrid), packet-loss
  concealment sequences, a contract-valid encode -> decode round
  trip (CBR/VBR/constrained-VBR x band window x reduced-rate I/O),
  Appendix-A custom-mode construction over arbitrary geometry, and
  a full-rate <-> reduced-rate decode differential (verdict
  lockstep + factor-exact lengths).

* **Round-451 — end-band configurations (the §3.1 CELT-mode
  bandwidths)**: both drivers now take an end band
  (`new_with_bands` / the general `new_with_config`; registry
  option `end_band`) — coded bands `start..end` with `end` = 13
  (NB), 17 (WB), 19 (SWB), 21 (FB), the spectrum above the end
  band zero and its energy state pinned to the reference reset
  values; composes with `start_band` and `resample`.
  **Oracle-gated** (NB/WB mono + SWB stereo, 20 ms CBR): our
  decode of listing streams at 107.3-108.6 dB float SNR, our
  streams symbol-clean through the listing decoder (cross-decode
  lockstep 133.5-133.9 dB), decoded quality +0.1 to +0.6 dB ahead
  of the listing encoder at every point. In-repo arm
  (`tests/end_band.rs`): round trips at all bandwidths x
  mono/stereo, the NB spectral bound, state pinning, start+end
  composition, validation.
* **Round-451 — registry loss packets**: an empty `Packet` through
  the registry decoder is a loss marker — the decoder conceals it
  through `decode_lost` and emits a full frame, resuming live
  decode on the next real packet.
* **Round-451 — packet-loss concealment (`decode_lost`)**: the
  reference concealment walk lands — pitch-locked LPC
  extrapolation for the first five losses of a run (2:1
  pitch-analysis downsampling with the damped 4th-order whitener,
  the coarse/fine/interpolated 67-480 Hz pitch search, a 24th-order
  Levinson fit on the windowed history, per-cycle decay matching,
  the 0.8 fade on repeat losses, the energy explosion guard, and
  the TDAC blend + carry pre-filter that folds the concealment into
  the next frame), then comfort noise for longer runs and
  Hybrid-layer streams (decayed band energies toward the long-term
  `backgroundLogE` floor, seeded band-shape noise). The decoder
  state now mirrors the reference layout (a per-channel
  2048-sample synthesized history + overlap carry), and live decode
  maintains the background floor and resets the loss counter.
  In-repo arm (`tests/plc.rs`): tone-continuing single-loss
  concealment at 3 geometries, decaying 12-loss runs, the Hybrid
  noise arm, downsampled-rate concealment, determinism.
  **Oracle-gated**: a lossy-stream A/B (singles, a double, and a
  7-frame run) holds 82.3 / 69.0 / 82.4 dB float SNR (20 ms mono,
  10 ms stereo, 20 ms mono at 16 kHz output) against the listing
  decoder over the concealed stretches included — branch and pitch
  decisions lockstep, residual at the recursive chain's float
  accumulation floor.
* **Round-451 — reduced-rate oracle A/B**
  (`tests/blackbox_downsample_oracle.rs`, runtime-gated on
  `CELT_DS_ENC`/`CELT_DS_DEC` harnesses over the reference
  listing's standard-mode API at reduced PCM rates): decode
  lockstep at **108.4–108.6 dB** float SNR at every output rate
  (24/16/12/8 kHz, 20 ms mono + 10 ms stereo — the decoder pair's
  numerical floor); Hybrid-layer (start = 17) downsampled decode
  113.9 dB at 24 kHz and **bit-exact all-zero agreement** at
  16/12/8 kHz (the coded band sits above the output Nyquist on
  both sides); encoder-side parity **within 0.1 dB of the listing
  at every input rate** (18.2/13.8/10.9/7.0 dB vs the oracle's
  18.3/13.8/10.9/7.0 dB at 24/16/12/8 kHz, 64 kb/s CBR) with
  cross-decode lockstep at 133.1–133.5 dB (symbol-exact interop).
* **Round-451 — registry `resample` option**: both factories accept
  `resample=true` to run the standard 48 kHz mode with reduced-rate
  PCM I/O — `sample_rate` (8/12/16/24/48 kHz) becomes the PCM rate
  and `frame_size` counts samples at that rate, while the wire stays
  48 kHz-mode CELT frames (wire-compatible with a plain 48 kHz
  decode of the same packets). Composes with `start_band`, `vbr`,
  and `vbr_constrained`; without the option a non-48 kHz
  `sample_rate` keeps deriving a custom mode. Registry round-trip +
  validation tests ride along.
* **Round-451 — encoder-side reduced input rates**: the standard
  48 kHz mode now encodes directly from 24/16/12/8 kHz PCM
  (`CeltRefEncoder::new_upsampled` /
  `new_with_start_upsampled`, `input_frame_size()`) — the RFC 6716
  reduced-rate input behaviour: the input is zero-stuffed onto the
  48 kHz analysis grid (the last slot of each group carries the
  sample), the MDCT spectrum below the input Nyquist is rescaled by
  `48000/rate` and zeroed above it, and the whole decision layer
  (transient, prefilter, VBR, silence) runs unchanged at 48 kHz.
  The reference float-path input guards land with it: non-finite
  samples clear to zero and the input clips at twice full scale.
  `tests/downsample.rs` adds full reduced-rate round trips
  (22.5/16.7/13.4/8.8 dB at 24/16/12/8 kHz, 64 kb/s CBR),
  cross-rate wire compatibility (a 16 kHz-input encode decodes on a
  plain 48 kHz decoder), VBR 2-byte silence collapse at reduced
  rates, and the input guards.
* **Round-451 — decoder-side downsampled output rates**: the
  standard 48 kHz mode now decodes directly to 24/16/12/8 kHz PCM
  (`CeltRefDecoder::new_downsampled`, plus
  `new_with_start_downsampled` for the Hybrid layer) — the RFC 6716
  reduced-rate output behaviour: the decode walk and synthesis run
  at 48 kHz, the denormalised spectrum is bounded to the output
  Nyquist (`bound = min(M·eBands[end], N/downsample)`) before the
  inverse MDCT, and the de-emphasis keeps every `48000/rate`-th
  sample. `output_frame_size()` reports the per-frame PCM span. The
  in-repo arm (`tests/downsample.rs`) pins the factor table, output
  sizing at every LM, bit-identical energy state against the 48 kHz
  decode, in-band equivalence with the decimated 48 kHz output
  (> 30 dB on band-limited content, the residual being genuine
  above-Nyquist energy), tone survival at every rate, Hybrid-layer
  out-of-band collapse, and decode robustness on random payloads.
* **Round-442 — custom modes (non-48 kHz operating points), the
  crate's last "lacks"**: `custom_mode::CeltCustomMode` transcribes
  the full Appendix A mode construction (Bark-scaled band-edge
  derivation at the mode's spectral resolution, allocation-matrix
  interpolation over the 400·`eband5ms` Hz grid, `logN`, the overlap
  window, rate-dependent pre/de-emphasis coefficients, and the
  pulse-cost cache + caps ladder rebuilt from this crate's own
  `V(N, K)` recursion) for any legal `(rate, frame size)` pair
  (8–96 kHz, 40–1024 even samples, 1 ms frame floor, 3.3 ms
  short-block ceiling, the construction's band-growth invariants).
  Fed `(48000, 960)`, it reproduces every staged 48 kHz table
  bit-exactly (Table 55 edges, Table 57 allocation, log-n400,
  cache_index50/cache_bits50, cache_caps50, window, pre-emphasis) —
  pinned by tests. The reference-exact chain is mode-parameterized
  end to end: `compute_allocation_exact` and `quant_all_bands` read
  band edges / allocation matrix / logN / pulse cache from the mode,
  per-band state widened to `MAX_BANDS = 25` (Bark layouts reach 23
  bands; the coarse walk's `min(band, 20)` prob-model clamp and the
  full 25-entry `eMeans` row become load-bearing), caps go i32
  (custom caps overflow i16), and the synthesis/analysis alignment
  generalizes (long basis `2·short·2^lm` at the mode overlap; short
  blocks emit their `[p_s, p_s + short + overlap)` window support at
  hop `short`; two-tap pre/de-emphasis below 40 kHz; VBR rate law on
  the mode's own sample rate). `CeltRefDecoder::new_custom` /
  `CeltRefEncoder::new_custom` expose both directions; the registry
  factories accept `sample_rate` + any legal `frame_size` (pts
  timebase, byte budgets, and output parameters at the actual rate;
  `start_band` stays a standard-mode option).

  **Measured** (runtime-gated black-box A/B against oracle harnesses
  over the reference listing's custom-mode API,
  `tests/blackbox_custom_oracle.rs`, eight configurations
  8 k/160 · 16 k/320 · 16 k/40 (the `eff_ebands < nb_ebands`
  family) · 24 k/480 · 32 k/640 · 44.1 k/720 · 48 k/1024 · 96 k/960
  × mono/stereo): our decode of oracle streams 74.0–120.6 dB float
  SNR against the oracle's own decode, oracle decode of our streams
  80.3–136.5 dB against ours — symbol-exact interop in both
  directions — decoded quality within ±2 dB of the oracle encoder
  at every point (ahead at nine of sixteen), and 44.1 kHz VBR at a
  64 kb/s target with identical 2-byte silence positions and totals
  within 0.1% (8319/8311 B). In-repo (`tests/custom_modes.rs`):
  self round-trips at nine configurations measure 15.2–50.1 dB
  delay-compensated SNR at ~128–192 kb/s equivalents, plus the
  `max_lm` ladder, determinism, VBR silence collapse, and
  arbitrary-byte decode robustness. Documented superset: geometries
  whose half-short-size is not 5-smooth (e.g. 44.1 kHz/880,
  short 110) are constructed and coded by this crate's direct-form
  transform but rejected by the oracle binary's transform planner,
  so they carry self-consistency coverage only. The standard 48 kHz
  wire is bit-unchanged (full suite + staged fixture gates).

## [0.1.11](https://github.com/OxideAV/oxideav-celt/compare/v0.1.10...v0.1.11) - 2026-07-30

### Other

- README + CHANGELOG — r434 VBR oracle validation, hybrid layer, high-rate
- multi-rate VBR oracle A/B — 32/96/128 kb/s, both modes
- registry vbr_constrained + start_band options
- high-rate coverage — 192/384 kb/s sweep, oracle A/B beats reference
- Hybrid-mode CELT layer — start=17 encode + decode, oracle-exact
- $A.1-exact silence detection + VBR oracle A/B regression
- decode the staged VBR/CVBR oracle sets in the raw-frame regression
- r419 README/CHANGELOG — encoder beats the listing at every measured rate
- $A.1 VBR controller — encode_frame_vbr + registry 'vbr' option
- $A.1 stereo_analysis dual/MS verdict + consec-transient anti-collapse
- signal the §5.3.1 pitch prefilter — the reference encoder's tonal RD lever
- clippy fixes for the coarse-RD commit (iterator loops, dead tell)
- two-pass badness-driven coarse-energy RD ($A.1 quant_coarse_energy)
- listing-exact alloc-trim analysis + stereo-averaged dynalloc contrast
- lambda-priced Viterbi TF analysis on long and transient frames
- request §4.3.5 anti-collapse on transient frames
- raw-frame fixture regression — reference-exact decode gated on the staged listing-encoded sets
- r417 README/lib.rs/decision-docs — encoder arc + registry status
- per-band §4.3.4.5 TF encode machinery + transient TF decision + budget-gate sweep
- §5.3.5 stereo decisions — Table-66 intensity threshold + L1 mid/side-vs-dual verdict
- oxideav-core registry wiring — Decoder + Encoder registration with dual-API factories
- reference-compatible encoder arc — exact Table-56 encode walk + §A.1-listing cross-decode validation
- mark internal §4.3 chain + ref-decode plumbing #[doc(hidden)]
- r414 README/CHANGELOG/status — reference-exact decode milestone
- deduplicate the black-box stream plumbing into tests/common
- black-box reference-decode sweep — 133-137 dB float SNR at every frame size, mono and stereo
- reference-exact end-to-end frame decoder — real reference streams decode at the comparison floor
- reference-exact §4.3.4 band-quantization loop (splits, itheta, folding, collapse masks)
- reference-exact §4.3.3 allocation walk from the normative Appendix A listing
- r408 README/status — reallocation walk + interop energy convention
- wire-interop absolute energy convention + black-box reference harness
- wire the §4.3.3 reallocation walk into every frame driver
- §4.3.3 reallocation walk per the staged behavioral spec
- §4.3.3 static allocation takes base-width N — fix the 2^LM inflation
- decode_stereo_frame doc — coarse-only prediction on the input-boundary variant
- §4.3.2.1 fine-energy feedback into the inter-frame prediction + RFC 8251 §8 energy cap
- r406 docs — README/CHANGELOG/lib.rs for the transient + anti-collapse + finalize round
- §4.3.2.2 final fine-energy backfill wired through the codec loops
- transient frame encode — the PCM codec loop closes over short-block frames
- transient frame decode + §4.3.5 anti-collapse wired through every decode driver
- §4.3.5 anti-collapse injection primitive
- §4.3.4.5 inverse TF transform for the encode direction
- transient frame spines — synthesize_frame / analyze_frame over one shared overlap state
- §4.3.1/§4.3.7 transient short-block WOLA primitives
- README — r393 §5.3.1 pitch pre-filter section + stale post-filter-rejection claims updated
- §5.3.1 pitch pre-filter wired into the mono PCM loop + §4.3.7.1 history fixes
- §5.3.1 pitch pre-filter inverse + pitch search
- r393 docs — README/CHANGELOG for the corrected-cache allocation round + tightened fidelity assertions
- in-crate fine/shape split — derived fine-energy bits in the auto codec loops
- §4.3.3 hard-minimum skip floor in the pulse derivation
- bit-exact cache pricing in the pulse derivation + rigorous budget fit
- corrected LM-major pulse-cache mapping (docs #184) + combinatoric validation
- add CI / crates.io / docs.rs / MIT-license badges
- stereo-loop depth coverage — narrow band window + mixed sound/silence stream
- README + crate docs — document the r389 stereo codec loop subsystem
- §5.3.5 stereo decisions — mid/side-vs-dual L1 rule + Table 66 intensity thresholds
- §5.3.4.2 allocation-trim decision, wired through the auto encoders
- stereo PCM codec loop (StereoCeltEncodeState + encode_stereo_celt_frame_pcm[_auto])
- dual-stereo frame codec + §4.3.4.1 balance-conservation fix
- dual-stereo residual walk + shared per-band pulse derivation

### Added

* **Round-434 — VBR oracle validation + §A.1-exact silence
  detection**: the staged VBR/CVBR fixture arm
  (`docs/audio/celt/fixtures/{vbr,cvbr}-lm*`, reference-listing
  encodes at a 64 kb/s target) now gates both codec directions. The
  decoder regression covers all ten raw-frame sets (99.4–109.2 dB
  float SNR, variable frame sizes and 2-byte silence frames
  included). The encoder's digital-silence rule was corrected to the
  listing's — every pre-emphasized sample of the *current* frame
  exactly zero, no overlap-tail window, no threshold — closing a
  one-frame offset the fixtures exposed; every 2-byte silence frame
  now lands at exactly the oracle's frame positions on all six sets.
  The `tests/vbr_oracle.rs` A/B pins mean rate (within 1.9% at 64 k;
  constrained totals **byte-equal** to the oracle's), per-frame size
  correlation 0.96–0.99, and SNR at the spent rate within 0.3 dB of
  the reference; a runtime-gated multi-rate arm holds the same gates
  at 32/96/128 kb/s (constrained means again byte-equal).

* **Round-434 — Hybrid-mode CELT layer (`start = 17`)**:
  `CeltRefDecoder::new_with_start` / `CeltRefEncoder::new_with_start`
  open the frame walk at an arbitrary first coded band with the
  reference `start != 0` behaviours (no post-filter fields, no pitch
  prefilter, intensity clamped into the coded window, out-of-range
  energy state pinned to its reset values each frame). Black-box A/B
  against listing-built oracle harnesses at start band 17: our decode
  of oracle hybrid streams 109.7–112.5 dB, cross-decoder on our
  streams 111.4–128.8 dB, quality parity within 0.1 dB, hybrid-VBR
  silence positions identical. Registry: new `start_band` option on
  both factories and `vbr_constrained` on the encoder.

* **Round-434 — high-rate coverage**: 192/384 kb/s CBR sweep (LM 2/3
  mono + 384 kb/s stereo) — oracle streams decode at 105.7–108.9 dB,
  and the encoder measures above the listing at every point on the
  steady tonal window (up to +5.0 dB at LM 2 192 kb/s) with
  full-file parity.

* **Round-419 — §5.3.1 pitch prefilter signalled by the reference
  encoder**: the encoder now runs the full prefilter chain per frame
  (pitch search over 1024 samples of unfiltered pre-emphasized
  history, the §A.1 gain/threshold envelope with continuity snap and
  the 3-bit §4.3.7.1 gain grid, the Table-56
  octave/period/gain/tapset field encode, and the comb prefilter —
  the §4.3.7.1 lobe over the unfiltered signal with negated gains
  and the squared-window parameter transition, the FIR inverse of
  the decoder's post-filter). This was the measured ~3 dB high-rate
  gap: a symbol-level A/B against the §A.1 listing showed
  near-identical allocations, with the listing's advantage coming
  entirely from post-filter noise shaping. Every mono LM × rate
  point of the oracle sweep now measures **above** the listing
  encoder (+1.2 to +11.0 dB), stereo +0.2 to +3.2 dB, with
  cross-decoder lockstep held at 99.4–133 dB on all eight
  LM × channel combos.

* **Round-419 — lambda-priced Viterbi TF analysis (long + transient
  frames)**: the §A.1 `tf_analysis` transcription replaces the
  transient-only L1-margin heuristic — the interleaved L1-over-L2
  sparsity metric with per-level width bias scores every reachable
  Haar time/frequency level per band, and a Viterbi pass prices
  per-band toggles against the differential tf-bit lambda (12/6/4/3
  by rate). Long frames now take time-splits; `tf_sum` feeds the
  VBR controller.

* **Round-419 — two-pass badness-driven coarse-energy RD**
  (`quant_coarse_energy_rd`): both intra and inter passes are
  encoded on scratch encoder/state clones and the lower-badness pass
  is kept (rate breaks ties, loss-rate intra bias hook), with the
  listing's decay bound (`max_decay = min(16, bytes/8)`) and
  end-of-budget `qi` clamps, plus the cross-frame delayed-intra
  loss-distortion statistic. Pinned by a decode-identity sweep.

* **Round-419 — §A.1 decision parity**: `alloc_trim_analysis` (the
  first-8-bands unit-shape correlation ladder + first-moment
  spectral tilt), `spreading_decision` (the per-band tonality-vote
  CDF with recursive averaging and hysteresis, plus the tapset arm),
  `stereo_analysis` (the L1 entropy dual-vs-mid/side verdict with
  the `thetas` degree-of-freedom charge; 2.5 ms frames always
  couple), stereo-averaged dynalloc contrast, and the
  consecutive-transient anti-collapse request rule. The listing's
  `>50-byte` dynalloc gate is deliberately not taken (measured 4–7
  dB win from contrast boosts at 40 bytes — the crate's documented
  encoder freedom); the LM 0 gate is.

* **Round-419 — VBR** (`encode_frame_vbr` + the registry `vbr`
  option): the §A.1 variable-bitrate controller — tf_sum/transient
  7/4 and 3/2 target boosts, long-frame trim, spent-bits fold-in,
  the 2-byte-margin floor, the drift integrator, 2-byte
  digital-silence frames, and the constrained-VBR reservoir with
  up-front max-rate pre-clamp. Decision gates key on the
  target-derived `effectiveBytes` in VBR mode. Measured: a 64 kb/s
  10 ms tonal stream tracks the target (rate pinned in-range past
  the adaptation ramp) and the mixed test signal (10% silence)
  lands at 55–67 kb/s across LMs with silence spans at the 2-byte
  floor.

* **Round-417 — anti-collapse requested on transient frames**: the
  encoder now writes the §4.3.5 anti-collapse bit as 1 whenever the
  reservation was made (previously always 0). The decoder noise-fills
  only short blocks whose collapse masks actually collapsed, so the
  request is free on fully-coded frames and prevents spectral holes
  on starved transients; decoder state is unaffected either way.
  Cross-decoder verification at starvation rates where the injection
  fires (20 ms mono 25 B, 10 ms stereo 35 B): this crate's decoder
  and the §A.1 listing decoder still agree at 132.7 / 123.0 dB float
  SNR — the injection's LCG seed pipeline is in exact lockstep.

* **Round-417 — staged raw-frame reference fixtures + decode
  regression**: four raw CELT frame streams encoded by the §A.1
  reference listing (bare 48 kHz frames, all four LMs, mono and
  stereo, tone/transient/silence/noise content) are staged with the
  listing decoder's float decodes under
  `docs/audio/celt/fixtures/ref-lm*` (generation commands + SHA-256
  in the staging README), and the new runtime-gated
  `celt_raw_frame_fixture_reference_exactness` test regresses this
  crate's decoder against them (>= 95 dB float SNR, <= 1e-4 max
  deviation; measures 99.4–109.2 dB) — reference-exactness coverage
  with no oracle build and no `opusenc`/`opusdec` dependency.

* **Round-417 — §4.3.4.5 per-band TF machinery + transient TF
  decision, and the byte-budget gate sweep**: `tf_encode` now codes
  arbitrary per-band TF toggles (differential bits under the exact
  decode-mirror budget gates; a gate-closed band keeps the running
  value exactly as the decoder reconstructs it), and
  `choose_tf_resolution` picks them: on **transient** frames a band
  stays at short-block resolution instead of the Table-62 default
  recombine when its short-resolution shape is markedly sparser in
  L1 (a concentrated onset codes better untangled). Non-transient
  frames keep the identity resolution — an A/B sweep measured the
  plain L1 proxy as a small net loss for the long-MDCT time-split
  candidates on tonal material (pricing those needs a
  rate-distortion lambda; follow-up). New regression test
  `tiny_and_odd_byte_budgets_roundtrip` drives every Table-56
  budget gate: frame budgets from 2 bytes up encode to exactly the
  requested size and decode finite at every LM × channels (a
  2..=1275 sweep over all combos measured zero failures).

* **Round-417 — §5.3.5 stereo coding decisions in the reference
  encoder**: the encode-side allocation walk now signals the
  Table-66 bitrate-threshold **intensity** start band and the L1
  mid/side-vs-dual **dual-stereo** verdict (both §5.3.5; previously
  pinned to full-band mid/side). The exact §4.3.4 band loop already
  carried both wire paths, so the change is decision wiring only.
  Measured on the oracle rate sweep: stereo decode quality improves
  ~2 dB at every rate (10 ms stereo 40 B: 10.9 → 13.2 dB, now ahead
  of the §A.1 listing encoder's 12.7 dB; 80 B: 18.9 → 20.8; 160 B:
  24.1 → 26.0). A spread None-vs-Normal A/B measured within
  ±0.3 dB; the constant Normal choice stays.

* **Round-417 — oxideav-core registry wiring** (`codec` module): the
  `celt` codec now registers a real decoder **and** encoder into the
  runtime context per the workspace dual-API convention — `register`
  installs the same `make_decoder` / `make_encoder` factories that
  are exported directly. `CeltDecoder` (one raw CELT frame per
  packet → interleaved-f32 `AudioFrame`, seek-safe `reset`) and
  `CeltEncoder` (frame-buffered f32 input → fixed-size packets, pts
  at 1/48 000, zero-padded final frame on `flush`) wrap the
  reference-exact chain. Stream configuration follows
  `CodecParameters` (`channels` 1/2, 48 kHz, `bit_rate` → per-frame
  byte budget) plus a schema-declared `frame_size` codec option
  (120/240/480/960); invalid parameter sets are rejected at the
  factory. Tests: full registry encode→decode round trip with
  fidelity gate, factory validation, reset-equals-fresh, and
  flush padding.

* **Round-417 — reference-compatible encoder arc**
  (`ref_encode::CeltRefEncoder`): the full Table-56 walk in the
  encode direction, mirroring every budget gate of the
  reference-exact decoder — silence flag, post-filter gate,
  transient flag, §5.3.3 two-pass intra/inter selection, §4.3.2.1
  coarse-energy encode on the absolute `eMeans` scale, the gated
  §4.3.4.5 tf walk, spread, §5.3.4.1 dynalloc band boosts
  (contrast rule `D_j = 2E_j − E_{j−1} − E_{j+1}` at the per-LM
  thresholds), the §5.3.4.2 tilt/stereo-correlation trim, the
  anti-collapse reservation, the exact §4.3.3 allocation walk in
  its encode direction (skip hysteresis on the previous frame's
  `coded_bands`, intensity/dual placement), fine energy,
  the exact §4.3.4 band loop (PVQ search + encode with
  resynthesis, mid/side stereo), and the §4.3.2.2 finalize
  backfill — assembled to a fixed frame size via the §5.1.5
  merge. The analysis front end is the exact adjoint of the
  decoder's synthesis alignment (§4.3.7.2 pre-emphasis at the
  reference signal scale; long-basis window support
  `[P, P + frame + overlap)` at half the §4.3.7 forward-companion
  scale; `2^LM` interleaved short blocks at hop 120 on transient
  frames; 120 samples of algorithmic delay), with the unquantized
  analysis→synthesis identity measured at 143–150 dB across every
  LM and both frame kinds. Measured (runtime-gated black-box
  harness `tests/ref_encode_interop.rs` against a decoder and an
  encoder built from the §A.1-extracted listing): every emitted
  stream decodes **identically** on the crate's decoder and the
  §A.1 listing decoder across 2.5/5/10/20 ms × mono/stereo
  (cross-decoder float SNR 99.4–133.0 dB — the measured numerical
  floor of the decoder pair itself, max per-sample diff ≤ 1.1e-5),
  and a rate sweep at 40/80/160 B/frame measures decode quality
  within −3.5 dB of the §A.1 listing encoder at high rates while
  **beating it at the low end** (e.g. 20 ms mono 40 B: 21.3 dB vs
  14.4 dB; 10 ms mono 40 B: 25.5 dB vs 21.4 dB). In-crate gates:
  every-LM mono+stereo encode→decode round trips through
  `CeltRefDecoder`, byte determinism, silence-frame runs, and
  long/short boundary crossings.

### Changed

* Marked the internal §4.3 band/allocation/PVQ chain and the
  reference-exact decoder plumbing `#[doc(hidden)]` (attributes only;
  no signature or visibility changes). The stable surface is the
  `ref_decode::CeltRefDecoder` decode entry point, the `Error` type,
  and `register`; everything else is exposed only for tests/fuzz and
  no longer counted as public API by cargo-semver-checks.

### Added

* **Round-414 — reference-exact decode: real reference-encoded CELT
  streams decode at the float-rounding floor.** The RFC 6716
  Appendix A reference listing — embedded in the staged RFC text and
  extracted per §A.1 (SHA-1-verified) — pins everything the staged
  behavioral chapter's §10 had left to bit-exactness, and three new
  modules transcribe it:
  * `alloc_exact` — the exact §4.3.3 allocation walk (codepoint
    search, 1/64 interpolation, concurrent skip with the exact
    predicate and the boosted-band `skip_start` floor,
    intensity/dual placement, the exact fine/shape split constants
    and priority-0/1 predicate, balance), plus the §4.3.4.1
    pseudo-pulse machinery (`get_pulses`, `bits2pulses` nearest-cost
    inversion with ties down, `pulses2bits`) and the 48 kHz `logN`
    table.
  * `band_quant` — the exact §4.3.4 band loop: per-band bit targets
    with the tell-coupled balance, the §4.3.4.4 split recursion with
    the coded split angle (step/uniform/triangular PDFs,
    `compute_qn`, `bitexact_cos`/`bitexact_log2tan`/`isqrt32`), the
    §4.3.4.5 Haar recombine/time transforms with Hadamard
    reordering, the §4.3.4.3 spreading rotation, spectral folding
    with the LCG noise fill, the stereo mid/side, intensity, and
    N = 2 special paths, and per-band collapse masks. Both decode
    and encode directions.
  * `ref_decode` (`CeltRefDecoder`) — the unified mono+stereo
    end-to-end frame decoder with every Table-56 budget gate at its
    exact position, the absolute `eMeans` energy scale, the exact
    §4.3.5 anti-collapse, the reference synthesis alignment
    (long-basis emission at `P = (frame - overlap)/2`, twice the
    §4.3.7 half-scale), the two-stage §4.3.7.1 comb filter, and the
    §4.3.7.2 de-emphasis at the reference output scale.

  Measured (runtime-gated black-box tests): the two staged
  reference-encoded fixtures decode at 90.4 / 87.6 dB SNR against
  `expected.wav` (the s16 comparison floor; 118 / 99 dB
  float-vs-float against the reference decode), least-squares gain
  1.000000; a generated sweep across 2.5/5/10/20 ms × mono/stereo
  measures 132.9–137.0 dB float SNR on all eight combos. Symbol
  traces (allocation, per-band targets, split angles, leaf pulse
  counts, collapse masks) are bit-identical to an instrumented
  oracle built from the staged listing per §A.1. This retires the
  r408 empirical `+14.0` energy bridge, the LM 0 band-dependent
  offset open item, and the −3 dB shape-SNR allocator gap.

### Fixed

* **Round-414 — dynalloc band-boost loop corrected to the normative
  listing** (in-crate wire change): the inner-loop budget gate scales
  the symbol cost to 1/8 bits (`tell + (logp << 3)`) and compares
  against the *diminishing* `total_bits`, and the per-band quanta
  width counts both channels (`width = C·N`). `decode_band_boosts` /
  `encode_band_boosts` take an explicit `channels` argument.

### Changed

* **Round-408 — the §4.3.3 reallocation walk is wired into every
  frame driver (wire-format change for in-crate streams):** the new
  `realloc_walk` module implements the freshly staged behavioral spec
  (bisection over the Table-57 quality codepoints, 1/64 interpolation
  on the cap-clamped bracketing vectors, concurrent top-down skip
  decoding, intensity/dual placement over the post-skip window, final
  cap-bounded reallocation, fine/shape split, priority stamp,
  balance). The Table-56 `skip` / `intensity` / `dual` symbols moved
  out of `decode_frame_prefix` / `encode_frame_prefix` (which now end
  at `alloc. trim`) into the walk, where the skip symbol can occur
  once per viable band. Frame drivers (mono + stereo, explicit +
  auto) run the walk on the live range coder; auto paths derive
  `band_k` / `fine_bits` from the walk (`run_prefix_walk` +
  `pulses_from_walk`), and the finalize step takes the walk's
  priority-0/1 output on both sides. Budget threading fixed per the
  §2 narrative: the boost loop's `total_bits` initialises to the
  frame size in 1/8 bits (not a post-reservation value), the trim
  gate compares against `frame_8th - total_boost`, and the §2.5
  reservations are measured at the post-trim coder position.
  `FramePrefix.allocation` carries walk defaults until the driver
  overwrites it; `derive_band_allocation`/`_dual` remain as
  arithmetic-only estimators and no longer describe the wire.

### Added

* **Round-408 — wire-interop absolute energy convention +
  black-box reference validation:** coarse-energy targets are now
  coded **mean-removed** against the staged `eMeans` table
  (`E_MEANS_Q4`, `docs/audio/opus/tables/e-means.csv`) in base-2
  log-amplitude units (one coarse step = 6 dB, matching RFC 6716
  §4.3.2.1), on the reference spectral scale
  (`SPECTRUM_SCALE_LOG2_Q8` — calibrated black-box by regressing
  per-band wire energies of reference-encoder streams against this
  crate's analyzer: the offset is flat at `14.0 ± 0.2` log2 across
  all 21 bands and the 5/10/20 ms sizes). Rendering converts back
  through `render_band_energy_q8` at the denormalization /
  anti-collapse / energy-history boundary, so the in-crate codec
  loop is unchanged while the wire becomes interop-meaningful.
  Two black-box harnesses land: `tests/blackbox_opusdec.rs` muxes
  this crate's frames into Ogg-Opus and measures a reference
  decoder's output (level now within ±1.4 dB at LM 1–3; shape SNR
  reported and tracked against the reallocation chapter's §10
  residual predicates; LM 0 level is a documented open item), and
  `tests/fixture_survey.rs` walks real reference streams through
  the prefix + reallocation walk (51/51 frames of the staged mono
  fixture walk cleanly, 440 Hz energy lands in band 2). Both are
  runtime-gated for CI.

### Fixed

* **Round-408 (2026-07-10) — §4.3.3 static-allocation dimensional
  fix:** the RFC's `channels * N * alloc[band][q] << LM >> 2` takes
  `N` at the 2.5 ms **base** frame size — the `<< LM` restores the
  actual bin count (clean-room narrative, reallocation-walk chapter
  §2). `combine_band_allocation` (and therefore the whole
  `find_combined_alloc` → `derive_band_allocation` chain) was feeding
  the evaluator the LM-scaled widths, double-applying the `2^LM`
  factor and inflating the static allocation on every frame size
  above 2.5 ms. The static term now evaluates on
  `SHORT_FRAME_BAND_BINS`; trim offsets and caps keep the actual
  frame-size widths the RFC defines them on.

### Added

* **Round-406 (2026-07-10) — transient (short-block) frames decode
  and encode end to end:** the §4.3.1 short-block WOLA pair
  (`MdctSynthesis::frame_short` / `MdctAnalysis::frame_short` +
  `short_block_geometry`) de-interleaves the frame spectrum into
  `2^LM` short MDCTs (`spectrum[nb_blocks*f + s]`) and overlap-adds
  them at stride `sb = 120` starting `pad = (N - sb)/2` into the
  frame — a placement *derived* from the [PRINCEN86]
  aliasing-cancellation requirement against the §4.3.7 low-overlap
  long window, so long and transient frames alternate freely on one
  stream (pinned by mixed-stream perfect-reconstruction tests across
  every transition kind and every `LM`).
  `LongMdctSynthesis::synthesize_frame` /
  `LongMdctAnalysis::analyze_frame` (+ the stereo `_kind` variants)
  route both block kinds over one shared overlap state; every decode
  driver (`decode_celt_frame[_auto]`,
  `decode_stereo_frame[_coded/_auto]`) and every encoder (spectrum +
  PCM, mono + stereo) now accepts transient frames — the former
  `NotImplemented` rejections are gone. The encoder searches the PVQ
  codebook against the inverse-§4.3.4.5-TF-transformed band shapes
  (`apply_tf_resolution_change_inverse` /
  `walsh_hadamard_sequency_inverse_inplace`) and reconstructs through
  the forward transform, keeping the loop bit-exact. Transient tonal
  fidelity matches the long-MDCT loop (measured rel ~0.044,
  corr ~0.9990 at `lm=3`/160 B).

* **Round-406 — §4.3.5 anti-collapse:** the `{1,1}/2` bit is coded /
  decoded at its Table-56 position (after the band shapes) exactly
  when the §4.3.3 reservation was made on a non-silent transient
  frame. A set bit fires `apply_anti_collapse`: per-(band, short-MDCT)
  collapse detection on the interleaved lanes the short-block
  synthesis de-interleaves, flat pseudo-random `±r` fill at the
  minimum-of-two-previous-frames energy (capped at the band's coded
  envelope), and band renormalization back to the §4.3.6 envelope —
  every property the §4.3.5 prose pins; the detection criterion, LCG,
  and injection arithmetic are documented in-crate decoder decisions.
  Both decoder states carry the two-frame per-band energy history +
  seed (`reset()` clears them; fresh states hold
  `ENERGY_HISTORY_FLOOR_LOG2`).

* **Round-406 — §4.3.2.2 final fine-energy backfill:** the finalize
  step lands on both sides of the wire, mono and stereo: leftover raw
  bits are spent one extra fine-energy bit per band per channel in
  the two-priority ascending-band order. The depth-aware pair
  (`finalize_extra_bits_depth` / `encode_finalize_extra_bits_depth`)
  refines each band one level below its existing fine depth
  (`±2^-(B_i+2)`, reducing to the flat `B = 1` cell at `B_i = 0`);
  `finalize_priorities_from_k` is the documented in-crate priority
  rule (funded bands first — the RFC pins the walk but defers the
  assignment to the allocation); `apply_finalize_scale_f32` folds the
  correction into the already-denormalized residual. Both sides
  measure the identical leftover budget through the §4.1.6/§5.1.6
  `tell()` lockstep, so the codec-loop bit-exactness identities pass
  unchanged with the refinement included.

* **Round-393 (2026-07-06) — §5.3.1 pitch pre-filter + pitch search,
  wired into the mono PCM loop:**
  `apply_pitch_prefilter_transition_f32` is the exact FIR inverse of
  the decoder's §4.3.7.1 post-filter transition (pinned by a
  multi-frame identity test with parameter changes); `pitch_search` /
  `choose_post_filter_params` implement the two §5.3.1 criteria the
  RFC states (continuity + avoidance of pitch multiples; the
  algorithm and thresholds are documented in-crate encoder freedom).
  `encode_celt_frame_pcm_auto` now honours a signalled post-filter —
  pre-filter after pre-emphasis, cross-frame unfiltered-input history
  and previous parameters carried in `CeltEncodeState` — closing the
  §5.3.1/§4.3.7.1 loop end to end (`PostFilter::from_period` derives
  the wire octave). Stereo PCM drivers still reject a signalled
  post-filter (front-end wiring, not a docs gap).

### Fixed

* **Round-406 — §4.3.2.1 inter-frame prediction now uses the final
  fine-quantized energy:** RFC 6716 §4.3.2.1 states "The time-domain
  prediction is based on the final fine quantization of the previous
  frame", but the prediction state carried coarse-only values. All
  four wire paths (mono/stereo × encode/decode) now fold the fine +
  finalize corrections back into `CoarseEnergyState` after each frame
  (identical f32 arithmetic from the wire-identical corrections, so
  the coarse lockstep is preserved — the loop lockstep assertions
  pass unchanged). The input-boundary
  `decode_stereo_frame` (caller-supplied fine) keeps coarse-only
  prediction, documented at the API.

* **Round-406 — RFC 8251 sec 8 cap on band energy:**
  `log_energy_q8_to_amplitude_f32` caps the log-domain band energy at
  32.0 base-2 log steps (`MAX_LOG_ENERGY_Q8`) before the linear
  conversion, per the Opus update: extreme bitstreams could otherwise
  overflow single-precision range and poison the PCM with NaNs.

* **Round-393:** the mono and stereo decoders stored the §4.3.7.1
  cross-frame post-filter history in **forward order** while the
  transition function's contract is most-recent-first, and its depth
  (one frame) could not cover legal periods up to 1022 at small `LM`s
  — latent while the encoders rejected post-filter frames. History is
  now kept most-recent-first at `POST_FILTER_PERIOD_MAX + 2` depth on
  both decode paths (`push_post_filter_history`).

* **Round-393 (2026-07-06) — corrected LM-major pulse cache +
  combinatoric validation:** the `cache_index50` offset table is
  indexed `(LM+1)*21 + band` across rows `LM ∈ {-1,0,1,2,3}` (docs
  trace correction #184), not `band*5 + LM`. Under the corrected
  mapping every coded `(band, LM)` tuple resolves to a cost curve for
  the band's actual Table-55 size `N`, the 8 sentinels are exactly
  bands 0–7 of the `LM = -1` half-block row, and the trace §2.3
  `qbits[K] + 1` retrieval convention makes the cache a tight,
  never-under-pricing upper bound on the monolithic PVQ index cost:
  validation tests re-derive `retrieved == ceil(8*log2 V(N, K))` for
  every `K <= 16` (single documented exception `N=11, K=9`, one
  eighth-bit high) and `>=` for all `K` from this crate's own
  `V(N, K)` recursion. `cache_offset_half_block`,
  `cache_stored_qbits`, `cost_exact_8th`,
  `cached_bits_to_pulses_extended` (exact monolithic pricing past the
  run's `maxK`, floored for monotonicity, for the in-crate
  single-block wire), `EXTENDED_K_CAP`. The old `V(2,40)`-at-7
  mispricing that had forced the r389 worst-case-estimator switch is
  pinned as a regression test.

* **Round-393 (2026-07-06) — bit-exact cache pricing in the pulse
  derivation + rigorous budget fit:** `derive_band_pulses[_dual]`
  (hence all four auto codec paths) now price on the corrected cache
  instead of the whole-bit estimator. The measured §5.1.4 `enc_uint`
  wire cost can exceed `ceil(8*log2 ft)` by exactly one eighth-bit,
  so the derivation provisions one eighth-bit per coded PVQ symbol
  (two per band on the dual wire) — `sum(actual) <= budget` now holds
  by construction. Two latent `RangeEncoder` defects exposed by new
  byte-budget sweep tests were fixed: the §5.1.5 shared-byte merge
  panicked (slice overrun) instead of erroring when no raw bits
  existed, and a finalized `rem == 0` byte — pure §5.1.5 padding —
  was emitted, wasting one byte of every tight frame. Sweeps pin
  mono 20–200-byte and stereo 32–200-byte frames at every `LM`
  encoding to exactly the requested size and decoding.

* **Round-393 (2026-07-06) — §4.3.3 hard-minimum skip floor
  (`bits_to_pulses_band_loop_cached_thresh`):** a band whose
  balance-adjusted target falls below
  `thresh[band] = max((24*N)/16, 8*channels)` is skipped (`K = 0`)
  and its raw target credited forward through the §4.3.4.1 balance —
  the RFC's own redistribution instrument. Which bands the floor
  zeroes is a documented deterministic in-crate reading (the
  reference's concurrent skip-bit decoding stays a docs gap); both
  codec sides derive it from the bit-identical prefix.

* **Round-393 (2026-07-06) — in-crate fine/shape split
  (`derive_band_allocation[_dual]`, `DerivedAllocation`):** the
  §4.3.3 "fine-energy vs. shape split" step, whose exact algorithm
  the RFC defers, gets a documented deterministic in-crate rule:
  `fine = min(MAX_FINE_BITS, bits/(8*channels*(N+1)))` split off each
  band's combined allocation before bits-to-pulses, skipped bands
  reclaiming their fine bits. All four auto codec paths now spend
  derived per-band fine-energy refinement with no out-of-band data.
  Tonal codec-loop steady-state relative L2 error drops 3–16x
  (lm=1/40B 0.107 → 0.0065; lm=3/160B 0.124 → 0.039) with
  correlation ≈ 1.000; fidelity assertions tightened accordingly
  (mono rel < 0.1 / corr > 0.99, stereo rel < 0.12 / corr > 0.99 per
  channel).

### Fixed

* **Round-393:** `RangeEncoder::finish_to_size` §5.1.5 shared-byte
  merge guard (`!back.is_empty()`) — a one-byte-over range-only frame
  now returns `Err(InvalidParameter)` instead of panicking — and
  trailing zero-`rem` padding suppression (one reclaimed byte per
  tight frame; the decoder substitutes zeros past the frame end, and
  every un-emitted §5.1.5 bit position lies below the trailing-zeros
  bound the RFC declares arbitrary-safe).

* **Round-389 (2026-07-04) — stereo-loop depth coverage:** the
  narrowed coded-band window (`end = 17`, reduced audio bandwidth)
  closes the same self-contained stereo loop (dual on the wire,
  intensity offset tracking the window, coarse lockstep), and a
  9-frame mixed sound → silence-run → sound stream stays in lockstep
  end to end and re-acquires non-silent output after the run (the
  §4.3.2.1 prediction survives silence frames on both sides).
  +2 integration tests.

* **Round-389 (2026-07-04) — §5.3.5 stereo decisions
  (`choose_mid_side_stereo`, `intensity_start_band`,
  `mid_side_extra_dof`):** the two RFC-pinned stereo encoder rules.
  The mid/side-vs-dual verdict transcribes the §5.3.5 L1 comparison
  literally — `L1_ms / (bins + E) < L1_lr / bins` over the first 13
  bands, `E = 13` for `LM > 1` else `5` — with the orthonormal
  `m,s = (l ± r)/sqrt(2)` rotation (the RFC does not pin the scaling;
  the norm-preserving reading is documented since it shifts the
  boundary). `intensity_start_band` is Table 66 with the
  coarse-energy 80-bit/frame subtraction and the `400 >> lm`
  frames-per-second rate scaling; the RFC's printed "84-84" row is
  read as the 68–84 gap it leaves (apparent erratum, noted). Both are
  *decision* helpers: the current encoders can only honour the dual
  verdict (mid-side/intensity coding is inside the §4.3.4.4 `itheta`
  gap, and §5.3.5 sanctions either choice on any frame), so they are
  exposed for the coupled path to adopt when the gap closes. Pinned
  by dual-mono → mid-side / hard-panned-at-LM1 → dual / manual-L1
  agreement, the `E` split, every Table-66 row + boundary + the
  80-bit subtraction + duration scaling. +3 tests.

* **Round-389 (2026-07-04) — §5.3.4.2 allocation-trim decision
  (`choose_alloc_trim` + `spectral_tilt_slope` +
  `low_band_stereo_correlation`), wired through the auto encoders:**
  the third §5.3.4 encoder decision. The RFC pins the decision's
  envelope — default 5, ±2 from the spectral tilt (low-heavy raises,
  high-heavy lowers), up to −4 for high low-frequency (first 8 bands)
  inter-channel correlation — but not the exact maps; the in-crate
  maps (least-squares log-energy slope × `TRIM_TILT_GAIN = 4`
  saturating at 3 dB/band; `round(4·r²)` on the normalized low-band
  correlation) are documented encoder freedom inside that envelope
  (trim is coded on the wire, so lockstep holds for any value). The
  mono auto encoders apply the tilt term; the stereo auto encoders
  add the correlation term over the two coded spectra (skipped on
  Hybrid windows, which code no low bands). Pinned by direction /
  saturation / clamp unit tests, the sign-blind + orthogonal
  correlation measure, and a wire-level test (low-heavy mono → trim 7,
  high-heavy → 3, dual-mono stereo → 1, each decoded back verbatim).
  +5 tests.

* **Round-389 (2026-07-04) — stereo PCM codec loop
  (`StereoCeltEncodeState`, `encode_stereo_celt_frame_pcm[_auto]`):**
  the top of the stereo encode stack. The streaming state wraps the
  per-channel front end (`StereoPcmAnalysis`: §4.3.7.2 pre-emphasis
  FIR tap + §4.3.7 forward-MDCT history per channel) and the shared
  two-channel §4.3.2.1 coarse prediction;
  `encode_stereo_celt_frame_pcm_auto` →
  `StereoCeltDecodeState::decode_stereo_frame_auto` is a fully
  self-contained **interleaved stereo PCM → bytes → PCM** codec loop
  (one frame of algorithmic delay per channel, no out-of-band data).
  Rejections (length / transient / post-filter / under-budget dual
  gate) leave the streaming front end untouched.
  `tests/stereo_pcm_codec_loop.rs` pins the loop at every `LM`
  (coarse lockstep + decoded PCM ≡ synthesis of the encoder's
  bit-exact per-channel reconstructions), per-channel waveform
  fidelity on a distinct-tone stereo signal (relative L2 < 0.8,
  correlation > 0.6 per channel — channels unswapped), a stereo
  silence run decaying to numerical quiet in lockstep, byte
  determinism + reset, and the explicit-allocation round trip.
  +5 integration tests.

* **Round-389 (2026-07-04) — dual-stereo residual walk + shared pulse
  derivation (`decode_stereo_residual_bands`,
  `derive_band_pulses_dual`):** the two documented sides of the
  uncoupled ("dual", RFC 6716 Table 56) stereo shape seam. The
  residual walk decodes one PVQ index per channel per band — bands in
  Table-56 order, channel 0 then channel 1 within each band (an
  in-crate wire convention mirroring the *specified* §4.3.2.1 coarse
  within-band channel interleave; the §4.3.4.4 joint stereo walk is
  deferred to the reference, so the exact reference interleave is an
  interop caveat) — with a shared `K`, shared spread/TF (Table 56
  codes one of each per frame), and per-channel §4.3.6
  denormalization. The pulse derivation runs the §4.3.3 combined
  column search with the stereo scaling (`channels = 2`, stereo
  `cap[]` row), splits each band's combined allocation evenly per
  channel (flooring the odd 1/8 bit), and runs the §4.3.4.1
  bits-to-pulses loop once — one shared `K` per band, derived
  identically on both sides from the bit-identical prefix. Validated
  by exact agreement with a manual per-band double `decode_band_shape`
  interleave, zero-pulse / saturated-codebook / bad-length edges,
  dual-K ≤ full-stereo-alloc-K dominance, and determinism. +7 tests.
  Provenance: RFC 6716 §4.3 (lines 5896–5902), Table 56, §4.3.3,
  §4.3.4.1, §4.3.4.4 (`docs/audio/opus/rfc6716-opus.txt`). No external
  library source consulted.

* **Round-389 (2026-07-04) — dual-stereo frame codec
  (`encode_stereo_celt_frame[_auto]`,
  `StereoCeltDecodeState::decode_stereo_frame_coded` /
  `decode_stereo_frame_auto`):** the full self-contained **stereo**
  bitstream loop over the uncoupled path. The encoder analyzes both
  channels (§4.3.6 energy + unit shape per band), writes the Table-56
  stereo prefix (both channels' §4.3.2.1 coarse energy — the
  *specified* interleave — plus the `dual` = 1 / intensity =
  "never applies" selectors, rejecting a frame whose budget gates
  cannot carry them), the per-band-per-channel §4.3.2.2 fine energy,
  and one PVQ index per channel per band at the shared derived `K`;
  the decoder walks the identical layout and runs the per-channel
  §4.3.6 → §4.3.7 → §4.3.7.1 → §4.3.7.2 synthesis. Both sides derive
  `band_k` from the bit-identical prefix — no out-of-band data.
  Pinned by round trips at every `LM`: coarse lockstep, dual on the
  wire, decoded PCM ≡ synthesis of the encoder's bit-exact
  per-channel reconstructions, silence frames, explicit fine-bits
  variant, and rejection edges. +4 tests.

* **Round-389 (2026-07-04, fix) — §4.3.4.1 balance accumulator no longer
  double-counts the granted share:** both bits-to-pulses band loops
  updated the running balance with the *adjusted* target, leaving a
  granted-and-spent share sitting in the balance — the surplus never
  depleted, and the aggregate spend could run past the sum of the raw
  targets (i.e. past the §4.3.3 budget). This was latent on the mono
  loop (one PVQ index per band left enough margin at tested rates)
  and surfaced as a hard byte-budget overrun on stereo frames (two
  indices per band). The loops now update with the raw target, per
  `BalanceAccumulator::update`'s own documented no-double-count
  contract; `sum(bits_used) <= sum(raw_target)` now holds by
  induction (new conservation property test over both loop variants).
  Two loop tests that pinned the double-counting arithmetic were
  recomputed to the conserving walk.

* **Round-389 (2026-07-04, fix) — pulse-count derivation budget re-measured
  at the wire (`FramePrefix::{tell_frac_after_prefix, frame_bytes}`)
  and moved to the worst-case cost estimator:** the arithmetic §4.3.3
  budget (`total_bits_remaining`) never pays for the boost-flag /
  trim / skip / intensity / dual symbols themselves, so the
  derivations now cap it by `frame_bytes * 64 - tell_frac_after_prefix
  - 1` (identical on both sides by the range-coder lockstep). The
  bits-to-pulses search behind `derive_band_pulses[_dual]` now runs on
  the §4.1.5 worst-case `dec_uint` estimator instead of the staged
  `cache_bits50` curve: the staged cache's `band*5 + LM` mapping
  prices some symbols far below their measured wire cost (e.g. a
  2-bin band's `K = 40` index — ~7.3 bits on the wire — at 7
  eighth-bits) and its run-sharing table assigns (band, LM) tuples of
  different `N` to a single cost curve, which no `(N, K)` cost cache
  can satisfy — flagged as a docs question on
  `docs/audio/opus/pulse-cache-format-trace.md` §2. The estimator
  never under-prices, so the encoded frame provably fits its byte
  budget at every `LM`, mono and stereo.

## [0.1.10](https://github.com/OxideAV/oxideav-celt/compare/v0.1.9...v0.1.10) - 2026-07-03

### Other

- §5.3.3 intra/inter coarse-mode decision (choose_intra_mode)
- README — document the r385 PCM analysis front end + PCM codec loop subsystem
- stereo PCM analysis front end (StereoPcmAnalysis)
- silence-frame encode/decode through the self-contained loop
- §5.3.4.1 encoder band-boost decision (encoder_decisions), wired through the auto encoders
- end-to-end PCM codec-loop integration tests (tests/pcm_codec_loop.rs)
- PCM-consuming frame encoder (CeltEncodeState + encode_celt_frame_pcm[_auto])
- long-MDCT analysis spine (LongMdctAnalysis + extract_coded_spectrum)
- streaming windowed forward-MDCT analysis (MdctAnalysis, mirror of MdctSynthesis)
- §4.3.7.2 encoder-side pre-emphasis (Preemphasis, FIR inverse of Deemphasis)
- README — document the r382 end-to-end mono frame encode subsystem
- caller-input-free encode (encode_celt_frame_auto) — self-contained codec loop
- full mono CELT frame encoder (encode_celt_frame) + end-to-end round-trip
- Table-56 frame-prefix encode driver + §5.1 fixed-size frame assembly
- §4.3.3 band-boost (dynalloc) encode (encode_band_boosts)
- §4.3.2.2 fine-energy quantization from an f32 residual
- energy encode->decode pipeline integration test
- §4.3.6 band energy analysis (encode front-end)
- coarse-energy encode in the Table-56 frame chain (integration test)
- §4.3.2.1 coarse-energy encode (encode_coarse_energy)
- §4.3.2.1 Laplace-symbol encode (ec_laplace_encode)
- assembled control-symbol encode chain integration test
- §4.3.3 band-allocation field encode — inverse of decode_band_allocation
- §4.3.4.3 spread encode — inverse of decode_spread
- §4.3.4.5 TF-parameter encode — inverse of decode_tf_parameters
- §4.3 frame-prefix encode — inverse of decode_prefix
- §4.3.4.2 PVQ shape encode into the range coder
- §4.3.2.2 fine-energy encode — inverse of decode_fine_energy
- §5.1 range encoder — exact inverse of the §4.1 range decoder
- extend §4.3.7.1 post-filter transition to the stereo path
- wire §4.3.7.1 post-filter transition into decode_celt_frame
- §4.3.7.1 post-filter cross-frame gain-transition crossfade
- caller-input-free mono decode — derive_band_pulses + decode_celt_frame_auto
- paraphrase two residual reference-code mentions in doc comments
- fix laplace_constants test for standalone CI (no docs/ include_str!)
- stereo frame-decode integration test (tests/stereo_decode.rs)
- stereo frame-decode driver (bitstream prefix + coarse energy -> interleaved PCM)
- re-anchor §4.3.2.1 Laplace/coarse-energy provenance to clean-room narrative
- PVQ encode→decode round-trip integration test
- PVQ encoder codeword search (§5.3.8.1) + encode_unit_shape
- PVQ codeword index encode — inverse of §4.3.4.2 decode loop
- pin documented allocation→pulses→synthesis seam (r348)
- README — document the stereo synthesis path + sharpen the gap list
- stereo synthesis-chain integration test (energy → denorm → PCM)
- stereo long-MDCT synthesis spine (§4.3.6→§4.3.7 per channel)
- neutralise enumerated-denial prose in e_prob_model provenance doc-comment
- end-to-end frame decode → PCM orchestrator (RFC 6716 §4.3 Table 56 → §4.3.7)
- §4.3.6→§4.3.7 long-MDCT synthesis spine (place_residual_spectrum + LongMdctSynthesis)
- §4.3.3 combined-candidate quality-column search (find_combined_alloc)
- §4.3.3 per-band shape-allocation assembly at a quality column (alloc_combine)
- §4.3.4 multi-band residual decode loop (residual)
- §4.3.4.1 bit-exact pulse-cost cache (cache_index50/cache_bits50)
- refresh to current status, drop per-round changelog cruft

### Added

* **Round-385 (2026-07-03) — §5.3.3 intra/inter coarse-mode decision
  (`choose_intra_mode`):** the second §5.3 encoder decision with a
  documented method: "it is best to try encoding the coarse energy
  both with and without inter-frame prediction such that the best
  prediction mode can be selected." Runs the §4.3.2.1 coarse encode
  twice on scratch states — each pass paying its own Table-56 intra
  flag (`{7,1}/8`, ~3 bits set vs ~0.19 clear) ahead of the walk, so
  the flag price is part of the comparison — and picks the mode with
  the lower `tell_frac`; ties go to inter (the time-arm prediction
  reduces the *next* frame's cost on stationary signals). Loss-aware
  weighting (§5.3.3 names packet loss as a factor) is transport policy
  left to the caller. Validated by exact agreement with a manual
  two-pass cost comparison over a state × target × LM sweep that
  provably exercises **both** outcomes, the
  stationary-stream-prefers-inter property, and bad-parameter
  propagation. +3 tests. Provenance: RFC 6716 §5.3.3 + §4.3.2.1
  (`docs/audio/opus/rfc6716-opus.txt`). No external library source
  consulted.

* **Round-385 (2026-07-03) — stereo PCM analysis front end
  (`StereoPcmAnalysis`):** the encode-side mirror of the stereo decode
  back end (`synthesize_stereo_frame`), drawing the identical channel
  boundary from the other side. The §4.3.7.2 pre-emphasis and §4.3.7
  windowed forward MDCT run **per channel** with independent
  cross-frame memory (FIR tap + analysis history per channel), exactly
  as the decode back end runs its de-emphasis and IMDCT per channel;
  each `analyze` call consumes one interleaved L/R/L/R frame and
  returns the two channels' coded-window spectra — the per-channel
  inputs the stereo synthesis takes, and the boundary at which the
  §4.3.4.4 `itheta` mid/side coupling docs gap begins on the bitstream
  side. Validated by a full stereo front-end → public back-end
  identity (an interleaved band-limited de-emphasized stereo stream
  analyzed per channel and re-synthesized through
  `StereoCeltDecodeState::synthesize_stereo_frame` reproduces the
  input exactly with one frame of delay, channels carrying distinct
  content) plus the rejection/reset/state-atomicity guards. +2 tests.
  Provenance: per-channel composition of existing RFC-grounded
  modules; RFC 6716 §4.3.7/§4.3.7.2/§5.3. No external library source
  consulted.

* **Round-385 (2026-07-03) — silence-frame encode/decode through the
  self-contained loop:** the §4.3 Table-56 `silence` flag is now a
  usable coding mode on both sides. A silence frame carries the full
  Table-56 prefix — including the §4.3.2.1 coarse energy, so the
  encoder/decoder prediction stays in lockstep across a silence run —
  but **no shape symbols**: `encode_celt_frame_auto` (and the PCM
  driver `encode_celt_frame_pcm_auto`) accept a silence header and
  encode the zero residual (zero boosts, no PVQ), and
  `decode_celt_frame_auto` skips the pulse derivation on the decoded
  flag, synthesizing the zero spectrum so the decoder plays out its
  overlap tail toward true silence (a fresh decoder emits exactly-zero
  PCM). The PCM front end still advances on silence frames, keeping
  the analysis history and coarse targets tracking the real input
  through the run. Combining the silence flag with an explicit
  caller-supplied allocation is rejected (`Error::NotImplemented`) as
  contradictory; `decode_celt_frame`'s silence contract is documented
  as "caller supplies the all-zero allocation" (what the auto path
  does). Whether the reference wire format additionally *truncates*
  the Table-56 walk after the silence bit — and how the prediction
  state behaves across reference silence frames — is not pinned by the
  RFC prose (documented interop caveat; the in-crate loop is
  self-consistent). Validated by a fresh-decoder exactly-zero
  round-trip with coarse lockstep, a loud→silence-run decay test
  (monotone peak decay to numerical quiet, lockstep at every frame,
  zero reconstructed residual), and the contradiction rejections on
  both drivers. +2 tests. Provenance: RFC 6716 §4.3 Table 56 (the
  silence PDF) + §4.5 (the silence-frame overlap-playout prose:
  "decoding a 2.5 ms silence frame ... as extracted by decoding a
  silence frame"). No external library source consulted.

* **Round-385 (2026-07-03) — §5.3.4.1 encoder band-boost decision
  (`encoder_decisions` module), wired through the auto encoders:** the
  first §5.3.4 encoder control decision the RFC spells out in closed
  form. `choose_band_boosts` computes the per-band contrast
  `D_j = 2*E_j - E_{j-1} - E_{j+1}` on the base-2 log-energy axis and
  boosts a band once if `D_j > t1`, twice if `D_j > t2`
  (`(t1, t2) = (2, 4)` for `LM >= 1`, `(3, 5)` for `LM < 1` — the
  literal §5.3.4.1 constants), each boost worth one §4.3.3 dynalloc
  quantum `min(8*N, max(48, N))` so the decision lands exactly on the
  wire grid (`boost_thresholds` / `boost_quanta_8th` expose the
  pieces). Edge bands are never boosted (the formula needs both
  neighbors — a documented encoder decision; boosts are §5.3.4 encoder
  freedom). `encode_celt_frame_auto` now applies the rule
  automatically over its analyzed band energies (the decoder reads the
  boosts back from the prefix, so the derived `band_k` stays in
  lockstep with no API change); the new
  `encode_celt_frame_auto_boosted` overrides the decision with
  caller-chosen targets; the explicit-allocation `encode_celt_frame`
  keeps zero boosts. The §5.3.4.2 trim deviation ("+/- 2 depending on
  the spectral tilt") is **not** implemented — the RFC gives direction
  and bound but no tilt→deviation map (documented docs gap; the
  default 5 stands). Validated by the threshold/quanta constants, the
  flat-envelope no-op, the once/twice/strict-threshold peak sweep on
  both sides of the LM split, edge + Hybrid-window behaviour, the
  input-validation matrix, a boosted-frame auto codec-loop round-trip
  (the double boost lands on the wire and decodes back identically),
  and the explicit-variant honour/rejection paths. +8 tests.
  Provenance: RFC 6716 §5.3.4/§5.3.4.1 + §4.3.3
  (`docs/audio/opus/rfc6716-opus.txt`). No external library source
  consulted.

* **Round-385 (2026-07-03) — end-to-end PCM codec-loop integration
  tests (`tests/pcm_codec_loop.rs`):** four cross-module tests pinning
  the whole PCM story through the public API. (1) **Unquantized
  inverse-pair identity**: a band-limited de-emphasized stream through
  pre-emphasis → windowed forward MDCT → inverse MDCT + WOLA →
  de-emphasis reproduces the input exactly (one frame of delay) at
  every `LM` — every encode front-end stage is the exact inverse of
  its decode back-end mirror. (2) The quantized
  `encode_celt_frame_pcm_auto` → `decode_celt_frame_auto` loop:
  decoded PCM equals the decode-side synthesis chain run on the
  encoder's bit-exact `reconstructed_spectrum`, with coarse lockstep,
  frame after frame. (3) **Waveform fidelity**: for a low-band tonal
  signal the steady-state decoded output tracks the delayed input
  (relative L2 error < 0.8, normalized correlation > 0.6 — loose but
  sufficient to pin that the loop transports the waveform). (4)
  **Spectral closure**: re-running the encode front end over the
  decoded PCM recovers the encoder's reconstructed residual spectra
  (one frame delayed, steady state) — tying the PCM loop to the
  quantized envelope + shape for every funded band with no per-band
  tolerance tuning. +4 tests.

* **Round-385 (2026-07-03) — PCM-consuming CELT frame encoder
  (`pcm_encode` module: `CeltEncodeState` +
  `encode_celt_frame_pcm[_auto]`):** the top of the encode stack — the
  encoder now consumes real time-domain PCM instead of spectra,
  closing the front-end gap the r382 encoder left. Chains §4.3.7.2
  pre-emphasis (`Preemphasis`) → the §4.3.7 windowed forward MDCT +
  coded-window extraction (`LongMdctAnalysis`) → the existing
  spectrum-domain frame encoders, each stage the documented inverse of
  the matching decode-stack stage. `CeltEncodeState` is the encode-side
  mirror of `CeltDecodeState`: it carries the pre-emphasis FIR tap, the
  MDCT analysis history, and the §4.3.2.1 coarse prediction across
  frames (`reset()` zeroes all three); on **any** error the streaming
  front-end state is left untouched so a failed frame cannot
  desynchronize the stream. `encode_celt_frame_pcm_auto` →
  `decode_celt_frame_auto` is now a fully self-contained **PCM → bytes
  → PCM** codec loop (one frame of algorithmic delay, see the
  `MdctAnalysis` latency contract). A signalled post-filter is
  rejected: the §5.3.1 pitch pre-filter's period *search* is described
  only as optimization criteria, so encoding the flag without applying
  the pre-filter would mis-shape the decoded output. Validated by the
  PCM encode → auto-decode loop at every `LM` (finite PCM, coarse
  lockstep, prefix equality, multi-frame), byte-level determinism,
  exact agreement with the manual stage-by-stage composition, the
  reject-without-state-advance matrix (length / transient / silence /
  post-filter / window), reset-restores-fresh-stream, and the
  explicit-allocation variant round-tripping through
  `decode_celt_frame`. +6 tests. Provenance: composition of existing
  RFC-grounded modules; RFC 6716 §4.3.7.2 / §4.3.7 / §5.3 / §5.3.1.
  No external library source consulted.

* **Round-385 (2026-07-03) — long-MDCT analysis spine
  (`analysis` module: `LongMdctAnalysis` + `extract_coded_spectrum`):**
  the encode-direction mirror of the `synthesis` module.
  `LongMdctAnalysis` wraps `MdctAnalysis` with the fixed-overlap
  §4.3.7 window for a fixed `lm`: each `analyze` call consumes
  `120 << lm` PCM samples and emits the coded-window MDCT spectrum in
  the band-contiguous residual layout `encode_celt_frame` consumes;
  `extract_coded_spectrum` is the exact inverse of
  `place_residual_spectrum` (the bins above the `100 << lm` Table-55
  coding top, and below a Hybrid `start`, are dropped — the same bins
  the decode side reconstructs as zero). Validated by the
  place/extract inverse identity over every `lm` × window, the full
  analysis→synthesis spectral round-trip at every `lm` (synthesize PCM
  from known band-limited spectra, analyze it back — exact from the
  first steady-state frame), the same round-trip over the Hybrid
  (17..21) window, near-zero recovered energy in the uncoded top bins,
  and the no-state-advance rejection + reset guards. Transient
  (short-block) analysis stays behind the §4.3.1 short-MDCT geometry
  docs gap, the same boundary the synthesis spine keeps. +7 tests.
  Provenance: RFC 6716 §4.3 Table 55 + §4.3.7 + §5.3
  (`docs/audio/opus/rfc6716-opus.txt`). No external library source
  consulted.

* **Round-385 (2026-07-03) — streaming windowed forward-MDCT analysis
  (`MdctAnalysis`, the exact mirror of `MdctSynthesis`):** the second
  stage of the PCM→MDCT front end. Each call consumes `N` new input
  samples, forms the `2N` sliding transform block `[history | input]`
  (hop `N`, one-frame history — the block layout the synthesis side
  overlap-adds at), applies the same power-complementary §4.3.7 window
  the synthesis side uses, and runs the forward MDCT
  (`mdct_naive_f32`), emitting `N` spectral bins; the first call folds
  against a zero history (the mirror of the synthesis zero tail).
  Latency contract: analysis → synthesis through the same window is
  the identity with exactly **one frame of delay** (analysis call `t`
  transforms the block covering input frames `t-1`/`t`; synthesis call
  `t` finishes that block's first half). Validated by
  streaming-vs-offline block agreement, the one-frame-delay perfect
  reconstruction through both the full-overlap and low-overlap window
  geometries, spectral recovery of a stream synthesized from known
  spectra, and the shape-rejection / reset guards. +5 tests.
  Provenance: RFC 6716 §4.3.7 (window + transform + WOLA, decode side)
  and §5.3 (the encoder performs the inverse); the one-frame-history
  alignment is the documented encoder decision under which the
  [PRINCEN86] TDAC round trip closes with no extra buffering. No
  external library source consulted.

* **Round-385 (2026-07-03) — §4.3.7.2 encoder-side *pre-emphasis*
  (`Preemphasis`, the exact FIR inverse of `Deemphasis`):** the first
  stage of the PCM→MDCT analysis front end. §4.3.7.2 writes the decoder
  filter as `1/A(z)` with `A(z) = 1 - alpha_p*z^-1` ("the inverse of
  the pre-emphasis filter used in the encoder"), so the encoder-side
  pre-emphasis is the first-order FIR `y(n) = x(n) - alpha_p * x(n-1)`
  with the same `alpha_p = 0.8500061035` (§5.3 confirms the direction:
  the encoder's filters are the inverse of the decoder's operations).
  `Preemphasis` carries the `x(n-1)` FIR memory across frames (the
  mirror of `Deemphasis::last_y`), with the same `step` / `apply` /
  `apply_in_place` / `reset` surface and a `preemphasize_in_place_f32`
  one-shot. Validated by both composition identities (pre→de and
  de→pre reproduce the input exactly across uneven frame splits with
  independent state carry), the literal FIR impulse response
  `[1, -alpha_p, 0, ...]`, the `(1 - alpha_p)` DC gain, frame-continuity
  state carry, entry-point agreement, and the mismatch/reset guards.
  +8 tests. Provenance: RFC 6716 §4.3.7.2 (the `A(z)` closed form) +
  §5.3 (encoder-is-inverse prose), `docs/audio/opus/rfc6716-opus.txt`.
  No external library source consulted.

* **Round-382 (2026-07-02) — caller-input-free encode
  (`encode_celt_frame_auto`) → self-contained codec loop:** the encode
  counterpart of `decode_celt_frame_auto`. After the Table-56 prefix is
  encoded, the per-band pulse counts are derived from the *returned*
  `FramePrefix` via `derive_band_pulses` — the identical §4.3.3 →
  §4.3.4.1 seam the auto-decoder runs over its *decoded* prefix. The
  two prefixes are bit-identical, so both sides land on the same
  `band_k` with **no allocation exchanged out of band**:
  `encode_celt_frame_auto` → `decode_celt_frame_auto` is a fully
  self-contained mono codec loop (spectrum → bytes → PCM). Validated by
  the auto loop round-trip (finite non-silent PCM, coarse prediction
  lockstep, bit-exact residual against the encoder reconstruction via a
  manual derive + decode walk, byte-level determinism) and a
  multi-frame stream at every `LM ∈ 0..=3`. +2 tests (659 total).

* **Round-382 (2026-07-02) — full mono CELT frame *encoder*
  (`encode_celt_frame`) + end-to-end encode→decode PCM round-trip:**
  the top-level encode driver, the bitstream inverse of
  `decode_celt_frame`. Chains §4.3.6 band analysis (energy + unit
  shape) → the Table-56 prefix (`encode_frame_prefix`, including the
  §4.3.2.1 coarse quantization) → §4.3.2.2 fine-energy quantization +
  raw-bit encode (walking all 21 bands in the decoder's order) →
  §4.3.4.2 PVQ shape search + encode per band → §5.1.5 fixed-size frame
  assembly. Spread is pinned to `None` and every `tf_change` to zero
  (legal encoder choices — a non-identity spread/TF needs the inverse
  §4.3.4.3/§4.3.4.5 orthonormal transforms before the PVQ search;
  fully specified, deferred, no re-shaping needed). `EncodedFrame`
  carries the frame bytes, the decoder-view prefix, the quantized Q8
  envelope, and the encoder's own reconstruction of the residual
  spectrum. `tests/frame_encode_decode.rs` proves the loop closes: a
  manual `decode_frame_prefix` → `decode_fine_energy` →
  `decode_residual_bands` walk over the encoded bytes reproduces the
  encoder's reconstructed spectrum **bit-exactly** (identical prefix,
  coarse state, and Q8 envelope), and `decode_celt_frame` turns the
  same bytes into finite non-silent PCM; per-band energy is preserved
  within the coarse+fine tolerance; two consecutive frames (intra then
  inter) keep encoder and decoder §4.3.2.1 prediction in lockstep;
  post-filter raw-bit parameters survive the fixed-size assembly;
  transient/silent/mismatched inputs are rejected. The `fine_bits` /
  `band_k` allocations remain inputs — the same RFC-deferred §4.3.3
  boundary the decoder keeps. +5 tests. Provenance: RFC 6716 §4.3
  Table 56 / §4.3.2 / §4.3.4.2 / §4.3.6 / §5.1; every stage delegates
  to an existing RFC-grounded module. No external library source
  consulted.

* **Round-382 (2026-07-02) — Table-56 frame-prefix *encode* driver
  (`encode_frame_prefix`, inverse of `decode_frame_prefix`):** the
  encode-side integration spine. Writes the header scalars → §4.3.2.1
  coarse energy (mutating the shared `CoarseEnergyState`) → §4.3.4.5 TF
  parameters → §4.3.4.3 spread → §4.3.3 dynalloc band boosts → §4.3.3
  band-allocation fields, in exact Table-56 order, threading the
  reservation/boost budget between steps via the §5.1.6/§4.1.6
  `tell_frac` lockstep so every gate fires identically on both sides.
  `FramePrefixSpec` carries the encoder's chosen control values; the
  returned `FramePrefix` is the decoder's view (gated-off fields
  normalized to §4.3.3 defaults, boosts gate-truncated). Validated by
  full-prefix round-trips through `decode_frame_prefix` reconstructing
  the identical `FramePrefix` field-for-field — mono/intra with
  post-filter raw bits + boosts + trim/skip, stereo/inter with
  intensity/dual, and a Hybrid (17..21) window — plus bad-input
  rejection. +4 tests. Provenance: RFC 6716 Table 56 + §4.3.3 +
  `celt-coarse-energy-and-allocation.md` §§2.1–2.7 (the same sources the
  decode driver transcribes). No external library source consulted.

* **Round-382 (2026-07-02) — §5.1 fixed-size frame assembly
  (`RangeEncoder::finish_to_size`):** finalizes the stream into a frame
  of exactly `target_len` bytes with the range-coded prefix at the
  front, the §5.1.3 raw bits at the back (where
  `RangeDecoder::dec_bits` reads them from), and zero fill between —
  the assembly a fixed-budget CELT frame needs, because post-`finish`
  zero-padding displaces the raw-bit region away from the frame end.
  Accepts the §5.1.5 one-byte shared-boundary OR merge; a target too
  small for the written symbols is rejected. The §5.1.5 `ec_enc_done`
  flush is factored into a shared `finalize_state` used by both finish
  paths. Validated by fixed-size round-trips mixing range symbols and
  raw bits at several target sizes, a raw-only frame-end placement
  check, and the too-small rejection. +2 tests. Provenance: RFC 6716
  §5.1 / §5.1.3 / §5.1.5. No external library source consulted.

* **Round-382 (2026-07-02) — §4.3.3 band-boost (dynalloc) *encode*
  (`encode_band_boosts`, inverse of `decode_band_boosts`):** walks the
  same per-band dynalloc-logp loop the decoder runs, writing a `1`
  while the band still owes boost quanta from the caller's
  `target_boost` and a terminating `0` — emitted only when the decoder
  would go on to read it (the §4.3.3 `tell + logp < total_bits +
  total_boost` AND `boost < cap` gates still open), so the two sides
  evaluate every gate identically via the §5.1.6/§4.1.6 `tell_frac`
  lockstep. Targets floor to the band's `quanta` grid and truncate at
  the gates; the returned `BoostResult` is what a matching decode
  reconstructs. Validated by encode→decode round-trips over zero /
  mixed / oversized targets (full `BoostResult` equality), an
  exact-honour case, the starved-budget zero-bit path, and bad-input
  rejection. +4 tests. Provenance: RFC 6716 §4.3.3 lines 6339–6360 +
  `celt-coarse-energy-and-allocation.md` §2.3 (the documented decode
  loop whose gate-respecting inverse this is). No external library
  source consulted.

* **Round-382 (2026-07-02) — §4.3.2.2 fine-energy quantization from an
  f32 residual (`quantize_fine_energy_f32`):** the encoder-natural entry
  point for the fine step. After the §4.3.2.1 coarse step reconstructs
  `E_coarse`, the residual `E_target - E_coarse` (f32, `1.0` = 6 dB) is
  bridged onto the Q14 grid (`round(residual * 2^14)`, via the new
  `FINE_Q14_ONE` constant) and quantized by `quantize_fine_energy_band`.
  Validated by agreement with the Q14 path over a residual sweep,
  grid-point recovery from each grid cell's exact f32 correction, and
  the `b_bits == 0` / out-of-range clamp corners. +1 test. Provenance:
  RFC 6716 §4.3.2.2 (the closed-form correction map); elementary f32→Q14
  bridge. No external library source consulted.

* **Round-382 (2026-07-02) — energy encode→decode pipeline (integration
  test):** `tests/energy_encode_pipeline.rs` drives the whole encoder
  energy front-end into the decoder energy back-end end-to-end —
  **analyze** an MDCT spectrum into per-band coarse-energy targets +
  unit shapes (§4.3.6 inverse), **encode** the coarse energy from those
  targets (§4.3.2.1), **decode** it back and assemble the Q8 envelope
  (§4.3.2), then **denormalize** the analyzed shapes at the
  reconstructed energies (§4.3.6) and confirm the recovered spectrum
  tracks the original to the coarse 6 dB resolution (per-band amplitude
  ratio within 2^±0.25). Asserts the coarse reconstruction is within a
  half 6 dB step, that the §4.3.2.2 fine step (applied arithmetically)
  never worsens and is bounded by the fine step, and that the encoder /
  decoder coarse state matches bit-exactly. +1 test.

* **Round-382 (2026-07-02) — §4.3.6 band energy *analysis* (encode
  front-end, `band_analysis` module):** the exact inverse of the §4.3.6
  denormalization. `analyze_band_f32` splits an MDCT-domain band into
  its per-band base-2 log-energy `E = log2(sum(band[i]^2))` (the
  §4.3.2.1 coarse-energy target `encode_coarse_energy` consumes) and its
  unit-L2-norm shape `band / sqrt(sum²)` (the §4.3.4.2 PVQ-search input
  `encode_shape` / `pvq_search` consumes). `band_energy_f32` /
  `band_log_energy_f32` expose the scalar pieces; `analyze_bands_f32`
  walks a contiguous 21-band spectrum. A silent band floors at
  `SILENCE_LOG_ENERGY = -28.0` (well below the §4.3.2.1 `-9.0`
  prediction clamp) and yields an all-zero shape rather than a
  non-finite value. Validated by round-tripping against
  `denormalize_band_f32` (energy recovered to Q8 resolution, shape to
  1e-5), a unit-norm shape check, the silent-band corner, and the
  full-spectrum walk. +5 tests. Provenance: RFC 6716 §4.3.6 (one
  sentence) + the §4.3.2.1 log-2 axis; elementary inverse arithmetic. No
  external library source consulted.

* **Round-382 (2026-07-02) — coarse-energy encode in the Table-56 frame
  chain (integration test):** `tests/coarse_energy_frame_roundtrip.rs`
  places the §4.3.2.1 coarse-energy block in its real frame position —
  between the frame prefix and the TF parameters (RFC 6716 §4.3, Table
  56) — chaining prefix → coarse energy → TF parameters → spread into
  one `RangeEncoder` frame and decoding it back, closing the gap
  `control_encode_roundtrip.rs` documents (it omitted coarse energy
  because the encode side did not exist). The frame carries no raw-bit
  symbols (post-filter off), so the finished bytes are padded to a fixed
  length and the decoder's `storage_bits()` equals the encoder's
  budget, keeping the coarse-energy budget dispatch in lockstep. Covers
  mono/intra, stereo/inter (both channels' coarse interleave), and two
  consecutive frames sharing a `CoarseEnergyState` (the second frame's
  inter-frame time-arm prediction runs against the first's reconstructed
  energies). +3 tests.

* **Round-382 (2026-07-02) — §4.3.2.1 coarse-energy *encode*
  (`encode_coarse_energy`, inverse of `decode_coarse_energy`):** given
  the encoder's chosen per-band target log-2 energies, walks the same
  band-major/channel-minor order, quantizes each band's prediction
  error to the nearest integer 6 dB step
  `qi = round(target - prediction)` (the natural inverse of the decoder
  reconstruction `E = prediction + qi`), and writes it through the same
  budget-keyed dispatch the decoder uses (≥15 bits → Laplace, ≥2 →
  2-bit zig-zag `SMALL_ENERGY_ICDF`, ≥1 → one `{1,1}/2` bit, else
  implicit `qi = -1`). Updates the prediction state with the actually
  coded `qi` so the two sides stay in exact range-coder lockstep.
  Validated by encode→decode round-trips reconstructing the identical
  `state.energy` across mono/stereo × intra/inter × every frame size on
  the full-Laplace path, a nearest-step reconstruction bound, a
  low-budget fallback round-trip, and out-of-range rejection. +4 tests.
  Provenance: RFC 6716 §4.3.2.1 + `celt-coarse-energy-and-allocation.md`
  §1.3 (the documented decode recursion whose inverse this is). No
  external library source consulted.

* **Round-382 (2026-07-02) — §4.3.2.1 Laplace-symbol *encode*
  (`ec_laplace_encode`, inverse of `ec_laplace_decode`):** builds the
  same `{fl, fs}` sub-interval the decoder recovers for a signed value
  and commits it to the §5.1 `RangeEncoder` with the 15-bit total
  (`ec_encode(fl, min(fl+fs, 32768), 32768)`). Mirrors the decode walk
  step for step — magnitude-1 seed, the `fs *= 2` / `decay` geometric
  body, the `LAPLACE_MINP` flat tail, and the sign placement — clamping
  an unrepresentable magnitude to the largest value the decoder can
  ever produce and returning the actually-encoded value. Validated by
  single-symbol and multi-symbol round-trips through `ec_laplace_decode`
  over a parameter spread, across **every `E_PROB_MODEL` cell**, plus a
  clamp-corner round-trip. +4 tests. Provenance: clean-room narrative
  `docs/audio/celt/spec/celt-laplace-decode.md` §5 (the documented
  mirror-image encoder interval construction) + RFC 6716 §4.3.2.1. No
  external library source consulted.

* **Round-371 (2026-06-25) — assembled control-symbol encode chain
  (integration test):** `tests/control_encode_roundtrip.rs` chains the
  round's encode primitives in RFC 6716 Table-56 relative order — frame
  prefix → TF parameters → spread → band-allocation fields → fine energy
  → a PVQ band shape — into one `RangeEncoder` frame and decodes the
  whole sequence back through the matching decoders, asserting every
  value (header fields, tf_changes/tf_select, spread, trim/skip, per-band
  fine corrections, quantised pulse vector) is recovered bit-exactly,
  for both a non-transient post-filter-on frame and a transient
  post-filter-off frame. Demonstrates the encode primitives compose
  exactly as the decoder reads them (the §4.3.2.1 coarse-energy Laplace
  block, which sits between the prefix and TF params in a real frame,
  remains DOCS-GAP blocked on the encode side and is omitted). +2 tests.

* **Round-371 (2026-06-25) — §4.3.3 band-allocation field *encode*
  (inverse of `decode_band_allocation`):** `encode_alloc_trim` (Table-58
  icdf), `encode_skip_flag` / `encode_dual_stereo` (`{1,1}/2`),
  `encode_intensity_band` (`enc_uint(offset, coded_bands+1)`), and the
  `encode_band_allocation` orchestrator write the four §4.3.3 scalar
  fields in Table-56 order, each emitted only when its gate is open —
  the exact inverse of the gated decode. Validated by a round-trip
  sweeping all-open / mono / all-closed gates × trim × skip × intensity
  offset × dual, asserting gated-off fields decode back to their §4.3.3
  defaults, plus out-of-range rejection. +2 tests (595 lib tests total).
  Provenance: RFC 6716 §4.3.3 + Table 58 (`docs/audio/opus/rfc6716-opus.txt`).
  Clean-room: gate-respecting inverse of the existing field decode; no
  external library source.

* **Round-371 (2026-06-25) — §4.3.4.3 spread *encode* (inverse of
  `decode_spread`):** `encode_spread(enc, spread)` writes the Table-56
  `spread` field (PDF `{7,2,21,2}/32`) via the §5.1.2.3 ICDF path, using
  the same `SPREAD_ICDF` table/`ftb` the decoder reads. Validated by a
  per-variant round-trip and a back-to-back spread stream. +2 tests
  (593 lib tests total). Provenance: RFC 6716 §4.3.4.3 + Table 56
  (`docs/audio/opus/rfc6716-opus.txt`). Clean-room: ICDF inverse of the
  existing spread decode; no external library source.

* **Round-371 (2026-06-25) — §4.3.4.5 TF-parameter *encode* (inverse of
  `decode_tf_parameters`):** `encode_tf_changes` recovers each band's
  toggle bit from the cumulative per-band TF choice (`tf_changes[k] !=
  tf_changes[k-1]`, `tf_changes[-1] = false`) and writes it with the
  §4.3.4.5 first/subsequent-band logp; `encode_tf_select` re-evaluates
  the "can it have an impact" gate (`tf_select_matters`) and writes the
  `{1,1}/2` bit only when open (rejecting a non-zero `tf_select` under a
  closed gate); `encode_tf_parameters` chains both in Table-56 order.
  Validated by `tf_changes` round-trips over seven patterns × transient,
  a full-group round-trip across every LM × pattern × gate-consistent
  `tf_select`, and closed-gate rejection. +3 tests (591 lib tests total).
  Provenance: RFC 6716 §4.3.4.5 (`docs/audio/opus/rfc6716-opus.txt`).
  Clean-room: algebraic inverse of the existing TF decode; no external
  library source.

* **Round-371 (2026-06-25) — §4.3 frame-prefix *encode* (inverse of
  `decode_prefix`):** `CeltFrameHeader::encode_prefix(enc)` writes the
  always-present Table-56 prefix — silence (icdf), post-filter flag +
  its four §4.3.7.1 parameters (octave `uniform(6)`, `fine_pitch` in
  `4+octave` raw bits reconstructed from `period`, gain 3 raw bits,
  tapset icdf), transient and intra flags — in exact decode order, and
  `encode_anti_collapse_flag(enc, transient, on)` writes the §4.3.5
  `{1,1}/2` bit on transient frames (no-op otherwise), matching the
  post-band-shape bitstream position. Validated by a 32-combination
  silence × transient × intra × post-filter round-trip through
  `decode_prefix`, an anti-collapse round-trip, a combined
  prefix → shape-symbols → anti-collapse stream in §4.3.5 order, and
  out-of-range post-filter field rejection. +4 tests (588 lib tests
  total). Provenance: RFC 6716 §4.3 / §4.3.7.1 / §4.3.5
  (`docs/audio/opus/rfc6716-opus.txt`). Clean-room: algebraic inverse of
  the existing prefix decode; no external library source.

* **Round-371 (2026-06-25) — §4.3.4.2 PVQ shape *encode* into the range
  coder (inverse of `decode_pulses`):** `encode_pulses(enc, pulses, n,
  k)` maps a pulse vector to its codeword index (via the existing
  `encode_pulses_to_index`) and writes it with `RangeEncoder::enc_uint`
  over `V(N, K)` — exactly the `dec_uint(V(N, K))` symbol
  `decode_pulses` consumes. `encode_shape(enc, x, n, k)` chains the
  §5.3.8.1 `pvq_search` quantiser with `encode_pulses`, giving the full
  input-vector → range-coded-bitstream → pulse-vector PVQ shape encode
  chain (the encode-side counterpart of `decode_unit_shape`). Validated
  by exhaustively enumerating every codeword for several small `(N, K)`
  and round-tripping each through `encode_pulses → finish →
  decode_pulses`, a back-to-back multi-band shape stream, an
  `encode_shape → decode_pulses` quantise-and-recover round-trip, and
  saturated/malformed-codeword rejection. With the §5.1 range encoder
  and the §4.3.2.2 fine-energy encode, the PVQ shape now has a complete
  bitstream serialiser. +4 tests (584 lib tests total). Provenance: RFC
  6716 §4.3.4.2 + §5.1 (`docs/audio/opus/rfc6716-opus.txt`). Clean-room:
  composes the existing decode-inverse index map with the §5.1 encoder;
  no external library source consulted.

* **Round-371 (2026-06-25) — §4.3.2.2 fine-energy *encode* (the inverse
  of `decode_fine_energy`):** `quantize_fine_energy_band(correction_q14,
  b_bits)` inverts the §4.3.2.2 decode map `correction = (f+1/2)/2^B -
  1/2` to recover the quantizer index `f = clamp(floor((correction +
  1/2)*2^B), 0, 2^B - 1)`; `encode_fine_energy_band` /
  `encode_fine_energy` write the chosen `f` as `B_i` raw bits through the
  new §5.1 `RangeEncoder` (`enc_bits`, LSB-first), the exact inverse of
  `decode_fine_energy_band` / `decode_fine_energy`. `B_i == 0` is a
  no-op on both sides. Validated by an exhaustive grid round-trip
  (`quantize ∘ fine_correction_q14 == id` over every legal `(f, B)` for
  `B ∈ 1..=8`), an `encode → finish → decode` bit-exact round-trip over
  every legal `(f, B)`, endpoint clamping, out-of-range `f` rejection,
  and a full 21-band envelope round-trip whose raw-bit budget matches
  `sum(B_i)`. This completes the energy-quantisation encode for the fine
  step (the coarse §4.3.2.1 Laplace encode remains DOCS-GAP blocked, same
  boundary as the coarse decode). +6 tests (580 lib tests total).
  Provenance: RFC 6716 §4.3.2.2 (`docs/audio/opus/rfc6716-opus.txt` lines
  6081–6099) + the §5.1 `RangeEncoder` landed earlier this round.
  Clean-room: pure algebraic inverse of the existing §4.3.2.2 decode map;
  no external library source consulted.

* **Round-371 (2026-06-25) — §5.1 range encoder (the exact inverse of
  the §4.1 range decoder):** new `range_encoder` module with the
  bit-exact CELT/SILK range *encoder* per RFC 6716 §5.1
  (`docs/audio/opus/rfc6716-opus.txt` lines 7352–7620). `RangeEncoder`
  keeps the §5.1 four-tuple state `(val, rng, rem, ext)` and implements
  every encode primitive: `encode` (§5.1.1 generic `(fl, fh, ft)`
  symbol), `encode_bin` (§5.1.2.1), `enc_bit_logp` (§5.1.2.2),
  `enc_icdf` (§5.1.2.3, sharing the decoder's icdf tables), `enc_bits`
  (§5.1.3 raw bits packed from the end), `enc_uint` (§5.1.4, including
  the `ftb > 8` range-coded-top-8-bits + raw-remainder split),
  renormalization (§5.1.1.1) with carry propagation / output buffering
  (§5.1.1.2, the `rem`/`ext` deferred-carry scheme), `finish` (§5.1.5
  `ec_enc_done`: the maximal-trailing-zeros `end` choice, carry flush,
  and range/raw byte merge), and `tell`/`tell_frac` budget accounting
  (§5.1.6) that reports the **same** value the decoder reports after the
  same symbols. Validated by full round-trips through the existing
  `RangeDecoder`: 11 lib tests + a `tests/range_codec_roundtrip.rs`
  integration suite (4 tests) drive every symbol type, the
  large-`ft` split path, mixed interleaved streams, and 500/1000-op
  deterministic pseudo-random streams, asserting bit-exact symbol
  recovery and `rng`/`tell`/`tell_frac` encoder↔decoder lockstep at
  every step (the §5.1 / §4.1.6 conformance hook). This is the
  foundation for the CELT encode direction — every encode-side range
  symbol (silence/post-filter/transient flags, the PVQ codeword index
  from `encode_pulses_to_index`, coarse-energy Laplace, allocation
  fields) now has a bit-packer to serialise into. +15 tests (574 lib
  tests total). Provenance: RFC 6716 §5.1 (range encoder) and §4.1.6
  (bit-usage accounting), both in-repo at
  `docs/audio/opus/rfc6716-opus.txt`. Clean-room: the encoder is derived
  purely as the algebraic inverse of the already-implemented §4.1
  decoder plus the §5.1 prose; no external library source was consulted.

* **Round-364 (2026-06-24) — §4.3.7.1 post-filter cross-frame
  gain-transition crossfade:** `apply_post_filter_transition_f32` +
  `PostFilterParams` implement the §4.3.7.1 smooth transition between
  frames whose post-filter parameters changed. RFC 6716 §4.3.7.1:
  "During a transition between different gains, a smooth transition is
  calculated using the square of the MDCT window. It is important that
  values of y(n) be interpolated one at a time such that the past value
  of y(n) used is interpolated." The old (previous-frame) and new
  (current-frame) filter lobes are blended `(1 - w^2)` / `w^2` over the
  §4.3.7 overlap region using the squared synthesis window
  `crate::mdct::celt_window_f32`; both lobes read the single
  already-blended past output `y` (written sample-by-sample into the
  output), so the recursion is interpolated one sample at a time exactly
  as the RFC requires. The `prev == cur` case reduces algebraically to a
  steady-state `apply_post_filter_f32` pass, and `OFF→OFF` to
  passthrough, so `decode_celt_frame` now routes **every** mono frame
  through the transition call. `CeltDecodeState` carries the previous
  frame's `PostFilterParams` (`reset()` clears it to `OFF`) as the
  cross-frame transition predecessor, alongside the existing post-filter
  output history. This advances the long-MDCT decode toward
  sample-correct output whenever the post-filter gain/period/tapset
  changes between frames — previously each frame applied a single
  parameter set with a hard switch at the frame boundary. +7 tests (563
  lib tests total). Provenance: RFC 6716 §4.3.7.1 (post-filter +
  transition prose, lines 6756–6793) and §4.3.7 (window construction,
  lines 6738–6754). Window-orientation / region-length is a documented
  decoder decision (the only assignment under which `prev == cur`
  reduces to steady-state); whether the reference additionally
  interpolates the *period* `T` within the region is noted as a residual
  §4.3.7.1 docs question. The **stereo** synthesis path
  (`StereoCeltDecodeState::synthesize_stereo_frame` /
  `decode_stereo_frame`) carries per-channel previous-frame
  `PostFilterParams` and applies the same transition crossfade per
  channel. No external library source consulted.

* **Round-360 (2026-06-22) — caller-input-free mono decode
  (`derive_band_pulses` + `decode_celt_frame_auto`):** the documented
  §4.3.3 → §4.3.4.1 allocation→pulses seam is now a public API (module
  `derive_pulses`), promoted from the `tests/allocation_to_pulses.rs`
  composition. `derive_band_pulses(prefix, lm, channels, stereo)` runs
  the §4.3.3 combined column search (`find_combined_alloc`) over a
  decoded `FramePrefix`'s post-boost budget, then the §4.3.4.1
  bits-to-pulses loop (`bits_to_pulses_band_loop_cached`, threading the
  balance accumulator across the coded-band window in spec order), and
  returns one per-band pulse count `K` — each clamped to the largest
  value whose PVQ codebook `V(N, K)` is representable in the documented
  single-block decode (a larger `K` is the deferred §4.3.4.4 split
  regime). `decode_celt_frame_auto(state, frame_bytes, start, end)`
  chains it end-to-end: decode the Table 56 prefix, derive the pulse
  counts, and run `decode_celt_frame` with no fine refinement — a mono,
  non-transient CELT frame → PCM with **no caller-supplied `band_k` /
  `fine_bits`**. It treats the whole combined allocation as shape (the
  maximal documented approximation given the RFC-deferred fine/shape
  split); a transient frame, an out-of-range window, or a band hitting
  the §4.3.4.4 split gap is surfaced as `Error::NotImplemented` /
  `InvalidParameter`, never mis-decoded. The derivation is deterministic
  and matches the manual `decode_frame_prefix` → `derive_band_pulses` →
  `decode_celt_frame` compose exactly. +8 tests (556 lib tests total).
  Provenance: RFC 6716 §4.3.3 (allocation search, lines 6111–6229) →
  §4.3.4.1 (bits-to-pulses + balance, lines 6476–6492); every step
  delegates to an existing RFC-grounded module. No external library
  source consulted.

### Changed

* **Round-356 (2026-06-21) — Laplace / coarse-energy provenance
  re-anchored to clean-room narrative:** the §4.3.2.1 `ec_laplace_decode`
  interval-narrowing recurrence and its fixed constants are now sourced
  from the staged clean-room narrative
  `docs/audio/celt/spec/celt-laplace-decode.md` (which recovers the
  range-coder interval narrowing as wire-format facts) and the data
  extraction `docs/audio/celt/tables/laplace_constants.csv`, rather than
  the RFC's Appendix A reference implementation (the C source extractable
  per §A.1, which the workspace clean-room policy bars). The same
  re-anchoring is applied to the `coarse_energy`, `e_prob_model`,
  `range_decoder`, and crate-level provenance notes: numeric prediction
  coefficients (`pred_coef` / `beta_coef` / `small_energy_icdf`) are
  cited as Q15 data, and the `ec_laplace_decode` / `unquant_coarse_energy`
  names are cited as the RFC §4.3.2.1 prose names (not as Appendix A
  source listings). No code behaviour changes; this corrects citations
  that read as reference-source derivation.

### Added

* **Round-356 (2026-06-21) — stereo frame-decode integration test
  (`tests/stereo_decode.rs`):** drives `decode_stereo_frame` from raw
  bitstream bytes + per-channel denormalized residual spectra through the
  public API and confirms it is a faithful composition: (1) the
  bitstream-decoded coarse energy for both channels equals a standalone
  stereo `decode_frame_prefix` of the same bytes, (2) the interleaved PCM
  equals the manual `prefix → per-channel synthesis → de-emphasis`
  composition, (3) the shared coarse-energy prediction carries across
  frames, and a Hybrid-mode (17..=21) stereo window decodes. +4 tests.

* **Round-356 (2026-06-21) — stereo frame-decode driver
  (`StereoCeltDecodeState::decode_stereo_frame` + `StereoDecodedFrame`):**
  the stereo counterpart of `decode_celt_frame`. It decodes the stereo
  Table 56 control prefix and **both channels' §4.3.2.1 coarse energy**
  from the range-coded bitstream (the stereo coarse channel interleave is
  specified — `decode_coarse_energy` with `channels = 2`), composes each
  channel's §4.3.2 Q8 log-energy envelope (bitstream coarse +
  caller-supplied fine corrections), and runs the per-channel §4.3.6 →
  §4.3.7 synthesis on the two denormalized residual spectra, emitting
  interleaved L/R/L/R PCM plus both assembled envelopes. The
  `StereoCeltDecodeState` now carries a shared `CoarseEnergyState` (both
  channels' inter-frame coarse-energy prediction); `reset()` zeroes it
  alongside the per-channel overlap / de-emphasis / post-filter memory. A
  transient prefix is rejected with `Error::NotImplemented`. The
  per-channel residual spectra and the main fine-energy corrections are
  inputs (the §4.3.4.4 `itheta` coupling + the main §4.3.2.2 fine-energy
  channel interleave are the docs-gap boundaries, mirroring the mono
  path's `band_k`). +7 tests (548 lib tests total).

* **Round-356 (2026-06-21) — `laplace_constants.csv` binding test
  (`laplace::tests::constants_match_staged_csv`):** pins
  `LAPLACE_LOG_MINP` / `LAPLACE_MINP` / `LAPLACE_NMIN` / the 32768 total
  / the Q14 decay unit / the two Q8→Q15/Q14 call-site shifts against the
  staged data extraction row for row (transcribed inline; the `docs/`
  submodule is not in the crate's standalone CI checkout), so a future
  table revision is caught rather than silently diverging. +1 test.

* **Round-354 (2026-06-21) — PVQ encode→decode round-trip integration
  test (`tests/pvq_encode_roundtrip.rs`):** a cross-module test driving
  the full encode chain through the public API: `pvq_search` (§5.3.8.1)
  → `encode_pulses_to_index` (§4.3.4.2) → `decode_index_to_pulses`
  (§4.3.4.2) → `normalize_to_unit_l2`. Over a deterministic random sweep
  of input vectors and `(N, K)` it confirms the decoded codeword equals
  the searched codeword exactly (the codeword↔index bijection),
  `encode_unit_shape` matches the manual composition, the reconstructed
  unit vector is L2-normalized with signs matching the integer codeword
  (the shape the §4.3.4.3 spreading stage consumes), and the search
  never settles on a net-negative correlation. +4 tests.

* **Round-354 (2026-06-21) — PVQ encoder codeword search
  (`pvq_search` + `encode_unit_shape` in `pvq`):** the encoder-side
  §5.3.8.1 codeword search. `pvq_search(x, N, K)` quantizes an input
  vector onto the §4.3.4.2 PVQ codebook (every integer vector with
  `sum(|y|) == K`) by the documented method: project `x` onto the
  `K-1`-pulse pyramid with truncate-toward-zero
  (`y0[j] = trunc((K-1)·x[j]/Σ|x|)`), then add the remaining pulses one
  at a time, each maximizing the signed normalized correlation
  `xᵀy/||y||` (minimizing §5.3.8.1's `J = -xᵀy/||y||`). Each greedy
  step is constrained to *add* a pulse (the matching-sign or zero-entry
  candidates), never cancel one, so `sum(|y|)` reaches `K` exactly; the
  metric is evaluated in closed form from running `xy`/`yy`
  accumulators. `encode_unit_shape` composes the search with
  `encode_pulses_to_index` to return `(index, pulses)` in one call.
  Together with the index encode below, this is the full PVQ encode
  chain — input vector → integer codeword → bitstream index — all
  within fully-specified §4.3.4.2/§5.3.8.1 territory (the RFC names the
  projection+greedy method and states implementers MAY use any search
  yielding a valid codebook vector). Validated by codeword-validity
  (`sum|y|==K`), dominant-axis/balanced-input shape checks, a
  greedy-vs-brute-force-optimum correlation check on small bands, and a
  `decode(encode_unit_shape) == pulses` round-trip. +8 tests.

* **Round-354 (2026-06-21) — PVQ codeword index encode
  (`encode_pulses_to_index` in `pvq`):** the exact arithmetic inverse
  of the §4.3.4.2 decode loop. Given a signed integer pulse vector `X`
  with `sum(|X|) == K`, it recovers the unique index `i ∈ [0, V(N, K))`
  for which `decode_index_to_pulses(i, N, K) == X`, by replaying the
  decoder's per-position half-selection + magnitude walk forward and
  re-accumulating exactly the residual the decoder subtracted from `i`.
  This is the first encode-direction building block in the crate (the
  decode-only PVQ codebook now round-trips), wholly within the
  fully-specified §4.3.4.2 indexing — no reference-implementation
  detail. Validated by an `encode∘decode == id` property test over the
  *entire* codeword space for every `(N, K)` in a small grid, plus
  range/`K=0`/malformed-input/saturation guards. +6 tests.

* **Round-348 (2026-06-20) — documented allocation→pulses→synthesis
  seam integration test (`tests/allocation_to_pulses.rs`):** a cross-
  module test that derives the residual loop's per-band pulse counts
  (`band_k`) from the documented §4.3.3 modules instead of taking them
  as a raw caller input — `decode_frame_prefix` (§4.3.2.1 coarse-energy
  Laplace envelope + boost/trim/reservation budget) → `find_combined_alloc`
  (the §4.3.3 column search "nearest but not exceeding ... subject to
  tilt, boosts, [and] band maximums") → `bits_to_pulses_band_loop_cached`
  (§4.3.4.1 bit-exact `cache_bits50` pulse counts), each `K` clamped to
  the non-overflow `V(N,K)` range. For pure-CELT mono (LM 2 and 3) the
  derived `band_k` drives the full `decode_celt_frame` synthesis pipeline
  to finite PCM, deterministically, with total pulses monotone in the
  frame budget; the hybrid window (bands 17..=20) is validated through
  the `band_k` derivation. This pins the documented composition on both
  sides of the one remaining §4.3.3 docs gap (`interp_bits2pulses`: the
  reallocation + concurrent skip + fine/shape split), demonstrating that
  the `band_k` the residual loop currently takes as an input *can* be
  produced from the documented modules for the part of §4.3.3 that is not
  deferred. +4 tests (534 → 538).

* **Round-344 (2026-06-20) — stereo long-MDCT synthesis spine
  (`StereoLongMdctSynthesis` in `synthesis`):** the two-channel
  counterpart of `LongMdctSynthesis` — two independent per-channel
  inverse-MDCT + weighted-overlap-add spines, each carrying its own
  §4.3.7 overlap tail. `synthesize(left_residual, right_residual, start,
  end)` places both channels' denormalized spectra into the full
  `120 << lm`-bin MDCT spectrum, transforms each, and interleaves the
  time-domain outputs into one L/R/L/R buffer of `2 * mdct_size(lm)`
  samples; both overlap tails advance atomically (a residual-length
  mismatch on either channel rejects the frame without advancing either
  tail), `reset()` zeroes both, and `StereoChannel { Left, Right }` names
  the interleave slots. The §4.3.6 denormalization and §4.3.7 inverse
  MDCT are per-channel and fully specified; only the §4.3.4.4 `itheta`
  mid/side coupling that produces the two channel spectra from the
  bitstream is the documented docs gap, so the spine takes the two
  channel spectra as input (the same boundary the mono spine draws).

* **Round-344 (2026-06-20) — stereo synthesis driver
  (`StereoCeltDecodeState` + `synthesize_stereo_frame` in
  `frame_synthesis`):** the streaming two-channel synthesis state running
  the full §4.3.6 → §4.3.7 chain per channel — denormalized spectra →
  per-channel inverse MDCT + WOLA (`StereoLongMdctSynthesis`) → §4.3.7.1
  post-filter (per-channel history) → §4.3.7.2 de-emphasis (per-channel
  filter memory) → interleaved L/R/L/R PCM. `PostFilterParams { period,
  gain, tapset }` carries the §4.3.7.1 parameters applied per channel
  (`None` = post-filter off). `reset()` zeroes every per-channel
  inter-frame memory (§4.5.2). This covers everything from the
  denormalized per-channel spectra onward — the part §4.3.6–§4.3.7 fully
  specify per channel — drawing the input boundary at the §4.3.4.4
  `itheta` coupling / §2.7 reallocation docs gap.

* **Round-341 (2026-06-19) — end-to-end frame decode → PCM orchestrator
  (`frame_synthesis` module):** `decode_celt_frame(state, frame_bytes,
  start, end, fine_bits, band_k)` chains the whole documented CELT
  decode pipeline into a single call for a **mono, non-transient (single
  long MDCT)** frame: Table 56 prefix (`decode_frame_prefix`) → §4.3.2.2
  fine energy (`decode_fine_energy`) → §4.3.2 per-band Q8 envelope
  assembly (`assemble_band_log_energy_q8`, sliced to the coded window) →
  §4.3.4 residual shape decode (`decode_residual_bands`) → §4.3.6/§4.3.7
  long-MDCT synthesis (`LongMdctSynthesis::synthesize`) → §4.3.7.1
  post-filter (`apply_post_filter_f32`, when the prefix signalled one) →
  §4.3.7.2 de-emphasis (`Deemphasis::apply_in_place`), returning a
  `DecodedFrame { pcm, prefix }` with the `120 << lm` PCM samples. The
  streaming `CeltDecodeState` carries the §4.3.2.1 coarse-energy
  prediction, the §4.3.7 synthesis overlap tail, the §4.3.7.1
  post-filter history, and the §4.3.7.2 de-emphasis memory across frames
  (gapless playback); `reset()` zeroes all four for the §4.5.2 decoder
  reset. The per-band pulse counts (`band_k`, the §4.3.4.1 output) and
  fine-bit counts (`fine_bits`, the §4.3.2.2 allocation) are inputs —
  the same RFC-deferred §4.3.3 reallocation boundary `decode_residual_bands`
  and `bits_to_pulses_band_loop` already keep — so the driver stays
  inside fully-specified §4.3 territory. A transient or stereo frame is
  rejected with `NotImplemented` (the §4.3.1/§4.3.7 short-block
  reassembly and §4.3.4.4 stereo-angle gaps); a saturated codebook
  surfaces the §4.3.4.4 split gap; a `silence`-flagged frame decodes to
  all-zero PCM. Eight new tests pin the full-window mono decode, the
  Hybrid-window decode, the cross-frame overlap-tail carry, the
  post-reset fresh-decode identity, the transient rejection, the
  invalid-parameter guards, and finite-PCM on a zero-pulse window.
  **Docs gap:** §4.3.5 anti-collapse injection — the RFC §4.3.5
  narrative gives the *intent* ("a pseudo-random signal is inserted with
  an energy corresponding to the minimum energy over the two previous
  frames; a renormalization step is then required") but no
  collapse-detection threshold, pseudo-random generator, or injection
  magnitude (deferred to `bands.c`). Does not block the non-transient
  path (the anti-collapse bit is only decoded on transient frames).
* **Round-336 (2026-06-18) — §4.3.6 → §4.3.7 long-MDCT synthesis spine
  (`synthesis` module):** closes the seam between the residual band-loop
  (`decode_residual_bands`) and the inverse MDCT. `mdct_size(lm)` is the
  full per-channel MDCT span `120 << lm` (vs. the `100 << lm` band-coded
  top of §4.3 Table 55); `CELT_OVERLAP` is the fixed 120-sample §4.3.7
  overlap. `place_residual_spectrum(residual, lm, start, end)` maps a
  coded-window residual spectrum into the full `120 << lm`-bin MDCT
  spectrum at its absolute band-edge offset
  `[band_edge(start), band_edge(end))`, leaving the uncoded low bins
  (below a Hybrid `start`) and the `20 << lm`-bin high-frequency gap at
  zero — the §4.3.7 inverse-MDCT input. `LongMdctSynthesis` is the
  streaming synthesis state for a fixed `lm`: `synthesize` places the
  residual spectrum and runs `MdctSynthesis::frame` with the
  fixed-overlap §4.3.7 window, emitting `120 << lm` time-domain samples
  (the §4.3.7.1 post-filter's input), with `reset()` for the §4.5.2
  decoder reset. This is the residual-spectrum → PCM counterpart of the
  `decode_residual_bands` band-loop spine, for the non-transient (single
  long MDCT) case; the transient short-block reassembly (per-short-block
  frequency-vector layout + inter-block overlap-add) stays a documented
  docs gap, deferred to the reference by RFC 6716 §4.3.1 / §4.3.7.
  Fourteen new tests pin the spectrum placement (full-band + Hybrid +
  high-gap zeroing), the windowed-IMDCT first-frame identity, the
  two-frame overlap-add, `reset()`, silence, and the validation paths.

* **Round-331 (2026-06-18) — §4.3.3 combined-candidate quality-column
  search (`find_combined_alloc`):** `find_static_alloc` searches the
  1/64-step interpolation grid against the *static-only* window total;
  this takes the search one step further into the §4.3.3 prose by
  searching against the **combined** per-band candidate
  `clamp(static[b] + boost[b] + trim_offset[b], 0, cap[b])` assembled by
  `combine_band_allocation` — "the entry nearest but not exceeding the
  available space, subject to the tilt, boosts, [and] band maximums,"
  before the linear interpolation. The boosts and trim offsets are
  column-independent and `clamp(static + const, 0, cap)` is
  non-decreasing in `static` (itself non-decreasing along the grid), so
  the combined window total stays monotone and the same two-phase
  bisection `find_static_alloc` uses is valid. The new
  `CombinedAllocSearch { qlo, frac, alloc }` carries the chosen grid
  position and the `CombinedAllocation` assembled there;
  `alloc.total <= budget` holds whenever the budget admits the `(0,0)`
  cell, otherwise the floor cell is returned (its total is the minimum
  achievable). Input validation propagates from
  `combine_band_allocation`. The §2.7 hard-minimum **skip** decision
  (the `thresh[]` floor + concurrent skip decoding) and the
  fine-energy/shape split remain deferred to the reference per RFC 6716
  §4.3.3 / the clean-room narrative §2.7 — the same docs-gap boundary
  `combine_band_allocation` draws. 6 unit tests: a brute-force
  agreement sweep across all four frame sizes / mono+stereo / four trim
  settings / seven budget points, budget-tightness exit, top-column
  saturation, zero-budget floor, Hybrid window, and the input-validation
  matrix. Sourced from `docs/audio/opus/rfc6716-opus.txt` §4.3.3 +
  `docs/audio/celt/spec/celt-coarse-energy-and-allocation.md` §§2.1–2.7.

* **Round-326 (2026-06-17) — §4.3.3 per-band shape-allocation assembly
  at a quality column (`alloc_combine`):** the static-allocation search
  (`find_static_alloc`) returns only a window total, and its
  `StaticAllocSearch` doc explicitly hands off to "the minimums / cap /
  boost composition in the next stage." The new `alloc_combine`
  module's `combine_band_allocation` → `CombinedAllocation` is that next
  stage, restricted to the part RFC 6716 §4.3.3 spells out term by
  term. For one quality column `(qlo, frac)` it sums the interpolated
  per-band static allocation (§2.1
  `window_static_alloc_per_band_1_8th`), the decoded band boosts (§2.3),
  and the `alloc.trim`-derived per-band tilt (§2.6 `compute_trim_offsets`
  — the "tilt"), then clamps each band to its `cap[]` (§2.2
  `compute_band_caps` — the "band maximums") and floors it at zero, all
  in 1/8-bit units. The result is the per-band shape-allocation
  candidate the §2.7 search evaluates at that column; `CombinedAllocation`
  carries the per-band `bits`, the `caps` used, and the window `total`.
  The accumulation runs in `i64` so the additive chain cannot overflow
  before the clamp re-narrows it. The §2.7 hard-minimum **skip**
  decision (comparing each candidate against `thresh[]` and dropping it
  to zero) stays out of scope: it is bound up with the reallocation
  bisection and concurrent skip decoding, which RFC 6716 §4.3.3 and the
  clean-room narrative §2.7 defer to the reference implementation. 8
  unit tests (static/trim/cap decomposition, additive boosts, cap and
  zero clamps binding, window-total identity, stereo cap-row selection,
  Hybrid `start = 17` window, full input-validation matrix).

* **Round-319 (2026-06-16) — §4.3.4 multi-band residual decode loop
  (`residual`):** the single-band shape chain (`decode_band_shape`)
  decoded one band; what was missing was the band-loop integration
  spine that walks the coded-band window in bitstream order and
  assembles the full MDCT-domain spectrum. The new `residual` module's
  `decode_residual_bands` → `ResidualSpectrum` is that driver — the
  residual-section counterpart of `decode_frame_prefix` (the
  prefix-section spine). For each coded band it computes `N`
  (RFC 6716 §4.3 Table 55 via `band_bins`), the short-block count
  (`2^lm` transient / `1` long, per §4.3.1), and the §4.3.4.5 TF
  adjustment, invokes the single-band chain, and lays the band's
  samples into its `band_bin_range` slot (offset to the window origin
  so a Hybrid `start = 17` window indexes from 0). It takes the
  per-band pulse counts `K[]` as an **input** (the §4.3.4.1
  bits-to-pulses output), keeping the loop entirely inside
  fully-specified §4.3.4 territory rather than depending on the
  RFC-deferred §4.3.3 reallocation pass — the same boundary
  `bits_to_pulses_band_loop` already draws. A saturated codebook (the
  §4.3.4.4 split gap), an indivisible block count, or an over-large TF
  request surfaces as `Error::NotImplemented` rather than a silent
  mis-decode; length-mismatched per-band slices and out-of-range
  windows are `Error::InvalidParameter`. 9 unit tests (mono long,
  transient short-block, Hybrid window, per-band energy scaling,
  zero-`K` slot, saturation, empty window, length/window rejection).
  Decode chain order RFC 6716 §4.3.4 (lines 6462–6474); short-block
  semantics §4.3.1 (lines 6009–6022); band layout §4.3 Table 55.

* **Round-314 (2026-06-15) — bit-exact §4.3.4.1 pulse-cost cache
  (`pulse_cache`):** the bits-to-pulses search previously drove `K`
  selection from a worst-case `ceil(log2 V(N, K))` estimator because
  the per-(band, LM) cost cache the RFC §4.3.4.1 search runs against
  ("a precomputed allocation table that only permits some K values for
  each N") was a docs gap. The new `pulse_cache` module embeds both
  cache tables bit-exact — `CACHE_INDEX50` (105 `i16` per-(band, LM)
  offsets, band-major `band*5 + LM`, `-1` = closed-form sentinel) and
  `CACHE_BITS50` (392 `u8` packed cost runs, each `maxK` byte followed
  by `qbits[1..=maxK]` in 1/8-bit units) — and walks them per the
  clean-room trace: `cache_offset`, `cache_max_k`, `cache_cost_8th`,
  and `cached_bits_to_pulses` (the §4.3.4.1 inner loop returning the
  largest `K` whose cost fits the budget). The 23 distinct runs tile
  the 392 bytes exactly (verified in-test: every run's leading byte
  equals its length-minus-one, every curve is monotone, the 8
  sentinels land on band 0 + band 1 LM0..2). `bits_to_pulses` gains
  `bits_to_pulses_band_loop_cached`, which consumes the bit-exact
  cache for cached tuples and falls back to the estimator only for the
  sentinel small-band cases. This closes the cost-cache gap §4.3.4.1
  carried and unblocks the §4.3.3 reallocation fine/shape split.
  Values from `docs/audio/opus/pulse-cache-format-trace.md` (#118) +
  `tables/cache-index50.csv` + `tables/cache-bits50.csv`.

## [0.1.9](https://github.com/OxideAV/oxideav-celt/compare/v0.1.8...v0.1.9) - 2026-06-15

### Other

- round-29 §4.3 MDCT band-layout module (RFC 6716 Table 55)
- §4.3 frame-prefix decode driver (Table 56 integration spine)
- celt r297: bump README status header to round-27
- celt r297: §4.3.3 per-band interpolated allocation vector (window_static_alloc_per_band_1_8th)
- §4.3.2 final per-band log-energy assembly + Q8 bridge

### Added

* **Round-29 (2026-06-15) — §4.3 MDCT band-layout module
  (`band_layout`):** every band-walking step of the CELT decode chain
  (the §4.3.6 denormalization across 21 bands, the §4.3.7 inverse-MDCT
  input layout, the §4.3.4 per-band PVQ shape walk, the §4.3.4.4
  band-split recursion, the §4.3.5 anti-collapse pass) needs to map a
  band index to the half-open range of MDCT bins `[start, end)` it
  occupies, but the crate exposed only the per-band *counts*
  (`BAND_BINS_LM`), forcing each call site to recompute the prefix-sum
  offset by hand. The new `band_layout` module supplies the edge-form
  companion: `EBAND_EDGES_5MS` is the canonical LM=0 band-edge layout
  (the 22 cumulative MDCT-bin offsets `0..=100` whose consecutive
  differences are the RFC 6716 §4.3 Table 55 "2.5 ms / Bins" column),
  and `band_edge(band, lm)` / `band_bins(band, lm)` /
  `band_bin_range(band, lm)` / `coded_total_bins(start, end, lm)` are the
  derived offset / count / range / window-span accessors (all scaled by
  `1 << lm` per Table 55's published frame-size doubling). `band_edge`
  tolerates the terminal edge index `band == NUM_BANDS` (the exclusive
  end of the last band, `100 << lm`); the range accessors reject it.
  `coded_total_bins` rejects an inverted or over-run window. The bin
  counts are bit-identical to `BAND_BINS_LM`/`SHORT_FRAME_BAND_BINS`; a
  test pins the edge-form and count-form transcriptions of Table 55
  against each other so neither can drift. Exposed at the crate root:
  `EBAND_EDGES_5MS`, `band_edge`, `band_bins`, `band_bin_range`,
  `coded_total_bins`, `NUM_BAND_EDGES`. 16 new unit tests (edge shape /
  monotonicity / endpoints, LM=0 widths vs Table 55, `band_bins` vs
  `BAND_BINS_LM` for every LM, `band_edge` as the running prefix sum,
  range tiling without gaps/overlap, full-band + Hybrid + per-band
  decomposition of `coded_total_bins`, empty window, terminal-edge
  handling, out-of-range and inverted-window rejection). Lib test count
  434 → 450. Wall: RFC 6716 §4.3 Table 55
  (`docs/audio/opus/rfc6716-opus.txt` lines 5813–5870) only; pure
  spec-grounded derivation, no range-decoder interaction, no new numeric
  table beyond the Table 55 edges. No external library source consulted.

* **Round-28 (2026-06-14) — §4.3 frame-prefix decode driver
  (`decode_frame_prefix` → `FramePrefix`):** the individual CELT
  control-symbol decoders (header prefix, coarse energy, TF parameters,
  spread, caps, band boosts, initial reservations, band allocation) were
  each implemented and unit-tested in isolation, but nothing chained
  them in bitstream order. The new `frame_decode` module supplies that
  integration spine: `decode_frame_prefix(dec, coarse_state, lm,
  frame_bytes, stereo, start, end) -> Result<FramePrefix, Error>` walks
  RFC 6716 Table 56 (lines 5943–5985) from `silence` through the §4.3.3
  band-allocation fields, threading the reservation/boost budget between
  steps so every gate fires against the correct intermediate
  `ec_tell_frac()`: the initial reservation walk reads the post-spread
  `tell_frac`, the band-boost loop advances the decoder, and the
  trim/skip/intensity/dual gates are evaluated against the post-boost
  `tell_frac` and accumulated `total_boost` exactly as §4.3.3 specifies.
  `FramePrefix` carries every decoded control parameter plus the running
  budget state (`reservations`, `boosts`, `caps`) the §4.3.3
  reallocation pass will consume, and the decoder is left positioned at
  the Table 56 `fine energy` symbol. The coarse-energy state is mutated
  in place so inter-frame prediction carries across frames. Everything
  from `fine energy` onward (the reallocation pass with concurrent skip
  decoding, the fine/shape split, the residual PVQ loop, §4.3.5
  anti-collapse processing, finalize) remains a documented docs gap —
  RFC 6716 §4.3.3 and the clean-room narrative §2.7 defer the
  reallocation bisection and fine/shape split to the reference
  implementation — so the driver stops at that boundary. Exposed at the
  crate root as `decode_frame_prefix` / `FramePrefix`. 6 new tests
  (pure-CELT mono, stereo with stereo-reservation, Hybrid window,
  invalid-parameter rejection, tell_frac monotonicity, inter-frame
  state carry). Wall: RFC 6716 Table 56 + §4.3.3 +
  `docs/audio/celt/spec/celt-coarse-energy-and-allocation.md` §§2.1–2.7;
  every decoded field produced by an existing in-crate module. No
  external library source consulted.

* **Round-27 (2026-06-14) — §4.3.3 per-band interpolated allocation
  vector (`window_static_alloc_per_band_1_8th`):** the existing
  `find_static_alloc` search returns only the scalar window total at the
  chosen `(qlo, frac)` interpolation position; the §4.3.3 reallocation
  pass (RFC 6716 §4.3.3 lines 6431–6460, §2.7 outcome prose) needs the
  per-band breakdown. The new `window_static_alloc_per_band_1_8th(
  coding_start, bins_per_band, qlo, frac, channels, lm, out) -> bool`
  fills `out` with the per-band 1/8-bit static allocations at that grid
  position — `channels * N * interp_alloc(band, qlo, frac) << LM >> 2`
  per band, exactly as `band_static_alloc_1_8th` computes one cell. The
  top-column saturated exit (`qlo == NUM_Q-1`, `frac == 0`) is reachable
  via direct integer-column evaluation (a non-zero `frac` there is
  rejected, since the grid has no sub-column past the last column). The
  emitted vector is a faithful decomposition: `out.iter().sum()` equals
  the `window_static_alloc_1_8th` total (or the column-evaluator total at
  saturation), proven across a budget sweep that feeds each
  `find_static_alloc` outcome back into the per-band split. Computed via
  a scratch buffer so the documented "leaves `out` unchanged on
  rejection" contract holds even on a late overflow. Exposed at the
  crate root. 7 new tests (decomposition invariant, top-column
  reachability + non-zero-frac rejection, search-outcome round-trip,
  Hybrid window, input-validation rejections). Wall: RFC 6716 §4.3.3 +
  `docs/audio/celt/spec/celt-coarse-energy-and-allocation.md` §2.1/§2.7
  only.

* **Round-26 (2026-06-13) — §4.3.2 final per-band log-energy assembly
  (`band_energy`):** the new `band_energy` module combines the three
  additive §4.3.2 envelope steps — the §4.3.2.1 coarse f32 log-energies
  in `CoarseEnergyState`, the §4.3.2.2 fine Q14 corrections from
  `decode_fine_energy`, and the §4.3.2.2 finalize Q14 corrections from
  `finalize_extra_bits` — into one final per-band base-2 log-energy
  envelope, and bridges it onto the Q8 axis the §4.3.6 denormalization
  and `decode_band_shape` consume (the `multiply by 256 and round`
  step those modules previously documented as the caller's
  responsibility). `assemble_band_log_energy_f32` returns the f32
  envelope; `assemble_band_log_energy_q8` returns the rounded Q8
  integers (coarse `×256` round-to-nearest, fine/finalize Q14 `÷64`
  round-to-nearest); `log_energy_f32_to_q8` exposes the per-value
  bridge standalone. Per-channel assembly (stereo channel 1 from
  `energy[1]`) is supported. Constants `FINE_Q14_DENOM = 16384` and
  `Q14_TO_Q8_SHIFT = 6` pin the rescale. 10 unit tests cover the
  no-correction passthrough on both axes, fine/finalize additivity,
  Q14→Q8 round-to-nearest, out-of-range-channel `None`, and an
  end-to-end check that the assembled Q8 value drives the §4.3.6
  amplitude (`sqrt(2)` at `+1.0` log-2 step). Pure spec-grounded
  arithmetic; no range-decoder interaction, no new table.

## [0.1.8](https://github.com/OxideAV/oxideav-celt/compare/v0.1.7...v0.1.8) - 2026-06-12

### Other

- round-25 §4.3.2.1 ec_laplace_decode + coarse-energy decode (RFC 6716 Appendix A)
- round-24 §4.3.7 inverse MDCT + low-overlap window (RFC 6716)
- round-23 §4.3.4 → §4.3.6 single-band shape-decode orchestrator (RFC 6716)
- round-22 §4.3.6 band denormalization (RFC 6716)
- round-21 §4.3.2.1 e_prob_model Laplace-parameter table (RFC 6716)
- scrub pre-existing enumerated denial in hadamard.rs + CHANGELOG
- round-20 §4.3.4.4 PVQ band-split gating + recursion geometry (RFC 6716)
- drop release-plz.toml — use release-plz defaults across the workspace
- round-19 §4.3.4.3 spreading rotation chain (RFC 6716)
- round-18 §4.3.4.1 bits-to-pulses search + balance accumulator (RFC 6716)
- round-17 §4.3.4.2 PVQ codebook + per-band shape decoder (RFC 6716)
- round-16 §4.3.3 static-allocation search (RFC 6716)
- round-15 §4.3.3 Table 57 static-allocation table (RFC 6716)
- round-14 §4.3.3 §2.6 minimums + trim_offsets + Table 55 (RFC 6716)
- round-13 §4.3.3 initial-reservations budget walk (RFC 6716)
- round-12 §4.3.3 cache_caps50 + band-boost decode (RFC 6716)
- round-11 §4.3.4.5 Hadamard transform primitives (RFC 6716)

### Changed

* **Round-25 (2026-06-12) — coarse-energy module reshaped to the
  normative decode path (breaking):** `CoarseEnergyState` now carries
  `energy: [[f32; NUM_BANDS]; MAX_CHANNELS]` (per-channel base-2
  log-energies, the normative floating-point representation) instead
  of the former mono Q8 scaffold field `prev_q8`, and gains
  `reset()`. `decode_coarse_energy` gained the
  `(start, end, channels)` window/channel parameters and returns
  `Result<(), Error>` (the envelope lands in the state) instead of
  the former `Result<Vec<i16>, Error>` `NotImplemented` stub. The
  scaffold helper `apply_intra_prediction` is removed: it pinned a
  geometric-decay frequency-arm recursion that does not match the
  §4.3.2.1 filter inversion (`prev += (1 - beta) * q`, no decay on
  the accumulator) now implemented — and roundtrip-validated —
  inside `decode_coarse_energy` itself. `Error` gained the
  `InvalidParameter` variant for out-of-range `lm` / band-window /
  channel-count arguments.

### Added

* **Round-25 §4.3.2.1 `ec_laplace_decode` + coarse-energy decode
  (2026-06-12):** the crate's "lacks ec_laplace_decode recurrence"
  tail. RFC 6716 §4.3.2.1 delegates the Laplace decode recurrence and
  the coarse-energy walk to its own Appendix A reference listing
  (`laplace.c`, `quant_bands.c`), which is embedded in the RFC's text
  as a base64 tarball; the §A.1 extraction (SHA-1-verified against
  the value §A.1 prints) makes it part of the staged spec, so both
  routines are transcribed from it directly.

  `laplace::ec_laplace_decode(dec, fs0, decay)` (RFC 6716 Appendix A
  `laplace.c`): one 15-bit `ec_decode_bin` probe, the zero span
  (`fm < fs0`), the geometric magnitude walk (`fs * decay >> 15` per
  step with the `LAPLACE_MINP = 1` floor folded in), the uniform
  far-tail (`di = (fm - fl) >> 1` once the geometric part bottoms
  out; `LAPLACE_NMIN = 16` deltas guaranteed per direction), sign
  from the lower (negative) / upper (positive) half of each span,
  and the `ec_dec_update(fl, min(fl + fs, 32768), 32768)` commit.
  `RangeDecoder` exposes the crate-internal `dec_update` pairing and
  a new public `storage_bits()` (frame size in bits, the §4.3.2.1
  budget).

  `coarse_energy::decode_coarse_energy(dec, state, intra, lm, start,
  end, channels)` (RFC 6716 Appendix A `quant_bands.c`,
  `unquant_coarse_energy`): per band × channel (band-major,
  channel-minor), budget-keyed dispatch on `storage_bits() - tell()`
  — ≥ 15 bits → Laplace with `E_PROB_MODEL[lm][intra][band]` scaled
  `prob << 7` (Q8→Q15) / `decay << 6` (Q8→Q14); ≥ 2 → 2-bit zig-zag
  over `SMALL_ENERGY_ICDF = {2, 1, 0}` (`qi ∈ {0, ±1}`); ≥ 1 → one
  `{1,1}/2` bit (`qi ∈ {0, -1}`); else implicit `qi = -1` without
  touching the decoder — then the normative floating-point
  reconstruction `E[b] = coef * max(-9.0, E_prev[b]) + prev + q`,
  `prev += (1 - beta) * q` (the `max(-9.0, ·)` floor is §4.3.2.1's
  "prediction is clamped internally" sentence). Inter coefficients
  `PRED_COEF_Q15 = [29440, 26112, 21248, 16384]` / `BETA_COEF_Q15 =
  [30147, 22282, 12124, 6554]` (Appendix A `quant_bands.c`); intra
  `α = 0, β = 4915/32768` (§4.3.2.1 prose). Exposed at the crate
  root: `ec_laplace_decode`, `LAPLACE_LOG_MINP`, `LAPLACE_MINP`,
  `LAPLACE_NMIN`, `decode_coarse_energy`, `CoarseEnergyState`,
  `MAX_CHANNELS`, `PRED_COEF_Q15`, `BETA_COEF_Q15`,
  `SMALL_ENERGY_ICDF`.

  Validation: `tests/laplace_roundtrip.rs` carries a TEST-ONLY range
  encoder transcribed from RFC 6716 Appendix A `entenc.c` plus the
  Appendix A `ec_laplace_encode`, and inverts the decoder
  bit-for-bit: every `(prob, decay)` cell of `E_PROB_MODEL` (4 × 2 ×
  21) roundtrips a signed-value pattern with the encoder/decoder
  `tell()` trajectories equal at every symbol; the uniform far-tail
  clamp roundtrips at ±20000 (decoder lands on the encoder-committed
  clamped value); a pinned anchor stream
  (`[0x27, 0x14, 0x5D, 0xDA, 0xEE]` for `[0, 1, -1, 3, -7, 12, 0,
  -2]` at `(fs0, decay) = (9216, 8128)`) guards both coder halves
  against drift; full `decode_coarse_energy` roundtrips cover mono ×
  all four LM × both prediction modes, stereo with distinct
  per-channel errors and a below-floor history slot, the hybrid
  17..21 window, a 4-byte budget-starved frame crossing every
  fallback tier, and a 0..=24-byte storage sweep — all compared
  bit-exactly (f32 equality) against an independent evaluation of
  the reconstruction recursion. 11 new lib tests (Laplace recurrence
  bounds/determinism/budget accounting + the rewritten coarse-energy
  unit suite incl. the -9.0 floor and hybrid-window isolation) + 8
  integration tests. Lib test count 401 → 411; total 419.

* **Round-24 §4.3.7 inverse MDCT + low-overlap window (2026-06-11):**
  the MDCT-machinery tail of the decode chain. RFC 6716 §4.3.7 states
  the inverse MDCT "has no special characteristics" — `N` frequency
  samples in, `2*N` time samples out, scaling by `1/2` — and gives the
  basic (full-overlap) 240-sample Vorbis-derived window formula plus
  the low-overlap construction recipe ("zero-padding the basic window
  and inserting ones in the middle, such that the resulting window
  still satisfies power complementarity").

  `celt_window_f32(n, overlap)` evaluates
  `W(n) = sin((pi/2) * sin((pi/2) * (n + 1/2) / L)^2)`. The RFC's
  ASCII art leaves the placement of the square ambiguous; the staged
  data-only extractions `docs/audio/opus/tables/window120.csv` /
  `window240.csv` match the inner-square (Vorbis power-of-sine)
  reading to full printed precision at every sampled position and do
  not match the outer-square reading anywhere, so the inner-square
  reading is pinned. `build_window_half_f32(overlap)` emits the rising
  half (the staged tables' layout); `build_low_overlap_window_f32(n,
  overlap)` builds the `2*N`-sample synthesis window
  `[0 × (N-L)/2 | rise | 1 × (N-L) | fall | 0 × (N-L)/2]`, which
  satisfies the [PRINCEN86] power complementarity
  `w(i)^2 + w(i+N)^2 = 1` exactly at hop `N` and degenerates to the
  basic 240-sample window at `N = L` (`BASIC_WINDOW_LEN = 240`,
  `BASIC_WINDOW_HALF = 120`).

  `imdct_naive_f32(spectrum, out)` is the direct-form `O(N^2)` inverse
  with the literal §4.3.7 `1/2` scaling
  (`y(n) = (1/2) Σ_k X(k) cos((pi/N)(n + 1/2 + N/2)(k + 1/2))`, f64
  accumulation); `mdct_naive_f32(time, out)` is the forward companion
  with the `4/N` analysis normalization — the unique choice making the
  `1/2`-scaled inverse a unit-gain weighted-overlap-add round trip
  (§4.3.7 leaves the analysis side unconstrained; documented as a
  decoder-crate convention). `MdctSynthesis` is the streaming
  weighted-overlap-add state (§4.3.7.1 "output of the inverse MDCT
  (after weighted overlap-add)"): per `frame()`, IMDCT → synthesis
  window → overlap-add against the previous frame's saved tail → emit
  `N` samples; `reset()` zeroes the tail for the §4.5.2 decoder reset.
  Exposed at the crate root: `celt_window_f32`,
  `build_window_half_f32`, `build_low_overlap_window_f32`,
  `imdct_naive_f32`, `mdct_naive_f32`, `MdctSynthesis`,
  `BASIC_WINDOW_LEN`, `BASIC_WINDOW_HALF`.

  17 new unit tests pin: the window formula against five sampled
  staged `window120.csv` values (`n = 0, 29, 59, 89, 119`) and five
  sampled `window240.csv` values (`n = 0, 59, 119, 179, 239`) at
  `1e-7`; strict monotonicity of the rising half within `(0, 1]`;
  exact rising-half power complementarity
  (`W(n)^2 + W(L-1-n)^2 = 1`); the low-overlap segment structure at
  `(N=480, L=120)` (180 zeros, rise, 360 ones, fall, 180 zeros);
  degeneration to the basic 240-sample window at full overlap;
  hop-`N` power complementarity for `N ∈ {120, 240, 480, 960}` at
  `L = 120`; geometry rejection (`N = 0`, `L = 0`, `L > N`, odd
  padding); IMDCT/MDCT length-contract rejection; zero spectrum ⇒
  zero output; IMDCT of a basis vector equals the closed-form
  `1/2`-scaled cosine; IMDCT linearity; windowed-overlap-add perfect
  reconstruction (analysis window → MDCT → IMDCT → synthesis window →
  overlap-add, steady-state ≤ 1e-4) for both the full-overlap
  `N = 120` and the low-overlap `(N=240, L=120)` geometries; streaming
  `MdctSynthesis` equality with the offline overlap-add; and shape
  rejection + `reset()` semantics on the streaming state.

  Pure clean-room: the window formula, basic length, low-overlap
  recipe, output length, and inverse scaling are RFC 6716 §4.3.7
  narrative; the MDCT is a public textbook transform; the staged
  window CSVs are data-only extractions used as validators. Lib test
  count 384 → 401 (+17).

* **Round-23 §4.3.4 → §4.3.6 single-band shape-decode orchestrator
  (2026-06-10):** the simplest-case per-band decode chain — for a band
  whose `V(N, K)` codebook fits in 32 bits, so no §4.3.4.4 split is
  required — wired up as a fixed composition of the RFC-grounded
  primitives the prior rounds built. RFC 6716 §4.3.4 (lines 6462–6474)
  describes the chain: bits → pulses (§4.3.4.1) → codebook size
  (§4.3.4.2) → uniform index → vector → unit norm. The unit-norm shape
  is then transformed in §4.3 bitstream order by the §4.3.4.3 spreading
  rotation, the §4.3.4.5 time-frequency resolution change, and the
  §4.3.6 denormalization. `decode_band_shape(dec, n, k, spread,
  nb_blocks, tf_adjustment, log_energy_q8) -> Option<BandShape>` runs
  the chain: `decode_unit_shape` (§4.3.4.1/§4.3.4.2) → `apply_spread`
  (§4.3.4.3) → `apply_tf_resolution_change` (§4.3.4.5, skipped when
  `tf_adjustment == 0`) → `denormalize_band_in_place_f32` (§4.3.6).
  `BandShape { samples, k }` carries the denormalized MDCT-domain band
  samples plus the consumed pulse count `K`. `None` is returned when the
  PVQ decode fails (saturated codebook ⇒ caller must split per §4.3.4.4,
  `N == 0` with `K > 0`, a sticky range-decoder error, or an
  out-of-range index) or when the spreading / TF shape constraints are
  violated (`nb_blocks == 0`, a band length not divisible by
  `nb_blocks`, or a TF request exceeding the available Hadamard levels).
  The §4.3.4.4 split-gain band-split path and the stereo joint-coding
  path remain out of scope for the same docs-gap reason flagged in
  round 20 (the §4.3.4.4 prose defers the split-gain precision/PDF to
  the reference). Exposed at the crate root: `decode_band_shape`,
  `BandShape`.

  13 new unit tests pin: a `0xFF…`-seeded decode at `(N=4, K=3)`,
  no-spread / no-TF, energy `E_q8 = 512` (amplitude 2.0) yields a band
  whose L2 norm equals the amplitude (the §4.3.4.3/§4.3.4.5 passes
  preserve the unit norm, §4.3.6 scales it); zero energy (`E_q8 = 0`)
  yields a unit-norm band; an aggressive spread preserves the band
  energy; a `−1` TF resolution change (2 blocks × 4 samples) preserves
  the norm; a `+1` TF change (4 blocks × 2 samples,
  frequency-resolution-increase branch) preserves the norm; `N == 0`
  with `K > 0` returns `None`; a saturated codebook (`V(180, 180)`)
  returns `None` (caller must split); `nb_blocks == 0` returns `None`;
  an indivisible band length (`N = 6`, `nb_blocks = 4`) returns `None`;
  an oversized TF request (`tf = −2` on 2-sample sub-vectors) returns
  `None`; negative energy (`E_q8 = −512`, amplitude 0.25) attenuates the
  band to the sub-unity amplitude; `BandShape::k` round-trips the
  supplied pulse count; `K == 0` decodes the all-zero band (no
  pseudo-random fill — that is the separate gap'd §4.3.5 anti-collapse
  stage) and consumes no PVQ index (`V(N, 0) = 1`, `tell()` unchanged).

  Pure clean-room composition. Every step is an RFC 6716-grounded
  primitive from a prior round; the chain ordering follows the §4.3
  bitstream / decode order. No external library source consulted; no new
  numeric constant introduced. Lib test count 371 → 384 (+13).

* **Round-22 §4.3.6 band denormalization (2026-06-09):** the §4.3.6
  multiplicative pass that scales each PVQ-decoded unit-norm shape
  vector by `sqrt(2^(E_q8 / 256))` so the inverse MDCT consumes
  energy-correct MDCT-domain samples. RFC 6716 §4.3.6 specifies the
  step in a single prose sentence ("each decoded normalized band is
  multiplied by the square root of the decoded energy") and delegates
  the implementation entry point name only; the arithmetic follows from
  the §4.3.2.1 Q8 base-2 log-energy representation
  ([`CoarseEnergyState::prev_q8`]) plus the elementary identity
  `sqrt(2^E) = 2^(E/2)`. `log_energy_q8_to_amplitude_f32(log_energy_q8)`
  returns the per-sample amplitude factor (`2^(E_q8 / 512)`);
  `scale_band_f32` / `scale_band_in_place_f32` apply a precomputed
  amplitude; `denormalize_band_f32` / `denormalize_band_in_place_f32`
  combine the two for the per-band §4.3.6 step;
  `denormalize_bands_f32(shapes, log_energies_q8, out)` walks the full
  21-band envelope into a concatenated output buffer and
  `denormalize_bands_in_place_f32(samples, bins_per_band,
  log_energies_q8)` is the contiguous-buffer in-place variant.
  Constants `Q8_DENOM = 256.0`, `SQRT_Q8_DENOM = 512.0` pin the Q8
  fractional-bit count and the sqrt-amplitude divisor. Exposed at the
  crate root: `log_energy_q8_to_amplitude_f32`, `scale_band_f32`,
  `scale_band_in_place_f32`, `denormalize_band_f32`,
  `denormalize_band_in_place_f32`, `denormalize_bands_f32`,
  `denormalize_bands_in_place_f32`, `Q8_DENOM`, `SQRT_Q8_DENOM`.

  22 new unit tests pin: the Q8 unit constants (`Q8_DENOM = 256`,
  `SQRT_Q8_DENOM = 512 = 2 * Q8_DENOM`); `E_q8 = 0` yields amplitude
  1.0 (unit-energy identity); a single Q8 integer log-2 step scales
  amplitude by `sqrt(2)`; two integer log-2 steps double the
  amplitude; symmetric negative two-step halves it; multiplicative
  composition `A(E1+E2) = A(E1)*A(E2)` across a 7×5 grid;
  `scale_band_f32` scales each sample and rejects length mismatch
  while leaving `out` untouched; `scale_band_in_place_f32` matches
  the copying variant on the same input; per-band energy preservation
  invariant — the squared L2 norm of a denormalized unit-shape band
  equals the linear energy `2^(E_q8/256)` — across a 9-point
  energy sweep; `denormalize_band_f32` zero-energy identity;
  `denormalize_band_in_place_f32` agreement with the copying form;
  `denormalize_band_f32` length-mismatch rejection;
  `denormalize_bands_f32` 21-band walk in band order;
  `denormalize_bands_f32` length-mismatch rejections (wrong shape
  count, wrong output length); `denormalize_bands_in_place_f32` on
  the canonical LM=0 layout (sum of per-band bin counts =
  `100 << 0 = 100`) preserves the per-band energy invariant after
  scaling each unit-norm band by amplitude `sqrt(2)`;
  length-mismatch rejection leaves the input buffer untouched;
  band-ordering preservation under alternating energies; empty bands
  pass through without advancing the output cursor (the §4.3.4.4
  band-split leaf case); all-zero per-band energies leave the
  concatenated shape buffer unchanged.

  Pure clean-room derivation. The §4.3.6 prose is a single
  sentence; the arithmetic is elementary. No external library source
  consulted. Lib test count 349 → 371 (+22).

* **Round-21 §4.3.2.1 `e_prob_model` Laplace-parameter table
  (2026-06-08):** the 4 × 2 × 21 = 168-pair coarse-energy Laplace
  probability model, transcribed verbatim from
  `docs/audio/celt/tables/e_prob_model.csv` (staged 2026-06 from the
  IETF clean-room corpus, structural narrative at
  `docs/audio/celt/spec/celt-coarse-energy-and-allocation.md` §1.2).
  Exposed at the crate root as `E_PROB_MODEL[lm][intra][band]
  -> ProbDecay { prob, decay }` with the matching `prob_decay(lm,
  intra, band) -> Option<ProbDecay>` accessor that folds the
  `bool intra` flag onto the staged CSV's `0 = inter / 1 = intra`
  middle axis. Both `prob` and `decay` are Q8 unsigned bytes per the
  staged `e_prob_model.meta`. Constants `NUM_LM_FRAME_SIZES = 4`,
  `NUM_PREDICTION_TYPES = 2`, `PRED_INTER = 0`, `PRED_INTRA = 1`
  formalise the table's three axes. Eight unit tests pin the shape
  (`4 * 2 * 21 = 168` pairs), the four corner cells against the CSV,
  the accessor's `bool -> axis-index` mapping, the out-of-range
  `None` discipline, the absence of zero `prob` / zero `decay`
  entries (the staged CSV's smallest values, `prob = 21` and
  `decay = 6`, are pinned), and a `LM`-axis-shape regression
  sentinel. The `ec_laplace_decode` algorithm itself remains queued
  for a future round (the RFC 6716 §4.3.2.1 narrative gives only the
  Laplace-distribution shape, not the per-symbol decode recurrence).

* **Round-20 §4.3.4.4 PVQ band-split gating + recursion geometry
  (2026-06-07):** the §4.3.4.4 trigger ("maximum codebook size 32
  bits") and the recursive halving tree the higher-level band-decode
  walker traverses to reach leaf-PVQ sub-bands.
  `band_needs_split(n, k) -> bool` returns `true` iff `V(N, K)` would
  not fit in 32 bits (reusing `pvq::v_count`'s saturation flag);
  `split_dimensions(n) -> (N_lo, N_hi)` halves the band per the
  §4.3.4.4 "two sub-vectors of size N/2" rule, with the smaller half
  on the low index when `N` is odd; `max_split_levels(lm)` pins the
  `LM + 1` recursion cap with a defensive clamp at `MAX_LM = 3`;
  `BandSplitNode { Leaf { n }, Split { lo, hi } }` is the recursive
  tree descriptor with `total_n` / `leaf_count` / `depth` /
  `for_each_leaf` / `leaf_dims` walkers; `plan_band_split(n, k, lm)`
  descends until the leaf codebook fits in 32 bits or the
  `LM + 1` cap is hit. The quantized split-gain parameter that
  redistributes the relative L2 norm across the two halves is queued
  as a docs gap (the RFC 6716 §4.3.4.4 prose defers the precise
  precision/PDF to the reference). Exposed at the crate root:
  `band_needs_split`, `split_dimensions`, `max_split_levels`,
  `plan_band_split`, `BandSplitNode`, `MAX_LM`.

* **Round-19 §4.3.4.3 spreading rotation chain (2026-06-07):** the
  §4.3.4.3 N-D rotation by `theta = pi * g_r^2 / 4` applied to a
  unit-norm PVQ shape vector, with the `(pi/2 - theta)` pre-rotation
  for blocks of 8+ samples. `rotation_angle_f64(spread, n, k) -> f64`
  computes the angle from `g_r = N / (N + f_r * K)` with `Spread::None`
  collapsing to zero; `apply_2d_rotation(x_i, x_j, cos_theta,
  sin_theta) -> (f32, f32)` is the single 2-D `R(i, j)` primitive
  (`x_i' = cos*x_i + sin*x_j`, `x_j' = -sin*x_i + cos*x_j`);
  `apply_nd_rotation(samples, theta)` walks the §4.3.4.3 forward chain
  `R(x_0, x_1), R(x_1, x_2), ..., R(x_{n-2}, x_{n-1})` then the
  mirrored reverse chain "back and forth" per the spec ordering;
  `apply_nd_rotation_multi_block(samples, nb_blocks, theta)` runs the
  chain independently on each time block laid out interleaved as
  `samples[b + nb_blocks * i]` (the layout the §4.3.4.5 Hadamard
  routines already use); `apply_pre_rotation(samples, nb_blocks,
  theta)` gates on `nb_blocks > 1` AND per-block sample count ≥ 8,
  then applies the `(pi/2 - theta)` rotation to each stride-
  interleaved sub-sequence `S_k = { stride * n + k }` with
  `stride = round(sqrt(N/nb_blocks))` per the §4.3.4.3 "extra
  rotation" rule; `apply_spread(spread, samples, k, nb_blocks)` is
  the full §4.3.4.3 orchestrator (`Spread::None` is a no-op; L2 norm
  preservation is verified across the pass). Exposed at the crate
  root: `apply_2d_rotation`, `apply_nd_rotation`,
  `apply_nd_rotation_multi_block`, `apply_pre_rotation`,
  `apply_spread`, `rotation_angle_f64`,
  `EXTRA_ROTATION_MIN_BLOCK_SAMPLES`.

* **Round-18 §4.3.4.1 bits-to-pulses search + balance accumulator
  (2026-06-05):** the §4.3.4.1 per-band `K` search and the running
  1/8-bit balance accumulator that adjusts subsequent bands'
  targets. `bits_to_pulses_search(n, target_8th, cost_fn) ->
  BitsToPulses` picks the largest `K ∈ [0, K_SEARCH_CAP]` whose
  reported `cost_fn(n, k)` does not exceed `target_8th`. The
  §4.3.4.1 "rounding down on tie" rule is enforced implicitly by
  the cost-monotone-in-K property — the search advances upward and
  stops at the last `K` within budget. `BalanceAccumulator`
  maintains the running 1/8-bit balance; `adjusted_target(raw,
  divisor)` folds the share into a candidate target with
  round-toward-zero division and a non-negative clamp;
  `update(raw, bits_used)` adds the residue into the running
  balance. `bits_to_pulses_band_loop(band_n, band_target_8th,
  cost_fn) -> (Vec<BitsToPulses>, BalanceAccumulator)` chains the
  search across a band sequence with the §4.3.4.1 share divisors:
  `DEFAULT_BALANCE_DIVISOR = 3` for the general case,
  `SECOND_TO_LAST_BALANCE_DIVISOR = 2` for band `nbands - 2`, and
  `LAST_BALANCE_DIVISOR = 1` (whole balance) for the last band.
  `cost_log2_v_count_8th(n, k)` is the default closed-form cost
  estimator: the §4.1.5 `dec_uint(V(N, K))` worst-case cost in 1/8
  bits (`ceil(log2(V(N, K))) * 8`), with `K = 0` free and saturated
  codebooks returning `u32::MAX`. The cost-of-(N, K) function is
  decoupled and supplied by the caller, so the same orchestrator
  runs unchanged against the bit-exact per-(N, K) cost cache when
  the docs gap on that table closes. `K_SEARCH_CAP = 128` pins a
  deterministic worst-case on the inner loop. Exposed at the crate
  root: `bits_to_pulses_search`, `bits_to_pulses_band_loop`,
  `cost_log2_v_count_8th`, `BalanceAccumulator`, `BitsToPulses`,
  `DEFAULT_BALANCE_DIVISOR`, `SECOND_TO_LAST_BALANCE_DIVISOR`,
  `LAST_BALANCE_DIVISOR`, `EIGHTH_BITS_PER_BIT`, `K_SEARCH_CAP`.

  30 new unit tests pin: `V(N, 0)` is free at every N; hand-
  computed worst-case costs at `(N, K) ∈ {(1, 1), (2, 1), (2, 2),
  (3, 2)}` match the `ceil(log2(V)) * 8` estimator; cost is
  monotonically non-decreasing in K across a 8 × 12 grid (the
  property the search relies on); search at zero target picks
  `K = 0`; search at `N = 0` returns `K = 0` for every target;
  search at `N = 1`, target 8 walks the cost plateau (V(1, K) = 2
  for all K ≥ 1) up to `K_SEARCH_CAP`; search at sub-K1-cost
  target picks `K = 0`; search never overshoots the budget across
  a 8 × 200 grid; search picks the largest K within budget across
  the same grid; the K-search cap is reachable under a generous
  budget. Balance: fresh accumulator is zero; zero balance is the
  identity on target; positive balance adds the divisor share;
  negative balance debits the target; huge debit saturates to
  zero; `update` records the residue; `reset` zeros it;
  round-toward-zero division convention pinned at +7/3 ⇒ +2 and
  -7/3 ⇒ -2. Band loop: length mismatch ⇒ None; empty input
  ⇒ empty output + zero balance; single band uses
  `LAST_BALANCE_DIVISOR`; two bands use `(2, 1)` divisors in
  order; three bands use `(3, 2, 1)` in order — every hand-
  computed `(K, bits_used, balance)` triple is verified explicitly;
  band loop never overshoots any band's adjusted target over a
  5-band mixed-N grid; custom cost functions compose.

* **Round-17 §4.3.4.2 PVQ codebook + shape decoder (2026-06-04):**
  the §4.3.4.2 Pyramid Vector Quantizer codebook size `V(N, K)` and
  the per-band shape decoder. `v_count(n, k)` evaluates the §4.3.4.2
  recurrence `V(N, K) = V(N-1, K) + V(N, K-1) + V(N-1, K-1)` with
  base cases `V(N, 0) = 1` and `V(0, K) = 0` for `K > 0`. The carry-
  one-row implementation runs in `O(N · K)` time and `O(K)` memory
  with `u64` intermediates so the §4.3.4.4 32-bit codebook budget is
  enforced cleanly: results above `u32::MAX` saturate to
  `V_COUNT_SATURATION = u32::MAX` rather than wrap. `decode_index_to_pulses(
  index, n, k) -> Option<Vec<i32>>` runs the §4.3.4.2 per-position
  reconstruction loop on a caller-supplied index in `[0, V(N, K))`
  and returns the signed integer pulse vector whose absolute-value
  sum is exactly `K`. `decode_pulses(dec, n, k)` composes
  `dec_uint(V(N, K))` (§4.1.5) with `decode_index_to_pulses`; a
  sticky range-decoder error propagates as `None`. `normalize_to_unit_l2(
  pulses)` divides by the f64 L2 norm so the output `f32` vector
  lies on the unit hypersphere; the all-zero input degrades to
  all-zero output rather than producing NaN. `decode_unit_shape(
  dec, n, k)` is the convenience composition that returns the
  unit-norm `Vec<f32>` ready to feed the §4.3.4.3 spreading rotation.
  Exposed at the crate root: `v_count`, `decode_index_to_pulses`,
  `decode_pulses`, `normalize_to_unit_l2`, `decode_unit_shape`,
  `V_COUNT_SATURATION`.

  27 new unit tests pin: `V(0, 0) = 1`, `V(0, K > 0) = 0`,
  `V(N, 0) = 1`; hand-computed `V(N, K)` for `(N, K) ∈ {(1, 1) = 2,
  (1, 2) = 2, (2, 1) = 4, (2, 2) = 8, (3, 1) = 6, (3, 2) = 18,
  (4, 1) = 8, (4, 2) = 32}` from the §4.3.4.2 recurrence;
  `V(3, 4) = 66` vs `V(4, 3) = 88` (the recurrence is not symmetric
  in `N` ↔ `K`); the recurrence `V(N, K) = V(N-1, K) + V(N, K-1) +
  V(N-1, K-1)` holds across a 12 × 12 grid; monotonicity in `K`
  (fixed `N`) and in `N` (fixed `K`); `V(180, 180)` saturates to
  `V_COUNT_SATURATION`; the `K = 0` codeword is the unique
  all-zero vector regardless of `N` and reading a higher index is
  rejected; `N = 0` paired with `K > 0` is rejected; out-of-range
  indices (`V(2, 1) = 4` index 4, `V(3, 2) = 18` index 18) return
  `None`; `V(1, 1) = 2` produces `{+1, -1}` codewords; the
  `sum(|X|) == K` and `|X[j]| <= K` invariants hold for every
  index in every `(N, K)` with `N ≤ 6` and `K ≤ 5`; the index ↔
  codeword map is a bijection (no duplicate decoded vectors across
  every legal index for `N ≤ 5`, `K ≤ 4`); the decoded codeword
  set matches a brute-force enumeration of integer vectors with
  `sum |X| = K` for `N ≤ 3`, `K ≤ 3`; the (test-only) `v_column`
  helper matches `v_count` pointwise across a small grid;
  `decode_pulses` integrated with `RangeDecoder` produces a
  well-formed codeword (`sum(|X|) == K`, `|X[j]| <= K`);
  `K = 0` is a no-op on the range decoder (`tell()` does not
  regress) and returns the all-zero vector; `N = 0`, `K > 0`
  returns `None`; `decode_pulses` against a saturated codebook
  size returns `None`; `normalize_to_unit_l2` returns the all-zero
  vector for all-zero input, returns the input unchanged for the
  already-unit `[1, 0, 0, 0]`, and produces unit-L2-norm output
  for every codeword at `(N, K) ∈ [1, 4]²` (within `1e-5` f64
  tolerance); sign preservation on a mixed-sign input;
  `decode_unit_shape` composition matches `normalize_to_unit_l2 ∘
  decode_pulses` step-for-step on the same range-decoder seed;
  `decode_unit_shape` with `K = 0` returns the all-zero vector.

  Clean-room provenance: every step comes from RFC 6716 §4.3.4.2
  (`docs/audio/opus/rfc6716-opus.txt` lines 6504–6536). The
  recurrence, the base cases, the per-position reconstruction
  loop, and the final unit-L2-norm normalisation are all
  reproduced from the IETF text alone. The reference
  implementation source file the RFC delegates to is outside the
  workspace clean-room allow-list and was not consulted. Lib
  test count 241 → 268 (+27).

* **Round-16 §4.3.3 static-allocation search (2026-06-04):** the
  inner §4.3.3 allocation search the RFC describes as "linearly
  interpolating between two values of q (in steps of 1/64) to find
  the highest allocation that does not exceed the number of bits
  remaining" (RFC 6716 §4.3.3 lines 6227–6229). `find_static_alloc(
  coding_start, bins_per_band, channels, lm, budget_1_8th) ->
  Option<StaticAllocSearch { qlo, frac, total_1_8th }>` bisects the
  1/64-step interpolation grid in two phases: a coarse column scan
  over `q ∈ 0..=NUM_Q-1` for the largest qlo whose integer-column
  window total fits the budget, then a fine fractional scan over
  `frac ∈ 0..=INTERP_STEPS` for the highest sub-column position
  whose interpolated window total fits. The §4.3.3 "very low rates"
  zero-allocation exit (budget below the q=0 column) returns
  `StaticAllocSearch { qlo: 0, frac: 0, total_1_8th: 0 }`. The
  canonical upper-column-edge pin (`frac == INTERP_STEPS`) is
  evaluated as the qlo+1 integer column at frac=0 so the
  interpolated evaluator's `frac ∈ 0..INTERP_STEPS` contract stays
  intact, and so the search can reach the top column (`qlo ==
  NUM_Q - 1`) which the interpolated path rejects.

  A new internal helper `window_static_alloc_at_column_1_8th(
  coding_start, bins_per_band, q, channels, lm)` evaluates the
  §4.3.3 `channels * N * alloc << LM >> 2` formula directly at an
  integer column `q` (no interpolation), reachable for the top
  column the interpolated path rejects, and used by the coarse-
  phase bisection. Exposed at the crate root: `find_static_alloc`,
  `StaticAllocSearch`.

  Phase-1 monotonicity rests on the RFC Table 57 invariant
  `STATIC_ALLOC[band][q+1] >= STATIC_ALLOC[band][q]` (proven by
  the existing `rows_monotonic_in_q` test). Phase-2 monotonicity
  rests on the interpolation formula `((64-frac)*lo + frac*hi +
  32) / 64` being non-decreasing in frac whenever hi >= lo (the
  invariant Phase-1 inherits from rows_monotonic_in_q).

  11 new tests cover the saturated top-column case (huge budget
  pins to qlo=10, frac=0, total=200), the zero-budget exit (total =
  0 with no overrun), exact-column-match commitment with the
  highest-position contract (next-step strictly exceeds budget),
  fractional-bracket landing with overrun verification, search
  invariants across budgets 0..=210 (chosen total ≤ budget AND
  next-step strictly exceeds — unless saturated), the
  multi-band-window exact-match case (bands 0..=2 at q=5 sum 381),
  the Hybrid window starting at band 17 at q=9 (sum 184),
  invalid-input rejection (channels=0, lm=4, window overflow),
  budget-monotonicity (larger budget never decreases total), the
  upper-column-edge pin scenario, and dedicated coverage for the
  new `window_static_alloc_at_column_1_8th` reaching the top column
  (q=10) plus rejecting q ≥ NUM_Q.

  Clean-room provenance: every numeric value and every step comes
  from RFC 6716 §4.3.3 (`docs/audio/opus/rfc6716-opus.txt` lines
  6202–6229) and the clean-room narrative at
  `docs/audio/celt/spec/celt-coarse-energy-and-allocation.md`
  §2.7. No external library source was consulted.

* **Round-15 §4.3.3 Table 57 static-allocation table (2026-06-03):** the
  full CELT Static Allocation Table from RFC 6716 §4.3.3 (`STATIC_ALLOC:
  [[u8; 11]; 21]`) plus the per-band evaluator
  `band_static_alloc_1_8th(band, qlo, frac, channels, bins_per_channel,
  lm)` that folds the §4.3.3 formula `channels * N * alloc[band][q] <<
  LM >> 2` with the 1/64-step linear interpolation between adjacent
  quality columns. Companion `interp_alloc_1_32nd(band, qlo, frac)`
  exposes the interpolated 1/32-bit-per-bin coefficient on its own (so
  callers can compose it with non-default scaling). `window_static_
  alloc_1_8th(coding_start, bins_per_band, qlo, frac, channels, lm)`
  sums across a coded-band window for the static-allocation search
  driver. Table 57 is transcribed verbatim from the RFC body
  (`docs/audio/opus/rfc6716-opus.txt` lines 6234–6286) — unlike
  `e_prob_model` / `cache_caps50` / `LOG2_FRAC_TABLE`, the §4.3.3
  static-allocation matrix lives entirely inside the RFC, so no
  staging round was needed. Exposed at the crate root: `STATIC_ALLOC`,
  `NUM_Q = 11`, `INTERP_STEPS = 64`, `interp_alloc_1_32nd`,
  `band_static_alloc_1_8th`, `window_static_alloc_1_8th`. 13 new
  tests cover the table shape (21 × 11), the q=0 all-zero column, the
  q=10 endpoints (200 saturation through band 7, then descending to
  104 at band 20), per-row monotonicity in q, interp anchor (frac=0
  recovers lower column) + bracket inclusion + monotonic frac (when
  the row is rising), the §4.3.3 hand-checked evaluations at
  (band 0, q=5, channels=1, N=4, LM=0) and stereo / LM=1 doublings,
  out-of-range rejection on channels / lm / band / qlo / frac, window
  sum over two adjacent bands and over the four-band Hybrid window at
  q=9 (cells 63, 56, 45, 20), and the interp half-step rounding
  constants.

* **Round-14 §4.3.3 §2.6 minimums + trim_offsets + Table 55 (2026-06-03):**
  the per-band hard-minimum shape allocation `compute_thresh` and the
  per-band trim-derived offset `compute_trim_offsets` (RFC 6716 §4.3.3
  lines 6431–6460), plus the full §4.3 Table 55 MDCT-bin layout as
  `BAND_BINS_LM[lm][band]` (`[[u32; 21]; 4]`, indexed by `LM ∈ 0..=3`
  and band `0..=20`) and the `SHORT_FRAME_BAND_BINS` LM=0 column the
  §2.6 trim_offsets prose explicitly cites. The §2.6 hard-minimum is
  `thresh[band] = max((24 * N[band]) / 16, 8 * channels)` in 1/8-bit
  units, the lower bound being "one bit per channel" and the bin term
  being "48 128th bits per MDCT bin". The §2.6 trim_offset for the
  i-th coded band is `((alloc_trim - 5 - LM) * channels *
  SHORT_FRAME_BAND_BINS[coding_start + i] * (window_len - i) *
  (1 << LM) * 8) / 64`, then `-= 8 * channels` when the band has only
  one MDCT bin per channel — the §2.6 prose "width 1 bands receive
  greater benefit from the coarse energy coding" downward adjustment.

  Both helpers operate on the caller-supplied coded-band window
  (`bins_per_band.len() == coding_end - coding_start`); the absolute
  band index used to index `SHORT_FRAME_BAND_BINS` is
  `coding_start + i`, so Hybrid mode (`coding_start = 17`) picks up
  the correct LM=0 reference cells (the §4.3 / §2.6 distinction
  between window-relative and absolute band index that the §2.6
  prose glosses over).

  Exposed at the crate root: `compute_thresh`, `compute_trim_offsets`,
  `BAND_BINS_LM`, `SHORT_FRAME_BAND_BINS`, `EIGHTH_BIT_QUANTUM = 8`,
  `NUM_LM = 4`. 16 new tests cover Table 55 row sums (`100 << lm`),
  the per-LM doubling pattern, Table 55 spot checks at every regime
  boundary (1-bin / 2-bin / 4-bin / 6-bin / 8-bin / 12-bin / 18-bin /
  22-bin bands), `compute_thresh` mono + stereo lower-bound vs
  bin-term regime splits at LM=0 + LM=3, `compute_trim_offsets`
  default-trim (alloc_trim=5) zero-offset + width-1 adjustments mono
  + stereo, `compute_trim_offsets` worked examples at alloc_trim=10
  mono LM=0, symmetry around alloc_trim=5, Hybrid window
  (coding_start=17) absolute-index lookups, and invalid-input
  rejection across alloc_trim, lm, channels, window over-run, and
  length-mismatch corners.

  Clean-room provenance: every numeric value and every formula comes
  from RFC 6716 §4.3 / §4.3.3 (`docs/audio/opus/rfc6716-opus.txt`)
  and the clean-room narrative at
  `docs/audio/celt/spec/celt-coarse-energy-and-allocation.md` §2.6.
  No external library source was consulted.

* **Round-13 §4.3.3 initial-reservations budget walk (2026-06-02):**
  the chained §4.3.3 / clean-room narrative §2.5 budget walk that
  takes `(frame_bytes, ec_tell_frac, is_transient, lm, stereo,
  coded_bands)` and emits an `InitialReservations` carrier with the
  `total_initial` budget, the four `*_rsv` 1/8-bit reservations
  (anti-collapse, skip, intensity, dual-stereo), the running `total`
  budget at the band-boost loop's entry point, and the threaded
  `coded_bands` / `stereo` flags. `compute_initial_reservations` runs
  the four §2.5 steps in fixed order: `total = frame_bytes*64 -
  ec_tell_frac - 1`; `anti_collapse_rsv = 8` iff transient AND `LM >
  1` AND `total >= (LM+2)*8`, with `total >= 0` clamp; `skip_rsv = 8`
  iff `total > 8`; stereo intensity_rsv (via `LOG2_FRAC_TABLE`); and
  `dual_stereo_rsv = 8` iff stereo AND `total > 8` after intensity.
  `InitialReservations::gates_for_band_allocation(ec_tell_frac_now,
  total_boost)` synthesises the `BandAllocationGates` the existing
  `decode_band_allocation` orchestrator needs, including the §4.3.3
  trim gate `ec_tell_frac() + 48 <= total_initial - total_boost`
  that consumes the band-boost loop's `total_boost` accumulator.

  Exposed at the crate root: `compute_initial_reservations`,
  `InitialReservations`, `RSV_BIT_8TH = 8`, `RSV_INITIAL_SLACK_8TH =
  1`. The walk is purely arithmetic — it does not consult the range
  decoder, so a caller running its own step-by-step §4.3.3
  accounting can drop this in without altering `ec_tell_frac()`
  trajectory.

  Defensive corners: `ec_tell_frac` larger than the raw frame budget
  yields a negative `total_initial` and zero reservations across the
  board; `lm > 3` saturates to `lm = 3` for the anti-collapse gate;
  the i32 budget arithmetic uses an i64 multiply to keep a
  pathological `frame_bytes` near `u32::MAX` from wrapping.

  20 new unit tests pin: `RSV_BIT_8TH = 8` and `RSV_INITIAL_SLACK_8TH
  = 1` constants; high-rate stereo 20 ms transient fires every
  reservation (anti-collapse + skip + intensity = 36 + dual = 8); mono
  transient fires anti-collapse + skip but never intensity or dual;
  non-transient skips anti-collapse regardless of LM/budget; `LM ∈
  {0, 1}` blocks the anti-collapse gate; the `total >= (LM+2)*8`
  budget gate is exact at LM=2 (threshold 32, accepts `total =
  32`, rejects `total = 31`); LM clamp at `lm > 3` saturates to 3;
  the skip gate's `total > 8` boundary at LM=0 non-transient
  (accepts `total = 9`, rejects `total = 8`); very-low-rate budget
  (`total_initial = 5`) drops every reservation; intensity drops
  when budget cannot cover `LOG2_FRAC_TABLE[21] = 36`; the
  dual-stereo `> 8` boundary at LM=0 non-transient stereo 4-band
  (accepts `total = 9`, rejects `total = 8`); the `total =
  total_initial - total_reserved()` identity across a (frame,
  tell, transient, lm, stereo, coded_bands) grid (skipping cases
  where the anti-collapse clamp engaged); `ec_tell_frac` larger
  than the frame budget gives all-zero reservations defensively;
  `gates_for_band_allocation` fires every gate at low `ec_tell_frac`
  and zero `total_boost`; a `total_boost` large enough to push the
  trim RHS below `ec_tell_frac + 48` gates trim off (and only trim);
  a mono frame gates intensity + dual off regardless of
  `total_boost`; an intensity reservation dropped during the walk
  (budget tight) gates intensity off in the band-allocation gates;
  a dual reservation dropped (boundary case) gates dual off; and a
  composition smoke test stitches the walk to a live
  `RangeDecoder::tell_frac()` after a single decoded symbol.

  No external library source consulted. Every step is transcribed
  from the clean-room narrative at
  `docs/audio/celt/spec/celt-coarse-energy-and-allocation.md` §2.5
  (which paraphrases RFC 6716 §4.3.3) and from RFC 6716 §4.3.3
  itself at `docs/audio/opus/rfc6716-opus.txt`. Lib test count 178 →
  198 (+20).

* **Round-12 §4.3.3 `cache_caps50` + band-boost decode (2026-06-01):**
  the §4.3.3 per-band maximum-allocation `cap[]` machinery and the
  matching band-boost dynalloc-logp loop. `CACHE_CAPS50: [[u8; 21]; 8]`
  reproduces the 168-entry Feist-facts table now staged at
  `docs/audio/celt/tables/cache_caps50.csv`, indexed as
  `CACHE_CAPS50[2*LM + stereo][band]`. `compute_band_caps(lm, stereo,
  channels, bins_per_band, caps)` applies the §4.3.3 conversion
  `cap = (cache.caps[i] + 64) * channels * N / 4` (RFC 6716 line
  6310), with i16 saturation in the unlikely overflow corner and
  defensive rejection of `lm > 3` / `channels ∉ {1,2}` / length
  mismatches. `decode_band_boosts(dec, start, end, bins_per_band,
  caps, total_bits)` runs the §4.3.3 dynalloc loop (RFC 6716 lines
  6339–6360) literally: per-band quanta `min(8*N, max(48, N))`,
  starting `dynalloc_logp = 6` falling to `1` mid-band on the first
  accepted boost and stepping down at-most one notch per
  boosted-band (clamped at the §4.3.3 floor of 2), with the §4.3.3
  loop guard `tell + dynalloc_loop_logp < total_bits + total_boost
  && boost < cap[band]`. `BoostResult { boost, total_boost,
  total_bits_remaining }` packages the per-band boosts plus the
  `total_boost` accumulator the §4.3.3 alloc-trim gate consumes
  (`ec_tell_frac() + 48 <= total_bits - total_boost`). The §4.3.3
  "at very low rates ... inner loop may not run even once" path is
  exercised explicitly (`total_bits` below the initial guard ⇒ zero
  boosts emitted, range decoder untouched). Closes the
  `cache_caps50` docs-gap blocker previously flagged in
  `bit_allocation` module docs.

  9 new unit tests pin: `CACHE_CAPS50` layout (8 rows × 21 bands)
  matches the staged CSV with spot-checks at corners (rows 0/7,
  bands 0/8/20); `compute_band_caps` applies the §4.3.3
  `(cache+64)*ch*N/4` formula bit-exactly at LM=2 mono; stereo
  correctly doubles via `channels` for both low-band (cache=224) and
  mid-band (cache=240) rows; malformed inputs (LM>3, channels∉{1,2},
  length mismatch, caps > NUM_BANDS) cleanly return false; the
  band-boost low-rate path emits zero boosts and does not touch the
  decoder; a one-biased stream (`0xFF` buffer) lands at least one
  boost with sum equal to `total_boost`; the cap ceiling clamps a
  band's boost to ≤ `cap[band]`; malformed inputs return None; and
  the quanta formula `min(8*N, max(48, N))` divides per-band boosts
  exactly for `N ∈ {1, 4, 6, 8, 16, 32, 64}` (expected quanta
  `{8, 32, 48, 48, 48, 48, 64}`).

* **Round-11 §4.3.4.5 Hadamard-transform primitives (2026-05-31):** the
  three pure helpers the §4.3.4.5 TF-resolution-change step needs once
  the per-band shape vectors come on-line. `walsh_hadamard_inplace`
  runs the orthonormal radix-2 forward Walsh–Hadamard transform in
  natural (Hadamard) order, with per-level `1/√2` scaling so the
  matrix is orthonormal and the L2 norm is preserved.
  `walsh_hadamard_sequency_inplace` runs the same transform in
  sequency (Walsh) order: the natural-order butterfly cascade
  followed by the textbook `bit_reverse(gray(s))` permutation that
  places the zero-sequency (DC) bin at output index 0 and the
  maximum-sequency bin at output index `2^levels - 1`. This is the
  variant the §4.3.4.5 prose calls for in the time-resolution-
  increase branch ("the decoder uses the 'sequency order' because
  the input vector is sorted in time"). `apply_tf_resolution_change`
  orchestrates the two over an interleaved `nb_blocks × subvec` band
  layout: `tf_adjustment < 0` ⇒ sequency-ordered WHT per sub-vector
  (time-resolution increase); `tf_adjustment > 0` ⇒ natural-order WHT
  across the interleaved blocks (frequency-resolution increase);
  `tf_adjustment == 0` is a no-op. Returns `false` and leaves the
  band unchanged when the shape constraints are violated (non-power-
  of-two block count or sub-vector length, or a request exceeding
  the available WHT levels in either direction).

  11 new unit tests pin: natural-order WHT of `[1,0,0,0]` yields the
  constant `0.5` row at N=4 (each row of the natural Hadamard matrix
  starts with `+1`); natural-order WHT of `[1,1,1,1]` yields
  `[2, 0, 0, 0]` (DC at sequency-0 bin under the natural ordering
  because the natural Hadamard matrix row 0 is the all-ones row);
  applying the WHT twice is identity within `1e-5` (orthonormal
  involutivity at N=8); L2 norm preserved at N=16; sequency-ordered
  WHT puts a constant signal in bin 0 (sequency-DC) and a maximum-
  sign-alternation signal in bin N-1 (highest sequency); `tf=0` is
  a strict no-op; `tf=-2` on a 2-block × 4-sample band with both
  blocks `[1,1,1,1]` produces `[2,0,0,0]` per sub-vector; `tf=+2`
  on a 4-block × 1-sample band with all-ones across the blocks
  produces `[2,0,0,0]` across blocks (natural-order DC); shape
  rejections for non-divisible band length, non-power-of-two
  sub-vector length, oversized `|tf_adjustment|`, and non-power-of-
  two block count; the internal `bit_reverse(gray(s))` permutation
  matches a hand-computed N=4 table.

  Normalization choice (`HADAMARD_LEVEL_SCALE = 1/√2`) is documented
  in `src/hadamard.rs` as a decoder-side decision because RFC 6716
  §4.3.4.5 is silent on the per-level scaling. Chosen to keep the
  unit-norm band shape vectors invariant across TF resolution
  changes so the §4.3.6 denormalization step (which multiplies by
  `sqrt(energy)`) sees the same shape regardless of `tf_adjustment`.
  Swap to `1.0` (unscaled butterfly) if a future `opusdec` trace
  shows the reference does no normalization at all.

  Pure clean-room derivation: the Walsh–Hadamard transform is
  textbook material that predates CELT by decades (Hadamard 1893,
  Walsh 1923). The radix-2 butterfly cascade was written from first
  principles against the matrix definition `H_2 = [[1,1],[1,-1]]`,
  `H_{2n} = H_2 ⊗ H_n`; no external library source consulted. The
  sequency-order permutation `bit_reverse(gray(s))` is the standard
  result from any DSP textbook covering the Walsh transform.

  Lib test count 158 → 169 (+11).

## [0.1.7](https://github.com/OxideAV/oxideav-celt/compare/v0.1.6...v0.1.7) - 2026-05-30

### Other

- round-10 §4.3.3 stereo reservation: LOG2_FRAC_TABLE + intensity_rsv + reserve_stereo (RFC 6716)
- round-9 §4.3.7.1 post-filter + §4.3.7.2 de-emphasis (RFC 6716)

### Added

* **Round-10 §4.3.3 stereo reservation helpers (2026-05-30):**
  the `LOG2_FRAC_TABLE` numeric constant + the two pure-arithmetic
  helpers that drive the §4.3.3 intensity-stereo and dual-stereo
  reservation gates. `LOG2_FRAC_TABLE: [u8; 24]` holds the
  conservative `log2(n)` in 1/8-bit units, indexed by `coded_bands ∈
  0..=23`; values come from the Feist-facts CSV at
  `docs/audio/celt/tables/log2_frac_table.csv` and are documented in
  the clean-room narrative §2.5 at
  `docs/audio/celt/spec/celt-coarse-energy-and-allocation.md`.
  `intensity_rsv(coded_bands, stereo, total_8th_bits) -> u32`
  returns the §4.3.3 intensity reservation in 1/8 bits — the
  `LOG2_FRAC_TABLE[coded_bands]` lookup when stereo + budget covers
  it, zero otherwise (mono frames, empty band ranges,
  out-of-table band counts, or budget too small per "if intensity_rsv
  > total, set it to 0"). `reserve_stereo(coded_bands, stereo,
  total_8th_bits) -> (u32, i32, u32)` runs the full two-step
  reservation in §4.3.3 order (intensity_rsv first, then
  dual_stereo_rsv if `total > 8` after intensity), returning
  `(intensity_rsv, total_after, dual_stereo_rsv)`. 16 new unit tests
  pin: `LOG2_FRAC_TABLE` has exactly 24 entries; spot-checks against
  the §2.5 narrative (`[0]=0`, `[1]=8`, `[2]=13`, `[3]=16`,
  `[16]=33`, `[23]=37`); the table is monotone non-decreasing; every
  entry sits between `floor(log2(n))*8` and `log2(n)*8 + 8` (the
  conservative-rounding bounds); `intensity_rsv` returns zero for
  mono regardless of band/budget combinations; zero band range
  returns zero; out-of-range band counts (`24, 25, 100, u32::MAX`)
  fall back to zero defensively; stereo with sufficient budget
  returns `LOG2_FRAC_TABLE[coded_bands]` for every legal value 1..=23;
  budget-tight at the §4.3.3 equality boundary (e.g. 21 bands needs
  36 → budget 35 drops, budget 36 keeps, budget 100 keeps); hybrid
  4-band CELT reserves 19 1/8-bits; `reserve_stereo` on mono is
  passthrough; large stereo budget reserves both intensity and dual
  (36 + 8 = 44 of total subtracted for 21-band CELT); tight stereo
  budget at the 44-budget boundary reserves only intensity, +1 budget
  flips dual on; under-budget for intensity drops it but dual still
  considers the remainder; empty band range + stereo skips intensity
  but reserves dual; `reserve_stereo`'s intensity output agrees with
  `intensity_rsv` across a (band, budget, stereo) grid.

  No external library source consulted. The clean-room narrative at
  `docs/audio/celt/spec/celt-coarse-energy-and-allocation.md` §2.5
  describes the §4.3.3 stereo reservation step in algebraic form;
  the numeric `LOG2_FRAC_TABLE` values come from the Feist-facts CSV
  extract at `docs/audio/celt/tables/log2_frac_table.csv` (24 entries
  of 1/8-bit units, unsigned byte). Lib test count 142 → 158 (+16).

## [0.1.6](https://github.com/OxideAV/oxideav-celt/compare/v0.1.5...v0.1.6) - 2026-05-29

### Other

- round-8 §4.3.4.3 spreading parameter + Table 56 / Table 59 (RFC 6716)
- round-7 §4.3.2.2 fine-energy refinement + finalize step (RFC 6716)
- scrub external-name disclaimer (clean-room hygiene)
- round-6 §4.3.4.5 time-frequency change: per-band tf_change + gated tf_select + Tables 60–63 (RFC 6716)
- round-5 §4.3.3 bit-allocation fields: alloc.trim / skip / intensity / dual (RFC 6716)
- round-4 coarse-energy scaffold: 21-band layout + intra prediction filter + DOCS GAP (RFC 6716 §4.3.2.1)
- round-3 frame header: silence/post-filter/transient/intra prefix + deferred anti-collapse (RFC 6716 §4.3, §4.3.5, §4.3.7.1)
- round-2 entropy primitives: ec_decode_bin / ec_dec_icdf / ec_tell_frac (RFC 6716 §4.1.3.1, §4.1.3.3, §4.1.6.2)
- round-1 bootstrap: bit-exact CELT/SILK range decoder (RFC 6716 §4.1)
- orphan rebuild: clean-room scaffold post 2026-05-20 audit

### Added

* **Round-9 post-filter + de-emphasis (2026-05-30):** RFC 6716
  §4.3.7.1 + §4.3.7.2, the last two pipeline stages between the
  inverse MDCT and the final PCM output. The post-filter contributes
  the three §4.3.7.1 tap shapes in both f32 (`POST_FILTER_TAPS_F32`)
  and Q15 fixed-point (`POST_FILTER_TAPS_Q15`); the gain
  reconstruction `G = 3*(gain+1)/32` in f32 (`gain_f32`) and exact
  Q15 (`gain_q15= 3*(gain+1)*1024`); a per-sample evaluator
  `filter_sample_f32(x, history, period, gain, tapset)` of the
  §4.3.7.1 recursion
  `y(n) = x + G*(g0*y(n-T) + g1*(y(n-T+1)+y(n-T-1)) + g2*(y(n-T+2)+y(n-T-2)))`;
  and an in-place slice variant `apply_post_filter_f32(out,
  prev_output, period, gain_index, tapset)` that carries the
  previous-frame's filtered tail through `prev_output` so the
  recursive part stays continuous across frame boundaries.
  Defensive corners: out-of-range tapsets clamp to the last valid
  entry; pitch periods below 15 clamp to `POST_FILTER_PERIOD_MIN`;
  past samples that lie before `history` are treated as zero, so
  the startup transient degrades to passthrough rather than reading
  out of bounds. 19 new unit tests pin: each of the three tap rows
  matches the RFC's decimal listing to f32 precision; the Q15 rows
  match `round(f32 * 32768)` exactly (with a documented ±1 ULP
  discrepancy on one entry due to the RFC's truncation of the
  underlying ratio); `g0 + 2*g1 + 2*g2 ≈ 1.0` (the unity-gain-at-
  pitch property each tapset relies on); tapset and Q15 lookup
  saturation; `gain_f32` matches `3*(gain+1)/32` across every legal
  raw index plus the corner cases `gain=0 ⇒ 0.09375` and `gain=7 ⇒
  0.75`; `gain_q15` matches `round(gain_f32 * 32768)` exactly with
  hand-checked corners; the per-sample evaluator returns `x`
  unchanged at `G=0` (the gain-transition crossfade corner); empty
  history degrades to passthrough; single-impulse history at the
  centre tap position contributes exactly `G * g0`; symmetric
  impulse pairs at `T±1` and `T±2` pick up the `2*G*g1` and `2*G*g2`
  lobe contributions; zero history with non-zero input is
  passthrough for every tapset and gain; the slice variant's
  startup-passthrough is held for `n < T-2`; the period bounds
  match the §4.3.7.1 "between 15 and 1022 inclusive" prose; the
  period clamp produces identical output for `period=0` and
  `period=15`. The de-emphasis filter contributes a single-pole IIR
  state struct `Deemphasis { last_y }` carrying `y(n-1)` across
  calls; `step` / `apply_in_place` / `apply` / `reset` methods; a
  one-shot convenience wrapper `deemphasize_in_place_f32`; the spec
  coefficient `ALPHA_P_F32 = 0.8500061035` and its Q15 form
  `ALPHA_P_Q15 = 27853`. 14 new unit tests pin: the f32 / Q15
  coefficients match the RFC decimal; default state is zero; an
  impulse produces the expected geometric decay
  `y(n) = α_p^n`; zero input + zero state stays zero; a DC input
  converges to the steady-state `1/(1-α_p) ≈ 6.667`; running the
  filter on two halves with state-carry matches running it on the
  joined buffer one-shot (the cross-frame continuity invariant);
  `step` and `apply_in_place` produce identical results on the same
  input; `apply` writes only to the destination slice; length
  mismatch panics; reset zeroes the state; the convenience wrapper
  matches the stateful filter; the response stays finite under
  bounded input.

  No external library source consulted. The §4.3.7.1 prose gives
  the full mathematical recursion and the three tap shapes as
  explicit decimals; §4.3.7.2 prints the single-pole IIR in
  algebraic form and `alpha_p` as a decimal. Both stages therefore
  close against the RFC text alone; the source files the RFC
  normatively delegates to sit outside the workspace clean-room
  allow-list and were not consulted.

* **Round-8 spreading parameter (2026-05-29):** RFC 6716 §4.3.4.3
  decoder for the `spread` scalar that sits between the global
  `tf_select` flag and the §4.3.3 dynamic-allocation phase in
  Table 56 order. `decode_spread(dec)` reads the §4.3.4.3 spread
  field with PDF `{7, 2, 21, 2}/32` via the §4.1.3.3 ICDF path
  (cumulative `[7, 9, 30, 32]`, ICDF `[25, 23, 2, 0]`, ftb=5) and
  returns one of the four `Spread` variants `{None, Light, Normal,
  Aggressive}` in raw-value order (`spread = 0..=3`). `Spread::f_r()`
  is the Table 59 lookup: `None` (`spread=0`, no rotation),
  `Some(15)` / `Some(10)` / `Some(5)` for `spread = 1 / 2 / 3`.
  `rotation_gain_ratio(spread, n, k)` returns the closed-form
  `g_r = N/(N + f_r*K)` rotation gain as a `(num, den)` unsigned-
  integer pair so the PVQ caller can pick its own fixed-point
  representation; `rotation_gain_squared_ratio` returns the same
  ratio squared (u64 per term) to feed the `theta = pi * g_r^2 / 4`
  rotation-angle computation. `pre_rotation_stride(n, nb_blocks)`
  returns the `round(sqrt(N/nb_blocks))` interleave stride for the
  §4.3.4.3 extra rotation by `(pi/2 - theta)` applied before the
  main rotation when each time block represents at least 8 samples
  (rounding direction round-half-up — the canonical interpretation
  of unqualified `round()` notation in IETF prose). 14 new unit
  tests cover: every `Spread` variant round-trips through
  `as_u8`/`from_u8`; `f_r` matches Table 59 row-by-row; the
  `DEFAULT_SPREAD` constant is `Spread::Normal` (the bulk-probability
  case at 21/32); the ICDF entries match the PDF cumulative
  reconstruction (sum = ft = 32, per-cell mass `{7, 2, 21, 2}`,
  monotonic descent, terminator-zero); `decode_spread` is total
  (every single-byte input produces one of the four legal variants,
  never panics); the rotation-gain identity for `Spread::None` is
  exactly `(0, 1)`; `rotation_gain_ratio` matches the closed-form
  `N / (N + f_r * K)` at hand-computed values for each non-identity
  spread; the squared form matches the pair-wise square; empty band
  (`N = 0`) collapses to `(0, 1)` defensively; `K = 0` is the unit
  ratio `(N, N)`; saturating arithmetic handles `u32::MAX` inputs
  without overflow; the pre-rotation stride is `None` below 8
  samples per block, `None` for `nb_blocks <= 1`, `None` for empty
  bands, matches `round(sqrt(per_block))` at spot-checked values
  (`per_block = 32/16/64/100`), the half-up tie-break is applied
  consistently, and the returned stride is never zero.

  This is decoder-side only. The 2-D rotation `R(i, j)` loop and
  the `(pi/2 - theta)` pre-rotation are PVQ-shape-decoder work
  (RFC 6716 §4.3.4.3 final paragraph); they sit on the per-band
  codevector vector and are queued for the band-decode round. The
  encoder-side §5.3.7 `spreading_decision` derivation is irrelevant
  on the decode side and explicitly out of scope.

  This commit also scrubs three pre-existing module docstrings
  (`bit_allocation.rs`, `coarse_energy.rs`, `fine_energy.rs`) that
  named the spec-delegation target source files inherited verbatim
  from RFC 6716 §4.3.2.1 / §4.3.2.2 / §4.3.3 prose. The RFC names
  the delegation targets in its normative text, but per the
  workspace clean-room policy the agent-authored module docstrings
  rephrase the delegation as "a source file outside the workspace
  clean-room allow-list" instead. The behaviour and public API are
  unchanged.

* **Round-7 fine-energy refinement (2026-05-29):** RFC 6716 §4.3.2.2
  decoder for the second of CELT's three-step coarse-fine-fine
  energy-envelope strategy. The fine step is purely a raw-bit channel
  (no Laplace decoder, no `e_prob_model` table) so it is implementable
  without consulting the source files that the §4.3.2.1 prose
  delegates to. `decode_fine_energy_band(dec, b_bits)` reads exactly
  `b_bits` raw bits, forms `f ∈ [0, 2^b_bits)`, and returns the
  closed-form Q14 correction `(2f+1) * 2^(13-b_bits) - 2^13`
  (derivation from the spec's `(f+1/2)/2^B - 1/2`).
  `decode_fine_energy(dec, &[u32; 21])` walks the full envelope.
  `fine_correction_q14` / `fine_correction_qn` expose the closed-form
  arithmetic standalone for encoders and test scaffolding (the Qn
  variant uses round-half-up arithmetic so callers at low precision
  get the nearest-representable answer rather than truncation).
  `finalize_extra_bits(dec, priorities, coded_bands, channels, budget)`
  walks the §4.3.2.2 finalize step: leftover raw bits are spent ≤ 1
  per band per channel in `(priority 0 ascending, priority 1
  ascending)` order, returning per-band Q14 corrections summed across
  channels plus `(bits_consumed, bits_unused)`. Excess budget is left
  unused per the spec. `MAX_FINE_BITS = 8` caps per-band fine bits.
  20 new unit tests cover: `b_bits=0` is a no-op on the decoder; the
  Q14 closed form matches the spec's decimal formula bit-for-bit at
  every `(f, B)` for B ∈ [1, 8]; correction range is `[-8192, +8191]`
  for every legal pair; symmetric `(half-1, half)` around zero;
  endpoint extrema at `f=0` and `f=max`; Q14 vs Qn agreement at
  n=14; Q8 / Q14 / 64 round-trip with documented one-step boundary at
  B=8; `decode_fine_energy_band` consumes exactly `b_bits` raw bits;
  full-envelope total matches `sum(bits_per_band)`; all-zero `B_i`
  envelope is a complete no-op; finalize's zero-budget / zero-coded-
  bands no-ops; finalize surplus-left-unused mono and stereo (Q14
  corrections summed across channels); finalize priority-0 drains
  fully before priority-1 starts; priority-1 walks ascending after
  priority-0; finalize's `bits_consumed` matches the `tell()` delta
  exactly; budget-tight at exactly the priority-0 capacity leaves
  priority-1 untouched; spot-check Q14 corrections against
  hand-computed decimal values; smoke stitches `decode_fine_energy`
  and `finalize_extra_bits` on the same decoder.

  This is decoder-side only. The §4.3.3 bit allocator that produces
  the per-band `B_i` vector and the `(priorities, leftover_budget)`
  inputs is gated separately on the `cache_caps50[]` DOCS-GAP; the
  fine-energy API here is parameterised on caller-supplied
  allocations so it composes cleanly once the gap closes.

* **Round-6 time-frequency change parameters (2026-05-25):** the
  §4.3.4.5 + §4.3.1 TF group. `decode_tf_changes(dec, start, end,
  is_transient)` reads one bit per coded band; first band uses
  PDF `{3,1}/4` (transient) or `{15,1}/16` (non-transient),
  subsequent bands use PDF `{15,1}/16` (transient) or `{31,1}/32`
  (non-transient). The rare "1" symbol toggles the running TF
  choice per the §4.3.4.5 differential encoding. `decode_tf_select`
  decodes the global `tf_select` flag (`{1,1}/2`) only when at
  least one band's tf_change would yield a different TF adjustment
  under `tf_select=0` vs `tf_select=1`; the §4.3.4.5 "no impact"
  gate is exposed standalone as `tf_select_matters` for caller
  inspection. `tf_adjustment` indexes the four published TF tables
  (60–63) in one function: `[i8;2]×4` rows per table, indexed by
  `LM ∈ {0,1,2,3}` (= 2.5/5/10/20 ms) and `tf_change ∈ {0,1}`.
  The four tables are exposed as `pub const`s
  (`TABLE_60_NON_TRANSIENT_SEL0`, `TABLE_61_NON_TRANSIENT_SEL1`,
  `TABLE_62_TRANSIENT_SEL0`, `TABLE_63_TRANSIENT_SEL1`).
  `decode_tf_parameters` orchestrates the whole §4.3.4.5 walk in
  Table 56 order and returns a `TfParameters { tf_changes,
  tf_select, tf_select_decoded }`. 19 new unit tests cover:
  every published TF table matches the RFC entry-for-entry; the
  non-transient `tf_change=0` column is all-zero (no-change ⇒ no
  adjustment); non-transient adjustments are all `<= 0`;
  `tf_adjustment` dispatch picks the right table per
  `(is_transient, tf_select)`; oversized `lm` saturates to 3
  rather than panicking; any non-zero `tf_select` is coerced to
  `select=1`; `TfParameters::zeros` has the right shape; empty
  band range is a no-op; full 21-band CELT range advances `tell()`
  and returns 21 entries; hybrid 17..21 range returns 4 entries;
  the low-byte (`val=127`) §4.1.1 init biases every per-band
  decode to "0"; the high-byte (`val=0`) init flips the first
  band's tf_change `true`; the `tf_select` gate is correctly
  satisfied / unsatisfied on the documented LM corner cases;
  `decode_tf_select` empty-`tf_changes` is a no-op; the
  full-pipeline `decode_tf_parameters` keeps `tf_select_decoded`
  in sync with the gate predicate across a (seed × transient × LM)
  product matrix; orchestrator agrees with a hand-stitched
  `decode_tf_changes` + `decode_tf_select` call on the same
  buffer; `decode_tf_parameters(start=end)` does not touch the
  range decoder; per-band `tf_adjustment` round-trips through every
  published table entry.

  This is decoder-side only. §4.3.4.1 transient detection is
  encoder-side; the Hadamard transform that implements the TF
  resolution change in the actual shape decode path is band-decode
  work for a later round. No Laplace decoding required.

* **Round-5 bit-allocation fields (2026-05-22):** the four §4.3.3
  scalar fields that sit between the coarse-energy block and the
  per-band shape vectors (Table 56 order: alloc.trim → skip →
  intensity → dual). `decode_alloc_trim` walks the Table 58 PDF
  `{2,2,5,10,22,46,22,10,5,2,2}/128` (icdf
  `[126,124,119,109,87,41,19,9,4,2,0]`, ftb=7), `decode_skip_flag`
  and `decode_dual_stereo` read `{1,1}/2` bits via `dec_bit_logp(1)`,
  and `decode_intensity_band` decodes a uniform value in
  `0..=coded_bands` via `dec_uint(coded_bands+1)`. Each field is
  gated by a caller-supplied boolean recording whether the §4.3.3
  reservation step fired; gated-off fields return `None` and do not
  touch the range decoder, preserving `ec_tell_frac()` accounting
  for the caller's outer budget walk. The `decode_band_allocation`
  orchestrator composes all four in Table 56 order and returns a
  `BandAllocation` with §4.3.3 defaults filled in (trim=5,
  skip=false, intensity offset=0, dual=false) for every gated-off
  field. 18 new unit tests cover: defaults match §4.3.3 prose; the
  Table 58 PDF round-trips through the icdf form (sum = ft = 128,
  per-cell mass exact, terminator-zero, monotonic descent); each
  per-field decoder is a no-op when gated off and advances `tell()`
  when gated on; intensity in-range across all 21 possible
  `coded_bands` values; the orchestrator's all-off path yields
  defaults with no decoder consumption; the all-on path advances
  `tell()` and lands in §4.3.3 value ranges; mono-only gating
  leaves intensity/dual at defaults; hybrid mode (`coded_bands=4`)
  bounds intensity correctly; field-order matches Table 56 by
  hand-decoding the same buffer step-by-step and comparing against
  the orchestrator's result; ensemble of inputs exercises the
  inner-cell trim values `{4, 5, 6}` (90/128 of the PDF mass).

  The full §4.3.3 budget walk (`total_boost`, per-band cap[]
  vector, anti-collapse / skip / intensity reservation arithmetic)
  is NOT in this round; the caller computes the gating booleans
  externally. The band-boost loop in particular depends on
  `cache_caps50[]` which RFC 6716 §4.3.3 delegates to a source file
  outside the workspace clean-room allow-list — that is a separate
  docs gap, queued behind the Laplace / `e_prob_model` blocker.

* **Round-4 coarse-energy scaffold (2026-05-21):** RFC 6716 §4.3.2.1
  scaffolding for the per-band coarse-energy decoder. Lands:
  `NUM_BANDS = 21` from Table 55; the intra-mode prediction
  coefficients `INTRA_ALPHA_Q15 = 0` and `INTRA_BETA_Q15 = 4915`
  (the only numeric coefficients §4.3.2.1 supplies directly, RFC
  line 6063); a `CoarseEnergyState` carrier struct holding the
  previous frame's per-band Q8 log-energies (zeroed on reset, the
  state for next-frame inter prediction); the post-Laplace-decode
  arithmetic `apply_intra_prediction` that runs the §4.3.2.1 2-D
  prediction filter in its intra reduction (β-IIR over bands with
  the time arm vanishing); and a public `decode_coarse_energy`
  entry-point whose signature is locked in for future rounds but
  currently returns `Error::NotImplemented`. 7 new unit tests pin
  band-count, intra prediction coefficients, fresh-state shape,
  the trivial all-zero reconstruction, the single-impulse β-decay
  cascade, an additive two-band hand-computed reconstruction, the
  gap'd `decode_coarse_energy` non-disturbance of the range decoder,
  and the IIR's steady-state stability bound under a constant input.

  **DOCS GAP filed.** RFC 6716 §4.3.2.1 normatively delegates the
  `e_prob_model` per-band Laplace probability table and the
  `ec_laplace_decode` algorithm to source files outside the
  workspace clean-room allow-list. Without either piece, this round
  cannot land a bit-exact coarse-energy decoder; the scaffold's
  `decode_coarse_energy` therefore returns `NotImplemented` and the
  module docstring documents the closure requirements (a clean-room
  derivation of the table + a prose specification of the Laplace
  decoder algorithm). The decoder's `tell()` and the state's
  `prev_q8` are asserted untouched on the gap'd path so that future
  rounds can drop the Laplace decoder in without altering the
  state shape or call site.

* **Round-3 frame header (2026-05-21):** the always-present prefix of
  the CELT frame header (RFC 6716 §4.3, Table 56) — silence flag
  (`{32767,1}/32768`), post-filter flag (`{1,1}/2`) and its four
  §4.3.7.1 parameters (`octave` uniform(6), `period` = `4+octave`
  raw bits, `gain` = 3 raw bits, `tapset` `{2,1,1}/4`), transient
  flag (`{7,1}/8`), and intra flag (`{7,1}/8`). The §4.3.5
  anti-collapse bit is exposed via `decode_anti_collapse_flag`
  because Table 56 places it after the band shape vectors, not in
  the prefix. New public types `CeltFrameHeader`, `PostFilter` and
  the helper `CeltFrameHeader::post_filter_gain_q15()` for the
  §4.3.7.1 gain reconstruction. 8 new unit tests cover: all-zero
  buffer biases every flag off, all-ones buffer biases every flag
  on, `decode_prefix` advances `tell()`, the post-filter
  gain-Q15 formula across all 8 raw indices including the spec's
  `gain=7 ⇒ G=0.75` corner, the §4.3.7.1 period-bound endpoints
  (`(16<<0)-1 = 15` and `(16<<5)+511-1 = 1022`),
  `decode_anti_collapse_flag` is a no-op when transient is unset,
  it advances `tell()` when transient is set, and a smoke test
  stitches the prefix walk and the deferred anti-collapse bit
  together end-to-end.

* **Round-2 entropy primitives (2026-05-21):** three additional
  range-decoder methods to round out the §4.1 surface:
  `decode_bin(ftb)` (§4.1.3.1, the division-free power-of-two `ft`
  decode), `dec_icdf(icdf, ftb)` (§4.1.3.3, the primary SILK
  interface — table-driven inverse-CDF symbol decode with combined
  search-and-update), and `tell_frac()` (§4.1.6.2, 1/8th-bit-precision
  bit-budget accounting). The `tell() == ceil(tell_frac()/8)`
  identity from §4.1.6.1 is asserted in CI on every decoder step.
  7 new unit tests cover: `decode_bin` ≡ generic `decode(1<<ftb)`,
  `tell_frac`-vs-`tell` consistency on a live decoder, the
  freshly-initialised `tell_frac` slack, `dec_icdf` ≡
  `dec_bit_logp` for the binary case, `dec_icdf` uniform-PDF
  in-range, the degenerate single-symbol icdf table, and
  `tell_frac` monotonicity under mixed symbol+raw operations.

* **Round-1 bootstrap (2026-05-20):** bit-exact CELT/SILK range
  decoder per RFC 6716 §4.1. `RangeDecoder` exposes `new`,
  `dec_bit_logp` (§4.1.3.2), `dec_bits` (§4.1.4), `dec_uint`
  (§4.1.5), `tell` (§4.1.6.1), and `has_error`. Internal helpers
  cover the symbol-update path (§4.1.2) and renormalization
  (§4.1.2.1) for use by the future band decoder. 9 unit tests
  cover initialization, normalization, the small-`ft` and
  large-`ft` `dec_uint` branches, LSB-first raw-bit ordering,
  zero-padding past end-of-frame, and `tell()` monotonicity.

### Changed

* **Orphan rebuild (2026-05-20).** The crate was reset to a clean-room
  scaffold. The prior implementation contained module-level docstrings
  and inline comments whose provenance could not be defended against
  the workspace clean-room rule (no external library source as
  reference, not even as a sanity check). Per the workspace's
  Implementer-Round procedure, such audit failures are unrecoverable
  via incremental cleanup and require an orphan rebuild.

  Every public API path now returns `Error::NotImplemented`. A
  clean-room re-implementation against RFC 6716 is planned for a
  future round.

  No `old` branch is retained; long-standing audit failures forfeit
  the archive per workspace policy.
