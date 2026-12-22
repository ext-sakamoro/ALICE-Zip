//! Adaptive rANS entropy coder for residual payloads (method M1).
//!
//! # MODEL
//!
//! - **Coder**: range-variant asymmetric numeral systems (rANS), the byte-wise
//!   variant. State `x` lives in `[L, L << 8)` with `L = 2^23` and is
//!   renormalised one byte at a time. rANS is last-in first-out, so the encoder
//!   models the symbols forward (pass 1) and emits them backward (pass 2); the
//!   decoder does both forward.
//! - ⚠️ **`TOTAL` must be a power of two, and at most `L >> 8`.** The encoder's
//!   renormalisation bound is `freq * ((L >> SCALE_BITS) << 8)`, which only
//!   partitions the state space exactly when `TOTAL` divides `L`. With an
//!   arbitrary total the floor in `L / total` leaves states the decoder can
//!   reach but the encoder never produces, and the two sides silently desync
//!   part-way through a stream — measured here as the decoder asking for a byte
//!   the encoder never emitted, 260 symbols into a 388-byte input. This is why
//!   the model below keeps every context's counts summing to exactly
//!   [`TOTAL`] rather than letting an adaptive total float.
//! - **Model**: order-1 adaptive. A symbol's context is the byte before it
//!   (`0` for the first). Each of the 256 contexts holds 256 counts summing to
//!   exactly [`TOTAL`], every count starting at `TOTAL / 256` and never
//!   reaching 0, so `freq >= 1` always holds and no symbol becomes
//!   unreachable. Coding a symbol decays every count in its context by
//!   `count >> ADAPT_RATE` and gives the whole freed mass to the coded symbol,
//!   which preserves the sum **exactly** — no rounding, no renormalisation
//!   pass. ⚠️ `TOTAL / 256` must exceed `2^ADAPT_RATE`, or the decay is `0` for
//!   every count and the model never adapts: measured at `TOTAL = 4096` with
//!   rate 5, where 5,000 constant bytes came out as 5,004.
//! - **Arithmetic**: integers only. No float, no `alice-det-math` call, no wall
//!   clock and no entropy source, so this codec moves no law identifier
//!   ([`crate::semantics`]) and the determinism gates keep holding. The only
//!   division is by `freq`, which is exact integer division and reproducible on
//!   every target.
//! - **Range of validity**: payloads up to 4 GiB (the length prefix is a
//!   `u32`). This is an entropy coder, not a match finder: it wins where the
//!   byte distribution is skewed and **loses on incompressible input**, where
//!   it emits more than it was given and **the penalty grows with length**:
//!   measured on uniform noise through the lossless container, rANS/input is
//!   1.063 at 1 KB, 1.089 at 5 KB, 1.212 at 20 KB, 1.248 at 64 KiB and 1.259 at
//!   256 KiB, against deflate's 1.043 / 1.009 / 1.002 / 1.001 / 1.000 — deflate
//!   falls back to stored blocks and costs nothing, this codec settles at about
//!   **+26%**. ⚠️ An adaptive model with no escape to uniform keeps betting on
//!   a pattern that is not there, and accumulates the loss. (An earlier draft
//!   of this note said "about 8%", read off the 5 KB point alone — one small
//!   sample extrapolated, which the measured curve corrects.) Long runs, which deflate
//!   encodes as matches, it still codes symbol by symbol. Measured against
//!   zlib level 6 on 5,000-byte synthetic inputs: constant 121 B against 29, a
//!   3-cycle pattern 562 against 30, a skewed alphabet **739 against 877** (the
//!   case an order-1 coder is for), uniform noise 5,413 against 5,011.
//! - ⚠️⚠️ **On real post-fit residuals this codec is usually the larger of the
//!   two.** Measured through the production path (`analyze_signal` /
//!   `SignalLaw::fit_polynomial`, residual quantised to 16 bits, whole
//!   container compared, 4,096 samples), rANS against deflate:
//!
//!   | fit | residual's character | rANS | deflate L6 | deflate L9 | ratio L6 | ratio L9 |
//!   |-----|----------------------|------|------------|------------|----------|----------|
//!   | Fourier 32 on two sinusoids | float rounding only | **1,946** | 2,288 | 2,282 | 0.851 | 0.853 |
//!   | Fourier 2 on two sinusoids | float rounding only (**not** a miss) | **2,076** | 2,339 | 2,339 | 0.888 | 0.888 |
//!   | Fourier 1 on two sinusoids | one dropped sinusoid (a real miss) | 7,967 | **7,945** | **7,945** | 1.003 | 1.003 |
//!   | Fourier 32 on the same plus 1% noise | measurement noise | 9,297 | **8,252** | **8,252** | 1.127 | 1.127 |
//!   | Polynomial 9 on two sinusoids | smooth misfit | 9,312 | **7,907** | **7,907** | 1.178 | 1.178 |
//!   | Polynomial 3 on a sawtooth | repeating structure | 9,301 | **8,217** | **8,217** | 1.132 | 1.132 |
//!   | Fourier 4 on a square wave | repeating structure | 2,804 | **605** | **605** | 4.635 | 4.635 |
//!
//!   L6 is the level the one live consumer passes; L9 is deflate at its
//!   strongest, so the comparison is not against a flattering middle. ⚠️ The
//!   ratio is **robust to the level**: L9 changes one case by 6 bytes (0.26%),
//!   five are byte-identical, and the count rANS wins does not move. Level
//!   governs how hard deflate hunts for matches and a quantised residual has
//!   few to find; the square wave's matches are long enough to be found at any
//!   level, which is why its 605 B is identical. The `level` argument has no
//!   meaning for this codec and that is measured, not assumed: rANS at 6 and at
//!   9 agree on all 6 cases.
//!
//!   ⚠️ **Identical numbers in two rows are not a coincidence to pass over.**
//!   The first version of this table had two rows equal to the byte, because
//!   `analyze_signal`'s 0.999 energy threshold trimmed both the 32- and the
//!   2-coefficient fits to the same two bins — the signal has only two non-zero
//!   bins, so no truncation was happening and the row labelled as a miss was
//!   not one. Measured again with trimming disabled. A parameter of the setup
//!   had quietly made it a different experiment.
//!
//!   ⚠️ **The two rows rANS wins are the same regime measured twice.** Both
//!   have `max|resid|` of 3.1e-7 and 4.0e-7, i.e. f32 rounding (eps 1.19e-7):
//!   the signal has exactly two non-zero bins, so keeping two coefficients
//!   keeps both and nothing is truncated. The first version of this table
//!   labelled the 2-coefficient row a miss; it is not one. **Fourier 1 is the
//!   real miss** — `max|resid|` 1.25e-1, exactly the dropped sinusoid's
//!   amplitude — and there rANS loses.
//!
//!   ⇒ it is smaller in 2 of 7 rows but in only **one regime**, the rounding of
//!   a near-exact fit. **Once the signal carries measurement noise, or the law
//!   misses at all, deflate wins** — in the square-wave case by 4.6x, because
//!   the structure the law left behind is exactly what a match finder is good
//!   at. **No regime in which the law actually misses favours this codec.** The
//!   regimes a residual container is normally in are therefore the ones it
//!   loses. ⚠️ A label is a hypothesis; `max|resid|` is the measurement that
//!   decides which regime a row is actually in. Nothing here changes the default,
//!   and whether this codec should be reached for at all is a question for that
//!   measurement rather than for its correctness, which is what the tests pin.
//! - **Verification**: `tests/residual_ans_codec.rs` at the container level and
//!   the unit tests below, which compare the encoder's and the decoder's
//!   probability tables step by step. The two sequences come from separate code
//!   paths, so their agreement is evidence rather than self-certification.
//!
//! # Layout
//!
//! `count: u32 LE` · rANS stream (absent when the count is 0). The count is needed because an rANS stream is
//! not self-terminating; the caller's `limit` is checked against it before a
//! single byte is produced. The stream ends with the decoder's state back at
//! exactly `L`, which [`decode`] verifies — a corrupt or truncated stream is
//! refused rather than returning plausible bytes.

use std::io;

/// `log2(TOTAL)`
///
/// 15 is the largest value the byte-wise coder allows here: the
/// renormalisation bound needs `TOTAL <= L >> 8 = 2^15`.
const SCALE_BITS: u32 = 15;
/// The total every context's counts sum to, exactly (see the MODEL note: this
/// being a power of two is a correctness requirement, not a tuning choice)
const TOTAL: u32 = 1 << SCALE_BITS;
/// Shift of the per-symbol decay; `TOTAL / SYMS` must exceed `2^ADAPT_RATE` or
/// nothing adapts
const ADAPT_RATE: u32 = 4;
/// Lower bound of the rANS state (`rans_byte`'s `RANS_BYTE_L`)
const RANS_L: u64 = 1 << 23;
/// Symbols in the alphabet (one byte)
const SYMS: usize = 256;
/// Bytes the coder state occupies when flushed
const STATE_BYTES: usize = 4;
/// Count every symbol starts at
const INIT_COUNT: u16 = (TOTAL / 256) as u16;

const _: () = {
    assert!(
        TOTAL as u64 <= RANS_L >> 8,
        "TOTAL exceeds the renorm bound"
    );
    // stated as a product rather than a remainder: it says the same thing and
    // also pins INIT_COUNT, which is where an uneven division would show up
    assert!(
        (INIT_COUNT as usize) * SYMS == TOTAL as usize,
        "TOTAL must divide evenly across the alphabet"
    );
    assert!(
        (INIT_COUNT as u32) >> ADAPT_RATE >= 1,
        "ADAPT_RATE too large for TOTAL: the model would never adapt"
    );
};

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Order-1 adaptive frequency table, built identically by both sides.
///
/// Nothing about it is transmitted: the encoder and the decoder derive every
/// probability from bytes the decoder has already produced.
struct Model {
    /// `counts[ctx * SYMS + sym]`; each context's row sums to exactly [`TOTAL`]
    /// and no entry is ever 0
    counts: Vec<u16>,
}

impl Model {
    fn new() -> Self {
        Self {
            counts: vec![INIT_COUNT; SYMS * SYMS],
        }
    }

    fn row(&self, ctx: u8) -> &[u16] {
        let base = usize::from(ctx) * SYMS;
        &self.counts[base..base + SYMS]
    }

    /// `(start, freq)` for `sym` in `ctx`
    fn encode_params(&self, ctx: u8, sym: u8) -> (u32, u32) {
        let row = self.row(ctx);
        let upto = usize::from(sym);
        let start = row[..upto].iter().map(|&c| u32::from(c)).sum();
        (start, u32::from(row[upto]))
    }

    /// The symbol whose cumulative range contains `slot`, with its
    /// `(start, freq)`
    ///
    /// `slot` always lies below [`TOTAL`] when it comes from the coder, so the
    /// final error is unreachable through [`decode`]; it is returned rather
    /// than panicked on because the alternative is an `unreachable!` that a
    /// future change could make reachable.
    fn decode_params(&self, ctx: u8, slot: u32) -> io::Result<(u8, u32, u32)> {
        let mut start = 0_u32;
        for (index, &count) in self.row(ctx).iter().enumerate() {
            let freq = u32::from(count);
            if slot < start + freq {
                let sym = u8::try_from(index)
                    .map_err(|_| invalid("ans: symbol index outside the alphabet"))?;
                return Ok((sym, start, freq));
            }
            start += freq;
        }
        Err(invalid(
            "ans: no symbol covers the decoded slot (corrupt stream)",
        ))
    }

    /// Credit `sym` in `ctx`: decay the whole context, give the freed mass to
    /// `sym`
    ///
    /// The sum is preserved exactly, so the coder's `TOTAL` never has to be
    /// recomputed or renormalised.
    fn update(&mut self, ctx: u8, sym: u8) {
        let base = usize::from(ctx) * SYMS;
        let mut freed = 0_u32;
        for count in &mut self.counts[base..base + SYMS] {
            // a count below 2^ADAPT_RATE decays by 0, which is what keeps every
            // symbol reachable without a clamp that would break the exact sum
            let decay = *count >> ADAPT_RATE;
            *count -= decay;
            freed += u32::from(decay);
        }
        let slot = base + usize::from(sym);
        let grown = u32::from(self.counts[slot]) + freed;
        // `grown` cannot exceed TOTAL: the rest of the row holds at least one
        // count each, and the row summed to TOTAL before this call
        self.counts[slot] = u16::try_from(grown).unwrap_or(u16::MAX);
    }
}

/// The probability one symbol was coded with, as taken from one side
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Step {
    ctx: u8,
    sym: u8,
    start: u32,
    freq: u32,
}

/// Compress `data`, also returning the probability table the encoder used
fn encode_traced(data: &[u8]) -> io::Result<(Vec<u8>, Vec<Step>)> {
    let count =
        u32::try_from(data.len()).map_err(|_| invalid("ans: input exceeds the 4 GiB limit"))?;

    // Pass 1 — model forward, recording what each symbol will be coded with.
    // These are exactly the probabilities the decoder will derive; the encoder
    // cannot adapt while emitting, because it emits in reverse.
    let mut model = Model::new();
    let mut steps = Vec::with_capacity(data.len());
    let mut ctx = 0_u8;
    for &sym in data {
        let (start, freq) = model.encode_params(ctx, sym);
        steps.push(Step {
            ctx,
            sym,
            start,
            freq,
        });
        model.update(ctx, sym);
        ctx = sym;
    }

    // Pass 2 — code backwards.
    let mut rev = Vec::new();
    let mut x = RANS_L;
    for step in steps.iter().rev() {
        let freq = u64::from(step.freq);
        if freq == 0 {
            return Err(invalid("ans: a symbol was modelled with zero frequency"));
        }
        let x_max = freq * ((RANS_L >> SCALE_BITS) << 8);
        while x >= x_max {
            let byte = u8::try_from(x & 0xFF)
                .map_err(|_| invalid("ans: renormalisation byte overflow"))?;
            rev.push(byte);
            x >>= 8;
        }
        x = (x / freq) * u64::from(TOTAL) + (x % freq) + u64::from(step.start);
    }

    // Flush the state, then reverse the buffer: the decoder reads the state
    // first and the emitted bytes in the opposite order from their production.
    //
    // ⚠️ An empty input carries no state at all. Writing one would be four
    // bytes the decoder must then agree to ignore, and "ignore the tail" is
    // exactly the hole that lets a corrupt empty payload decode as success —
    // found by the independent Python decoder in
    // `scripts/codec_bytes_reference.py`, which refused the four bytes this
    // used to emit.
    if !steps.is_empty() {
        let state = u32::try_from(x).map_err(|_| invalid("ans: final state outside 32 bits"))?;
        rev.extend_from_slice(&state.to_le_bytes());
    }
    rev.reverse();

    let mut out = Vec::with_capacity(STATE_BYTES + rev.len());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&rev);
    Ok((out, steps))
}

/// Decompress `payload`, also returning the probability table the decoder used
fn decode_traced(payload: &[u8], limit: usize) -> io::Result<(Vec<u8>, Vec<Step>)> {
    if payload.len() < STATE_BYTES {
        return Err(invalid("ans: payload shorter than its length prefix"));
    }
    let (prefix, stream) = payload.split_at(STATE_BYTES);
    let mut count_bytes = [0_u8; STATE_BYTES];
    count_bytes.copy_from_slice(prefix);
    let count = usize::try_from(u32::from_le_bytes(count_bytes))
        .map_err(|_| invalid("ans: recorded length does not fit this platform"))?;
    if count > limit {
        return Err(invalid(format!(
            "ans: recorded length {count} exceeds the caller's limit {limit}"
        )));
    }
    if count == 0 {
        if !stream.is_empty() {
            return Err(invalid(format!(
                "ans: empty payload carries {} trailing byte(s)",
                stream.len()
            )));
        }
        return Ok((Vec::new(), Vec::new()));
    }
    if stream.len() < STATE_BYTES {
        return Err(invalid("ans: payload carries no coder state"));
    }

    // The state was written little-endian and the buffer then reversed, so it
    // reads back big-endian from the front.
    let mut x = 0_u64;
    for &byte in &stream[..STATE_BYTES] {
        x = (x << 8) | u64::from(byte);
    }
    let mut pos = STATE_BYTES;

    let mut model = Model::new();
    let mut out = Vec::with_capacity(count);
    let mut steps = Vec::with_capacity(count);
    let mut ctx = 0_u8;
    for _ in 0..count {
        let slot = u32::try_from(x % u64::from(TOTAL))
            .map_err(|_| invalid("ans: decoded slot outside 32 bits"))?;
        let (sym, start, freq) = model.decode_params(ctx, slot)?;
        steps.push(Step {
            ctx,
            sym,
            start,
            freq,
        });
        out.push(sym);

        x = u64::from(freq) * (x >> SCALE_BITS) + u64::from(slot) - u64::from(start);
        while x < RANS_L {
            let byte = *stream
                .get(pos)
                .ok_or_else(|| invalid("ans: stream ended before the last symbol"))?;
            x = (x << 8) | u64::from(byte);
            pos += 1;
        }

        model.update(ctx, sym);
        ctx = sym;
    }

    // The encoder started at exactly `RANS_L`, so a correct decode ends there.
    // Anything else means the stream was corrupt or truncated in a way that
    // still produced bytes — refuse it instead of returning plausible output.
    if x != RANS_L {
        return Err(invalid(format!(
            "ans: stream did not terminate at the initial state (got {x}, expected {RANS_L})"
        )));
    }
    if pos != stream.len() {
        return Err(invalid(format!(
            "ans: {} trailing byte(s) after the last symbol",
            stream.len() - pos
        )));
    }
    Ok((out, steps))
}

/// Compress `data` with the adaptive rANS coder
pub(crate) fn encode(data: &[u8]) -> io::Result<Vec<u8>> {
    encode_traced(data).map(|(out, _)| out)
}

/// Decompress `payload`, producing at most `limit` bytes
pub(crate) fn decode(payload: &[u8], limit: usize) -> io::Result<Vec<u8>> {
    decode_traced(payload, limit).map(|(out, _)| out)
}

#[cfg(test)]
mod tests {
    use super::{
        decode, decode_traced, encode, encode_traced, Model, ADAPT_RATE, INIT_COUNT, RANS_L, SYMS,
        TOTAL,
    };

    /// Inputs covering the shapes the container sees: empty, one byte, constant
    /// (longest runs), a repeating pattern, every byte value, a skewed alphabet
    /// (what an order-1 coder is for) and deterministic noise (incompressible).
    fn corpus() -> Vec<(&'static str, Vec<u8>)> {
        let mut noise = Vec::with_capacity(20_000);
        let mut skew = Vec::with_capacity(5_000);
        let mut state = 0x1234_5678_u32;
        for _ in 0..20_000 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            noise.push(u8::try_from(state >> 24).unwrap_or(0));
        }
        for byte in noise.iter().take(5_000) {
            skew.push(match byte % 26 {
                0 => 200,
                1..=5 => 4,
                _ => 3,
            });
        }
        vec![
            ("empty", Vec::new()),
            ("one", vec![0x7F]),
            ("constant", vec![0xAB; 5_000]),
            (
                "pattern",
                (0..5_000).map(|i| if i % 3 == 0 { 1 } else { 2 }).collect(),
            ),
            ("all-values", (0..=255).collect()),
            ("skew", skew),
            ("noise", noise),
        ]
    }

    #[test]
    fn round_trip_is_byte_exact() {
        let mut compared = 0_usize;
        for (name, input) in corpus() {
            let packed = encode(&input).expect(name);
            let back = decode(&packed, input.len()).expect(name);
            assert_eq!(back, input, "{name}: round trip changed the bytes");
            compared += 1;
        }
        assert_eq!(compared, 7, "corpus shrank: {compared} inputs compared");
    }

    /// Lengths are where a coder desyncs: a power-of-two total was needed
    /// because the first failure appeared only at 388 bytes, well past any
    /// hand-written case. Every length up to 1,200 is checked on two shapes.
    #[test]
    fn every_length_round_trips() {
        let mut compared = 0_usize;
        let mut state = 0x9E37_79B9_u32;
        for n in 0..1_200_usize {
            let constant = vec![0xAB_u8; n];
            let packed = encode(&constant).expect("encode constant");
            assert_eq!(
                decode(&packed, n).expect("decode constant"),
                constant,
                "constant run of {n} did not round trip"
            );
            let mixed: Vec<u8> = (0..n)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    u8::try_from(state >> 24).unwrap_or(0)
                })
                .collect();
            let packed = encode(&mixed).expect("encode mixed");
            assert_eq!(
                decode(&packed, n).expect("decode mixed"),
                mixed,
                "mixed run of {n} did not round trip"
            );
            compared += 2;
        }
        assert_eq!(compared, 2_400, "{compared} lengths compared");
    }

    /// The encoder's and the decoder's probability tables come from separate
    /// code paths and must agree step by step. A desync is exactly the defect a
    /// round-trip test hides when both sides are wrong the same way.
    #[test]
    fn both_sides_derive_the_same_table() {
        let mut compared = 0_usize;
        for (name, input) in corpus() {
            let (packed, encode_steps) = encode_traced(&input).expect(name);
            let (back, decode_steps) = decode_traced(&packed, input.len()).expect(name);
            assert_eq!(back, input, "{name}: round trip changed the bytes");
            assert_eq!(
                encode_steps.len(),
                input.len(),
                "{name}: encoder recorded {} steps for {} bytes",
                encode_steps.len(),
                input.len()
            );
            assert_eq!(
                encode_steps, decode_steps,
                "{name}: the two sides modelled different probabilities"
            );
            compared += encode_steps.len();
        }
        assert!(
            compared >= 30_000,
            "too few steps compared: {compared} (the corpus must exercise adaptation)"
        );
    }

    /// The invariant the exact-sum adaptation exists to hold, counted
    /// independently of the update that maintains it.
    #[test]
    fn every_context_sums_to_total_and_stays_reachable() {
        let mut model = Model::new();
        let mut state = 0x5151_5151_u32;
        for _ in 0..50_000 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let ctx = u8::try_from((state >> 16) & 0xFF).unwrap_or(0);
            let sym = u8::try_from((state >> 24) & 0xFF).unwrap_or(0);
            model.update(ctx, sym);
        }
        let mut checked = 0_usize;
        let mut zero_counts = 0_usize;
        for ctx in 0_u8..=u8::MAX {
            let sum: u32 = model.row(ctx).iter().map(|&c| u32::from(c)).sum();
            assert_eq!(sum, TOTAL, "context {ctx} sums to {sum}, not {TOTAL}");
            zero_counts += model.row(ctx).iter().filter(|&&c| c == 0).count();
            checked += 1;
        }
        assert_eq!(checked, SYMS, "did not check every context");
        assert_eq!(zero_counts, 0, "{zero_counts} symbols became unreachable");
    }

    /// The two relations that make the coder correct at all, asserted from the
    /// constants rather than trusted from the comment above them.
    #[test]
    fn the_coder_preconditions_hold() {
        assert!(
            TOTAL.is_power_of_two(),
            "TOTAL must be a power of two or the state space is not partitioned exactly"
        );
        assert!(
            u64::from(TOTAL) <= RANS_L >> 8,
            "TOTAL exceeds the renormalisation bound"
        );
        assert!(
            u32::from(INIT_COUNT) >> ADAPT_RATE >= 1,
            "the decay is zero at the starting count: the model would never adapt"
        );
    }

    #[test]
    fn a_damaged_stream_is_refused_not_decoded() {
        let input = vec![0xAB; 5_000];
        let packed = encode(&input).expect("encode");
        assert!(packed.len() > 8, "payload too short to damage meaningfully");
        let mut refused = 0_usize;
        for cut in [4, 5, packed.len() / 2, packed.len() - 1] {
            assert!(
                decode(&packed[..cut], input.len()).is_err(),
                "truncating to {cut} bytes decoded anyway"
            );
            refused += 1;
        }
        // a flipped bit must not produce plausible output either
        for bit in [0_usize, 7, 33] {
            let mut damaged = packed.clone();
            let index = STATE_BYTES_FOR_TEST + (bit % (damaged.len() - STATE_BYTES_FOR_TEST));
            damaged[index] ^= 0x01;
            if let Ok(out) = decode(&damaged, input.len()) {
                assert_ne!(out, input, "a flipped bit decoded to the original");
            }
            refused += 1;
        }
        assert_eq!(refused, 7, "{refused} damaged streams exercised");
    }

    const STATE_BYTES_FOR_TEST: usize = 4;

    /// Damage inside the coder state must be **refused**, not decoded into
    /// different-but-plausible bytes.
    ///
    /// ⚠️ This is what gives the terminal-state check its teeth. Without it the
    /// check is dead weight: measured by removing `if x != RANS_L` — every
    /// other test in this file and in `tests/residual_ans_codec.rs` stayed
    /// green, because they only require damaged input to decode *differently*.
    /// A decoder that returns the wrong bytes with `Ok` is the failure mode
    /// this codec must not have, so it is asserted directly.
    #[test]
    fn damage_in_the_coder_state_is_refused_rather_than_decoded() {
        let input = vec![0xAB; 5_000];
        let packed = encode(&input).expect("encode");
        let mut refused = 0_usize;
        // the four state bytes sit right after the length prefix
        for index in STATE_BYTES_FOR_TEST..STATE_BYTES_FOR_TEST * 2 {
            for bit in [0_u8, 3, 7] {
                let mut damaged = packed.clone();
                damaged[index] ^= 1_u8 << bit;
                let err = decode(&damaged, input.len()).err().unwrap_or_else(|| {
                    panic!("byte {index} bit {bit}: damaged state decoded without an error")
                });
                let text = err.to_string();
                assert!(
                    text.contains("did not terminate at the initial state")
                        || text.contains("trailing byte")
                        || text.contains("stream ended before the last symbol"),
                    "byte {index} bit {bit}: unexpected refusal: {text}"
                );
                refused += 1;
            }
        }
        assert_eq!(refused, 12, "{refused} state-damage cases exercised");
    }

    /// Damage that consumes every byte and produces the right symbol count, so
    /// **only the terminal-state check can catch it**.
    ///
    /// ⚠️ This test exists because the first version of the damage tests left
    /// `if x != RANS_L` with no teeth: removing it kept every other test green,
    /// since the truncation and trailing-byte checks already covered the flips
    /// they tried. Flipping the **last** payload byte is the case that isolates
    /// it — measured over all 968 single-bit flips of a 125-byte payload, 6
    /// land in "all bytes consumed, state wrong" and every one of those 6 is in
    /// the last byte.
    #[test]
    fn damage_that_only_the_terminal_state_check_can_see_is_refused() {
        let input = vec![0xAB; 5_000];
        let packed = encode(&input).expect("encode");
        let last = packed.len() - 1;
        let mut refused = 0_usize;
        let mut by_terminal_check = 0_usize;
        for bit in 0_u8..8 {
            let mut damaged = packed.clone();
            damaged[last] ^= 1_u8 << bit;
            let err = decode(&damaged, input.len())
                .err()
                .unwrap_or_else(|| panic!("bit {bit} of the last byte decoded without an error"));
            if err
                .to_string()
                .contains("did not terminate at the initial state")
            {
                by_terminal_check += 1;
            }
            refused += 1;
        }
        assert_eq!(refused, 8, "{refused} last-byte flips exercised");
        assert!(
            by_terminal_check > 0,
            "no last-byte flip was caught by the terminal-state check: it has no teeth"
        );
    }

    /// An empty payload must carry nothing after its count.
    ///
    /// ⚠️ The first version emitted four state bytes here and the decoder
    /// ignored them, so an empty payload with anything appended decoded as
    /// success. The independent Python decoder refused those four bytes, which
    /// is how it was found.
    #[test]
    fn an_empty_payload_rejects_anything_appended() {
        let packed = encode(&[]).expect("encode empty");
        assert_eq!(packed.len(), 4, "empty input must be the count alone");
        assert!(decode(&packed, 0).expect("decode empty").is_empty());
        let mut with_tail = packed.clone();
        with_tail.extend_from_slice(&[0, 0, 0, 0]);
        let err = decode(&with_tail, 0).expect_err("trailing bytes were accepted");
        assert!(err.to_string().contains("trailing byte"), "{err}");
    }

    #[test]
    fn the_limit_is_enforced_before_any_output() {
        let input = vec![0xAB; 1_000];
        let packed = encode(&input).expect("encode");
        let err = decode(&packed, 999).expect_err("limit was not enforced");
        assert!(
            err.to_string().contains("exceeds the caller's limit"),
            "{err}"
        );
        assert!(decode(&packed, 1_000).is_ok(), "exact limit was refused");
    }
}
