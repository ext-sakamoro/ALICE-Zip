//! `ResidualCodec::Ans` を**容器の層で**確かめる test
//!
//! 圧縮経路は std-gated なので file ごと gate する (`tests/analytic_oracle.rs` と同じ形)
//!
//! ⚠️ **層の区別** (`tests/residual_codec_invariants.rs` と同じ): 本 file の主張は
//! **codec 層** (渡した byte 列がそのまま返る) と **量子化の段から導いた許容幅**の 2 つだけ
//! `model + residual` が元に戻るかは別の層の別の主張で、`_lossless` では成り立たない
//!
//! ⚠️ **符号側 / 復号側の確率表の突合はここには無い** — `src/ans.rs` の
//! `#[cfg(test)] mod tests::both_sides_derive_the_same_table` が持つ (裁定済)
//! module 内なら private が見えるので **accessor を公開せずに済む** ⇒ 確率表が公開 API の
//! 一部になるのを避けた 置き場は可視性の都合であって、「正解を作った側と独立に数える」
//! 規律は緩んでいない (2 つの表は別経路で取り出して比べている)
//!
//! ⚠️ 本 file は `tests/` = 本体とは別 crate なので、見えるのは **crate の外から見た API** だけ
#![cfg(feature = "std")]

use alice_zip::compression::{
    compress_residual_lossless_with, compress_residual_quantized_with,
    decompress_residual_lossless_strict, decompress_residual_quantized_strict,
    residual_codec_default, residual_container_codec, ResidualCodec,
};

/// 実在する消費者が渡す level / bits ([実] ALICE-Edge `src/zip_bridge.rs:37` が
/// `compress_residual_quantized(&floats, 16, 6)` を呼ぶ)
const CONSUMER_LEVEL: u32 = 6;
const CONSUMER_BITS: u8 = 16;

/// `marker · codec tag · SEMANTICS_ID(32) · bits(1) · min(8 LE) · scale(8 LE) · len(4 LE) · payload`
///
/// ⚠️ `residual_codec_invariants.rs` と同じ読み方 (別 crate なので共有できず写している)
/// 目的は **offset のずれの検出**と、許容幅を**実装が使った scale から**導くこと
fn stored_scale(packed: &[u8]) -> f64 {
    const MARKER_AND_TAG: usize = 2;
    let sem = alice_zip::law::SEMANTICS_ID;
    assert_eq!(
        &packed[MARKER_AND_TAG..MARKER_AND_TAG + sem.len()],
        &sem[..],
        "容器の配置が変わった (識別子が想定の位置に無い)"
    );
    let min_off = MARKER_AND_TAG + sem.len() + 1;
    let scale = f64::from_le_bytes(
        packed[min_off + 8..min_off + 16]
            .try_into()
            .expect("容器に scale の 8 byte が無い"),
    );
    assert!(
        scale.is_finite() && scale > 0.0,
        "容器の scale が有限の正でない: {scale}"
    );
    scale
}

/// 量子化の**段から導いた**許容幅 (`residual_codec_invariants.rs` と同じ導出)
///
/// [実] `quantize_16bit` = `round(clamp((v - min) / scale, 0, 1) * 65535)`、
/// `dequantize_16bit` = `(f64::from(v) / 65535.0 * scale + min_val) as f32`
/// ⇒ 丸めの半段 `scale / 65535 / 2` + 最後の f64 → f32 の高々半 ulp
/// ⚠️ `scale` は**実装が使った値**を渡す (再導出しない) 余裕 (pad) は足していない
fn derived_bound_16bit(scale: f64, v: f32) -> f64 {
    let bound = scale / 65535.0 / 2.0 + f64::from(v.abs()) * f64::from(f32::EPSILON) / 2.0;
    assert!(
        bound.is_finite() && bound >= 0.0,
        "許容幅が有限の非負でない: {bound}"
    );
    bound
}

/// 消費者の経路 (quantized / bits 16) で、**導出した許容幅**の中で戻ること
///
/// ⚠️ **bit 一致ではない** — この容器は契約上 lossy (`quantize_16bit` を通る)
/// ⚠️ NaN / inf は契約上対象外 (量子化後の値が unspecified と doc にある)
#[test]
fn ans_quantized_bits16_round_trips_within_the_derived_bound_nan_and_inf_excluded_by_contract() {
    let data: Vec<f32> = (0_u16..4096)
        .map(|i| {
            let t = f32::from(i) / 4096.0;
            // 法則の当てはめ後の残差らしい形 (滑らかで振幅が小さく、0 を跨ぐ)
            alice_det_math::sin(t * core::f32::consts::TAU) * 0.25 - 0.5
        })
        .collect();
    let packed =
        compress_residual_quantized_with(&data, CONSUMER_BITS, ResidualCodec::Ans, CONSUMER_LEVEL)
            .expect("ans quantised container");
    let back = decompress_residual_quantized_strict(&packed, data.len()).expect("round trip");
    assert_eq!(back.len(), data.len(), "標本数が変わった");

    let scale = stored_scale(&packed);
    let mut compared = 0_usize;
    let mut worst = 0.0_f64;
    for (i, (&want, &got)) in data.iter().zip(back.iter()).enumerate() {
        let bound = derived_bound_16bit(scale, got);
        let err = (f64::from(want) - f64::from(got)).abs();
        assert!(err <= bound, "標本 {i}: 誤差 {err:e} > 許容幅 {bound:e}");
        if err > worst {
            worst = err;
        }
        compared += 1;
    }
    assert_eq!(
        compared,
        data.len(),
        "比較件数が標本数と違う: {compared} / {}",
        data.len()
    );
    // ⚠️ 「全部 0 誤差」も疑う — 量子化を通っているので誤差は非 0 のはず
    //    (0 なら入力が退化しているか、容器が量子化を通っていない)
    assert!(worst > 0.0, "最大誤差が 0 — 量子化の段を通っていない疑い");
}

/// codec 層の bit 一致 (±0 / subnormal / **こちらが選んだ** NaN の bit 列)
///
/// ⚠️ **model が計算で作る NaN の bit 列には何も主張しない** (未規定)
/// codec に対しては「byte を入れたら同じ byte が出る」だけを要求する
#[test]
fn ans_lossless_codec_layer_preserves_bits_including_negative_zero_subnormal_and_a_chosen_nan() {
    let data: [f32; 6] = [
        0.0,
        -0.0,
        f32::from_bits(0x0000_0001),
        f32::from_bits(0x7fc0_0001),
        -2.25,
        f32::MAX,
    ];
    let packed = compress_residual_lossless_with(&data, ResidualCodec::Ans, CONSUMER_LEVEL)
        .expect("ans lossless container");
    let back = decompress_residual_lossless_strict(&packed, data.len()).expect("round trip");
    let mut compared = 0_usize;
    for (i, (&want, &got)) in data.iter().zip(back.iter()).enumerate() {
        // ⚠️ `==` では NaN も ±0 も判定できない bit で比べる
        assert_eq!(want.to_bits(), got.to_bits(), "標本 {i} の bit が変わった");
        compared += 1;
    }
    assert_eq!(compared, data.len(), "比較件数が標本数と違う: {compared}");
}

/// 長い入力でも codec 層が bit 一致であること (短い入力では rANS の
/// 再正規化も適応も 1 度も起きないので、歯が無い)
#[test]
fn ans_lossless_codec_layer_is_bit_exact_on_a_long_input() {
    let data: Vec<f32> = (0_u32..8192)
        .map(|i| {
            let wrapped = u16::try_from(i % 4096).unwrap_or(0);
            let t = f32::from(wrapped) / 4096.0;
            alice_det_math::sin(t * core::f32::consts::TAU * 4.0) * 0.03125
        })
        .collect();
    let packed = compress_residual_lossless_with(&data, ResidualCodec::Ans, CONSUMER_LEVEL)
        .expect("ans lossless container");
    let back = decompress_residual_lossless_strict(&packed, data.len()).expect("round trip");
    let mut compared = 0_usize;
    for (i, (&want, &got)) in data.iter().zip(back.iter()).enumerate() {
        assert_eq!(want.to_bits(), got.to_bits(), "標本 {i} の bit が変わった");
        compared += 1;
    }
    assert_eq!(compared, 8192, "比較件数が標本数と違う: {compared}");
}

/// 容器が書かれた codec を名乗ること (tag 2)
///
/// ⚠️ Debug 文字列でなく**値**で比べる (`matches!` は型で縛る)
#[test]
fn ans_container_reports_the_ans_codec() {
    let data: Vec<f32> = (0_i16..32).map(|i| f32::from(i) * 0.25).collect();
    let packed = compress_residual_lossless_with(&data, ResidualCodec::Ans, CONSUMER_LEVEL)
        .expect("ans lossless container");
    assert!(
        matches!(
            residual_container_codec(&packed).expect("codec"),
            ResidualCodec::Ans
        ),
        "容器が Ans を名乗らない"
    );
    // deflate の容器が Ans を名乗らないことも見る (名乗りが定数でないことの確認)
    let other = compress_residual_lossless_with(&data, ResidualCodec::Deflate, CONSUMER_LEVEL)
        .expect("deflate lossless container");
    assert!(
        !matches!(
            residual_container_codec(&other).expect("codec"),
            ResidualCodec::Ans
        ),
        "deflate の容器まで Ans を名乗っている (名乗りが codec を見ていない)"
    );
}

/// 既定を変えていないこと
///
/// ⚠️ 既定を `Ans` にすると**古い build が新しい容器を読めなくなる**
/// (`from_tag` が未知 tag に error を返す = 意図どおり loud だが、下流の準備が要る)
/// ⇒ 既定の切り替えは比較の表が出てからの別の着地
#[test]
fn the_default_codec_is_not_ans() {
    assert!(
        !matches!(residual_codec_default(), ResidualCodec::Ans),
        "既定が Ans に変わっている (下流の準備より先に切り替えてはいけない)"
    );
}
