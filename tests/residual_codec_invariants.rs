//! 残差 codec の不変量 — **既存の codec (Deflate / Lzma) に対して** 書く
//!
//! ⚠️ 本 file は新しい codec の test ではない 不変量そのものが正しいかを、
//! **今ある codec で**確かめるための歯の検査である ⇒ **deflate で落ちる不変量は
//! 誤った不変量** 落ちたら oracle を合わせに行かず、そのまま報告する
//!
//! ⚠️⚠️ **層の区別 (混同禁止)**
//! - **codec 層** = 「渡した byte 列がそのまま返るか」 `_lossless` と `_xor` は
//!   どちらも配列を正確に保つので、**この層では同じ主張が成り立つ**
//! - **pipeline 層** = 「`model + residual` が元に戻るか」 `_lossless` は
//!   **成り立たない** (`original - model` を f32 で引くと `|original| << |model|`
//!   の所で元が丸め落ちる、本家 doc の実測で 10 万標本中 99 = 全てのゼロ交差)
//!   `_xor` にはこの隙が無い
//! - 本 file が主張するのは **codec 層だけ** test 名にも `codec_layer` と書く

// `compression` は `std` feature 配下なので、この file 全体を同じ feature で gate する
// (`tests/analytic_oracle.rs:14` と同じ作法 既定 build では true なので「走らない test」には
//  ならない ⚠️ 決して真にならない `cfg(any())` とは別物)
#![cfg(feature = "std")]

use alice_zip::compression::{
    compress_residual_lossless_with, compress_residual_quantized_with, compress_residual_xor_with,
    decompress_residual_lossless_strict, decompress_residual_quantized_strict,
    decompress_residual_xor_strict, residual_container_codec, ResidualCodec,
};

/// 実在する消費者が渡す level (ALICE-Edge `src/zip_bridge.rs:37`)
const CONSUMER_LEVEL: u32 = 6;
/// README の数字が出る example が渡す level (`examples/compression_ratio.rs:35`)
const README_LEVEL: u32 = 9;
/// 実在する消費者が渡す bits (同上)
const CONSUMER_BITS: u8 = 16;

/// 比較する codec (lzma は feature で消えるので、消えたことを件数で検出する)
fn codecs() -> Vec<ResidualCodec> {
    #[cfg(feature = "lzma")]
    let v = vec![ResidualCodec::Deflate, ResidualCodec::Lzma];
    #[cfg(not(feature = "lzma"))]
    let v = vec![ResidualCodec::Deflate];
    // ⚠️ matrix の完全性は **全 test で** 見る (ここに置けば 5 本すべてが通る)
    //    ⚠️ **ここは 1 箇所の assert が 5 回評価されるだけ**で、5 個の独立した assert ではない
    //    (= 消される時は 1 箇所消せば 5 本すべてから歯が無くなる)
    //    ⚠️⚠️ **件数 + 1 要素の存在では足りない** — `vec![Lzma, Lzma]` (Deflate を**消さずに
    //    差し替える**) が「件数 2」と「Lzma が居る」を両方満たして素通りする (実測: 5 passed)
    //    Deflate は既定の codec で、実在する消費者が呼ぶのもこちら ⇒ **集合として** assert する
    #[cfg(feature = "lzma")]
    let expected: &[ResidualCodec] = &[ResidualCodec::Deflate, ResidualCodec::Lzma];
    #[cfg(not(feature = "lzma"))]
    let expected: &[ResidualCodec] = &[ResidualCodec::Deflate];
    for want in expected {
        assert!(
            v.iter().any(|c| c == want),
            "codec が matrix から欠けた: {want:?} が居ない"
        );
    }
    assert_eq!(
        v.len(),
        expected.len(),
        "codec の数が feature から導いた期待数と違う"
    );
    // ⚠️ 重複の検査は**置かない** — 上の 2 つから**論理的に導ける**ので、置くと
    //    「3 つ目の検査がある」と後の読者に数えられる到達不能な枝になる
    //    (期待する k 個の相異な要素が全部在って、かつ長さが k なら、鳩の巣原理で
    //     各々ちょうど 1 回 ⇒ 重複は起こり得ない k=1..3 で全数確認済)
    //    ⚠️ **上の長さの検査を緩めるとこの論証が崩れる**ので、緩めない
    v
}

/// 実装が**実際に使った** `scale` を、作った容器の bytes から読む
///
/// ⚠️⚠️ **test 側で min / max から導出し直さない** `src/quantize.rs` の `range()` は
/// (a) det-math の min / max (±0 の扱いが比較や `f32::min` と違う) と
/// (b) **閾値つきの定数 guard** (`if scale < 1e-10 { 1.0 }`) の両方を持つので、
/// 再導出するとその 2 つを写す必要があり、**写した瞬間に二重管理**になる
/// (閾値が動いたら黙ってずれる、`0 < range < 1e-10` の帯は「非 0」の assert を素通りする)
/// ⇒ **実装が容器に書いた値そのもの**を読めば、min / max の意味も閾値も将来の変更も
/// まとめて追従する
///
/// 配置 [実 `src/compression.rs` の `pack_v1` / `with_semantics` / quantized の extra]:
/// `marker · codec tag · SEMANTICS_ID(32) · bits(1) · min(8 LE) · scale(8 LE) · len(4 LE) · payload`
fn stored_header(packed: &[u8]) -> (f64, f64) {
    const MARKER_AND_TAG: usize = 2;
    let sem = alice_zip::law::SEMANTICS_ID;
    // ⚠️ 目的は **offset のずれの検出だけ** — 配置が変わった時に黙って別の byte を
    //    読むのを止める
    //    ⚠️ **既知の限界 (直さない)**: 比べる相手が実装自身の `SEMANTICS_ID` なので、
    //    **識別子が変わったことは原理的に検出できない** (両辺が一緒に変わる)
    //    識別子の変化は `tests/residual_semantics_id.rs` 等の担当
    assert_eq!(
        &packed[MARKER_AND_TAG..MARKER_AND_TAG + sem.len()],
        &sem[..],
        "容器の配置が変わった (識別子が想定の位置に無い)"
    );
    let min_off = MARKER_AND_TAG + sem.len() + 1;
    let min = f64::from_le_bytes(
        packed[min_off..min_off + 8]
            .try_into()
            .expect("容器に min の 8 byte が無い"),
    );
    let scale = f64::from_le_bytes(
        packed[min_off + 8..min_off + 16]
            .try_into()
            .expect("容器に scale の 8 byte が無い"),
    );
    // 安い健全性の確認 (これが許容幅を守る主役ではない 主役は「実装の値を読む」こと)
    assert!(
        scale.is_finite() && scale > 0.0,
        "容器の scale が有限の正でない: {scale}"
    );
    (min, scale)
}

/// 読んだ field が**本当に `scale` か**を関係式で確かめる
///
/// ⚠️ 配置の assert は識別子の位置しか見ず、安全網の assert は桁外れの値しか捕まえない
/// ⇒ **もっともらしい取り違え** (`min` を `scale` と読む等) はどちらも素通りする
/// [実] `range()` は `min_val` / `max_val` を f32 → f64 の**厳密変換**で作り
/// `scale = max_val - min_val` とするので、**定数 guard の帯の外**なら
/// `min + scale == max(入力)` が厳密に成り立つ ⇒ field を取り違えた瞬間に落ちる
/// ⚠️⚠️ **訂正**: 以前ここに「入力が帯の外であることは `scale > 0` 側で別に見ている」と
/// 書いていたが **これは誤り** — 帯の中では実装が `scale = 1.0` を代入するので `scale > 0` は
/// 成立してしまう (帯の中の入力を食わせると、取り違えが無いのに「取り違えた可能性」で落ちた)
/// ⇒ **前提は test 自身の入力で assert する** (下の `GUARD_BAND`、**閾値の値を 1 つ写すだけ**で
/// 導出は写していない)
///
/// ⚠️ **既知の限界 (直さない)**: 入力の最大を実装と同じ `alice_det_math::max` で取るので、
/// **その primitive 自体の欠陥は両辺で相殺する** ここで別実装を書く方が悪い (det-math には
/// 自分の gate がある)
fn assert_the_scale_field_is_the_scale(packed: &[u8], data: &[f32]) {
    /// `range()` が定数データに `1.0` を代入する閾値 ([実] `src/quantize.rs`)
    /// ⚠️ **値を 1 つだけ写している** (導出は写していない) 前提の確認にのみ使う
    const GUARD_BAND: f64 = 1e-10;
    let (min, scale) = stored_header(packed);
    // 入力の最小 / 最大も `range()` と同じ取り方で (比較や `f32::min` / `max` では ±0 の扱いが変わる)
    let min_in = f64::from(
        data.iter()
            .copied()
            .fold(f32::INFINITY, alice_det_math::min),
    );
    let max_in = f64::from(
        data.iter()
            .copied()
            .fold(f32::NEG_INFINITY, alice_det_math::max),
    );
    // ⚠️ 関係式の前提: 入力の範囲が guard の帯の外にあること (帯の中では実装が 1.0 を代入
    //    するので `min + scale == max` は成り立たない 前提が崩れた入力でこの assert を
    //    使うと、取り違えが無いのに落ちる)
    assert!(
        max_in - min_in > GUARD_BAND,
        "この assert の前提が崩れている: 入力の範囲 {} が guard の帯 {GUARD_BAND:e} 以下",
        max_in - min_in
    );
    assert_eq!(
        min + scale,
        max_in,
        "容器の min / scale が入力の最大と噛み合わない (field を取り違えた可能性)"
    );
}

/// 量子化の**段から導いた**許容幅 — 値を選ばない / 他所から写さない
///
/// [実] `quantize_16bit` = `round(clamp((v - min) / scale, 0, 1) * 65535)`、
/// `dequantize_16bit` = `(f64::from(v) / 65535.0 * scale + min_val) as f32`
/// ⇒ 丸めの半段 = `scale / 65535 / 2`
/// ⇒ 最後の f64 → f32 は **高々半 ulp** = `|戻り値| * f32::EPSILON / 2`
/// ⚠️ ulp の項は **戻ってきた値** (`got`) の大きさで測る (丸めはそちらで起きる)
/// 第 1 項が今日の入力では約 100 倍支配的なので判定は変わらないが、**変わりうる前に直す**
/// ⚠️ `scale` は**実装が使った値**を渡す ([`stored_header`] が返す値、再導出しない)
/// ⚠️ 余裕 (pad) は足していない 足す時は「選んだ余裕」と明記する (宣言しない pad は
/// 欠陥を隠す許容幅になる、許容幅は導出した非 0 の値という規則)
fn derived_bound_16bit(scale: f64, v: f32) -> f64 {
    let bound = scale / 65535.0 / 2.0 + f64::from(v.abs()) * f64::from(f32::EPSILON) / 2.0;
    assert!(
        bound.is_finite() && bound >= 0.0,
        "許容幅が有限の非負でない: {bound}"
    );
    bound
}

#[test]
fn quantized_bits16_round_trips_within_the_derived_bound_nan_and_inf_excluded_by_contract() {
    // ⚠️ NaN / inf は入れない 量子化の doc が「法則の定義域の外、量子化後の値は
    //    unspecified」と書いている ⇒ unspecified な値を固定する oracle は
    //    厳しい oracle ではなく **誤った** oracle になる
    // ⚠️ 三角関数は禁止 (決定論のため det-math 経由が正典) かつ 6.283.. は TAU の
    //    近似値として弾かれる ⇒ **有理数だけで**残差らしい列を作る (符号が混ざり、
    //    範囲が非 0 で、同じ値が続かないことだけが要件)
    let data: Vec<f32> = (0..4096)
        .map(|i| {
            let a = ((i * 37) % 101) as f32 * 0.001;
            let b = ((i * 7) % 13) as f32 * 0.01;
            a - b - 0.05
        })
        .collect();

    let mut compared = 0usize;
    for codec in codecs() {
        let packed = compress_residual_quantized_with(&data, CONSUMER_BITS, codec, CONSUMER_LEVEL)
            .expect("quantised container");
        let back = decompress_residual_quantized_strict(&packed, data.len()).expect("round trip");
        assert_eq!(back.len(), data.len(), "{codec:?}: 標本数が変わった");
        // ⚠️ 許容幅は **実装が使った scale** から作る (test 側で導出し直さない)
        assert_the_scale_field_is_the_scale(&packed, &data);
        let (_min_used, scale_used) = stored_header(&packed);
        for (i, (&want, &got)) in data.iter().zip(back.iter()).enumerate() {
            let bound = derived_bound_16bit(scale_used, got);
            let err = (f64::from(want) - f64::from(got)).abs();
            assert!(
                err <= bound,
                "{codec:?}: 標本 {i} の誤差 {err:e} が導出した許容幅 {bound:e} を超えた"
            );
            compared += 1;
        }
    }
    // ⚠️ 比較 0 件で fail (codec が 1 つも回らなかった / 入力が空だった を検出)
    assert!(compared > 0, "比較が 0 件 (何も測っていない)");
    // ⚠️⚠️ codec 数は `codecs()` と比べない — **同じ関数で両辺を数えると自己認証**になり、
    //      codec が matrix から欠けても両辺が一緒に縮んで素通りする (2026-12-22 実測:
    //      Deflate を消す変異が `--features lzma` 下で 5 passed になった)
    //      ⇒ 期待数は feature から**独立に**書き、lzma 有効時は Lzma の実在も見る
    #[cfg(feature = "lzma")]
    let expected_codecs = 2;
    #[cfg(not(feature = "lzma"))]
    let expected_codecs = 1;
    assert_eq!(
        compared,
        data.len() * expected_codecs,
        "比較件数が 期待 codec 数 × 標本数 に一致しない"
    );
}

#[test]
fn lossless_codec_layer_preserves_bits_including_negative_zero_subnormal_and_a_chosen_nan() {
    // ⚠️ codec 層の主張のみ: 渡した bit 列がそのまま返ること
    //    pipeline (model + residual) の bit 一致は **別の層の別の主張**で、
    //    `_lossless` では成り立たない (module doc の実測)
    // ⚠️ NaN は「こちらが選んだ bit 列」を往復させる
    //    **model が計算で作る NaN の bit 列には何も主張しない** (未規定)
    let data: [f32; 8] = [
        0.0,
        -0.0,
        f32::from_bits(0x0000_0001), // 最小の subnormal
        -f32::from_bits(0x0080_0000),
        f32::from_bits(0x7fc0_0001), // 選んだ NaN の bit 列
        f32::MAX,
        f32::MIN_POSITIVE,
        -1.5,
    ];

    let mut compared = 0usize;
    for codec in codecs() {
        for level in [CONSUMER_LEVEL, README_LEVEL] {
            let packed =
                compress_residual_lossless_with(&data, codec, level).expect("lossless container");
            let back =
                decompress_residual_lossless_strict(&packed, data.len()).expect("round trip");
            assert_eq!(back.len(), data.len());
            for (i, (&want, &got)) in data.iter().zip(back.iter()).enumerate() {
                // ⚠️ `==` では NaN も ±0 も判定できない bit で比べる
                assert_eq!(
                    want.to_bits(),
                    got.to_bits(),
                    "{codec:?} level {level}: 標本 {i} の bit が変わった"
                );
                compared += 1;
            }
        }
    }
    assert!(compared > 0, "比較が 0 件 (何も測っていない)");
}

#[test]
fn xor_codec_layer_preserves_bits_including_negative_zero_subnormal_and_a_chosen_nan() {
    let original: [f32; 6] = [
        -0.0,
        0.0,
        f32::from_bits(0x0000_0001),
        f32::from_bits(0x7fc0_0001),
        2.5,
        -f32::MAX,
    ];
    let model: [f32; 6] = [0.0, -0.0, 0.0, 1.0, 2.0, 1.0];

    let mut compared = 0usize;
    for codec in codecs() {
        let packed = compress_residual_xor_with(&original, &model, codec, CONSUMER_LEVEL)
            .expect("xor container");
        let back = decompress_residual_xor_strict(&packed, &model).expect("round trip");
        for (i, (&want, &got)) in original.iter().zip(back.iter()).enumerate() {
            assert_eq!(
                want.to_bits(),
                got.to_bits(),
                "{codec:?}: 標本 {i} の bit が変わった"
            );
            compared += 1;
        }
    }
    assert!(compared > 0, "比較が 0 件 (何も測っていない)");
}

#[test]
fn container_reports_the_codec_it_was_written_with() {
    let data: Vec<f32> = (0..64).map(|i| i as f32 * 0.5 - 8.0).collect();
    // ⚠️ この test の `compared` は **codec を数えている** (標本ではない) ので、
    //    入力が空でも codec が回れば素通りする ⇒ **標本数も 0 で落ちるように別に見る**
    assert!(!data.is_empty(), "入力が空 (何も符号化していない)");
    let mut compared = 0usize;
    for codec in codecs() {
        let packed =
            compress_residual_lossless_with(&data, codec, CONSUMER_LEVEL).expect("container");
        let got = residual_container_codec(&packed).expect("codec を読めない");
        assert_eq!(got, codec, "容器が書かれた codec と違う codec を名乗った");
        compared += 1;
    }
    assert!(compared > 0, "比較が 0 件");
}

#[test]
fn the_same_input_and_codec_and_level_produce_byte_identical_containers() {
    // 決定論: 同じ入力を 2 度符号化したら byte 一致でなければならない
    // ⚠️ 時間は同値でなくてよい (計測 harness の条件 4) が、byte は同値でなければならない
    let data: Vec<f32> = (0..512)
        .map(|i| ((i * 37) % 101) as f32 * 0.125 - 6.0)
        .collect();
    // ⚠️ 同上: `compared` は codec を数えるので、標本数も別に見る
    assert!(!data.is_empty(), "入力が空 (何も符号化していない)");
    let mut compared = 0usize;
    for codec in codecs() {
        let a = compress_residual_lossless_with(&data, codec, CONSUMER_LEVEL).expect("1 回目");
        let b = compress_residual_lossless_with(&data, codec, CONSUMER_LEVEL).expect("2 回目");
        assert_eq!(a, b, "{codec:?}: 同じ入力で容器の byte が違う");
        compared += 1;
    }
    assert!(compared > 0, "比較が 0 件");
}
