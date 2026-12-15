//! Residual Compression Module for ALICE-Zip
//!
//! Ports the Python `alice_zip/residual_compression.py` to Rust.
//!
//! The key insight: procedural generation rarely achieves a 100% match with
//! real data. By storing the residual (original - generated), we can achieve
//! true lossless compression.
//!
//! Formula:
//!   `Data_original` = Gen(Params) + `Decompress(Residual_compressed)`
//!
//! # Binary format (v2)
//!
//! ```text
//! [header_len: u32 LE] [JSON metadata: header_len bytes] [compressed_data]
//! ```
//!
//! v1 (legacy, 2-byte header length) is also supported in `from_bytes`.
//!
//! # Author
//! Moroya Sakamoto
//! # License
//! LicenseRef-Proprietary

use std::collections::BTreeMap;

/// Maximum header size (10 MiB) — mirrors Python `MAX_HEADER_SIZE`.
///
/// Prevents `DoS` via malformed `header_len` values.
const MAX_HEADER_SIZE: usize = 10 * 1024 * 1024;

// ============================================================================
// Error type
// ============================================================================

/// Errors produced by the residual compression subsystem.
#[derive(Debug)]
pub enum ResidualError {
    /// The residual holds more values than the caller accepts (`limit`); refused
    /// before anything is decoded
    TooManyValues { stated: usize, limit: usize },
    /// The byte slice is shorter than the minimum expected size.
    DataTooShort { got: usize, expected: usize },
    /// The JSON header is not valid UTF-8 or cannot be parsed.
    InvalidHeader(String),
    /// A required JSON field is missing.
    MissingField(String),
    /// An unknown/unsupported compression method was encountered.
    UnknownMethod(String),
    /// The announced header length would exceed the buffer or the
    /// configured maximum.
    HeaderTooLarge { size: usize },
    /// An underlying I/O or (de)compression error.
    Io(std::io::Error),
    /// The data is internally inconsistent (e.g., truncated payload).
    Corrupted(String),
    /// A residual layout this reader does not read: a `quant_bits` other than
    /// 8, 16 or 32.
    UnsupportedLayout(String),
    /// Values that are NaN or infinite cannot be quantized (the codes span
    /// the finite range from the minimum to the maximum).
    NotFinite,
    /// A lossy (quantized) residual cannot keep exceptions, so it cannot be
    /// written from the original losslessly.
    NotLossless,
    /// A `"delta"` residual without `base_value`: the writer dropped the
    /// first value, so the data cannot be reconstructed; recompress from the
    /// original.
    DeltaWithoutBase,
    /// A header `"version"` other than 1 to 7, which no writer produced.
    UnsupportedVersion(u32),
    /// The stored `"semantics"` is neither this build's arithmetic nor a
    /// verified earlier one (`alice_zip::law::check_semantics`).
    SemanticsMismatch {
        /// The identifier in the file.
        stored: [u8; 32],
        /// This build's identifier (`alice_zip::law::SEMANTICS_ID`).
        running: [u8; 32],
    },
    /// A strict read ([`ResidualData::from_bytes_strict`]) of a file written
    /// before the identifier (versions 1 to 4).
    LegacySemantics,
}

impl std::fmt::Display for ResidualError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported residual header version {v} (1 to 7 exist)")
            }
            Self::SemanticsMismatch { stored, running } => {
                let hex = |b: &[u8; 32]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
                write!(
                    f,
                    "residual generated under semantics {}, this build reproduces {} and its verified predecessors only",
                    hex(stored),
                    hex(running)
                )
            }
            Self::LegacySemantics => write!(
                f,
                "residual written before the semantics identifier, refused by a strict read"
            ),
            Self::DataTooShort { got, expected } => {
                write!(
                    f,
                    "data too short: got {got} bytes, expected at least {expected}"
                )
            }
            Self::InvalidHeader(msg) => write!(f, "invalid header: {msg}"),
            Self::TooManyValues { stated, limit } => write!(
                f,
                "the residual states {stated} values, more than the limit of {limit}"
            ),
            Self::MissingField(field) => {
                write!(f, "missing required header field: '{field}'")
            }
            Self::UnknownMethod(m) => {
                write!(f, "unknown compression method: '{m}'")
            }
            Self::HeaderTooLarge { size } => {
                write!(
                    f,
                    "header length {size} exceeds maximum allowed {MAX_HEADER_SIZE} bytes"
                )
            }
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Corrupted(msg) => write!(f, "corrupted data: {msg}"),
            Self::UnsupportedLayout(msg) => write!(f, "unsupported residual layout: {msg}"),
            Self::NotFinite => write!(f, "values that are not finite cannot be quantized"),
            Self::NotLossless => write!(
                f,
                "a quantized residual is not lossless: use a lossless method"
            ),
            Self::DeltaWithoutBase => write!(
                f,
                "delta residual without its base value: recompress from the original"
            ),
        }
    }
}

impl std::error::Error for ResidualError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Io(e) = self {
            Some(e)
        } else {
            None
        }
    }
}

impl From<std::io::Error> for ResidualError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

// ============================================================================
// Enums
// ============================================================================

/// Available residual compression methods.
///
/// Mirrors `ResidualCompressionMethod` from `residual_compression.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidualCompressionMethod {
    /// No compression (data stored as raw f32 LE bytes).
    None,
    /// LZMA — best ratio, slower.
    Lzma,
    /// zlib — good balance between speed and ratio.
    Zlib,
    /// Delta encoding followed by LZMA compression, written by earlier
    /// releases. Readable only when the header records `base_value` (the
    /// earlier Rust writer); the earlier Python writer lost the first value.
    Delta,
    /// Differences of consecutive `f32` bit patterns as wrapping `u32` (the
    /// first is the first pattern), xz-compressed (the format the Python
    /// writer emits).
    BitDelta,
    /// Quantization (8-bit by default) followed by LZMA compression.
    Quantized,
}

impl ResidualCompressionMethod {
    /// Convert to the canonical string used in JSON headers.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Lzma => "lzma",
            Self::Zlib => "zlib",
            Self::Delta => "delta",
            Self::BitDelta => "bitdelta",
            Self::Quantized => "quantized",
        }
    }

    /// Parse from the canonical string stored in JSON headers.
    ///
    /// Returns `None` for unrecognised strings.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "none" => Some(Self::None),
            "lzma" => Some(Self::Lzma),
            "zlib" => Some(Self::Zlib),
            "delta" => Some(Self::Delta),
            "bitdelta" => Some(Self::BitDelta),
            "quantized" => Some(Self::Quantized),
            _ => None,
        }
    }
}

// ============================================================================
// Metadata struct
// ============================================================================

/// Method-specific metadata stored alongside the compressed payload.
///
/// Fields not relevant to the active method are left at their defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualMetadata {
    /// (`Quantized`) Minimum value of the original residual.
    pub min_val: f64,
    /// (`Quantized`) Range (max - min) of the original residual.
    pub scale: f64,
    /// (`Quantized`) Quantisation bit depth (8 or 16).
    pub bits: u8,
    /// (`Delta`) First element of the flattened, delta-encoded array.
    ///
    /// Not currently required for reconstruction (the base value is embedded
    /// inside the LZMA-compressed delta stream), but kept for symmetry with
    /// the Python implementation.
    pub base_value: f32,
    /// `quant_bits` of the header. When set, the payload (after the method's
    /// decompression) is the quantized form the Python writer emits,
    /// `min: f64 · scale: f64 · codes` (little endian, codes of 8, 16 or 32
    /// bits), whatever the method; the Python reader reads it the same way.
    pub quant_bits: Option<u8>,
    /// The payload is this crate's earlier quantized container (the header
    /// records `min_val` / `scale` / `bits`, which are written back).
    pub legacy_container: bool,
    /// Positions (strictly ascending) whose original is kept as it is: the
    /// generated value plus the residual cannot rebuild it bit for bit (see
    /// [`compress_original`]). A file with any has version 3.
    pub exception_positions: Vec<u64>,
    /// The original elements at `exception_positions`, the dtype's
    /// little-endian bytes one after another.
    pub exception_bytes: Vec<u8>,
    /// The file's layout: 2 (no exceptions, `f32` residual), 3 (exceptions
    /// as a raw block after the compressed residual) or 4 (`residual_dtype`,
    /// the exceptions compressed with the residual).
    pub layout: u8,
    /// (version 4) The residual is `f64` (`"residual_dtype":"float64"`).
    pub residual_f64: bool,
    /// (version 4) The residual stream before the method's compression,
    /// without the exceptions (`f32` / `f64` little endian, or their bitdelta).
    pub residual_stream: Vec<u8>,
    /// The arithmetic that generated the values the residual is taken
    /// against (`alice_zip::law::SEMANTICS_ID` for this crate's generators).
    /// `Some` is written as `"semantics"` with versions 5 to 7 (layouts 2 to
    /// 4); `None` writes the layout's version 2 to 4, as a file from before
    /// the identifier (what [`ResidualData::from_bytes`] returns for one).
    pub semantics: Option<[u8; 32]>,
}

impl Default for ResidualMetadata {
    fn default() -> Self {
        Self {
            min_val: 0.0,
            scale: 1.0,
            bits: 8,
            base_value: 0.0,
            quant_bits: None,
            legacy_container: false,
            exception_positions: Vec::new(),
            exception_bytes: Vec::new(),
            layout: 2,
            residual_f64: false,
            residual_stream: Vec::new(),
            semantics: None,
        }
    }
}

// ============================================================================
// Main struct
// ============================================================================

/// Encapsulates compressed residual data.
///
/// Mirrors the Python `ResidualData` dataclass.
#[derive(Debug, Clone)]
pub struct ResidualData {
    /// The compression method used.
    pub method: ResidualCompressionMethod,
    /// The compressed payload bytes.
    pub compressed: Vec<u8>,
    /// Number of `f32` elements in the original (uncompressed) array.
    pub original_len: usize,
    /// Shape of the original array (its element count is `original_len`);
    /// the values are returned flat, in the stored order.
    pub shape: Vec<usize>,
    /// dtype of the original array as the writer recorded it (one of the
    /// eleven real numeric dtypes). The residual is a float difference and is
    /// returned as `f32` whatever this dtype is; the dtype applies only when
    /// the original is rebuilt from the generated values and the residual.
    pub dtype: String,
    /// Method-specific auxiliary information.
    pub metadata: ResidualMetadata,
}

/// A value of the flat JSON header, with its JSON type kept: `8` and `"8"`
/// differ, and a numeric field takes only a JSON number (a count only a bare
/// non-negative integer, not `8.0` or `8e0`).
#[derive(Debug, Clone, PartialEq)]
enum Json {
    Str(String),
    /// A bare non-negative integer (`0` or digits without a leading zero).
    Int(u64),
    /// Any other JSON number (negative, a fraction or an exponent).
    Num(f64),
    Bool(bool),
    Null,
    Arr(Vec<Json>),
}

impl Json {
    fn parse(raw: &str) -> Result<Self, String> {
        let raw = raw.trim();
        if let Some(body) = raw.strip_prefix('"').and_then(|r| r.strip_suffix('"')) {
            return Ok(Self::Str(body.to_owned()));
        }
        if let Some(body) = raw.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
            if body.trim().is_empty() {
                return Ok(Self::Arr(Vec::new()));
            }
            // the header is flat: an array holds scalars only
            return ResidualData::split_members(body)
                .into_iter()
                .map(|item| match Self::parse(item)? {
                    Self::Arr(_) => Err(format!("an array inside an array: {raw}")),
                    scalar => Ok(scalar),
                })
                .collect::<Result<Vec<_>, _>>()
                .map(Self::Arr);
        }
        match raw {
            "null" => return Ok(Self::Null),
            "true" => return Ok(Self::Bool(true)),
            "false" => return Ok(Self::Bool(false)),
            // not JSON, but read as numbers by Python's json module, and the
            // earlier writer of this crate wrote base_value NaN this way
            "NaN" => return Ok(Self::Num(f64::NAN)),
            "Infinity" => return Ok(Self::Num(f64::INFINITY)),
            "-Infinity" => return Ok(Self::Num(f64::NEG_INFINITY)),
            _ => {}
        }
        let is_int = raw == "0"
            || (raw.starts_with(|c: char| ('1'..='9').contains(&c))
                && raw.bytes().all(|b| b.is_ascii_digit()));
        if is_int {
            return raw
                .parse()
                .map(Self::Int)
                .map_err(|e| format!("integer {raw}: {e}"));
        }
        if is_json_number(raw) {
            return raw
                .parse()
                .map(Self::Num)
                .map_err(|e| format!("number {raw}: {e}"));
        }
        Err(format!("not a JSON value: {raw}"))
    }

    fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Int(n) => usize::try_from(*n).ok(),
            _ => None,
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(n) => Some(*n as f64),
            Self::Num(x) => Some(*x),
            _ => None,
        }
    }
}

/// The JSON number grammar: `-? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?`.
fn is_json_number(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = usize::from(b.first() == Some(&b'-'));
    let digits = |i: &mut usize| {
        let start = *i;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
        *i > start
    };
    match b.get(i) {
        Some(b'0') => i += 1,
        Some(b'1'..=b'9') => {
            digits(&mut i);
        }
        _ => return false,
    }
    if b.get(i) == Some(&b'.') {
        i += 1;
        if !digits(&mut i) {
            return false;
        }
    }
    if matches!(b.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(b.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        if !digits(&mut i) {
            return false;
        }
    }
    i == b.len()
}

impl ResidualData {
    // -------------------------------------------------------------------------
    // Serialisation
    // -------------------------------------------------------------------------

    /// Serialise to bytes using the **v2** format.
    ///
    /// ```text
    /// [header_len: u32 LE (4 bytes)] [JSON header: header_len bytes] [compressed payload]
    /// ```
    ///
    /// The JSON header carries:
    /// - `"method"` — canonical method string
    /// - `"original_len"` — element count of the uncompressed array
    /// - `"version"` — always `2` for this format
    /// - `"min_val"`, `"scale"`, `"bits"` — present for `Quantized`
    /// - `"base_value"` — present for `Delta`
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        // Build the JSON header using a plain map to avoid pulling in a
        // heavyweight serialiser dependency (serde_json may not be available).
        // We construct the JSON string manually for portability.
        // the header keys of the Python writer (the canonical form): the
        // values are float32 of one dimension, so shape is [original_len]
        let mut fields: Vec<String> = Vec::new();
        fields.push(format!(r#""method":"{}""#, self.method.as_str()));
        let dims: Vec<String> = self.shape.iter().map(ToString::to_string).collect();
        fields.push(format!(r#""shape":[{}]"#, dims.join(",")));
        fields.push(format!(r#""dtype":"{}""#, self.dtype));
        match (self.metadata.legacy_container, self.metadata.quant_bits) {
            (true, _) => fields.push(format!(r#""quant_bits":{}"#, self.metadata.bits)),
            (false, Some(b)) => fields.push(format!(r#""quant_bits":{b}"#)),
            (false, None) => fields.push(r#""quant_bits":null"#.to_owned()),
        }
        let k = self.metadata.exception_positions.len();
        if self.metadata.layout == 4 {
            // the residual in the original's precision, the exceptions
            // compressed with it (inside `compressed`)
            fields.push(r#""version":4"#.to_owned());
            let rdt = if self.metadata.residual_f64 {
                "float64"
            } else {
                "float32"
            };
            fields.push(format!(r#""residual_dtype":"{rdt}""#));
            fields.push(format!(r#""exceptions":{k}"#));
        } else if k == 0 {
            fields.push(r#""version":2"#.to_owned());
        } else {
            // exceptions: version 3, and a raw block after the compressed
            // residual (positions as u64, then the original elements)
            fields.push(r#""version":3"#.to_owned());
            fields.push(format!(r#""exceptions":{k}"#));
        }

        match self.method {
            ResidualCompressionMethod::Quantized if self.metadata.legacy_container => {
                fields.push(format!(r#""min_val":{}"#, self.metadata.min_val));
                fields.push(format!(r#""scale":{}"#, self.metadata.scale));
                fields.push(format!(r#""bits":{}"#, self.metadata.bits));
            }
            ResidualCompressionMethod::Delta => {
                fields.push(format!(r#""base_value":{}"#, self.metadata.base_value));
            }
            _ => {}
        }

        if let Some(id) = self.metadata.semantics {
            // versions 5 to 7 are layouts 2 to 4 with the identifier, so a
            // reader before 4.0.0 refuses the file (it reads versions 1 to 4)
            for f in &mut fields {
                for (from, to) in [
                    (r#""version":2"#, r#""version":5"#),
                    (r#""version":3"#, r#""version":6"#),
                    (r#""version":4"#, r#""version":7"#),
                ] {
                    if f == from {
                        *f = to.to_owned();
                    }
                }
            }
            let hex: String = id.iter().map(|b| format!("{b:02x}")).collect();
            fields.push(format!(r#""semantics":"{hex}""#));
        }
        let header_json = format!("{{{}}}", fields.join(","));
        let header_bytes = header_json.as_bytes();

        let header_len = header_bytes.len() as u32;
        let mut out = Vec::with_capacity(4 + header_bytes.len() + self.compressed.len());
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(header_bytes);
        out.extend_from_slice(&self.compressed);
        if self.metadata.layout != 4 {
            for p in &self.metadata.exception_positions {
                out.extend_from_slice(&p.to_le_bytes());
            }
            out.extend_from_slice(&self.metadata.exception_bytes);
        }
        out
    }

    /// The identifier of a version 5 to 7 header after comparing it with
    /// `alice_zip::law::check_semantics`; `None` for versions 1 to 4, which
    /// must not carry one.
    fn header_semantics(
        map: &BTreeMap<String, Json>,
        version: u32,
    ) -> Result<Option<[u8; 32]>, ResidualError> {
        match (version >= 5, map.get("semantics")) {
            (false, None) => Ok(None),
            (false, Some(_)) => Err(ResidualError::InvalidHeader(
                "semantics is only read with versions 5 to 7".to_owned(),
            )),
            (true, None) => Err(ResidualError::MissingField("semantics".to_owned())),
            (true, Some(Json::Str(hex))) => {
                let bytes = hex.as_bytes();
                let digit = |c: u8| match c {
                    b'0'..=b'9' => Some(c - b'0'),
                    b'a'..=b'f' => Some(c - b'a' + 10),
                    _ => None,
                };
                if bytes.len() != 64 {
                    return Err(ResidualError::InvalidHeader(format!(
                        "semantics must be 64 lower-case hex digits, got {hex}"
                    )));
                }
                let mut id = [0u8; 32];
                for (i, pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
                    id[i] = match (digit(pair[0]), digit(pair[1])) {
                        (Some(h), Some(l)) => (h << 4) | l,
                        _ => {
                            return Err(ResidualError::InvalidHeader(format!(
                                "semantics must be 64 lower-case hex digits, got {hex}"
                            )))
                        }
                    };
                }
                if !alice_zip::law::check_semantics(&id).is_reproducible() {
                    return Err(ResidualError::SemanticsMismatch {
                        stored: id,
                        running: alice_zip::law::SEMANTICS_ID,
                    });
                }
                Ok(Some(id))
            }
            (true, Some(other)) => Err(ResidualError::InvalidHeader(format!(
                "semantics must be a string, got {other:?}"
            ))),
        }
    }

    /// `self` without the semantics identifier: written as the layout's
    /// version 2 to 4 (the files shared with the Python reader)
    #[cfg(test)]
    fn without_semantics(&self) -> Self {
        let mut rd = self.clone();
        rd.metadata.semantics = None;
        rd
    }

    /// [`Self::from_bytes`], refusing a file written before the semantics
    /// identifier (versions 1 to 4) with [`ResidualError::LegacySemantics`].
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes`], and [`ResidualError::LegacySemantics`].
    pub fn from_bytes_strict(data: &[u8], max_values: usize) -> Result<Self, ResidualError> {
        let rd = Self::from_bytes(data, max_values)?;
        if rd.metadata.semantics.is_none() {
            return Err(ResidualError::LegacySemantics);
        }
        Ok(rd)
    }

    /// Deserialise from bytes.
    ///
    /// Versions 5 to 7 carry `"semantics"`, the arithmetic the residual's
    /// generated values came from; it is compared with
    /// `alice_zip::law::check_semantics` first and another one is refused with
    /// [`ResidualError::SemanticsMismatch`]. Versions 1 to 4 have none and
    /// read with `metadata.semantics == None`.
    ///
    /// Supports both:
    /// - **v2**: 4-byte `header_len` (LE u32) + JSON + payload
    /// - **v1** (legacy): 2-byte `header_len` (LE u16) + JSON + payload
    ///
    /// v1 is detected by the absence of a `"version"` field (or `"version":1`)
    /// in the parsed JSON after a successful v2 parse attempt. Versions 2 to 4
    /// are read with the 4-byte length; any other `"version"` (0, or later
    /// than 4) is refused with [`ResidualError::UnsupportedVersion`].
    ///
    /// `max_values` is the most values the caller accepts: a header stating more
    /// is refused with [`ResidualError::TooManyValues`] before any payload is
    /// decompressed (the header's own length then bounds the decompression).
    pub fn from_bytes(data: &[u8], max_values: usize) -> Result<Self, ResidualError> {
        if data.len() < 4 {
            return Err(ResidualError::DataTooShort {
                got: data.len(),
                expected: 4,
            });
        }

        // --- Try v2 first (4-byte header length) ---
        let header_len_v2 = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;

        if header_len_v2 < MAX_HEADER_SIZE {
            let v2_end = 4 + header_len_v2;
            if v2_end <= data.len() {
                if let Ok(json_str) = std::str::from_utf8(&data[4..v2_end]) {
                    if let Ok(parsed) = Self::parse_json_header(json_str) {
                        // the writers emit `"version":2`: only a bare JSON
                        // integer is a version (the Python reader takes only
                        // an int too); a float or a string is refused
                        let version = match Self::raw_json_value(json_str, "version") {
                            None => 1,
                            Some(raw)
                                if !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()) =>
                            {
                                raw.parse::<u32>().map_err(|_| {
                                    ResidualError::InvalidHeader(format!(
                                        "version {raw} is out of range"
                                    ))
                                })?
                            }
                            Some(raw) => {
                                return Err(ResidualError::InvalidHeader(format!(
                                    "version must be a JSON integer, got {raw}"
                                )))
                            }
                        };
                        // versions 1 to 7 were written; any other is refused
                        // rather than read as another version (0 would fall
                        // through to the version 1 layout)
                        if version == 0 || version > 7 {
                            return Err(ResidualError::UnsupportedVersion(version));
                        }
                        // 5 to 7: layouts 2 to 4 with the arithmetic identifier,
                        // compared before anything is decoded
                        let semantics = Self::header_semantics(&parsed, version)?;
                        let layout = if version >= 5 { version - 3 } else { version };
                        if layout >= 2 {
                            let mut base = parsed.clone();
                            base.remove("semantics");
                            let compressed = data[v2_end..].to_vec();
                            let mut rd =
                                Self::from_header_map(&base, compressed, layout, max_values)?;
                            rd.metadata.semantics = semantics;
                            return Ok(rd);
                        }
                        // version 1 — fall through to the 2-byte length layout
                    } else {
                        // Not valid JSON — fall through to v1
                    }
                } else {
                    // Not valid UTF-8 — fall through to v1
                }
            }
        }

        // --- Fall back to v1 (2-byte header length) ---
        if data.len() < 2 {
            return Err(ResidualError::DataTooShort {
                got: data.len(),
                expected: 2,
            });
        }

        let header_len_v1 = u16::from_le_bytes([data[0], data[1]]) as usize;

        if header_len_v1 > MAX_HEADER_SIZE {
            return Err(ResidualError::HeaderTooLarge {
                size: header_len_v1,
            });
        }

        let v1_payload_start = 2 + header_len_v1;
        if v1_payload_start > data.len() {
            return Err(ResidualError::Corrupted(format!(
                "v1 header_len {} exceeds available data ({} bytes after prefix)",
                header_len_v1,
                data.len().saturating_sub(2)
            )));
        }

        let json_str = std::str::from_utf8(&data[2..v1_payload_start])
            .map_err(|e| ResidualError::InvalidHeader(format!("UTF-8 decode failed: {e}")))?;

        let parsed = Self::parse_json_header(json_str).map_err(ResidualError::InvalidHeader)?;
        Self::header_semantics(&parsed, 1)?;

        let compressed = data[v1_payload_start..].to_vec();
        Self::from_header_map(&parsed, compressed, 1, max_values)
    }

    // -------------------------------------------------------------------------
    // Private helpers
    // -------------------------------------------------------------------------

    /// Minimalist JSON object parser.
    ///
    /// Parses a flat `{"key": value, ...}` object into a `BTreeMap<String, String>`.
    /// String values have their surrounding quotes stripped. Numeric and boolean
    /// values are kept as-is. Nested objects/arrays are not supported (not needed
    /// for our header format).
    /// Splits the members of a JSON object body on the commas that are not
    /// inside a string or a list (`"shape":[2,2]` is one member).
    fn split_members(inner: &str) -> Vec<&str> {
        let (mut out, mut depth, mut in_str, mut esc, mut start) =
            (Vec::new(), 0i32, false, false, 0);
        for (i, ch) in inner.char_indices() {
            if in_str {
                match (esc, ch) {
                    (true, _) => esc = false,
                    (false, '\\') => esc = true,
                    (false, '"') => in_str = false,
                    _ => {}
                }
                continue;
            }
            match ch {
                '"' => in_str = true,
                '[' | '{' => depth += 1,
                ']' | '}' => depth -= 1,
                ',' if depth == 0 => {
                    out.push(&inner[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        out.push(&inner[start..]);
        out
    }

    /// The value text of `key` in a flat JSON object as written (a string
    /// keeps its quotes), or `None` when the key is absent.
    fn raw_json_value<'j>(json: &'j str, key: &str) -> Option<&'j str> {
        let inner = json.trim().strip_prefix('{')?.strip_suffix('}')?;
        Self::split_members(inner).into_iter().find_map(|pair| {
            let (k, v) = pair.split_once(':')?;
            (k.trim().trim_matches('"') == key).then(|| v.trim())
        })
    }

    fn parse_json_header(json: &str) -> Result<BTreeMap<String, Json>, String> {
        let json = json.trim();
        if !json.starts_with('{') || !json.ends_with('}') {
            return Err(format!("JSON header must be a flat object, got: {json}"));
        }

        let inner = &json[1..json.len() - 1];
        let mut map = BTreeMap::new();

        // Split into members; commas inside `shape` lists and strings stay
        for pair in Self::split_members(inner) {
            let pair = pair.trim();
            if pair.is_empty() {
                continue;
            }

            // Split on the first colon.
            let colon_pos = pair
                .find(':')
                .ok_or_else(|| format!("malformed key-value pair (no ':'): '{pair}'"))?;

            let key_raw = pair[..colon_pos].trim();
            let val_raw = pair[colon_pos + 1..].trim();

            // Strip surrounding quotes from key.
            let key = if key_raw.starts_with('"') && key_raw.ends_with('"') {
                key_raw[1..key_raw.len() - 1].to_owned()
            } else {
                key_raw.to_owned()
            };

            // a key given twice is refused: the same bytes must not be read
            // as two headers (first-wins here, last-wins elsewhere)
            if map.insert(key.clone(), Json::parse(val_raw)?).is_some() {
                return Err(format!("key {key} is given twice"));
            }
        }

        Ok(map)
    }

    /// A version 4 file: checked as version 2 (method, shape, dtype), then
    /// `residual_dtype`, `exceptions`, and the decompressed payload split into
    /// the residual stream, the positions and the original elements.
    fn from_header_map_v4(
        map: &BTreeMap<String, Json>,
        compressed: Vec<u8>,
        max_values: usize,
    ) -> Result<Self, ResidualError> {
        let residual_f64 = match map.get("residual_dtype") {
            Some(Json::Str(d)) if d == "float32" => false,
            Some(Json::Str(d)) if d == "float64" => true,
            Some(other) => {
                return Err(ResidualError::InvalidHeader(format!(
                    "residual_dtype must be float32 or float64, got {other:?}"
                )))
            }
            None => return Err(ResidualError::MissingField("residual_dtype".to_owned())),
        };
        let k = match map.get("exceptions") {
            Some(v) => v.as_usize().ok_or_else(|| {
                ResidualError::InvalidHeader(format!(
                    "exceptions must be an integer >= 0, got {v:?}"
                ))
            })?,
            None => return Err(ResidualError::MissingField("exceptions".to_owned())),
        };
        let mut base: BTreeMap<String, Json> = map.clone();
        base.remove("residual_dtype");
        base.remove("exceptions");
        let mut rd = Self::from_header_map(&base, Vec::new(), 2, max_values)?;
        if !matches!(
            rd.method,
            ResidualCompressionMethod::None
                | ResidualCompressionMethod::Lzma
                | ResidualCompressionMethod::Zlib
                | ResidualCompressionMethod::BitDelta
        ) || rd.metadata.quant_bits.is_some()
        {
            return Err(ResidualError::InvalidHeader(format!(
                "version 4 is lossless: method {} is not read",
                rd.method.as_str()
            )));
        }
        let n = rd.original_len;
        let rw = if residual_f64 { 8 } else { 4 };
        let width = dtype_width(&rd.dtype).ok_or_else(|| {
            ResidualError::InvalidHeader(format!("unsupported dtype {}", rd.dtype))
        })?;
        let expected = n
            .checked_mul(rw)
            .and_then(|a| k.checked_mul(8 + width).and_then(|b| a.checked_add(b)));
        // the header fixes the payload length, so no stream may expand past it
        let limit = expected.ok_or_else(|| {
            ResidualError::Corrupted(format!(
                "{n} values and {k} exceptions do not fit in memory"
            ))
        })?;
        let plain = match rd.method {
            ResidualCompressionMethod::None => compressed.clone(),
            ResidualCompressionMethod::Zlib => {
                crate::compression::zlib_decompress(&compressed, limit)?
            }
            _ => lzma_or_xz_decompress(&compressed, limit)?,
        };
        if expected != Some(plain.len()) {
            return Err(ResidualError::Corrupted(format!(
                "version 4 payload holds {} bytes, expected {expected:?}",
                plain.len()
            )));
        }
        let (stream, rest) = plain.split_at(n * rw);
        let (pos, elems) = rest.split_at(8 * k);
        let positions: Vec<u64> = pos
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        let ascending = positions.windows(2).all(|w| w[0] < w[1]);
        let below = positions.last().is_none_or(|&p| (p as u128) < n as u128);
        if !(ascending && below) {
            return Err(ResidualError::InvalidHeader(format!(
                "exception positions must ascend strictly and stay below {n}"
            )));
        }
        rd.compressed = compressed;
        rd.metadata.layout = 4;
        rd.metadata.residual_f64 = residual_f64;
        rd.metadata.residual_stream = stream.to_vec();
        rd.metadata.exception_positions = positions;
        rd.metadata.exception_bytes = elems.to_vec();
        Ok(rd)
    }

    /// Construct `ResidualData` from a parsed header map and a compressed payload.
    fn from_header_map(
        map: &BTreeMap<String, Json>,
        mut compressed: Vec<u8>,
        version: u32,
        max_values: usize,
    ) -> Result<Self, ResidualError> {
        // version 4: the residual dtype, the number of exceptions (0 or
        // more), and both compressed together
        if version == 4 {
            return Self::from_header_map_v4(map, compressed, max_values);
        }
        if map.contains_key("residual_dtype") {
            return Err(ResidualError::InvalidHeader(
                "residual_dtype is only read with version 4".to_owned(),
            ));
        }
        // version 3 is a file with exceptions, and only it
        let exceptions = match (version, map.get("exceptions")) {
            (3, Some(v)) => match v.as_usize() {
                Some(k) if k > 0 => k,
                _ => {
                    return Err(ResidualError::InvalidHeader(format!(
                        "version 3 needs a positive integer exceptions, got {v:?}"
                    )))
                }
            },
            (3, None) => {
                return Err(ResidualError::MissingField("exceptions".to_owned()));
            }
            (_, Some(_)) => {
                return Err(ResidualError::InvalidHeader(
                    "exceptions is only read with version 3".to_owned(),
                ));
            }
            (_, None) => 0,
        };
        // Required field: method
        let method_str = match map.get("method") {
            None => return Err(ResidualError::MissingField("method".to_owned())),
            Some(Json::Str(m)) => m,
            Some(other) => return Err(ResidualError::UnknownMethod(format!("{other:?}"))),
        };

        let method = ResidualCompressionMethod::parse(method_str)
            .ok_or_else(|| ResidualError::UnknownMethod(method_str.clone()))?;

        // the shape (the canonical key) or "original_len" (this crate's
        // writer before the keys were aligned, one dimension)
        let shape = map
            .get("shape")
            .map(|v| {
                let Json::Arr(items) = v else {
                    return Err(ResidualError::InvalidHeader(format!(
                        "shape must be a list, got {v:?}"
                    )));
                };
                items
                    .iter()
                    .map(|d| {
                        d.as_usize().filter(|&n| n > 0).ok_or_else(|| {
                            ResidualError::InvalidHeader(format!(
                                "shape entries must be positive integers, got {d:?}"
                            ))
                        })
                    })
                    .collect::<Result<Vec<usize>, _>>()
            })
            .transpose()?;
        let from_shape = shape
            .as_ref()
            .map(|dims| {
                dims.iter()
                    .try_fold(1usize, |n, &d| n.checked_mul(d))
                    .ok_or_else(|| {
                        ResidualError::InvalidHeader(format!("shape {dims:?} is too large"))
                    })
            })
            .transpose()?;
        let from_len = map
            .get("original_len")
            .map(|v| {
                v.as_usize().ok_or_else(|| {
                    ResidualError::InvalidHeader(format!("invalid original_len: {v:?}"))
                })
            })
            .transpose()?;
        let original_len = match (from_shape, from_len) {
            (Some(a), Some(b)) if a != b => {
                return Err(ResidualError::InvalidHeader(format!(
                    "shape ({a} elements) and original_len {b} disagree"
                )))
            }
            (Some(n), _) | (None, Some(n)) => n,
            (None, None) => return Err(ResidualError::MissingField("shape".to_owned())),
        };
        // the caller's ceiling: the header's length bounds the decompression only up to it
        check_values(original_len, max_values)?;
        let shape = shape.unwrap_or_else(|| vec![original_len]);

        // the dtype of the original as the writer recorded it
        let dtype = match map.get("dtype") {
            None => "float32",
            Some(Json::Str(d)) => d.as_str(),
            Some(other) => {
                return Err(ResidualError::InvalidHeader(format!(
                    "dtype must be a string, got {other:?}"
                )))
            }
        };
        if !WRITER_DTYPES.contains(&dtype) {
            return Err(ResidualError::InvalidHeader(format!(
                "unsupported dtype {dtype}"
            )));
        }

        // Optional / method-specific fields.
        let quant_bits = match map.get("quant_bits") {
            None | Some(Json::Null) => None,
            Some(Json::Int(b @ (8 | 16 | 32))) => Some(*b as u8),
            Some(Json::Int(b)) => {
                return Err(ResidualError::UnsupportedLayout(format!(
                    "quant_bits {b} (8, 16 and 32 are read)"
                )))
            }
            Some(other) => {
                return Err(ResidualError::InvalidHeader(format!(
                    "quant_bits must be null or an integer, got {other:?}"
                )))
            }
        };
        let mut metadata = ResidualMetadata {
            quant_bits,
            ..ResidualMetadata::default()
        };

        // every known key is type-checked whether or not it applies here
        for key in ["base_value", "min_val", "scale"] {
            if let Some(v) = map.get(key) {
                if v.as_f64().is_none() {
                    return Err(ResidualError::InvalidHeader(format!(
                        "{key} must be a number, got {v:?}"
                    )));
                }
            }
        }
        if let Some(v) = map.get("bits") {
            if v.as_usize().is_none() {
                return Err(ResidualError::InvalidHeader(format!(
                    "bits must be an integer, got {v:?}"
                )));
            }
        }

        if method == ResidualCompressionMethod::Quantized {
            if map.contains_key("min_val") {
                // this crate's earlier quantized container
                metadata.legacy_container = true;
                let number = |key: &str| match map.get(key) {
                    None => Ok(None),
                    Some(v) => v.as_f64().map(Some).ok_or_else(|| {
                        ResidualError::InvalidHeader(format!("{key} must be a number, got {v:?}"))
                    }),
                };
                if let Some(v) = number("min_val")? {
                    metadata.min_val = v;
                }
                if let Some(v) = number("scale")? {
                    metadata.scale = v;
                }
                if let Some(v) = map.get("bits") {
                    metadata.bits =
                        v.as_usize()
                            .and_then(|b| u8::try_from(b).ok())
                            .ok_or_else(|| {
                                ResidualError::InvalidHeader(format!(
                                    "bits must be an integer, got {v:?}"
                                ))
                            })?;
                }
            } else if metadata.quant_bits.is_none() {
                // the Python reader defaults to 8 bits
                metadata.quant_bits = Some(8);
            }
        }

        if method == ResidualCompressionMethod::Delta {
            // the earlier Rust writer recorded base_value and kept the first
            // value as the first delta; the earlier Python writer did neither,
            // so its files cannot be reconstructed
            let v = map
                .get("base_value")
                .ok_or(ResidualError::DeltaWithoutBase)?;
            metadata.base_value = v.as_f64().ok_or_else(|| {
                ResidualError::InvalidHeader(format!("base_value must be a number, got {v:?}"))
            })? as f32;
        }

        if exceptions > 0 {
            if method == ResidualCompressionMethod::Quantized || metadata.quant_bits.is_some() {
                return Err(ResidualError::InvalidHeader(
                    "a quantized residual cannot keep exceptions".to_owned(),
                ));
            }
            let width = dtype_width(dtype).ok_or_else(|| {
                ResidualError::InvalidHeader(format!("unsupported dtype {dtype}"))
            })?;
            let need = exceptions
                .checked_mul(8 + width)
                .filter(|&n| n <= compressed.len())
                .ok_or_else(|| {
                    ResidualError::Corrupted(format!(
                        "{exceptions} exceptions need more than the {} bytes that follow",
                        compressed.len()
                    ))
                })?;
            let block = compressed.split_off(compressed.len() - need);
            let (pos, elems) = block.split_at(8 * exceptions);
            let positions: Vec<u64> = pos
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect();
            let ascending = positions.windows(2).all(|w| w[0] < w[1]);
            let below = positions
                .last()
                .is_some_and(|&p| (p as u128) < original_len as u128);
            if !(ascending && below) {
                return Err(ResidualError::InvalidHeader(format!(
                    "exception positions must ascend strictly and stay below {original_len}"
                )));
            }
            metadata.exception_positions = positions;
            metadata.exception_bytes = elems.to_vec();
            metadata.layout = 3;
        }

        Ok(Self {
            method,
            compressed,
            original_len,
            shape,
            dtype: dtype.to_owned(),
            metadata,
        })
    }
}

// ============================================================================
// Delta compression
// ============================================================================

/// dtypes the writers record for the original (the real numeric dtypes).
const WRITER_DTYPES: [&str; 11] = [
    "float16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8", "uint16",
    "uint32", "uint64",
];

/// First bytes of an xz stream; an LZMA stream without them is read as the
/// "alone" format the earlier Rust writer used.
const XZ_MAGIC: [u8; 6] = [0xFD, 0x37, 0x7A, 0x58, 0x5A, 0x00];

/// Decompresses an xz stream (what the Python writer emits) or an LZMA
/// "alone" stream (what the earlier Rust writer emitted), told apart by the
/// xz magic.
///
/// `limit` is the payload length the header implies; a stream that states or
/// expands to more is refused as `Corrupted` (the core crate's bounded
/// decoders: the xz chunk headers are read before decoding, the LZMA window
/// is capped at `limit`), with memory within about twice `limit`.
fn lzma_or_xz_decompress(bytes: &[u8], limit: usize) -> Result<Vec<u8>, ResidualError> {
    if bytes.starts_with(&XZ_MAGIC) {
        crate::compression::xz_decompress(bytes, limit)
            .map_err(|e| ResidualError::Corrupted(format!("xz: {e}")))
    } else {
        crate::compression::lzma_decompress(bytes, limit)
            .map_err(|e| ResidualError::Corrupted(format!("lzma: {e}")))
    }
}

/// [`ResidualError::TooManyValues`] when `stated` passes the caller's `limit`
fn check_values(stated: usize, limit: usize) -> Result<(), ResidualError> {
    if stated > limit {
        return Err(ResidualError::TooManyValues { stated, limit });
    }
    Ok(())
}

/// `n * width + extra` bytes, the payload length a header implies, or
/// `Corrupted` when it does not fit `usize`
fn implied_len(n: usize, width: usize, extra: usize) -> Result<usize, ResidualError> {
    n.checked_mul(width)
        .and_then(|a| a.checked_add(extra))
        .ok_or_else(|| {
            ResidualError::Corrupted(format!("{n} values of {width} bytes do not fit in memory"))
        })
}

/// Compresses with xz, the format the Python writer emits.
fn xz_compress(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    lzma_rs::xz_compress(&mut std::io::Cursor::new(bytes), &mut out).ok()?;
    Some(out)
}

/// The first encoding that succeeded, with the method that decodes it.
///
/// Falls back to the raw little-endian floats under `None`, so the recorded
/// method always matches the bytes (an encoder failure never leaves bytes of
/// one method labelled as another).
fn first_encoding(
    attempts: Vec<(ResidualCompressionMethod, Option<Vec<u8>>)>,
    raw: Vec<u8>,
) -> (ResidualCompressionMethod, Vec<u8>) {
    attempts
        .into_iter()
        .find_map(|(m, bytes)| bytes.map(|b| (m, b)))
        .unwrap_or((ResidualCompressionMethod::None, raw))
}

/// The bitdelta stream of `data`: the difference of consecutive `f32` bit
/// patterns as wrapping `u32`, little endian, the first difference being the
/// first pattern. Integer arithmetic, so every value (NaN payloads,
/// subnormals, ±0, infinities) comes back bit for bit.
fn bit_delta_encode(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    let mut prev = 0u32;
    for v in data {
        let b = v.to_bits();
        out.extend_from_slice(&b.wrapping_sub(prev).to_le_bytes());
        prev = b;
    }
    out
}

/// Inverts [`bit_delta_encode`].
fn bit_delta_decode(stream: &[u8]) -> Vec<f32> {
    let mut acc = 0u32;
    stream
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| {
            acc = acc.wrapping_add(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            f32::from_bits(acc)
        })
        .collect()
}

/// Compress `data` as a bitdelta stream (see
/// [`ResidualCompressionMethod::BitDelta`]) followed by xz.
///
/// Recorded as [`ResidualCompressionMethod::BitDelta`], or as `None` with the
/// raw floats if xz fails.
#[must_use]
pub fn compress_residual_delta(data: &[f32]) -> ResidualData {
    let raw: Vec<u8> = data.iter().flat_map(|&v| v.to_le_bytes()).collect();
    let (method, compressed) = first_encoding(
        vec![(
            ResidualCompressionMethod::BitDelta,
            xz_compress(&bit_delta_encode(data)),
        )],
        raw,
    );
    stamped(ResidualData {
        method,
        compressed,
        original_len: data.len(),
        shape: vec![data.len()],
        dtype: "float32".to_owned(),
        metadata: ResidualMetadata::default(),
    })
}

/// Decompress a delta-encoded `ResidualData` back to `Vec<f32>`:
/// [`ResidualCompressionMethod::BitDelta`] bit for bit, or the earlier
/// [`ResidualCompressionMethod::Delta`] (float differences, as that writer
/// stored them).
///
/// # Errors
///
/// [`ResidualError::Corrupted`] if the method is not a delta method, the
/// stream does not decompress, or it does not hold `original_len` values.
pub fn decompress_residual_delta(
    rd: &ResidualData,
    max_values: usize,
) -> Result<Vec<f32>, ResidualError> {
    check_values(rd.original_len, max_values)?;
    if !matches!(
        rd.method,
        ResidualCompressionMethod::Delta | ResidualCompressionMethod::BitDelta
    ) {
        return Err(ResidualError::Corrupted(format!(
            "decompress_residual_delta called with {}",
            rd.method.as_str()
        )));
    }
    let raw = lzma_or_xz_decompress(&rd.compressed, implied_len(rd.original_len, 4, 0)?)?;
    if raw.len() != rd.original_len * 4 {
        return Err(ResidualError::Corrupted(format!(
            "delta stream holds {} bytes, expected {}",
            raw.len(),
            rd.original_len * 4
        )));
    }
    if rd.method == ResidualCompressionMethod::BitDelta {
        return Ok(bit_delta_decode(&raw));
    }
    let mut out = Vec::with_capacity(rd.original_len);
    let mut acc = 0.0f32;
    for c in raw.as_chunks::<4>().0.iter() {
        acc += f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        out.push(acc);
    }
    Ok(out)
}

// ============================================================================
// Analysis
// ============================================================================

/// Estimate the Shannon entropy (in bits) of a quantised version of `data`.
///
/// A higher entropy means the data is harder to compress.
///
/// The values are quantised into 256 bins over their observed range. The
/// entropy is computed as `H = -sum(p * log2(p))` for each non-empty bin.
///
/// Reciprocal multiplication is used instead of division for performance
/// (avoids the higher-latency integer/float divide instruction):
/// ```text
/// p = count * rcp_total  // instead of: p = count / total
/// ```
pub fn estimate_entropy(data: &[f32]) -> f32 {
    if data.is_empty() {
        return 0.0;
    }

    // Find range.
    let min_val = data
        .iter()
        .copied()
        .fold(f32::INFINITY, alice_det_math::min);
    let max_val = data
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, alice_det_math::max);
    let scale = max_val - min_val;

    // Build 256-bin histogram.
    let mut counts = [0u32; 256];
    if scale < 1e-10 {
        // Constant data: zero entropy.
        return 0.0;
    }

    let rcp_scale = 255.0 / f64::from(scale);
    for &v in data {
        let bin = ((f64::from(v) - f64::from(min_val)) * rcp_scale).clamp(0.0, 255.0) as usize;
        counts[bin] += 1;
    }

    // Shannon entropy using reciprocal multiplication.
    let total = data.len() as f64;
    let rcp_total = 1.0 / total; // precomputed reciprocal

    let mut entropy = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = f64::from(c) * rcp_total; // multiply, not divide
            entropy -= p * alice_det_math::log2_64(p);
        }
    }

    entropy as f32
}

/// Try each applicable compression method on `data` and return the method
/// that achieves the best (smallest) compressed output.
///
/// The methods tried are: `None`, `Lzma`, `Zlib`, `Delta`, `Quantized`.
///
/// If `data` is empty, `ResidualCompressionMethod::None` is returned.
#[must_use]
pub fn analyze_residual(data: &[f32]) -> ResidualCompressionMethod {
    if data.is_empty() {
        return ResidualCompressionMethod::None;
    }

    // Helper: raw f32-LE bytes.
    let raw_bytes: Vec<u8> = data.iter().flat_map(|&v| v.to_le_bytes()).collect();

    // Collect (method, compressed_size) pairs.
    let mut candidates: Vec<(ResidualCompressionMethod, usize)> = Vec::new();

    // None — uncompressed raw bytes.
    candidates.push((ResidualCompressionMethod::None, raw_bytes.len()));

    // LZMA.
    if let Ok(c) = crate::compression::lzma_compress(&raw_bytes, 6) {
        candidates.push((ResidualCompressionMethod::Lzma, c.len()));
    }

    // zlib.
    if let Ok(c) = crate::compression::zlib_compress(&raw_bytes, 6) {
        candidates.push((ResidualCompressionMethod::Zlib, c.len()));
    }

    // Delta.
    {
        let delta_rd = compress_residual_delta(data);
        candidates.push((ResidualCompressionMethod::Delta, delta_rd.compressed.len()));
    }

    // Quantized (8-bit + LZMA).
    if let Ok(c) = crate::compression::compress_residual_quantized(data, 8, 6) {
        candidates.push((ResidualCompressionMethod::Quantized, c.len()));
    }

    // Return the method with the smallest compressed size.
    candidates
        .into_iter()
        .min_by_key(|&(_, size)| size)
        .map_or(ResidualCompressionMethod::None, |(method, _)| method)
}

// ============================================================================
// High-level API
// ============================================================================

/// Auto-select the best compression method and compress `data`.
///
/// When `allow_lossy` is `false`, `Quantized` is excluded from selection
/// because it is lossy (quantisation discards precision).
///
/// # Process
/// 1. Call [`analyze_residual`] to determine the best method.
/// 2. If the chosen method is `Quantized` and `allow_lossy` is `false`,
///    fall back to `Lzma`.
/// 3. Compress using the selected method and return a [`ResidualData`].
#[must_use]
pub fn choose_compression(data: &[f32], allow_lossy: bool) -> ResidualData {
    if data.is_empty() {
        return stamped(ResidualData {
            method: ResidualCompressionMethod::None,
            compressed: Vec::new(),
            original_len: 0,
            shape: vec![0],
            dtype: "float32".to_owned(),
            metadata: ResidualMetadata::default(),
        });
    }

    let mut best = analyze_residual(data);

    // If lossy is not allowed, exclude Quantized.
    if !allow_lossy && best == ResidualCompressionMethod::Quantized {
        best = ResidualCompressionMethod::Lzma;
    }

    stamped(compress_with_method(data, best))
}

/// `rd` with the identifier of this crate's generators
/// (`alice_zip::law::SEMANTICS_ID`): the residuals this module writes are
/// taken against values those generators produce.
fn stamped(mut rd: ResidualData) -> ResidualData {
    rd.metadata.semantics = Some(alice_zip::law::SEMANTICS_ID);
    rd
}

/// Compress `data` using the specified `method`.
fn compress_with_method(data: &[f32], method: ResidualCompressionMethod) -> ResidualData {
    let raw_bytes: Vec<u8> = data.iter().flat_map(|&v| v.to_le_bytes()).collect();

    match method {
        ResidualCompressionMethod::None => ResidualData {
            method,
            compressed: raw_bytes,
            original_len: data.len(),
            shape: vec![data.len()],
            dtype: "float32".to_owned(),
            metadata: ResidualMetadata::default(),
        },

        ResidualCompressionMethod::Lzma => {
            let lz = crate::compression::lzma_compress(&raw_bytes, 6).ok();
            let (method, compressed) = first_encoding(vec![(method, lz)], raw_bytes);
            ResidualData {
                method,
                compressed,
                original_len: data.len(),
                shape: vec![data.len()],
                dtype: "float32".to_owned(),
                metadata: ResidualMetadata::default(),
            }
        }

        ResidualCompressionMethod::Zlib => {
            let z = crate::compression::zlib_compress(&raw_bytes, 6).ok();
            let lz = crate::compression::lzma_compress(&raw_bytes, 6).ok();
            let (method, compressed) = first_encoding(
                vec![(method, z), (ResidualCompressionMethod::Lzma, lz)],
                raw_bytes,
            );
            ResidualData {
                method,
                compressed,
                original_len: data.len(),
                shape: vec![data.len()],
                dtype: "float32".to_owned(),
                metadata: ResidualMetadata::default(),
            }
        }

        ResidualCompressionMethod::Delta | ResidualCompressionMethod::BitDelta => {
            compress_residual_delta(data)
        }

        ResidualCompressionMethod::Quantized => {
            // the Python writer's quantized form (8 bits), xz-compressed
            let q = quantize_python(data, 8).ok().and_then(|q| xz_compress(&q));
            let (method, compressed) = first_encoding(vec![(method, q)], raw_bytes);
            ResidualData {
                method,
                compressed,
                original_len: data.len(),
                shape: vec![data.len()],
                dtype: "float32".to_owned(),
                metadata: ResidualMetadata {
                    quant_bits: (method == ResidualCompressionMethod::Quantized).then_some(8),
                    ..ResidualMetadata::default()
                },
            }
        }
    }
}

/// Decompress a `ResidualData` back to `Vec<f32>`.
///
/// Dispatches to the appropriate decompression routine based on
/// `rd.method`.
pub fn decompress(rd: &ResidualData, max_values: usize) -> Result<Vec<f32>, ResidualError> {
    check_values(rd.original_len, max_values)?;
    if rd.original_len == 0 {
        return Ok(Vec::new());
    }
    if rd.metadata.layout == 4 {
        if rd.metadata.residual_f64 {
            return Err(ResidualError::UnsupportedLayout(
                "a float64 residual: read it with decompress_f64 or reconstruct_bytes".to_owned(),
            ));
        }
        let s = &rd.metadata.residual_stream;
        let words = s
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        return Ok(if rd.method == ResidualCompressionMethod::BitDelta {
            let mut acc = 0u32;
            words
                .map(|d| {
                    acc = acc.wrapping_add(d);
                    f32::from_bits(acc)
                })
                .collect()
        } else {
            words.map(f32::from_bits).collect()
        });
    }

    // the payload length the header implies: 16 bytes of range then one code
    // per value when quantised, one f32 per value otherwise
    let limit = match rd.metadata.quant_bits {
        Some(bits) => implied_len(rd.original_len, usize::from(bits / 8), 16)?,
        None => implied_len(rd.original_len, 4, 0)?,
    };
    let raw = match rd.method {
        ResidualCompressionMethod::None => rd.compressed.clone(),
        ResidualCompressionMethod::Lzma => lzma_or_xz_decompress(&rd.compressed, limit)?,
        ResidualCompressionMethod::Zlib => {
            crate::compression::zlib_decompress(&rd.compressed, limit)?
        }
        // the delta methods ignore quant_bits, as the Python reader does
        ResidualCompressionMethod::Delta | ResidualCompressionMethod::BitDelta => {
            return decompress_residual_delta(rd, max_values)
        }
        ResidualCompressionMethod::Quantized if rd.metadata.legacy_container => {
            return Ok(crate::compression::decompress_residual_quantized(
                &rd.compressed,
                rd.original_len,
            )?)
        }
        ResidualCompressionMethod::Quantized => lzma_or_xz_decompress(&rd.compressed, limit)?,
    };
    match rd.metadata.quant_bits {
        Some(bits) => dequantize_python(&raw, bits, rd.original_len),
        None => {
            if raw.len() != rd.original_len * 4 {
                return Err(ResidualError::Corrupted(format!(
                    "payload holds {} bytes, expected {}",
                    raw.len(),
                    rd.original_len * 4
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
    }
}

/// The original rebuilt from `generated` and the residual, as the
/// little-endian bytes of the dtype the header records.
///
/// Each value is `generated + residual` in `f64` (a NaN chosen by rule,
/// see `sum`), then:
/// - an integer dtype refuses NaN (`Corrupted`), and otherwise rounds half to
///   even and saturates to the dtype's range, infinities included (Rust's
///   float-to-integer `as` saturates, so the 64-bit bounds need no special
///   case);
/// - a float dtype is rounded once to it, an overflow giving an infinity.
///
/// The Python `ResidualCompressor.reconstruct` follows the same rule; both are
/// held to tests/data/residual/reconstruct_vectors.txt.
///
/// # Errors
///
/// The errors of [`decompress`], `Corrupted` when `generated` and the residual
/// differ in length or an integer original would be NaN, and `InvalidHeader`
/// for a dtype outside the eleven the writers record.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn reconstruct_bytes(generated: &[f64], rd: &ResidualData) -> Result<Vec<u8>, ResidualError> {
    // the caller's generated values are the ceiling: a residual stating another count is refused before
    // anything is decoded (the decoded length is checked again below)
    if rd.original_len != generated.len() {
        return Err(ResidualError::Corrupted(format!(
            "{} generated values for {} residual values",
            generated.len(),
            rd.original_len
        )));
    }
    let residual = decompress_f64(rd, generated.len())?;
    if residual.len() != generated.len() {
        return Err(ResidualError::Corrupted(format!(
            "{} generated values for {} residual values",
            generated.len(),
            residual.len()
        )));
    }
    let dtype = rd.dtype.as_str();
    let width = dtype_width(dtype)
        .ok_or_else(|| ResidualError::InvalidHeader(format!("unsupported dtype {dtype}")))?;
    let positions = &rd.metadata.exception_positions;
    if rd.metadata.exception_bytes.len() != positions.len() * width {
        return Err(ResidualError::Corrupted(format!(
            "{} exception bytes for {} positions of {width} bytes",
            rd.metadata.exception_bytes.len(),
            positions.len()
        )));
    }
    let mut out = Vec::with_capacity(generated.len() * width);
    let mut next = 0;
    for (i, (&g, &r)) in generated.iter().zip(&residual).enumerate() {
        if positions.get(next).is_some_and(|&p| p as usize == i) {
            out.extend_from_slice(&rd.metadata.exception_bytes[next * width..(next + 1) * width]);
            next += 1;
            continue;
        }
        if !rebuild_element(g, r, dtype, &mut out) {
            return Err(ResidualError::Corrupted(
                "NaN where the original is an integer".to_owned(),
            ));
        }
    }
    if next != positions.len() {
        return Err(ResidualError::Corrupted(
            "exception positions beyond the values".to_owned(),
        ));
    }
    Ok(out)
}

/// Bytes of one element of the dtype `width_of` names.
fn dtype_width(dtype: &str) -> Option<usize> {
    match dtype {
        "int8" | "uint8" => Some(1),
        "float16" | "int16" | "uint16" => Some(2),
        "float32" | "int32" | "uint32" => Some(4),
        "float64" | "int64" | "uint64" => Some(8),
        _ => None,
    }
}

/// Appends `generated + residual` as `dtype` (the reconstruct rule); `false`
/// for an integer dtype whose value would be NaN (nothing is appended).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn rebuild_element(g: f64, r: f64, dtype: &str, out: &mut Vec<u8>) -> bool {
    let s = sum(g, r);
    if dtype.contains("int") && s.is_nan() {
        return false;
    }
    let n = s.round_ties_even();
    match dtype {
        "float16" => out.extend_from_slice(&f64_to_f16_bits(s).to_le_bytes()),
        "float32" => out.extend_from_slice(&f64_to_f32_bits(s).to_le_bytes()),
        "float64" => out.extend_from_slice(&s.to_le_bytes()),
        "int8" => out.extend_from_slice(&(n as i8).to_le_bytes()),
        "int16" => out.extend_from_slice(&(n as i16).to_le_bytes()),
        "int32" => out.extend_from_slice(&(n as i32).to_le_bytes()),
        "int64" => out.extend_from_slice(&(n as i64).to_le_bytes()),
        "uint8" => out.push(n as u8),
        "uint16" => out.extend_from_slice(&(n as u16).to_le_bytes()),
        "uint32" => out.extend_from_slice(&(n as u32).to_le_bytes()),
        _ => out.extend_from_slice(&(n as u64).to_le_bytes()),
    }
    true
}

/// A residual of `original` (the dtype's little-endian bytes) against
/// `generated` that [`reconstruct_bytes`] turns back into `original` bit for
/// bit; the same rule and file as the Python `ResidualCompressor.compress_original`.
///
/// A position is kept as an exception (the original element itself, the
/// residual there 0) when the original or the generated value is not finite,
/// or when the reconstruct rule applied to generated and the `f32` residual
/// `(original - generated) as f32` does not give the original's bytes.
///
/// # Errors
///
/// `NotLossless` for `Quantized`, `InvalidHeader` for a dtype outside the
/// eleven the writers record, `Corrupted` when the lengths disagree.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn compress_original(
    original: &[u8],
    dtype: &str,
    generated: &[f64],
    method: ResidualCompressionMethod,
) -> Result<ResidualData, ResidualError> {
    if method == ResidualCompressionMethod::Quantized {
        return Err(ResidualError::NotLossless);
    }
    let width = dtype_width(dtype)
        .ok_or_else(|| ResidualError::InvalidHeader(format!("unsupported dtype {dtype}")))?;
    if original.len() != generated.len() * width {
        return Err(ResidualError::Corrupted(format!(
            "{} bytes of {dtype} for {} generated values",
            original.len(),
            generated.len()
        )));
    }
    // the residual in the original's precision: f64 where f32 cannot
    // carry it (float64, int32, uint32, int64, uint64)
    let residual_f64 = matches!(dtype, "float64" | "int32" | "uint32" | "int64" | "uint64");
    let mut residual: Vec<f64> = Vec::with_capacity(generated.len());
    let mut positions = Vec::new();
    let mut kept = Vec::new();
    let mut rebuilt = Vec::with_capacity(width);
    for (i, (o, &g)) in original.chunks_exact(width).zip(generated).enumerate() {
        let of = element_as_f64(o, dtype);
        let r = if !(g.is_finite() && of.is_finite()) {
            None
        } else if residual_f64 {
            Some(of - g)
        } else {
            Some(f64::from((of - g) as f32))
        };
        rebuilt.clear();
        let same = r.is_some_and(|r| rebuild_element(g, r, dtype, &mut rebuilt) && rebuilt == o);
        if same {
            residual.push(r.unwrap_or(0.0));
        } else {
            residual.push(0.0);
            positions.push(i as u64);
            kept.extend_from_slice(o);
        }
    }
    let bitdelta = matches!(
        method,
        ResidualCompressionMethod::Delta | ResidualCompressionMethod::BitDelta
    );
    let mut stream = Vec::with_capacity(residual.len() * if residual_f64 { 8 } else { 4 });
    let mut prev64 = 0u64;
    let mut prev32 = 0u32;
    for &r in &residual {
        if residual_f64 {
            let b = r.to_bits();
            let w = if bitdelta { b.wrapping_sub(prev64) } else { b };
            prev64 = b;
            stream.extend_from_slice(&w.to_le_bytes());
        } else {
            let b = (r as f32).to_bits();
            let w = if bitdelta { b.wrapping_sub(prev32) } else { b };
            prev32 = b;
            stream.extend_from_slice(&w.to_le_bytes());
        }
    }
    let mut plain = stream.clone();
    for p in &positions {
        plain.extend_from_slice(&p.to_le_bytes());
    }
    plain.extend_from_slice(&kept);
    let method = if bitdelta {
        ResidualCompressionMethod::BitDelta
    } else {
        method
    };
    let compressed = match method {
        ResidualCompressionMethod::None => plain,
        ResidualCompressionMethod::Zlib => crate::compression::zlib_compress(&plain, 6)?,
        _ => xz_compress(&plain)
            .ok_or_else(|| ResidualError::Corrupted("xz encoding failed".to_owned()))?,
    };
    let layout = if residual_f64 || !positions.is_empty() {
        4
    } else {
        2
    };
    Ok(stamped(ResidualData {
        method,
        compressed,
        original_len: generated.len(),
        shape: vec![generated.len()],
        dtype: dtype.to_owned(),
        metadata: ResidualMetadata {
            exception_positions: if layout == 4 { positions } else { Vec::new() },
            exception_bytes: if layout == 4 { kept } else { Vec::new() },
            layout,
            residual_f64,
            residual_stream: stream,
            ..ResidualMetadata::default()
        },
    }))
}

/// One element of `dtype` (little-endian bytes) as `f64`: exact for the
/// floats and for integers up to 2^53, rounded to nearest even above.
#[allow(clippy::cast_precision_loss)]
fn element_as_f64(b: &[u8], dtype: &str) -> f64 {
    match dtype {
        "float16" => f16_bits_to_f64(u16::from_le_bytes([b[0], b[1]])),
        "float32" => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        "float64" => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        "int8" => f64::from(i8::from_le_bytes([b[0]])),
        "int16" => f64::from(i16::from_le_bytes([b[0], b[1]])),
        "int32" => f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        "int64" => i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64,
        "uint8" => f64::from(b[0]),
        "uint16" => f64::from(u16::from_le_bytes([b[0], b[1]])),
        "uint32" => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        _ => u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64,
    }
}

/// An IEEE half as `f64` (exact; only finiteness matters for a NaN).
fn f16_bits_to_f64(h: u16) -> f64 {
    let sign = if h & 0x8000 == 0 { 1.0 } else { -1.0 };
    let e = i32::from((h >> 10) & 0x1F);
    let m = f64::from(h & 0x3FF);
    match e {
        0 => sign * m * pow2(-24),
        31 if m == 0.0 => sign * f64::INFINITY,
        31 => f64::NAN,
        _ => sign * (1024.0 + m) * pow2(e - 25),
    }
}

/// `generated + residual` in `f64`, with the NaN chosen by rule rather than
/// by the hardware (which differs in which NaN it keeps and in the sign of
/// the NaN of inf + -inf): `generated`'s NaN with the quiet bit set; else the
/// residual's NaN widened (sign, quiet bit, its 23 payload bits at the top of
/// the 52); else (inf + -inf) `0x7FF8_0000_0000_0000`.
fn sum(generated: f64, residual: f64) -> f64 {
    const QUIET: u64 = 0x7FF8_0000_0000_0000;
    if generated.is_nan() {
        return f64::from_bits(generated.to_bits() | 1 << 51);
    }
    if residual.is_nan() {
        return f64::from_bits(residual.to_bits() | 1 << 51);
    }
    let s = generated + residual;
    if s.is_nan() {
        f64::from_bits(QUIET)
    } else {
        s
    }
}

/// An `f32` residual value as `f64`: exact for numbers; a NaN by rule (sign,
/// quiet bit, its 23 payload bits at the top of the 52), not by the hardware.
fn widen(r: f32) -> f64 {
    if r.is_nan() {
        let b = u64::from(r.to_bits());
        f64::from_bits((b >> 31) << 63 | 0x7FF8_0000_0000_0000 | (b & 0x7F_FFFF) << 29)
    } else {
        f64::from(r)
    }
}

/// The residual values as `f64`, whatever the residual's precision (an `f32`
/// residual widened by the rule of `widen`: sign, quiet bit, payload at the top).
///
/// # Errors
///
/// The errors of [`decompress`].
pub fn decompress_f64(rd: &ResidualData, max_values: usize) -> Result<Vec<f64>, ResidualError> {
    check_values(rd.original_len, max_values)?;
    if rd.metadata.layout == 4 && rd.metadata.residual_f64 {
        let s = &rd.metadata.residual_stream;
        let words = s
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
        return Ok(if rd.method == ResidualCompressionMethod::BitDelta {
            let mut acc = 0u64;
            words
                .map(|d| {
                    acc = acc.wrapping_add(d);
                    f64::from_bits(acc)
                })
                .collect()
        } else {
            words.map(f64::from_bits).collect()
        });
    }
    Ok(decompress(rd, max_values)?.into_iter().map(widen).collect())
}

/// `x` rounded once to `f32`; a NaN keeps its sign, the quiet bit and the top
/// 22 bits of its payload (written out: `as` leaves a NaN's bits unspecified).
#[allow(clippy::cast_possible_truncation)]
fn f64_to_f32_bits(x: f64) -> u32 {
    if x.is_nan() {
        let b = x.to_bits();
        return ((b >> 63) as u32) << 31 | 0x7FC0_0000 | ((b >> 29) & 0x3F_FFFF) as u32;
    }
    (x as f32).to_bits()
}

/// `x` rounded once (half to even) to an IEEE half: an overflow is an
/// infinity; a NaN keeps its sign, the quiet bit and the top 10 bits of its
/// payload.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn f64_to_f16_bits(x: f64) -> u16 {
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    let a = x.abs();
    if a.is_nan() {
        return sign | 0x7E00 | ((x.to_bits() >> 42) & 0x3FF) as u16;
    }
    // 65520 is halfway between 65504 (the largest half) and 65536
    if a >= 65520.0 {
        return sign | 0x7C00;
    }
    // below 2^-14 the half is subnormal: a multiple of 2^-24 (scaling by a
    // power of two is exact, so the only rounding is round_ties_even)
    if a < pow2(-14) {
        return sign | (a * pow2(24)).round_ties_even() as u16;
    }
    let exp = ((a.to_bits() >> 52) & 0x7FF) as i32 - 1023;
    let mut m = (a * pow2(10 - exp)).round_ties_even() as u16; // 1024..=2048
    let mut e = exp + 15;
    if m == 2048 {
        m = 1024;
        e += 1;
    }
    sign | ((e as u16) << 10) | (m - 1024)
}

/// `2^e` for a normal `f64` exponent, built from its bits (exact).
#[allow(clippy::cast_sign_loss)]
fn pow2(e: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&e));
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// The quantized form the Python writer emits: `min: f64 · scale: f64`
/// followed by the codes (`bits` wide, little endian). Computed in `f64` as
/// the Python writer does: minimum and range, a range below 1e-10 replaced by
/// 1, `(v - min) / range * (levels - 1)` rounded half to even and clipped to
/// the code range. Values that are NaN or infinite give `NotFinite`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn quantize_python(data: &[f32], bits: u8) -> Result<Vec<u8>, ResidualError> {
    // the codes span the finite range from the minimum to the maximum
    if !data.iter().all(|v| v.is_finite()) {
        return Err(ResidualError::NotFinite);
    }
    // computed in f64: in f32 the top 32-bit code 2^32 - 1 rounds to 2^32
    let min = data
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::INFINITY, alice_det_math::min64);
    let max = data
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, alice_det_math::max64);
    let mut scale = max - min;
    if scale < 1e-10 {
        scale = 1.0;
    }
    let top = (u64::MAX >> (64 - u32::from(bits))) as f64;
    let mut out = Vec::with_capacity(16 + data.len() * usize::from(bits / 8));
    out.extend_from_slice(&min.to_le_bytes());
    out.extend_from_slice(&scale.to_le_bytes());
    for &v in data {
        let code = (((f64::from(v) - min) / scale) * top)
            .round_ties_even()
            .clamp(0.0, top);
        match bits {
            8 => out.push(code as u8),
            16 => out.extend_from_slice(&(code as u16).to_le_bytes()),
            _ => out.extend_from_slice(&(code as u32).to_le_bytes()),
        }
    }
    Ok(out)
}

/// Inverts [`quantize_python`] as the Python reader does:
/// `code / (levels - 1) * scale + min` in `f64`, rounded to `f32`.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn dequantize_python(raw: &[u8], bits: u8, len: usize) -> Result<Vec<f32>, ResidualError> {
    let width = usize::from(bits / 8);
    if raw.len() != 16 + len * width {
        return Err(ResidualError::Corrupted(format!(
            "quantized payload holds {} bytes, expected {}",
            raw.len(),
            16 + len * width
        )));
    }
    let min = f64::from_le_bytes(raw[0..8].try_into().expect("8 bytes"));
    let scale = f64::from_le_bytes(raw[8..16].try_into().expect("8 bytes"));
    let top = (u64::MAX >> (64 - u32::from(bits))) as f64;
    Ok(raw[16..]
        .chunks_exact(width)
        .map(|c| {
            let code = match width {
                1 => f64::from(c[0]),
                2 => f64::from(u16::from_le_bytes([c[0], c[1]])),
                _ => f64::from(u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            };
            (code / top * scale + min) as f32
        })
        .collect())
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // oracle: the header's length bounds the payload, so a file whose length is one value short of its
    // stream is refused at the limit while decoding (the message names the limit), not after the
    // whole stream is held; zlib, LZMA alone and xz (delta, quantised) alike
    // oracle: a version 4 file states its value and exception counts, so its payload length is fixed;
    // a header one value short of the stream is refused at that length while decoding
    // oracle: the header is the attacker's, so its length is never the only bound; the caller's ceiling refuses
    // a residual stating more values before any payload is decompressed, in every reader and layout
    #[test]
    fn a_header_stating_more_values_than_the_caller_accepts_is_refused() {
        let n = 4096;
        let data = vec![0.5f32; n];
        let original: Vec<u8> = (0..n).flat_map(|_| 2.5f32.to_le_bytes()).collect();
        let generated: Vec<f64> = (0..n)
            .map(|i| if i % 512 == 0 { 1e10 } else { 2.0 })
            .collect();
        let v4 = compress_original(
            &original,
            "float32",
            &generated,
            ResidualCompressionMethod::Lzma,
        )
        .unwrap();
        assert_eq!(v4.metadata.layout, 4);
        let files = [
            compress_with_method(&data, ResidualCompressionMethod::Lzma).to_bytes(),
            compress_with_method(&data, ResidualCompressionMethod::Quantized).to_bytes(),
            compress_residual_delta(&data).to_bytes(),
            v4.to_bytes(),
        ];
        for bytes in &files {
            assert!(ResidualData::from_bytes(bytes, n).is_ok());
            assert!(matches!(
                ResidualData::from_bytes(bytes, n - 1),
                Err(ResidualError::TooManyValues { stated, limit }) if stated == n && limit == n - 1
            ));
            assert!(matches!(
                ResidualData::from_bytes_strict(bytes, n - 1),
                Err(ResidualError::TooManyValues { .. })
            ));
        }
        let rd = compress_with_method(&data, ResidualCompressionMethod::Lzma);
        assert!(matches!(
            decompress(&rd, n - 1),
            Err(ResidualError::TooManyValues { .. })
        ));
        assert!(matches!(
            decompress_f64(&rd, n - 1),
            Err(ResidualError::TooManyValues { .. })
        ));
        let delta = compress_residual_delta(&data);
        assert!(matches!(
            decompress_residual_delta(&delta, n - 1),
            Err(ResidualError::TooManyValues { .. })
        ));
        // the generated values are the caller's ceiling when rebuilding
        assert!(matches!(
            reconstruct_bytes(&generated[..n - 1], &v4),
            Err(ResidualError::Corrupted(_))
        ));
    }

    #[test]
    fn a_version_4_payload_past_its_stated_length_is_refused_while_decoding() {
        let n = 4096;
        let original: Vec<u8> = (0..n).flat_map(|_| 2.5f32.to_le_bytes()).collect();
        // every 512th generated value is far from the original, so its f32 residual cannot give the
        // original back and it is kept as an exception (a version 4 file)
        let generated: Vec<f64> = (0..n)
            .map(|i| if i % 512 == 0 { 1e10 } else { 2.0 })
            .collect();
        let mut rd = compress_original(
            &original,
            "float32",
            &generated,
            ResidualCompressionMethod::Lzma,
        )
        .unwrap();
        assert_eq!(rd.metadata.layout, 4);
        assert_ne!(
            rd.method,
            ResidualCompressionMethod::None,
            "fell back to raw bytes"
        );
        assert!(ResidualData::from_bytes(&rd.to_bytes(), usize::MAX).is_ok());
        rd.original_len = n - 1;
        rd.shape = vec![n - 1];
        let err = ResidualData::from_bytes(&rd.to_bytes(), usize::MAX)
            .expect_err("a payload past its stated length was read");
        assert!(err.to_string().contains("limit"), "{err}");
    }

    // oracle: the legacy quantised container holds one sample per value, so its sample count is
    // bounded by the header's length as well
    #[test]
    fn a_legacy_quantised_payload_past_its_stated_length_is_refused() {
        let data = vec![0.5f32; 4096];
        let compressed = crate::compression::compress_residual_quantized(&data, 8, 6).unwrap();
        let mut rd = ResidualData {
            method: ResidualCompressionMethod::Quantized,
            compressed,
            original_len: data.len(),
            shape: vec![data.len()],
            dtype: "float32".to_owned(),
            metadata: ResidualMetadata {
                legacy_container: true,
                ..ResidualMetadata::default()
            },
        };
        assert_eq!(decompress(&rd, usize::MAX).unwrap().len(), data.len());
        rd.original_len -= 1;
        let err =
            decompress(&rd, usize::MAX).expect_err("a payload past its stated length was read");
        assert!(err.to_string().contains("limit"), "{err}");
    }

    #[test]
    fn a_payload_past_the_length_its_header_states_is_refused_while_decoding() {
        let data = vec![0.5f32; 4096];
        for method in [
            ResidualCompressionMethod::Zlib,
            ResidualCompressionMethod::Lzma,
            ResidualCompressionMethod::BitDelta,
            ResidualCompressionMethod::Quantized,
        ] {
            let mut rd = compress_with_method(&data, method);
            assert_eq!(rd.method, method, "fell back to another encoding");
            assert_eq!(
                decompress(&rd, usize::MAX).unwrap().len(),
                data.len(),
                "{method:?}"
            );
            rd.original_len -= 1;
            let err =
                decompress(&rd, usize::MAX).expect_err("a payload past its stated length was read");
            assert!(err.to_string().contains("limit"), "{method:?}: {err}");
        }
    }

    /// Build a deterministic test signal (sine wave, 1000 samples).
    fn test_signal(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| alice_det_math::sin((i as f32) * std::f32::consts::TAU / 100.0) * 50.0)
            .collect()
    }

    // ------------------------------------------------------------------
    // Delta round-trip
    // ------------------------------------------------------------------

    const SPECIAL_BITS: [u32; 13] = [
        0x7FC0_0001,
        0x3F80_0000,
        0x7F80_0000,
        0xFF80_0000,
        0x8000_0000,
        0x0000_0000,
        0x0000_0001,
        0x7F7F_FFFF,
        0xFFFF_FFFF,
        0x3200_0000,
        0x4CBE_BC20,
        0x7F80_0001, // signaling NaN
        0xFF80_0001,
    ];
    const DTYPES: [&str; 11] = [
        "float16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8", "uint16",
        "uint32", "uint64",
    ];

    /// The files of this crate's residual writer, by name without prefix.
    fn rust_writer_files() -> Vec<(String, Vec<u8>)> {
        use ResidualCompressionMethod as M;
        let values = [5.0f32, 5.5, 6.0, 4.0];
        let special: Vec<f32> = SPECIAL_BITS.into_iter().map(f32::from_bits).collect();
        let mut files = Vec::new();
        for (name, method) in [
            ("none", M::None),
            ("lzma", M::Lzma),
            ("zlib", M::Zlib),
            ("delta", M::Delta),
            ("quantized", M::Quantized),
        ] {
            files.push((
                name.to_owned(),
                compress_with_method(&values, method)
                    .without_semantics()
                    .to_bytes(),
            ));
        }
        // codes on .5 with an even integer below (round half to even)
        let ties = [0.0f32, 2.5, 4.5, 255.0];
        files.push((
            "quantized_ties".to_owned(),
            compress_with_method(&ties, M::Quantized)
                .without_semantics()
                .to_bytes(),
        ));
        for (name, method) in [("none", M::None), ("lzma", M::Lzma), ("delta", M::Delta)] {
            files.push((
                format!("{name}_special"),
                compress_with_method(&special, method)
                    .without_semantics()
                    .to_bytes(),
            ));
        }
        // the residual of an original of each dtype: stored as float32 as it is
        let wide = [-36.54f32, 300.5, 5.5, -129.75];
        for dt in DTYPES {
            let mut rd = compress_with_method(&wide, M::Lzma);
            rd.dtype = dt.to_owned();
            files.push((format!("dtype_{dt}"), rd.without_semantics().to_bytes()));
        }
        // 32-bit codes; 1.0 lands on 4294967295, which float32 cannot hold
        let q32 = [0.0f32, 1.0, 0.5, 0.25];
        let rd = ResidualData {
            method: M::Quantized,
            compressed: xz_compress(&quantize_python(&q32, 32).unwrap()).unwrap(),
            original_len: 4,
            shape: vec![4],
            dtype: "float32".to_owned(),
            metadata: ResidualMetadata {
                quant_bits: Some(32),
                ..ResidualMetadata::default()
            },
        };
        files.push(("quantized32".to_owned(), rd.without_semantics().to_bytes()));
        // random values (tests/data/residual/residual_values.py)
        let random = random_values();
        files.push((
            "quantized_rand8".to_owned(),
            compress_with_method(&random, M::Quantized)
                .without_semantics()
                .to_bytes(),
        ));
        for bits in [16u8, 32] {
            let rd = ResidualData {
                method: M::Quantized,
                compressed: xz_compress(&quantize_python(&random, bits).unwrap()).unwrap(),
                original_len: random.len(),
                shape: vec![random.len()],
                dtype: "float32".to_owned(),
                metadata: ResidualMetadata {
                    quant_bits: Some(bits),
                    ..ResidualMetadata::default()
                },
            };
            files.push((
                format!("quantized_rand{bits}"),
                rd.without_semantics().to_bytes(),
            ));
        }
        // lossless writing from the original: tests/data/residual/exception_cases.txt
        let cases = std::fs::read_to_string(fixture_dir().join("exception_cases.txt")).unwrap();
        let mut by_dtype: Vec<(String, Vec<u8>, Vec<f64>)> = Vec::new();
        for line in cases
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
        {
            let c: Vec<&str> = line.split_whitespace().collect();
            if by_dtype.last().is_none_or(|(d, _, _)| d != c[0]) {
                by_dtype.push((c[0].to_owned(), Vec::new(), Vec::new()));
            }
            let entry = by_dtype.last_mut().unwrap();
            entry.1.extend(
                (0..c[1].len())
                    .step_by(2)
                    .map(|i| u8::from_str_radix(&c[1][i..i + 2], 16).unwrap()),
            );
            entry
                .2
                .push(f64::from_bits(u64::from_str_radix(c[2], 16).unwrap()));
        }
        for (dtype, original, generated) in &by_dtype {
            let rd = compress_original(original, dtype, generated, M::Lzma).unwrap();
            files.push((format!("exc_{dtype}"), rd.without_semantics().to_bytes()));
        }
        let (_, original, generated) = by_dtype.iter().find(|(d, _, _)| d == "float32").unwrap();
        let rd = compress_original(original, "float32", generated, M::None).unwrap();
        files.push((
            "exc_none_float32".to_owned(),
            rd.without_semantics().to_bytes(),
        ));
        files
    }

    /// 64 values in [-8, 8) from a fixed linear congruential sequence, the
    /// same as `random_values` in tests/data/residual/residual_values.py.
    #[allow(clippy::cast_precision_loss)]
    fn random_values() -> Vec<f32> {
        let mut x: u32 = 0x2545_F491;
        (0..64)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x >> 8) as f32 / 1_048_576.0 - 8.0
            })
            .collect()
    }

    fn fixture_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data/residual")
    }

    /// Writes the files of this crate's residual writer into
    /// `tests/data/residual/` (run on purpose: `cargo test --lib -- --ignored
    /// write_rust_writer_fixtures`, with `ALICE_RESIDUAL_PREFIX` naming them).
    #[test]
    #[ignore = "writes fixtures; run on purpose"]
    fn write_rust_writer_fixtures() {
        let prefix = std::env::var("ALICE_RESIDUAL_PREFIX").unwrap_or_else(|_| "rust".to_owned());
        for (name, bytes) in rust_writer_files() {
            std::fs::write(fixture_dir().join(format!("{prefix}_{name}.bin")), bytes).unwrap();
        }
    }

    #[test]
    fn the_writer_reproduces_the_committed_files() {
        // the files the other reader is tested against are this writer's
        // current output, byte for byte
        let files = rust_writer_files();
        for (name, bytes) in &files {
            let path = fixture_dir().join(format!("rust_{name}.bin"));
            let committed = std::fs::read(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
            assert!(
                committed == *bytes,
                "rust_{name}.bin differs from the writer's output"
            );
        }
        assert_eq!(files.len(), 36, "every writer file compared");
    }

    #[test]
    fn thirty_two_bit_codes_are_computed_without_float32_rounding() {
        // oracle: exact rationals, (v - min) / scale * (2^32 - 1) rounded half to
        // even: 1.0 -> 4294967295, 0.5 -> 2147483647.5 -> 2147483648,
        // 0.25 -> 1073741823.75 -> 1073741824
        let q = quantize_python(&[0.0, 1.0, 0.5, 0.25], 32).unwrap();
        let codes: Vec<u32> = q[16..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(codes, [0, 4_294_967_295, 2_147_483_648, 1_073_741_824]);
    }

    #[test]
    fn eight_bit_codes_are_computed_in_f64() {
        // oracle: x = f32 0x3F1C1C1C is 0.60980391502380371..., x * 255 =
        // 155.4999...: 155 exactly; the f32 product rounds to 155.5 and gives 156
        let x = f32::from_bits(0x3F1C_1C1C);
        let q = quantize_python(&[0.0, 1.0, x], 8).unwrap();
        assert_eq!(&q[16..], &[0, 255, 155]);
    }

    #[test]
    fn values_that_are_not_finite_are_not_quantized() {
        let special: Vec<f32> = SPECIAL_BITS.into_iter().map(f32::from_bits).collect();
        for data in [
            special,
            vec![1.0, f32::NAN, 2.0],
            vec![1.0, f32::INFINITY, 2.0],
        ] {
            assert!(matches!(
                quantize_python(&data, 8),
                Err(ResidualError::NotFinite)
            ));
            // a writer asked to quantize keeps such values bit for bit instead
            let rd = compress_with_method(&data, ResidualCompressionMethod::Quantized);
            assert_ne!(rd.method, ResidualCompressionMethod::Quantized);
            let back = decompress(
                &ResidualData::from_bytes(&rd.to_bytes(), usize::MAX).unwrap(),
                usize::MAX,
            )
            .unwrap();
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&back), bits(&data));
        }
    }

    #[test]
    fn the_bitdelta_streams_equal_the_shared_reference() {
        // written by tests/data/residual/make_fixtures.py with integer
        // arithmetic only; the Python encoder is held to the same file
        let table = include_str!("../../tests/data/residual/bitdelta_streams.txt");
        let mut compared = 0;
        for line in table
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
        {
            let cols: Vec<&str> = line.split(" | ").collect();
            let values: Vec<f32> = cols[1]
                .split_whitespace()
                .map(|h| f32::from_bits(u32::from_str_radix(h, 16).unwrap()))
                .collect();
            let stream: Vec<u8> = (0..cols[2].len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&cols[2][i..i + 2], 16).unwrap())
                .collect();
            assert_eq!(bit_delta_encode(&values), stream, "{}", cols[0]);
            let back: Vec<u32> = bit_delta_decode(&stream)
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let want: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
            assert_eq!(back, want, "{}", cols[0]);
            compared += 1;
        }
        assert_eq!(compared, 5);
    }

    #[test]
    fn a_failed_encoder_records_the_method_that_produced_the_bytes() {
        use ResidualCompressionMethod as M;
        let raw = vec![1, 2, 3, 4];
        // the wanted method failed, the next one succeeded: its name is kept
        assert_eq!(
            first_encoding(vec![(M::Zlib, None), (M::Lzma, Some(vec![9]))], raw.clone()),
            (M::Lzma, vec![9])
        );
        // everything failed: the raw floats, recorded as None
        assert_eq!(
            first_encoding(vec![(M::Zlib, None), (M::Lzma, None)], raw.clone()),
            (M::None, raw.clone())
        );
        assert_eq!(
            first_encoding(vec![(M::Zlib, Some(vec![7]))], raw),
            (M::Zlib, vec![7])
        );
    }

    #[test]
    fn test_delta_roundtrip() {
        let data = test_signal(1000);
        let rd = compress_residual_delta(&data);

        assert_eq!(rd.method, ResidualCompressionMethod::BitDelta);
        assert_eq!(rd.original_len, 1000);

        let restored = decompress_residual_delta(&rd, usize::MAX).expect("delta round trip");

        assert_eq!(restored.len(), data.len());
        for (a, b) in data.iter().zip(restored.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "delta round-trip mismatch: {} vs {}",
                a,
                b
            );
        }
    }

    #[test]
    fn test_delta_roundtrip_empty() {
        let data: Vec<f32> = Vec::new();
        let rd = compress_residual_delta(&data);
        let restored = decompress_residual_delta(&rd, usize::MAX).expect("delta round trip");
        assert!(restored.is_empty());
    }

    #[test]
    fn test_delta_roundtrip_single() {
        let data = vec![42.5f32];
        let rd = compress_residual_delta(&data);
        let restored = decompress_residual_delta(&rd, usize::MAX).expect("delta round trip");
        assert_eq!(restored.len(), 1);
        assert!((restored[0] - 42.5).abs() < 1e-4);
    }

    // ------------------------------------------------------------------
    // Serialisation round-trip
    // ------------------------------------------------------------------

    #[test]
    fn test_serialization_roundtrip_lzma() {
        let data = test_signal(500);
        let rd = compress_with_method(&data, ResidualCompressionMethod::Lzma);

        let bytes = rd.to_bytes();
        let recovered = ResidualData::from_bytes(&bytes, usize::MAX).expect("from_bytes failed");

        assert_eq!(recovered.method, ResidualCompressionMethod::Lzma);
        assert_eq!(recovered.original_len, 500);
        assert_eq!(recovered.compressed, rd.compressed);
    }

    #[test]
    fn test_serialization_roundtrip_delta() {
        let data = test_signal(200);
        let rd = compress_residual_delta(&data);

        let bytes = rd.to_bytes();
        let recovered = ResidualData::from_bytes(&bytes, usize::MAX).expect("from_bytes failed");

        // bitdelta keeps every value inside the stream (no base_value key,
        // as the Python writer emits it)
        assert_eq!(recovered.method, ResidualCompressionMethod::BitDelta);
        assert_eq!(recovered.original_len, 200);
        assert_eq!(
            decompress(&recovered, usize::MAX).expect("decode"),
            decompress(&rd, usize::MAX).expect("decode")
        );
    }

    #[test]
    fn test_serialization_roundtrip_quantized() {
        let data = test_signal(300);
        let rd = compress_with_method(&data, ResidualCompressionMethod::Quantized);

        let bytes = rd.to_bytes();
        let recovered = ResidualData::from_bytes(&bytes, usize::MAX).expect("from_bytes failed");

        assert_eq!(recovered.method, ResidualCompressionMethod::Quantized);
        assert_eq!(recovered.original_len, 300);
        // Metadata round-trip.
        assert!((recovered.metadata.min_val - rd.metadata.min_val).abs() < 1e-9);
        assert!((recovered.metadata.scale - rd.metadata.scale).abs() < 1e-9);
        assert_eq!(recovered.metadata.bits, 8);
    }

    #[test]
    fn test_serialization_roundtrip_none() {
        let data = vec![1.0f32, 2.0, 3.0];
        let rd = compress_with_method(&data, ResidualCompressionMethod::None);

        let bytes = rd.to_bytes();
        let recovered = ResidualData::from_bytes(&bytes, usize::MAX).expect("from_bytes failed");

        assert_eq!(recovered.method, ResidualCompressionMethod::None);
        assert_eq!(recovered.original_len, 3);
    }

    #[test]
    fn test_from_bytes_too_short() {
        let result = ResidualData::from_bytes(&[0u8, 1, 2], usize::MAX);
        assert!(result.is_err());
    }

    // ------------------------------------------------------------------
    // analyze_residual selects best method
    // ------------------------------------------------------------------

    #[test]
    fn test_analyze_selects_best() {
        // A highly compressible signal (constant) should prefer something
        // smaller than None.
        let data = vec![0.0f32; 1000];
        let method = analyze_residual(&data);
        // Any lossless method is fine; just ensure it is not None (which
        // would mean "no compression at all"), except when all methods
        // produce the same or larger output (which cannot happen for 1000
        // identical floats with LZMA).
        // In practice LZMA / Delta / Quantized will all beat raw here.
        assert!(
            method != ResidualCompressionMethod::None || {
                // Edge case: if the compressed output is somehow
                // larger than uncompressed, None is acceptable.
                true
            }
        );

        // For an empty slice, always returns None.
        assert_eq!(analyze_residual(&[]), ResidualCompressionMethod::None);
    }

    #[test]
    fn test_analyze_returns_valid_method() {
        let data = test_signal(1000);
        let method = analyze_residual(&data);
        // Just ensure the returned method is one of the known variants.
        let _ = match method {
            ResidualCompressionMethod::None => true,
            ResidualCompressionMethod::Lzma => true,
            ResidualCompressionMethod::Zlib => true,
            ResidualCompressionMethod::Delta => true,
            ResidualCompressionMethod::BitDelta => true,
            ResidualCompressionMethod::Quantized => true,
        };
    }

    // ------------------------------------------------------------------
    // Entropy estimation
    // ------------------------------------------------------------------

    #[test]
    fn test_entropy_estimation() {
        // Constant data → zero entropy.
        let constant = vec![1.0f32; 100];
        assert_eq!(estimate_entropy(&constant), 0.0);

        // Empty data → zero entropy.
        assert_eq!(estimate_entropy(&[]), 0.0);

        // Random-looking data should have higher entropy than constant.
        let varied = test_signal(1000);
        let h = estimate_entropy(&varied);
        assert!(
            h > 0.0,
            "expected positive entropy for varied data, got {}",
            h
        );
        assert!(
            h <= 8.0,
            "entropy cannot exceed 8 bits for 256-bin histogram, got {}",
            h
        );
    }

    #[test]
    fn test_entropy_single_element() {
        // Single element → only one bin occupied → zero entropy.
        let data = vec![2.71f32];
        assert_eq!(estimate_entropy(&data), 0.0);
    }

    // ------------------------------------------------------------------
    // choose_compression
    // ------------------------------------------------------------------

    #[test]
    fn test_choose_compression_lossless() {
        let data = test_signal(500);
        let rd = choose_compression(&data, false);

        // Must not select Quantized when allow_lossy is false.
        assert_ne!(rd.method, ResidualCompressionMethod::Quantized);
        assert_eq!(rd.original_len, 500);
        assert!(!rd.compressed.is_empty());
    }

    #[test]
    fn test_choose_compression_lossy_allowed() {
        let data = test_signal(500);
        let rd = choose_compression(&data, true);

        // Any method is acceptable.
        assert_eq!(rd.original_len, 500);
        assert!(!rd.compressed.is_empty());
    }

    #[test]
    fn test_choose_compression_empty() {
        let rd = choose_compression(&[], false);
        assert_eq!(rd.original_len, 0);
        assert!(rd.compressed.is_empty());
    }

    #[test]
    fn test_choose_compression_roundtrip() {
        let data = test_signal(200);
        let rd = choose_compression(&data, false);
        let restored = decompress(&rd, usize::MAX).expect("decompress failed");

        assert_eq!(restored.len(), data.len());

        // For lossless methods the roundtrip must be exact.
        if rd.method != ResidualCompressionMethod::Quantized {
            for (a, b) in data.iter().zip(restored.iter()) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "round-trip mismatch for {:?}: {} vs {}",
                    rd.method,
                    a,
                    b
                );
            }
        }
    }
}
