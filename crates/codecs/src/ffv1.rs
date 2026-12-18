//! FFV1 lossless video (RFC 9043), decoded by craft-video's [`TrackDecoder`].
//!
//! FFV1 has no picture size of its own: the decoder takes the container's. So each container hands
//! the decoder craft-media's [`CodecParams`] (codec, configuration record, full `u32` size) rather
//! than an ISO-BMFF sample entry, whose size fields are 16-bit:
//!
//! - Matroska (`V_FFV1`, or `V_MS/VFW/FOURCC` with `FFV1`) and AVI: the demuxer's own
//!   `codec_params()`.
//! - MP4 and QuickTime: [`entry_params`], from the `FFV1` sample entry's `glbl` box; the
//!   [`ffv1_factory`] serves them through the decoder factories.
//!
//! What craft-video decodes: version 3 with the range coder, keyframes only. Anything else is
//! [`CodecError::Unsupported`] with craft-video's reason, as for H.264 and HEVC, so the clip shows
//! the unreadable slate.
//!
//! Pictures ([`to_video_frame`]):
//!
//! - Y'CbCr at 4:2:0, 4:2:2 and 4:4:4 as they are. FFV1's other subsamplings (4:1:1, 4:1:0, 4:4:0,
//!   …) have their chroma samples repeated out to the nearest of those three: every coded sample is
//!   kept, at the least memory (craft-media-source's shared conversion repeats them all out to
//!   4:4:4). Gray gets neutral chroma. 8 bits is [`PixelData::Yuv8`], deeper is
//!   [`PixelData::Yuv16`].
//! - RGB at 8 bits as [`PixelData::Rgba8`]; deeper RGB as linear premultiplied
//!   [`PixelData::RgbaF32`], so no bits are dropped. RGB is taken to be sRGB-encoded, as other RGB
//!   sources are, and the sRGB curve is applied here: a clip's input colour space setting does not
//!   reach deep RGB (it does reach 8-bit RGB).
//! - Samples are clamped to the bit depth: craft-video stores RGB after its colour transform
//!   without masking, so a damaged stream could otherwise give transparency above 1.
//! - A converted frame larger than 1 GiB is refused as unsupported, the ceiling ProRes and DNx keep,
//!   and every buffer is reserved fallibly, so a hostile size can't abort the process.

use std::sync::Arc;

use craft_media::{CodecId, CodecParams};
use craft_video::frame::{ColorFamily, Plane, Samples, VideoFrame as DecodedPicture};
use craft_video::{TrackDecoder, VideoError};
use filmcraft_frame::{Chroma, PixelData, VideoFrame};
use filmcraft_isobmff::{CodecConfig, SampleEntry};

use crate::video::{DecodedFrame, VideoDecoder};
use crate::{CodecError, Result};

/// The sample entry format and the AVI / VfW FourCC of FFV1.
pub const FOURCC: [u8; 4] = *b"FFV1";

/// Bytes of a visual sample entry's fields, before its child boxes (ISO/IEC 14496-12 §12.1.3).
const VISUAL_ENTRY_FIELDS: usize = 78;

/// Largest converted frame, the ceiling the ProRes and DNx decoders keep.
const MAX_FRAME_BYTES: usize = 1 << 30;

/// The codec parameters of an `FFV1` MP4 / QuickTime sample entry: the configuration record of its
/// `glbl` box (empty without one) and the entry's frame size. `None` for any other entry.
pub fn entry_params(e: &SampleEntry) -> Option<CodecParams> {
    let CodecConfig::Unknown { fourcc, raw } = &e.codec else { return None };
    if fourcc.0 != FOURCC {
        return None;
    }
    let record = raw.get(VISUAL_ENTRY_FIELDS..).and_then(|boxes| filmcraft_isobmff::boxes::find(boxes, b"glbl")).unwrap_or_default();
    let (w, h) = e.video.as_ref().map_or((0, 0), |v| (u32::from(v.width), u32::from(v.height)));
    Some(CodecParams::new(CodecId::Ffv1).with_tag(FOURCC).with_extradata(record).with_size(w, h))
}

/// Whether the FFV1 stream `params` describes codes transparency (its extra plane), read from the
/// configuration record by the decoder that decodes it. False when the stream does not decode.
pub fn configured_alpha(params: &CodecParams) -> bool {
    Ffv1Decoder::new(params).is_ok_and(|d| d.dec.configured_alpha() == Some(true))
}

/// A craft-video decoder error as a [`CodecError`]: a feature it does not implement is
/// [`CodecError::Unsupported`], as for H.264 and HEVC, so the media pool shows the unreadable slate
/// with the reason; anything else is a decode error.
fn codec_error(e: VideoError) -> CodecError {
    match e {
        VideoError::Unsupported(why) => CodecError::Unsupported(why),
        other => CodecError::Decode(other.to_string()),
    }
}

/// Our FFV1 decoder: every frame it reads is a keyframe, decoded on its own.
pub struct Ffv1Decoder {
    dec: TrackDecoder,
}

impl Ffv1Decoder {
    /// A decoder for the FFV1 track `params` describes (its configuration record and frame size).
    pub fn new(params: &CodecParams) -> Result<Ffv1Decoder> {
        // Versions 0 and 1 keep their parameters in the frames: no configuration record
        if params.extradata.is_empty() {
            return Err(CodecError::Unsupported("FFV1: versions 0 and 1 (no configuration record)".into()));
        }
        Ok(Ffv1Decoder { dec: TrackDecoder::new(params).map_err(codec_error)? })
    }
}

impl VideoDecoder for Ffv1Decoder {
    fn decode(&mut self, sample: &[u8], pts: i64) -> Result<Vec<DecodedFrame>> {
        let pictures = self.dec.decode(sample, pts).map_err(codec_error)?;
        pictures.into_iter().map(|p| Ok(DecodedFrame { pts: p.pts.unwrap_or(pts), frame: to_video_frame(p)?, draft: false })).collect()
    }
    fn flush(&mut self) -> Vec<DecodedFrame> {
        // one frame per packet, none held
        Vec::new()
    }
    fn reset(&mut self) {
        // keeps the configuration and size; FFV1 holds nothing between frames
        let _ = self.dec.reset();
    }
    fn name(&self) -> &str {
        "FilmCraft FFV1"
    }
    // craft-video refuses inter frames (`keyframe` 0), so every frame it returns stands alone.
    // When it learns them, this must look at the configuration record's `intra` flag.
    fn intra_only(&self) -> bool {
        true
    }
}

/// FFV1 in MP4 / QuickTime ([`entry_params`]); Matroska and AVI make [`Ffv1Decoder`]s from their
/// own codec parameters.
pub fn ffv1_factory(e: &SampleEntry) -> Option<Result<Box<dyn VideoDecoder>>> {
    let params = entry_params(e)?;
    Some(Ffv1Decoder::new(&params).map(|d| Box::new(d) as Box<dyn VideoDecoder>))
}

fn too_big() -> CodecError {
    CodecError::Unsupported("FFV1: frame dimensions exceed the decoder memory limit".into())
}

fn short() -> CodecError {
    CodecError::Decode("FFV1 plane shorter than its frame".into())
}

/// An empty buffer for `len` items, reserved fallibly.
fn buffer<T>(len: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| too_big())?;
    Ok(v)
}

/// The `w` x `h` samples of `p` (not clamped). craft-video gives FFV1 pictures as packed 16-bit
/// planes, which are moved, not copied; another layout is refused.
fn packed(p: Plane) -> Result<Vec<u16>> {
    let (w, h, stride) = (p.width() as usize, p.height() as usize, p.stride());
    let n = w.checked_mul(h).ok_or_else(too_big)?;
    match p.into_samples() {
        Samples::U16(mut v) if stride == w => {
            if v.len() < n {
                return Err(short());
            }
            v.truncate(n);
            Ok(v)
        }
        _ => Err(CodecError::Unsupported("FFV1: a picture layout FilmCraft does not read".into())),
    }
}

/// The samples of `p`, packed and clamped to `max`.
fn samples(p: Plane, max: u16) -> Result<Vec<u16>> {
    let mut v = packed(p)?;
    v.iter_mut().for_each(|s| *s = (*s).min(max));
    Ok(v)
}

/// The samples of an 8-bit plane, packed and clamped to `max`, in one pass.
fn samples8(p: Plane, max: u16) -> Result<Vec<u8>> {
    let v = packed(p)?;
    let mut out = buffer(v.len())?;
    out.extend(v.iter().map(|&s| s.min(max) as u8));
    Ok(out)
}

/// The FilmCraft chroma layout for an FFV1 subsampling (log2 per axis): the nearest one that keeps
/// every chroma sample, and its shifts.
fn chroma_for(shift: (u8, u8)) -> (Chroma, (u8, u8)) {
    match (shift.0.min(1), shift.1.min(1)) {
        (1, 1) => (Chroma::C420, (1, 1)),
        (1, 0) => (Chroma::C422, (1, 0)),
        // 4:4:0 has no layout of its own
        _ => (Chroma::C444, (0, 0)),
    }
}

/// A chroma plane of a `w` x `h` picture coded with subsampling `from`, repeated out to the finer
/// subsampling `to`.
fn resample<T: Copy>(plane: Vec<T>, w: usize, h: usize, from: (u8, u8), to: (u8, u8)) -> Result<Vec<T>> {
    if from == to {
        return Ok(plane);
    }
    let (sw, sh) = (w.div_ceil(1 << from.0), h.div_ceil(1 << from.1));
    if plane.len() < sw * sh {
        return Err(short());
    }
    let (tw, th) = (w.div_ceil(1 << to.0), h.div_ceil(1 << to.1));
    let mut out = buffer(tw * th)?;
    for y in 0..th {
        let row = &plane[((y << to.1) >> from.1) * sw..][..sw];
        out.extend((0..tw).map(|x| row[(x << to.0) >> from.0]));
    }
    Ok(out)
}

/// The Cb and Cr planes in FilmCraft's layout: the coded ones repeated out to the nearest layout
/// ([`chroma_for`]), or neutral ones (`mid`) at 4:2:0 for gray.
fn chroma_planes<T: Copy>(
    gray: bool,
    shift: (u8, u8),
    w: usize,
    h: usize,
    mid: T,
    mut next: impl FnMut() -> Result<Vec<T>>,
) -> Result<(Chroma, Vec<T>, Vec<T>)> {
    if gray {
        let len = w.div_ceil(2) * h.div_ceil(2);
        let mut cb = buffer(len)?;
        cb.resize(len, mid);
        let mut cr = buffer(len)?;
        cr.extend_from_slice(&cb);
        return Ok((Chroma::C420, cb, cr));
    }
    let (chroma, to) = chroma_for(shift);
    Ok((chroma, resample(next()?, w, h, shift, to)?, resample(next()?, w, h, shift, to)?))
}

/// Bytes of the frame [`to_video_frame`] makes of `p`, or `None` past `usize`.
fn converted_bytes(p: &DecodedPicture) -> Option<usize> {
    let (w, h) = (p.width() as usize, p.height() as usize);
    let n = w.checked_mul(h)?;
    let deep = p.bit_depth() > 8;
    match p.family() {
        ColorFamily::Rgb => n.checked_mul(if deep { 16 } else { 4 }),
        family => {
            let to = if family == ColorFamily::Gray { (1, 1) } else { chroma_for((p.subsampling().x, p.subsampling().y)).1 };
            let chroma = w.div_ceil(1 << to.0).checked_mul(h.div_ceil(1 << to.1))?.checked_mul(2)?;
            let alpha = if p.alpha().is_some() { n } else { 0 };
            n.checked_add(chroma)?.checked_add(alpha)?.checked_mul(if deep { 2 } else { 1 })
        }
    }
}

/// 8-bit R, G, B (and transparency) interleaved as RGBA8, clamped to `max` in the same pass.
fn rgba8(r: &[u16], g: &[u16], b: &[u16], a: Option<&[u16]>, max: u16) -> Result<Vec<u8>> {
    let mut px = buffer::<u8>(r.len() * 4)?;
    px.resize(r.len() * 4, 0);
    let rgb = px.as_chunks_mut::<4>().0.iter_mut().zip(r).zip(g).zip(b);
    let c = |v: u16| v.min(max) as u8;
    match a {
        Some(a) => rgb.zip(a).for_each(|((((o, &r), &g), &b), &a)| *o = [c(r), c(g), c(b), c(a)]),
        None => rgb.for_each(|(((o, &r), &g), &b)| *o = [c(r), c(g), c(b), 255]),
    }
    Ok(px)
}

/// Deep R, G, B (and transparency) as linear premultiplied RGBA float: the sRGB curve once per
/// code value, not three times per pixel.
fn rgba_linear(r: &[u16], g: &[u16], b: &[u16], a: Option<&[u16]>, max: u16) -> Result<Vec<f32>> {
    let transfer = filmcraft_color::ColorInfo::SRGB_FULL.transfer;
    let scale = 1.0 / f32::from(max);
    let mut linear = buffer::<f32>(usize::from(max) + 1)?;
    linear.extend((0..=max).map(|v| filmcraft_color::to_linear(f32::from(v) * scale, transfer)));
    let lin = |v: u16| linear[usize::from(v.min(max))];
    let mut px = buffer::<f32>(r.len() * 4)?;
    px.resize(r.len() * 4, 0.0);
    let rgb = px.as_chunks_mut::<4>().0.iter_mut().zip(r).zip(g).zip(b);
    match a {
        Some(a) => rgb.zip(a).for_each(|((((o, &r), &g), &b), &a)| {
            let a = f32::from(a.min(max)) * scale;
            *o = [lin(r) * a, lin(g) * a, lin(b) * a, a];
        }),
        None => rgb.for_each(|(((o, &r), &g), &b)| *o = [lin(r), lin(g), lin(b), 1.0]),
    }
    Ok(px)
}

/// Convert a decoded FFV1 picture (see the module doc for the layouts).
pub fn to_video_frame(p: DecodedPicture) -> Result<VideoFrame> {
    to_video_frame_within(p, MAX_FRAME_BYTES)
}

/// [`to_video_frame`], refusing a frame of more than `max_bytes`.
pub(crate) fn to_video_frame_within(p: DecodedPicture, max_bytes: usize) -> Result<VideoFrame> {
    if converted_bytes(&p).is_none_or(|n| n > max_bytes) {
        return Err(too_big());
    }
    let (width, height) = (p.width(), p.height());
    let (w, h) = (width as usize, height as usize);
    let n = w * h;
    let (family, shift) = (p.family(), (p.subsampling().x, p.subsampling().y));
    let bits = u32::from(p.bit_depth().clamp(1, 16));
    let max = ((1u32 << bits) - 1) as u16;
    let (planes, alpha) = p.into_planes();
    let mut planes = planes.into_iter();
    let mut next = || planes.next().ok_or_else(short);
    let whole = |v: &[u16]| if v.len() == n { Ok(()) } else { Err(short()) };
    let data = match family {
        ColorFamily::Rgb => {
            let (r, g, b) = (packed(next()?)?, packed(next()?)?, packed(next()?)?);
            let a = alpha.map(packed).transpose()?;
            for plane in [Some(&r), Some(&g), Some(&b), a.as_ref()].into_iter().flatten() {
                whole(plane)?;
            }
            if bits <= 8 {
                PixelData::Rgba8(Arc::new(rgba8(&r, &g, &b, a.as_deref(), max)?))
            } else {
                PixelData::RgbaF32(Arc::new(rgba_linear(&r, &g, &b, a.as_deref(), max)?))
            }
        }
        ColorFamily::YCbCr | ColorFamily::Gray => {
            let gray = family == ColorFamily::Gray;
            if bits <= 8 {
                let y = samples8(next()?, max)?;
                let alpha = alpha.map(|a| samples8(a, max)).transpose()?;
                if y.len() != n || alpha.as_ref().is_some_and(|a| a.len() != n) {
                    return Err(short());
                }
                let (chroma, cb, cr) = chroma_planes(gray, shift, w, h, 128u8, || samples8(next()?, max))?;
                PixelData::Yuv8 { planes: [Arc::new(y), Arc::new(cb), Arc::new(cr)], chroma, alpha: alpha.map(Arc::new) }
            } else {
                let y = samples(next()?, max)?;
                let alpha = alpha.map(|a| samples(a, max)).transpose()?;
                whole(&y)?;
                if let Some(a) = &alpha {
                    whole(a)?;
                }
                let (chroma, cb, cr) = chroma_planes(gray, shift, w, h, 1u16 << (bits - 1), || samples(next()?, max))?;
                PixelData::Yuv16 { planes: [Arc::new(y), Arc::new(cb), Arc::new(cr)], chroma, bits, alpha: alpha.map(Arc::new) }
            }
        }
    };
    let color = match family {
        ColorFamily::Rgb => filmcraft_color::ColorInfo::SRGB_FULL,
        // FFV1 does not say; a container's colour wins, as for the other codecs
        _ => filmcraft_color::ColorInfo { matrix: filmcraft_frame::default_matrix(width, height), ..filmcraft_color::ColorInfo::REC709 },
    };
    Ok(VideoFrame { width, height, data, color, par: (1, 1), pts: filmcraft_time::Tick::ZERO })
}
