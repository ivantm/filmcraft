//! FFV1 through the containers and into frames ([`crate::ffv1`]). The streams are coded here with
//! craft-video's FFV1 encoder and the files written with the muxers; no media files.

use std::io::Cursor;
use std::sync::Arc;

use craft_video::ffv1::{Colorspace, Encoder, EncoderConfig, Frame};
use craft_video::frame::{ColorFamily, Plane, Samples, Subsampling};
use filmcraft_frame::{Chroma, PixelData, VideoFrame};
use filmcraft_isobmff::{Brand, CodecConfig, FourCc, SampleEntry};
use filmcraft_media::{FrameRequest, MediaError, MediaSource};
use filmcraft_time::Tick;

use crate::CodecError;
use crate::ffv1::{FOURCC, Ffv1Decoder, to_video_frame, to_video_frame_within};
use crate::video::VideoDecoder;

const FPS: u32 = 30;

/// Frame `k` of a `w` x `h` picture: every sample differs from its neighbours and from the same
/// sample of the other frames.
fn picture(k: u16, w: u32, h: u32, colorspace: Colorspace, bit_depth: u8, chroma_shift: (u8, u8), planes: usize) -> Frame {
    let max = (1u32 << bit_depth) - 1;
    let planes = (0..planes)
        .map(|p| {
            let chroma = colorspace == Colorspace::YCbCr && (p == 1 || p == 2);
            let (pw, ph) = if chroma { (w.div_ceil(1 << chroma_shift.0), h.div_ceil(1 << chroma_shift.1)) } else { (w, h) };
            (0..pw * ph).map(|i| ((i * 7 + p as u32 * 31 + u32::from(k) * 13) % (max + 1)) as u16).collect()
        })
        .collect();
    Frame { width: w, height: h, colorspace, bit_depth, chroma_shift, planes }
}

/// `frames` coded: the configuration record and one packet per frame.
fn encode(frames: &[Frame]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let enc = Encoder::new(&frames[0], EncoderConfig::default()).expect("encoder");
    (enc.config_record(), frames.iter().map(|f| enc.encode(f).expect("encode")).collect())
}

/// `f` coded and decoded again by FilmCraft's FFV1 decoder.
fn round_trip(f: &Frame) -> VideoFrame {
    let (record, packets) = encode(std::slice::from_ref(f));
    let params = craft_media::CodecParams::new(craft_media::CodecId::Ffv1).with_extradata(record).with_size(f.width, f.height);
    let mut dec = Ffv1Decoder::new(&params).expect("decoder");
    dec.decode(&packets[0], 0).expect("decode").remove(0).frame
}

fn mkv(id: &str, private: Vec<u8>, size: (u32, u32), packets: &[Vec<u8>]) -> Arc<[u8]> {
    use filmcraft_matroska::{MkvWriter, MuxOptions, TrackKind, TrackSpec};
    let mut spec = TrackSpec::new(TrackKind::Video, id);
    spec.codec_private = private;
    spec.video_size = Some(size);
    spec.default_duration_ns = Some(1_000_000_000 / u64::from(FPS));
    let mut w = MkvWriter::new(Cursor::new(Vec::new()), vec![spec], MuxOptions::default()).expect("writer");
    for (k, p) in packets.iter().enumerate() {
        w.write_frame(0, k as i64 * 1_000_000_000 / i64::from(FPS), true, p, None).expect("frame");
    }
    w.finish().expect("finish").into_inner().into()
}

/// A `V_MS/VFW/FOURCC` bitmap header: 40 bytes, then the configuration record.
fn bitmap_info_header(record: &[u8], (w, h): (u32, u32)) -> Vec<u8> {
    let mut b = vec![0u8; 40];
    b[0..4].copy_from_slice(&(40 + record.len() as u32).to_le_bytes());
    b[4..8].copy_from_slice(&w.to_le_bytes());
    b[8..12].copy_from_slice(&h.to_le_bytes());
    b[12..14].copy_from_slice(&1u16.to_le_bytes());
    b[14..16].copy_from_slice(&24u16.to_le_bytes());
    b[16..20].copy_from_slice(&FOURCC);
    b.extend_from_slice(record);
    b
}

fn avi(record: Vec<u8>, (w, h): (u32, u32), packets: &[Vec<u8>]) -> Arc<[u8]> {
    use craft_media::avi::{AviWriter, MuxOptions, StreamSpec, VideoSpec};
    let mut spec = VideoSpec::new(FOURCC, w, h, FPS, 1);
    spec.format.extra = record;
    let mut wr = AviWriter::new(Cursor::new(Vec::new()), vec![StreamSpec::Video(spec)], MuxOptions::default()).expect("writer");
    for p in packets {
        wr.write_chunk(0, p, true).expect("chunk");
    }
    wr.finish().expect("finish").into_inner().into()
}

fn mp4_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut b = (8 + payload.len() as u32).to_be_bytes().to_vec();
    b.extend_from_slice(kind);
    b.extend_from_slice(payload);
    b
}

/// An `FFV1` visual sample entry: the 78 bytes of fields, then pixel aspect and colour boxes ahead
/// of the `glbl` box with the configuration record.
fn entry(record: &[u8], w: u16, h: u16) -> SampleEntry {
    let mut raw = vec![0u8; 78];
    raw[6..8].copy_from_slice(&1u16.to_be_bytes());
    raw[24..26].copy_from_slice(&w.to_be_bytes());
    raw[26..28].copy_from_slice(&h.to_be_bytes());
    raw[74..76].copy_from_slice(&24u16.to_be_bytes());
    raw[76..78].copy_from_slice(&(-1i16).to_be_bytes());
    raw.extend(mp4_box(b"pasp", &[0, 0, 0, 1, 0, 0, 0, 1]));
    raw.extend(mp4_box(b"colr", &[b'n', b'c', b'l', b'x', 0, 1, 0, 1, 0, 1, 0]));
    raw.extend(mp4_box(b"glbl", record));
    SampleEntry::video(FourCc(FOURCC), CodecConfig::Unknown { fourcc: FourCc(FOURCC), raw }, w, h)
}

fn mp4(brand: Brand, record: &[u8], (w, h): (u32, u32), packets: &[Vec<u8>]) -> Arc<[u8]> {
    use filmcraft_isobmff::{Mp4Writer, TrackConfig, WriteSample, WriterOptions};
    let mut mux = Mp4Writer::new(Cursor::new(Vec::new()), WriterOptions::new(brand)).expect("writer");
    let t = mux.add_track(TrackConfig::new(entry(record, w as u16, h as u16), FPS)).expect("track");
    for p in packets {
        mux.write_sample(t, WriteSample { data: p, duration: 1, composition_offset: 0, is_sync: true }).expect("sample");
    }
    mux.finish().expect("finish").into_inner().into()
}

/// The stream opened from each container FFV1 is read from.
fn every_container(record: &[u8], size: (u32, u32), packets: &[Vec<u8>]) -> Vec<(&'static str, Box<dyn MediaSource>)> {
    vec![
        ("Matroska V_FFV1", Box::new(crate::MkvSource::open("a.mkv", mkv("V_FFV1", record.to_vec(), size, packets)).expect("open"))),
        ("Matroska VfW", Box::new(crate::MkvSource::open("b.mkv", mkv("V_MS/VFW/FOURCC", bitmap_info_header(record, size), size, packets)).expect("open"))),
        ("AVI", Box::new(crate::AviSource::open("c.avi", avi(record.to_vec(), size, packets)).expect("open"))),
        ("MP4", Box::new(crate::Mp4Source::open("d.mp4", mp4(Brand::Mp4, record, size, packets)).expect("open"))),
        ("QuickTime", Box::new(crate::Mp4Source::open("e.mov", mp4(Brand::Mov, record, size, packets)).expect("open"))),
    ]
}

/// The middle of frame `k`.
fn frame_time(k: usize) -> Tick {
    Tick::from_seconds_f64((k as f64 + 0.5) / f64::from(FPS))
}

#[test]
fn every_container_gives_back_the_coded_pictures() {
    let size = (48, 32);
    let frames: Vec<Frame> = (0..3).map(|k| picture(k, size.0, size.1, Colorspace::YCbCr, 10, (1, 1), 3)).collect();
    let (record, packets) = encode(&frames);
    for (container, src) in every_container(&record, size, &packets) {
        assert_eq!(src.info().video.as_ref().map(|v| v.codec.as_str()), Some("FFV1"), "{container}");
        for (k, want) in frames.iter().enumerate() {
            let got = src.video_frame(FrameRequest::full(frame_time(k))).unwrap_or_else(|e| panic!("{container} frame {k}: {e}"));
            let PixelData::Yuv16 { planes, chroma: Chroma::C420, bits: 10, alpha: None } = &got.data else {
                panic!("{container}: not 10-bit 4:2:0 Y'CbCr: {:?}", got.data);
            };
            for (p, plane) in planes.iter().enumerate() {
                assert!(plane.as_slice() == want.planes[p].as_slice(), "{container} frame {k} plane {p} differs from what was coded");
            }
        }
    }
}

#[test]
fn sizes_past_16_bits_decode_whole() {
    // FFV1 takes its size from the container: a size cut to 16 bits would decode a different picture
    let size = (65_552, 2);
    let frame = picture(0, size.0, size.1, Colorspace::YCbCr, 8, (0, 0), 3);
    let (record, packets) = encode(std::slice::from_ref(&frame));
    let files: [(&str, Box<dyn MediaSource>); 2] = [
        ("Matroska", Box::new(crate::MkvSource::open("wide.mkv", mkv("V_FFV1", record.clone(), size, &packets)).expect("open"))),
        ("AVI", Box::new(crate::AviSource::open("wide.avi", avi(record, size, &packets)).expect("open"))),
    ];
    for (container, src) in &files {
        let got = src.video_frame(FrameRequest::full(frame_time(0))).unwrap_or_else(|e| panic!("{container}: {e}"));
        assert_eq!((got.width, got.height), size, "{container}");
        let PixelData::Yuv8 { planes, .. } = &got.data else { panic!("{container}: not 8-bit Y'CbCr") };
        assert!(planes[0].iter().map(|&v| u16::from(v)).eq(frame.planes[0].iter().copied()), "{container}: luma differs from what was coded");
    }
}

#[test]
fn subsampling_without_its_own_layout_keeps_every_chroma_sample() {
    let (w, h) = (16, 8);
    // 4:1:0 repeats out to 4:2:0; 4:4:0 to 4:4:4
    for (shift, chroma, to) in [((2, 2), Chroma::C420, (1, 1)), ((0, 1), Chroma::C444, (0, 0))] {
        let src = picture(0, w, h, Colorspace::YCbCr, 8, shift, 3);
        let f = round_trip(&src);
        let PixelData::Yuv8 { planes, chroma: got, .. } = &f.data else { panic!("not 8-bit Y'CbCr") };
        assert_eq!(*got, chroma, "{shift:?}");
        let (sw, tw) = (w.div_ceil(1 << shift.0) as usize, w.div_ceil(1 << to.0) as usize);
        for p in 1..3 {
            for (i, v) in planes[p].iter().enumerate() {
                let (x, y) = (i % tw, i / tw);
                let covering = src.planes[p][((y << to.1) >> shift.1) * sw + ((x << to.0) >> shift.0)];
                assert_eq!(u16::from(*v), covering, "{shift:?} plane {p} at {x},{y}: not the sample that covers it");
            }
        }
    }
}

#[test]
fn rgb_keeps_its_depth_and_transparency() {
    let (w, h) = (8, 4);
    let src = picture(1, w, h, Colorspace::Rgb, 8, (0, 0), 4);
    let PixelData::Rgba8(px) = &round_trip(&src).data else { panic!("8-bit RGB is not RGBA8") };
    for (i, p) in px.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(p.iter().map(|&v| u16::from(v)).collect::<Vec<_>>(), (0..4).map(|c| src.planes[c][i]).collect::<Vec<_>>(), "pixel {i}");
    }

    // 12 bits: neighbouring code values stay apart (no rounding to 8 bits), brighter stays
    // brighter, and colour is premultiplied by the transparency
    let mut src = picture(1, w, h, Colorspace::Rgb, 12, (0, 0), 4);
    let n = src.planes[0].len() as u16;
    src.planes[0] = (0..n).map(|i| 2000 + i).collect();
    src.planes[3] = (0..n).map(|i| 4095 - i * 50).collect();
    let PixelData::RgbaF32(px) = &round_trip(&src).data else { panic!("12-bit RGB is not float") };
    let px: Vec<&[f32; 4]> = px.as_chunks::<4>().0.iter().collect();
    for (i, p) in px.iter().enumerate() {
        assert!((p[3] - f32::from(src.planes[3][i]) / 4095.0).abs() < 1e-6, "pixel {i} transparency");
        assert!(p[..3].iter().all(|&c| c <= p[3] + 1e-6), "pixel {i} is not premultiplied");
    }
    let red: Vec<f32> = px.iter().map(|p| p[0] / p[3]).collect();
    assert!(red.windows(2).all(|r| r[0] < r[1]), "consecutive 12-bit codes are not each brighter than the last");
}

/// A decoded RGB picture with every sample at `value`, as a damaged stream can leave them.
fn rgb_picture(bits: u8, value: u16) -> craft_video::frame::VideoFrame {
    let plane = || Plane::packed(4, 2, bits, Samples::U16(vec![value; 8])).expect("plane");
    craft_video::frame::VideoFrame::new(4, 2, ColorFamily::Rgb, Subsampling::S444, vec![plane(), plane(), plane()], Some(plane())).expect("picture")
}

#[test]
fn samples_past_the_bit_depth_are_clamped() {
    // craft-video does not mask RGB after its colour transform
    let PixelData::RgbaF32(px) = &to_video_frame(rgb_picture(12, u16::MAX)).expect("frame").data else { panic!("not float") };
    for p in px.as_chunks::<4>().0 {
        assert!(p[3] <= 1.0, "transparency above 1: {p:?}");
        assert!(p[..3].iter().all(|&c| c <= p[3]), "not premultiplied: {p:?}");
    }
    // 8 bits: 300 is brighter than any 8-bit value, not 44 after wrapping
    let PixelData::Rgba8(px) = &to_video_frame(rgb_picture(8, 300)).expect("frame").data else { panic!("not RGBA8") };
    assert!(px.iter().all(|&v| v == u8::MAX), "{px:?}");
}

/// A decoded odd-sized gray picture with transparency, every sample at `value`.
fn gray_picture(bits: u8, value: u16) -> craft_video::frame::VideoFrame {
    let plane = || Plane::packed(5, 3, bits, Samples::U16(vec![value; 15])).expect("plane");
    craft_video::frame::VideoFrame::new(5, 3, ColorFamily::Gray, Subsampling::S444, vec![plane()], Some(plane())).expect("picture")
}

#[test]
fn frames_past_the_memory_limit_are_refused() {
    // The limit is the size of the frame made, whatever its layout: one byte less refuses it
    for p in [rgb_picture(8, 1), rgb_picture(12, 1), gray_picture(8, 1), gray_picture(10, 1)] {
        let bytes = to_video_frame(p.clone()).expect("frame").byte_size();
        assert!(to_video_frame_within(p.clone(), bytes).is_ok(), "{bytes} bytes");
        assert!(matches!(to_video_frame_within(p, bytes - 1), Err(CodecError::Unsupported(_))), "{bytes} bytes");
    }
}

/// The Y'CbCr planes and transparency of `f` widened to 16 bits, and its chroma layout.
fn yuv_planes(f: &VideoFrame) -> (Chroma, Vec<Vec<u16>>, Option<Vec<u16>>) {
    let wide = |p: &[u8]| p.iter().map(|&v| u16::from(v)).collect::<Vec<_>>();
    match &f.data {
        PixelData::Yuv8 { planes, chroma, alpha } => (*chroma, planes.iter().map(|p| wide(p)).collect(), alpha.as_deref().map(|a| wide(a))),
        PixelData::Yuv16 { planes, chroma, alpha, .. } => (*chroma, planes.iter().map(|p| p.to_vec()).collect(), alpha.as_deref().cloned()),
        other => panic!("not Y'CbCr: {other:?}"),
    }
}

#[test]
fn gray_gets_neutral_chroma_at_any_size() {
    // An odd size: the chroma planes round up, as 4:2:0 does
    let (w, h) = (17, 9);
    for (bits, with_alpha) in [(8, false), (8, true), (10, true)] {
        let src = picture(2, w, h, Colorspace::YCbCr, bits, (0, 0), if with_alpha { 2 } else { 1 });
        let f = round_trip(&src);
        assert_eq!(matches!(f.data, PixelData::Yuv8 { .. }), bits == 8, "{bits} bits");
        let (chroma, planes, alpha) = yuv_planes(&f);
        assert_eq!(chroma, Chroma::C420, "{bits} bits");
        assert!(planes[0] == src.planes[0], "{bits} bits: luma differs from what was coded");
        for cb_cr in &planes[1..] {
            assert_eq!(cb_cr.len(), (w.div_ceil(2) * h.div_ceil(2)) as usize, "{bits} bits: chroma does not cover the picture");
            assert!(cb_cr.iter().all(|&v| v == 1 << (bits - 1)), "{bits} bits: chroma is not neutral");
        }
        assert_eq!(alpha.as_ref(), src.planes.get(1).filter(|_| with_alpha), "{bits} bits: transparency differs");
    }
}

#[test]
fn streams_it_cannot_read_are_reported_unsupported() {
    // versions 0 and 1 keep their parameters in the frames: MP4 has no `glbl` box, Matroska and
    // AVI no record, and the picture is refused as unsupported (the unreadable slate), not as damaged
    let mut no_box = entry(&[], 16, 16);
    if let CodecConfig::Unknown { raw, .. } = &mut no_box.codec {
        raw.truncate(78);
    }
    assert!(matches!(crate::make_video_decoder(&no_box), Err(CodecError::Unsupported(_))));
    let empty_private = crate::MkvSource::open("v1.mkv", mkv("V_FFV1", Vec::new(), (16, 16), &[vec![0; 16]])).expect("open");
    let err = empty_private.video_frame(FrameRequest::full(Tick::ZERO)).expect_err("a version 1 stream decodes");
    assert!(matches!(err, MediaError::Unsupported(_)), "{err:?}");
}

#[test]
fn transparency_shows_in_stream_info() {
    let size = (16, 16);
    for alpha in [false, true] {
        let f = picture(0, size.0, size.1, Colorspace::YCbCr, 8, (1, 1), if alpha { 4 } else { 3 });
        let (record, packets) = encode(std::slice::from_ref(&f));
        for (container, src) in every_container(&record, size, &packets) {
            assert_eq!(src.info().video.as_ref().map(|v| v.has_alpha), Some(alpha), "{container}");
        }
    }
}
