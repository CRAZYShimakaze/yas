use image::RgbImage;

const NAMES: [&str; 10] = [
    "恩典之华",
    "承命之翎",
    "含信之晷",
    "坚贞之盏",
    "公义之冕",
    "尘露一捻",
    "清溪拾羽",
    "玉漏眠迟",
    "韶景倾杯",
    "晴云选冠",
];

// White text on the artifact title bar. Old titles act as negative classes.
pub(super) fn recognize(img: &RgbImage) -> Option<&'static str> {
    let white = |x, y| img.get_pixel(x, y).0.iter().all(|&v| v >= 185);
    let (mut l, mut t, mut r, mut b) = (img.width(), img.height(), 0, 0);
    for (x, y, _) in img.enumerate_pixels() {
        if white(x, y) {
            l = l.min(x);
            t = t.min(y);
            r = r.max(x + 1);
            b = b.max(y + 1);
        }
    }
    if r <= l || b <= t || !(3.2..=4.8).contains(&((r - l) as f32 / (b - t) as f32)) {
        return None;
    }
    let mut mask = [false; 1600];
    for (i, v) in mask.iter_mut().enumerate() {
        let j = i as u32;
        *v = white(
            l + (2 * (j % 80) + 1) * (r - l) / 160,
            t + (2 * (j / 80) + 1) * (b - t) / 40,
        );
    }
    let count = mask.iter().filter(|&&v| v).count() as f32;
    let mut best = 0.76;
    let mut result = None;
    for (i, row) in include_bytes!("models/titles73.bin")
        .chunks_exact(1600)
        .enumerate()
    {
        let mut dot = 0u32;
        let mut norm = 0u32;
        for (&pixel, &weight) in mask.iter().zip(row) {
            let w = weight as u32;
            norm += w * w;
            if pixel {
                dot += w;
            }
        }
        let score = dot as f32 / (count * norm as f32).sqrt();
        if score > best {
            best = score;
            result = NAMES.get(i).copied();
        }
    }
    result
}
