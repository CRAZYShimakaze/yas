use image::RgbImage;

// Interior samples avoid the selection border and the lock icon.
#[derive(Clone)]
struct Cell(Vec<[u8; 3]>);

impl Cell {
    fn flat(&self) -> bool {
        (0..3).all(|ch| {
            let values = self.0.iter().map(|p| p[ch]);
            values.clone().max().unwrap() - values.min().unwrap() < 45
        })
    }

    fn matches(&self, other: &Self) -> bool {
        let delta: usize = self
            .0
            .iter()
            .zip(&other.0)
            .flat_map(|(a, b)| a.iter().zip(b))
            .map(|(&a, &b)| a.abs_diff(b) as usize)
            .sum();
        delta <= self.0.len() * 3 * 10
    }
}

pub(super) struct Page {
    cells: Vec<Cell>,
    cols: usize,
}

impl Page {
    pub(super) fn sample(
        image: &RgbImage,
        rows: usize,
        cols: usize,
        size: (f64, f64),
        pitch: (f64, f64),
    ) -> Self {
        let mut cells = Vec::new();
        for row in 0..rows {
            for col in 0..cols {
                let mut pixels = Vec::new();
                for y in 1..10 {
                    for x in 1..8 {
                        let left = (pitch.0 * col as f64 + size.0 * x as f64 / 8.0) as u32;
                        let top = (pitch.1 * row as f64 + size.1 * y as f64 / 10.0) as u32;
                        pixels.push(
                            image
                                .get_pixel(left.min(image.width() - 1), top.min(image.height() - 1))
                                .0,
                        );
                    }
                }
                cells.push(Cell(pixels));
            }
        }
        Self { cells, cols }
    }

    // An empty slot must be followed only by other empty slots.
    pub(super) fn occupied(&self) -> usize {
        self.cells
            .iter()
            .rposition(|c| !c.flat())
            .map_or(0, |i| i + 1)
    }

    pub(super) fn overlap(&self, next: &Page) -> usize {
        let rows = self.cells.len() / self.cols;
        for n in (1..=rows).rev() {
            let length = n * self.cols;
            let matches = self.cells[self.cells.len() - length..]
                .iter()
                .zip(&next.cells[..length])
                .filter(|(a, b)| a.matches(b))
                .count();
            // A cursor/hover effect may obscure one icon per row.
            if matches >= length - length / 8 {
                return n;
            }
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn page(first: usize, count: usize) -> Page {
        let image = RgbImage::from_fn(80, 50, |x, y| {
            let i = (y / 10 * 8 + x / 10) as usize;
            let v = ((first + i) * 31 % 200) as u8;
            image::Rgb(if i >= count {
                [15; 3]
            } else {
                [v, (y % 10 * 25) as u8, ((first + i) * 11 % 256) as u8]
            })
        });
        Page::sample(&image, 5, 8, (10., 10.), (10., 10.))
    }

    #[test]
    fn end_and_partial_scroll() {
        let previous = page(880, 40);
        assert_eq!(previous.overlap(&page(880, 40)), 5);
        assert_eq!(previous.overlap(&page(920, 40)), 0);
        let last = page(888, 35);
        assert_eq!(previous.overlap(&last), 4);
        assert_eq!(last.occupied() - 4 * 8, 3);
        assert_eq!(page(0, 0).occupied(), 0);
        assert_eq!(page(0, 7).occupied(), 7);
    }

    #[test]
    fn filtered_inventory_with_large_count_hint() {
        for count in [1usize, 8, 39, 40, 41, 899, 920, 923, 2687] {
            let mut start = 0;
            let mut current = page(0, count);
            let mut visited = Vec::new();
            let mut skip = 0;
            for _ in 0..70 {
                let occupied = current.occupied();
                visited.extend(start + skip..start + occupied);
                if occupied < 40 || visited.len() >= 2687 {
                    break;
                }
                start = (start + 40).min(count.div_ceil(8).saturating_sub(5) * 8);
                let next = page(start, count - start);
                skip = current.overlap(&next) * 8;
                if skip == 40 {
                    break;
                }
                current = next;
            }
            assert_eq!(visited, (0..count).collect::<Vec<_>>());
        }
    }
}
