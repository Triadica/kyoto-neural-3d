use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Clone, Copy)]
pub enum PixelOrder {
    Rgba,
    Bgra,
}

/// Writes a 24-bit uncompressed BMP (readable by Preview / sips without extra crates).
pub fn write_bmp(path: &Path, w: u32, h: u32, px: &[u8], order: PixelOrder) -> std::io::Result<()> {
    let row_bytes = (w * 3 + 3) & !3;
    let img_size = row_bytes * h;
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(b"BM")?;
    f.write_all(&(54 + img_size).to_le_bytes())?;
    f.write_all(&0u32.to_le_bytes())?;
    f.write_all(&54u32.to_le_bytes())?;
    f.write_all(&40u32.to_le_bytes())?;
    f.write_all(&(w as i32).to_le_bytes())?;
    f.write_all(&(h as i32).to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&24u16.to_le_bytes())?;
    f.write_all(&[0u8; 24])?;

    let pad = vec![0u8; (row_bytes - w * 3) as usize];
    let mut row = vec![0u8; (w * 3) as usize];
    for y in (0..h).rev() {
        let src = &px[(y * w * 4) as usize..((y + 1) * w * 4) as usize];
        for (x, p) in src.chunks_exact(4).enumerate() {
            let (r, g, b) = match order {
                PixelOrder::Rgba => (p[0], p[1], p[2]),
                PixelOrder::Bgra => (p[2], p[1], p[0]),
            };
            row[x * 3] = b;
            row[x * 3 + 1] = g;
            row[x * 3 + 2] = r;
        }
        f.write_all(&row)?;
        f.write_all(&pad)?;
    }
    f.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bmp_header_padding_and_channel_order() {
        let path = std::env::temp_dir().join(format!("kyoto_bmp_test_{}.bmp", std::process::id()));
        // 3x2 image: row stride 9 bytes -> padded to 12
        let mut px = vec![0u8; 3 * 2 * 4];
        px[0..4].copy_from_slice(&[10, 20, 30, 255]); // top-left
        write_bmp(&path, 3, 2, &px, PixelOrder::Rgba).unwrap();
        let data = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).ok();

        assert_eq!(&data[0..2], b"BM");
        assert_eq!(data.len(), 54 + 12 * 2);
        assert_eq!(u32::from_le_bytes(data[2..6].try_into().unwrap()) as usize, data.len());
        // Bottom-up rows: top-left pixel lives in the second stored row, written as B, G, R
        assert_eq!(&data[54 + 12..54 + 15], &[30, 20, 10]);

        write_bmp(&path, 3, 2, &px, PixelOrder::Bgra).unwrap();
        let data = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(&data[54 + 12..54 + 15], &[10, 20, 30]);
    }
}
