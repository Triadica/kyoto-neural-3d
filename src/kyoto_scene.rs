use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use glam::Vec3;

use crate::types::{GpuBox, GpuTri, MAX_BOXES, MAX_TRIS};

pub struct KyotoScene {
    pub boxes: Vec<GpuBox>,
    pub tris: Vec<GpuTri>,
    pub label: String,
}

impl KyotoScene {
    pub fn load_or_default(obj_path: Option<&str>) -> Self {
        if let Some(path) = obj_path {
            match Self::from_plateau_obj(path) {
                Ok(scene) => {
                    eprintln!(
                        "[SCENE] Loaded Project PLATEAU OBJ '{}' ({} triangles)",
                        path,
                        scene.tris.len()
                    );
                    return scene;
                }
                Err(err) => {
                    eprintln!(
                        "[SCENE] Failed to load OBJ '{}': {}. Falling back to built-in Kyoto Gion/Kamogawa block.",
                        path, err
                    );
                }
            }
        }
        Self::procedural_kyoto_gion()
    }

    /// Zero-dependency Wavefront .obj loader for official MLIT Project PLATEAU Kyoto City 3D tiles
    fn from_plateau_obj(path: &str) -> Result<Self, String> {
        let file = File::open(Path::new(path)).map_err(|e| e.to_string())?;
        let reader = BufReader::new(file);

        let mut verts: Vec<Vec3> = Vec::new();
        let mut raw_faces: Vec<[usize; 3]> = Vec::new();

        for line in reader.lines() {
            let line = line.map_err(|e| e.to_string())?;
            let line = line.trim();
            if let Some(rest) = line.strip_prefix("v ") {
                let mut parts = rest.split_whitespace();
                if let (Some(x), Some(y), Some(z)) = (
                    parts.next().and_then(|s| s.parse::<f32>().ok()),
                    parts.next().and_then(|s| s.parse::<f32>().ok()),
                    parts.next().and_then(|s| s.parse::<f32>().ok()),
                ) {
                    verts.push(Vec3::new(x, y, z));
                }
            } else if let Some(rest) = line.strip_prefix("f ") {
                let idxs: Vec<usize> = rest
                    .split_whitespace()
                    .filter_map(|tok| tok.split('/').next()?.parse::<isize>().ok())
                    .filter_map(|i| {
                        if i > 0 {
                            Some((i - 1) as usize)
                        } else if i < 0 {
                            let len = verts.len() as isize;
                            let resolved = len + i;
                            if resolved >= 0 {
                                Some(resolved as usize)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    })
                    .collect();
                if idxs.len() >= 3 {
                    for k in 1..(idxs.len() - 1) {
                        raw_faces.push([idxs[0], idxs[k], idxs[k + 1]]);
                    }
                }
            }
        }

        if verts.is_empty() || raw_faces.is_empty() {
            return Err("OBJ contains no valid geometry".to_string());
        }

        // Auto-center and normalize scale so any PLATEAU Kyoto tile sits cleanly in a ~120m arena
        let mut bmin = Vec3::splat(f32::MAX);
        let mut bmax = Vec3::splat(f32::MIN);
        for &v in &verts {
            bmin = bmin.min(v);
            bmax = bmax.max(v);
        }
        let extent = (bmax - bmin).max(Vec3::splat(0.01));
        let center_xz = Vec3::new((bmin.x + bmax.x) * 0.5, bmin.y, (bmin.z + bmax.z) * 0.5);
        let horiz_span = extent.x.max(extent.z).max(1.0);
        let scale = if horiz_span > 160.0 || horiz_span < 20.0 {
            110.0 / horiz_span
        } else {
            1.0
        };

        let mut tris = Vec::with_capacity(raw_faces.len().min(MAX_TRIS));
        for [i0, i1, i2] in raw_faces.into_iter().take(MAX_TRIS) {
            if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
                continue;
            }
            let p0 = (verts[i0] - center_xz) * scale;
            let p1 = (verts[i1] - center_xz) * scale;
            let p2 = (verts[i2] - center_xz) * scale;
            let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
            if n.length_squared() < 0.01 {
                continue;
            }
            // Semantic classification: upward faces = roof (3) or road (1), vertical faces = building wall (2)
            let sem = if n.y.abs() > 0.65 {
                if p0.y < 1.0 && p1.y < 1.0 && p2.y < 1.0 {
                    1.0
                } else {
                    3.0
                }
            } else {
                2.0
            };
            tris.push(GpuTri {
                v0: [p0.x, p0.y, p0.z, sem],
                v1: [p1.x, p1.y, p1.z, 0.0],
                v2: [p2.x, p2.y, p2.z, 0.0],
                normal: [n.x, n.y, n.z, 0.0],
            });
        }

        let file_name = Path::new(path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("plateau.obj");

        Ok(Self {
            boxes: Vec::new(),
            tris,
            label: format!("PLATEAU OBJ ({})", file_name),
        })
    }

    /// Built-in Kyoto Gion Hanamikoji + Yasaka Five-Story Pagoda + Kamogawa River & Bridge (PLATEAU LOD2 style)
    pub fn procedural_kyoto_gion() -> Self {
        let mut boxes: Vec<GpuBox> = Vec::with_capacity(MAX_BOXES);

        let mut push_box = |min_p: Vec3, max_p: Vec3, sem: f32, roof_slope: f32, col: Vec3, emissive: f32| {
            if boxes.len() < MAX_BOXES {
                boxes.push(GpuBox {
                    min_p: [min_p.x, min_p.y, min_p.z, sem],
                    max_p: [max_p.x, max_p.y, max_p.z, roof_slope],
                    color: [col.x, col.y, col.z, emissive],
                });
            }
        };

        // 1. Kamogawa River channel on the left side (x in [-48, -22]) + stone embankments
        push_box(
            Vec3::new(-50.0, -0.35, -75.0),
            Vec3::new(-22.0, -0.05, 75.0),
            5.0, // river
            0.0,
            Vec3::new(0.14, 0.24, 0.34),
            0.0,
        );
        // Wooden bridge (Shijo/Gojo style) crossing Kamogawa at z = -12
        push_box(
            Vec3::new(-52.0, 0.0, -16.0),
            Vec3::new(-20.0, 1.2, -8.0),
            6.0, // bridge
            0.0,
            Vec3::new(0.46, 0.36, 0.26),
            0.0,
        );
        // Bridge wooden railings & vermilion posts
        push_box(
            Vec3::new(-52.0, 1.2, -16.1),
            Vec3::new(-20.0, 2.2, -15.5),
            6.0,
            0.0,
            Vec3::new(0.58, 0.22, 0.16),
            0.0,
        );
        push_box(
            Vec3::new(-52.0, 1.2, -8.5),
            Vec3::new(-20.0, 2.2, -7.9),
            6.0,
            0.0,
            Vec3::new(0.58, 0.22, 0.16),
            0.0,
        );

        // 2. Yasaka Five-Story Pagoda (八坂の塔 / 法観寺五重塔) at the focal end of Hanamikoji street (x=0, z=28)
        let pag_x = 0.0;
        let pag_z = 28.0;
        // Stone platform
        push_box(
            Vec3::new(pag_x - 7.5, 0.0, pag_z - 7.5),
            Vec3::new(pag_x + 7.5, 1.8, pag_z + 7.5),
            4.0,
            0.0,
            Vec3::new(0.45, 0.43, 0.40),
            0.0,
        );
        // 5 tiered pagoda cores + overhanging kawara tile eaves
        let mut cur_y = 1.8;
        for tier in 0..5 {
            let t = tier as f32;
            let core_r = 4.6 - t * 0.42;
            let eave_r = core_r + 2.4 - t * 0.16;
            let h = 4.6 - t * 0.28;
            // Wooden core
            push_box(
                Vec3::new(pag_x - core_r, cur_y, pag_z - core_r),
                Vec3::new(pag_x + core_r, cur_y + h, pag_z + core_r),
                4.0,
                0.0,
                Vec3::new(0.42, 0.26, 0.18),
                0.0,
            );
            // Sweeping dark tile roof eave
            push_box(
                Vec3::new(pag_x - eave_r, cur_y + h - 0.3, pag_z - eave_r),
                Vec3::new(pag_x + eave_r, cur_y + h + 1.15, pag_z + eave_r),
                3.0,
                0.7,
                Vec3::new(0.18, 0.20, 0.24),
                0.0,
            );
            cur_y += h + 0.9;
        }
        // Bronze spire (Sorin 相輪)
        push_box(
            Vec3::new(pag_x - 0.35, cur_y, pag_z - 0.35),
            Vec3::new(pag_x + 0.35, cur_y + 7.5, pag_z + 0.35),
            4.0,
            0.0,
            Vec3::new(0.55, 0.48, 0.32),
            0.0,
        );

        // 3. Two rows of traditional Kyoto Machiya (京町家) lining Hanamikoji cobblestone street (x = -12..-5 and x = 5..12)
        let mut seed: u32 = 2026_1125;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32) / 16_777_216.0
        };

        for side in [-1.0f32, 1.0f32] {
            let mut z = -42.0f32;
            while z < 16.0 {
                let len = 5.2 + next_f() * 3.8;
                let depth = 7.0 + next_f() * 3.5;
                let height = 5.4 + next_f() * 2.8;
                let street_x = side * 5.2;
                let (x0, x1) = if side < 0.0 {
                    (street_x - depth, street_x)
                } else {
                    (street_x, street_x + depth)
                };

                // Dark cedar wood & white plaster Machiya facade
                let wood_tone = 0.20 + next_f() * 0.14;
                push_box(
                    Vec3::new(x0, 0.0, z),
                    Vec3::new(x1, height, z + len - 0.25),
                    2.0, // machiya building
                    0.0,
                    Vec3::new(wood_tone * 1.15, wood_tone * 0.95, wood_tone * 0.78),
                    0.0,
                );
                // First-floor overhanging wooden eaves (Hisashi 庇)
                let eave_out = side * -0.9;
                let (ex0, ex1) = if side < 0.0 {
                    (street_x - 0.5, street_x - eave_out)
                } else {
                    (street_x - eave_out, street_x + 0.5)
                };
                push_box(
                    Vec3::new(ex0.min(ex1), 2.8, z),
                    Vec3::new(ex0.max(ex1), 3.35, z + len - 0.25),
                    3.0,
                    0.0,
                    Vec3::new(0.20, 0.21, 0.24),
                    0.0,
                );
                // Sloped Kawara ceramic tile roof
                push_box(
                    Vec3::new(x0 - 0.5, height, z - 0.2),
                    Vec3::new(x1 + 0.5, height + 2.2, z + len - 0.05),
                    3.0, // roof tile
                    1.0,
                    Vec3::new(0.21, 0.23, 0.27),
                    0.0,
                );
                // Warm glowing paper lantern (Chochin 提灯) hanging outside each teahouse
                let lx = side * 4.55;
                let lz = z + len * 0.5;
                push_box(
                    Vec3::new(lx - 0.28, 2.15, lz - 0.28),
                    Vec3::new(lx + 0.28, 2.78, lz + 0.28),
                    8.0, // lantern
                    0.0,
                    Vec3::new(1.0, 0.72, 0.34),
                    2.6,
                );

                z += len;
            }
        }

        // 4. Outer Kyoto city blocks (PLATEAU LOD2 mid-rise background buildings on East & Far North)
        for bx in 0..5 {
            for bz in 0..6 {
                let cx = 22.0 + bx as f32 * 13.5;
                let cz = -38.0 + bz as f32 * 14.5;
                let w = 4.2 + next_f() * 2.2;
                let d = 4.5 + next_f() * 2.5;
                let h = 7.5 + next_f() * 14.0;
                let grey = 0.52 + next_f() * 0.22;
                push_box(
                    Vec3::new(cx - w, 0.0, cz - d),
                    Vec3::new(cx + w, h, cz + d),
                    2.0,
                    0.0,
                    Vec3::new(grey, grey * 0.97, grey * 0.93),
                    0.0,
                );
            }
        }

        // 5. Cherry blossom / maple trees lining the Kamogawa embankment (x = -19.5)
        for i in 0..10 {
            let tz = -40.0 + i as f32 * 9.2;
            // Trunk
            push_box(
                Vec3::new(-19.8, 0.0, tz - 0.3),
                Vec3::new(-19.2, 3.6, tz + 0.3),
                2.0,
                0.0,
                Vec3::new(0.28, 0.20, 0.14),
                0.0,
            );
            // Blossoming canopy
            let r = 2.4 + next_f() * 1.1;
            push_box(
                Vec3::new(-19.5 - r, 3.2, tz - r),
                Vec3::new(-19.5 + r, 3.2 + r * 1.65, tz + r),
                7.0, // sakura tree
                0.0,
                Vec3::new(0.95, 0.72, 0.78),
                0.0,
            );
        }

        // 6. Vermilion Torii gate framing the entrance to Yasaka Pagoda lane (z = -26)
        push_box(
            Vec3::new(-4.4, 0.0, -26.4),
            Vec3::new(-3.7, 7.2, -25.7),
            4.0,
            0.0,
            Vec3::new(0.84, 0.18, 0.12),
            0.0,
        );
        push_box(
            Vec3::new(3.7, 0.0, -26.4),
            Vec3::new(4.4, 7.2, -25.7),
            4.0,
            0.0,
            Vec3::new(0.84, 0.18, 0.12),
            0.0,
        );
        push_box(
            Vec3::new(-5.8, 6.9, -26.7),
            Vec3::new(5.8, 7.75, -25.4),
            4.0,
            0.0,
            Vec3::new(0.86, 0.16, 0.10),
            0.0,
        );
        push_box(
            Vec3::new(-4.8, 5.6, -26.3),
            Vec3::new(4.8, 6.15, -25.8),
            4.0,
            0.0,
            Vec3::new(0.82, 0.16, 0.10),
            0.0,
        );

        Self {
            boxes,
            tris: Vec::new(),
            label: "京都祇园·鸭川·八坂塔 (内置 LOD2 街区)".to_string(),
        }
    }
}
