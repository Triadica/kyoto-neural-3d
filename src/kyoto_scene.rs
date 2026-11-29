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
                        "[SCENE] Failed to load OBJ '{}': {}. Falling back to built-in Kyoto Gion/Yasaka district.",
                        path, err
                    );
                }
            }
        }
        Self::procedural_kyoto_gion()
    }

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
                            let resolved = verts.len() as isize + i;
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

    /// Rich Kyoto Gion + Shirakawa Canal + Arched Red Bridge + Illuminated Yasaka Five-Story Pagoda
    pub fn procedural_kyoto_gion() -> Self {
        let mut boxes: Vec<GpuBox> = Vec::with_capacity(MAX_BOXES);

        let mut push_box =
            |min_p: Vec3, max_p: Vec3, sem: f32, roof_slope: f32, col: Vec3, emissive: f32| {
                if boxes.len() < MAX_BOXES {
                    boxes.push(GpuBox {
                        min_p: [min_p.x, min_p.y, min_p.z, sem],
                        max_p: [max_p.x, max_p.y, max_p.z, roof_slope],
                        color: [col.x, col.y, col.z, emissive],
                    });
                }
            };

        // -------------------------------------------------------------------
        // 1. HERO LANDMARK: Illuminated Yasaka Five-Story Pagoda (八坂五重塔)
        // Positioned prominently at (0, 0, 18) with unobstructed sightline!
        // -------------------------------------------------------------------
        let pag_x = 0.0;
        let pag_z = 18.0;
        // Two-tier stone temple foundation + wide stone steps
        push_box(
            Vec3::new(pag_x - 8.5, 0.0, pag_z - 8.5),
            Vec3::new(pag_x + 8.5, 1.1, pag_z + 8.5),
            4.0,
            0.0,
            Vec3::new(0.46, 0.43, 0.39),
            0.08,
        );
        push_box(
            Vec3::new(pag_x - 6.8, 1.1, pag_z - 6.8),
            Vec3::new(pag_x + 6.8, 2.2, pag_z + 6.8),
            4.0,
            0.0,
            Vec3::new(0.52, 0.48, 0.42),
            0.12,
        );
        // Stone approach stairs
        for s in 0..4 {
            let sy = s as f32 * 0.55;
            let sz = pag_z - 10.4 + s as f32 * 0.85;
            push_box(
                Vec3::new(-3.2, sy, sz),
                Vec3::new(3.2, sy + 0.55, sz + 0.9),
                1.0,
                0.0,
                Vec3::new(0.44, 0.41, 0.38),
                0.05,
            );
        }
        // Two glowing stone temple lanterns (石灯笼) flanking the pagoda stairs
        for side in [-1.0f32, 1.0f32] {
            let lx = side * 4.4;
            let lz = pag_z - 10.6;
            push_box(
                Vec3::new(lx - 0.35, 0.0, lz - 0.35),
                Vec3::new(lx + 0.35, 1.65, lz + 0.35),
                4.0,
                0.0,
                Vec3::new(0.48, 0.46, 0.42),
                0.0,
            );
            push_box(
                Vec3::new(lx - 0.42, 1.65, lz - 0.42),
                Vec3::new(lx + 0.42, 2.35, lz + 0.42),
                8.0,
                0.0,
                Vec3::new(1.0, 0.72, 0.32),
                3.0,
            );
            push_box(
                Vec3::new(lx - 0.65, 2.35, lz - 0.65),
                Vec3::new(lx + 0.65, 2.75, lz + 0.65),
                3.0,
                0.0,
                Vec3::new(0.36, 0.35, 0.34),
                0.0,
            );
        }

        // 5 Iconic Pagoda Tiers — warm golden uplighting + stepped upturned double eaves!
        let mut cur_y = 2.2;
        for tier in 0..5 {
            let t = tier as f32;
            let core_r = 4.6 - t * 0.46;
            let mid_eave_r = core_r + 1.55 - t * 0.10;
            let outer_eave_r = core_r + 2.75 - t * 0.18;
            let h = 4.2 - t * 0.24;

            // Warm-lit vermilion & cedar wooden pagoda core
            push_box(
                Vec3::new(pag_x - core_r, cur_y, pag_z - core_r),
                Vec3::new(pag_x + core_r, cur_y + h, pag_z + core_r),
                4.0,
                0.0,
                Vec3::new(0.68, 0.34, 0.20),
                0.42, // warm architectural spotlight glow so Pagoda ALWAYS pops in AI render!
            );
            // Illuminated golden balcony band & shoji windows around each story
            push_box(
                Vec3::new(pag_x - core_r - 0.25, cur_y + 0.55, pag_z - core_r - 0.25),
                Vec3::new(pag_x + core_r + 0.25, cur_y + 1.45, pag_z + core_r + 0.25),
                8.0,
                0.0,
                Vec3::new(1.0, 0.74, 0.38),
                0.95,
            );
            // Lower overhanging eave skirt (stepped pagoda roof silhouette)
            push_box(
                Vec3::new(pag_x - outer_eave_r, cur_y + h - 0.35, pag_z - outer_eave_r),
                Vec3::new(pag_x + outer_eave_r, cur_y + h + 0.55, pag_z + outer_eave_r),
                3.0,
                0.7,
                Vec3::new(0.24, 0.26, 0.31),
                0.10,
            );
            // Upper pitched roof step
            push_box(
                Vec3::new(pag_x - mid_eave_r, cur_y + h + 0.55, pag_z - mid_eave_r),
                Vec3::new(pag_x + mid_eave_r, cur_y + h + 1.35, pag_z + mid_eave_r),
                3.0,
                0.7,
                Vec3::new(0.28, 0.30, 0.35),
                0.12,
            );
            cur_y += h + 1.15;
        }
        // Golden bronze Sorin spire (相輪) crowning the Pagoda
        push_box(
            Vec3::new(pag_x - 0.9, cur_y, pag_z - 0.9),
            Vec3::new(pag_x + 0.9, cur_y + 1.2, pag_z + 0.9),
            4.0,
            0.0,
            Vec3::new(0.86, 0.68, 0.32),
            0.55,
        );
        push_box(
            Vec3::new(pag_x - 0.28, cur_y + 1.2, pag_z - 0.28),
            Vec3::new(pag_x + 0.28, cur_y + 8.5, pag_z + 0.28),
            4.0,
            0.0,
            Vec3::new(0.95, 0.78, 0.38),
            0.85,
        );

        // -------------------------------------------------------------------
        // 2. FOREGROUND SHIRAKAWA CANAL & ARCHED VERMILION WOODEN BRIDGE
        // Canal cuts across z in [-18.5, -13.0] with stone embankments
        // -------------------------------------------------------------------
        push_box(
            Vec3::new(-45.0, -0.30, -18.5),
            Vec3::new(45.0, 0.04, -13.0),
            5.0, // reflective canal water
            0.0,
            Vec3::new(0.10, 0.20, 0.32),
            0.0,
        );
        // Arched wooden bridge deck across the canal at x in [-4.4, 4.4]
        push_box(
            Vec3::new(-4.5, 0.0, -19.2),
            Vec3::new(4.5, 0.55, -12.3),
            6.0,
            0.0,
            Vec3::new(0.36, 0.27, 0.20),
            0.0,
        );
        push_box(
            Vec3::new(-4.5, 0.45, -17.6),
            Vec3::new(4.5, 0.90, -13.9),
            6.0,
            0.0,
            Vec3::new(0.38, 0.28, 0.21),
            0.0,
        );
        // Vermilion bridge railings & glowing Giboshi corner post lanterns
        for side in [-1.0f32, 1.0f32] {
            let rx = side * 4.35;
            push_box(
                Vec3::new(rx - 0.16, 0.75, -19.0),
                Vec3::new(rx + 0.16, 1.75, -12.5),
                4.0,
                0.0,
                Vec3::new(0.84, 0.18, 0.12),
                0.15,
            );
            for bz in [-18.8f32, -12.7f32] {
                push_box(
                    Vec3::new(rx - 0.22, 1.75, bz - 0.22),
                    Vec3::new(rx + 0.22, 2.35, bz + 0.22),
                    8.0,
                    0.0,
                    Vec3::new(1.0, 0.74, 0.34),
                    2.8,
                );
            }
        }

        // -------------------------------------------------------------------
        // 3. TWO ROWS OF DETAILED KYOTO MACHIYA TOWNHOUSES (京町家)
        // Lining Hanamikoji street (z = -36..-20 and z = -11..+8)
        // -------------------------------------------------------------------
        let mut seed: u32 = 2026_1126;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32) / 16_777_216.0
        };

        let segments: [(f32, f32); 2] = [(-36.0, -20.0), (-11.0, 7.5)];
        for &(z_start, z_end) in &segments {
            for side in [-1.0f32, 1.0f32] {
                let mut z = z_start;
                while z < z_end {
                    let len = (4.8 + next_f() * 3.0).min(z_end - z);
                    if len < 2.2 {
                        break;
                    }
                    let depth = 7.5 + next_f() * 3.0;
                    let height = 5.6 + next_f() * 2.4;
                    let street_x = side * 5.6;
                    let (x0, x1) = if side < 0.0 {
                        (street_x - depth, street_x)
                    } else {
                        (street_x, street_x + depth)
                    };

                    // Main Machiya dark cedar & plaster facade
                    let wood = 0.18 + next_f() * 0.12;
                    push_box(
                        Vec3::new(x0, 0.0, z),
                        Vec3::new(x1, height, z + len - 0.2),
                        2.0,
                        0.0,
                        Vec3::new(wood * 1.18, wood * 0.94, wood * 0.76),
                        0.0,
                    );
                    // First-floor overhanging tiled eave (Hisashi 庇)
                    let (ex0, ex1) = if side < 0.0 {
                        (street_x - 0.4, street_x + 1.05)
                    } else {
                        (street_x - 1.05, street_x + 0.4)
                    };
                    push_box(
                        Vec3::new(ex0, 2.75, z - 0.05),
                        Vec3::new(ex1, 3.30, z + len - 0.15),
                        3.0,
                        0.0,
                        Vec3::new(0.20, 0.22, 0.26),
                        0.0,
                    );
                    // Stepped Kawara pitched roof (2 steps for realistic gabled skyline!)
                    push_box(
                        Vec3::new(x0 - 0.6, height, z - 0.15),
                        Vec3::new(x1 + 0.6, height + 1.15, z + len - 0.05),
                        3.0,
                        1.0,
                        Vec3::new(0.19, 0.21, 0.26),
                        0.0,
                    );
                    push_box(
                        Vec3::new(x0 + 1.2, height + 1.15, z + 0.05),
                        Vec3::new(x1 - 1.2, height + 2.35, z + len - 0.25),
                        3.0,
                        1.0,
                        Vec3::new(0.23, 0.25, 0.30),
                        0.0,
                    );

                    // Crimson / indigo Noren shop curtain hanging under the first-floor eave
                    let nx = side * 5.25;
                    let noren_col = if next_f() > 0.45 {
                        Vec3::new(0.72, 0.14, 0.14) // vermilion/crimson noren
                    } else {
                        Vec3::new(0.14, 0.22, 0.46) // indigo noren
                    };
                    push_box(
                        Vec3::new(nx - 0.12, 1.85, z + len * 0.25),
                        Vec3::new(nx + 0.12, 2.75, z + len * 0.72),
                        4.0,
                        0.0,
                        noren_col,
                        0.15,
                    );

                    // Hanging glowing Kyoto paper lantern (Chochin) + glowing standing signboard
                    let lx = side * 4.85;
                    let lz = z + len * 0.5;
                    push_box(
                        Vec3::new(lx - 0.26, 2.05, lz - 0.26),
                        Vec3::new(lx + 0.26, 2.72, lz + 0.26),
                        8.0,
                        0.0,
                        Vec3::new(1.0, 0.70, 0.30),
                        2.9,
                    );
                    if next_f() > 0.35 {
                        // Standing wooden street lantern box (Andon 行灯) on pavement
                        let ax = side * 4.95;
                        let az = z + 0.9;
                        push_box(
                            Vec3::new(ax - 0.22, 0.0, az - 0.22),
                            Vec3::new(ax + 0.22, 0.95, az + 0.22),
                            8.0,
                            0.0,
                            Vec3::new(1.0, 0.76, 0.42),
                            2.2,
                        );
                    }

                    z += len;
                }
            }
        }

        // -------------------------------------------------------------------
        // 4. BLOOMING SAKURA & WEEPING WILLOW TREES ALONG CANAL & PAGODA COURTYARD
        // -------------------------------------------------------------------
        let tree_spots: [(f32, f32, f32); 12] = [
            (-8.5, -19.6, 2.7),
            (-14.0, -19.5, 3.0),
            (8.5, -19.6, 2.8),
            (14.5, -19.4, 3.1),
            (-9.0, -12.0, 2.6),
            (9.2, -12.0, 2.9),
            (-10.5, 12.5, 3.2),
            (10.5, 12.5, 3.2),
            (-12.0, 22.0, 3.6),
            (12.0, 22.0, 3.6),
            (-6.8, 8.8, 2.2),
            (6.8, 8.8, 2.2),
        ];
        let mut tris: Vec<GpuTri> = Vec::new();
        let mut tris_seed: u32 = 0;
        for (tx, tz, r) in tree_spots {
            // Trunk
            push_box(
                Vec3::new(tx - 0.28, 0.0, tz - 0.28),
                Vec3::new(tx + 0.28, 3.4, tz + 0.28),
                2.0,
                0.0,
                Vec3::new(0.24, 0.17, 0.12),
                0.0,
            );
            // Lumpy, rounded sakura crown mesh (triangles) so the depth ControlNet sees foliage, not a cube
            crown_mesh(&mut tris, Vec3::new(tx, 2.9 + r * 0.72, tz), r, tris_seed);
            tris_seed = tris_seed.wrapping_add(1);
        }

        // -------------------------------------------------------------------
        // 5. DISTANT HIGASHIYAMA TEMPLE PAVILIONS & HILLSIDE ROOFS BEHIND PAGODA
        // -------------------------------------------------------------------
        let hillside: [(f32, f32, f32, f32); 6] = [
            (-22.0, 34.0, 9.0, 8.5),
            (22.0, 34.0, 9.5, 9.0),
            (-15.0, 44.0, 11.0, 11.5),
            (16.0, 44.0, 10.5, 11.0),
            (-28.0, 20.0, 8.0, 7.5),
            (28.0, 20.0, 8.0, 7.5),
        ];
        for (hx, hz, hw, hh) in hillside {
            push_box(
                Vec3::new(hx - hw * 0.5, 0.0, hz - hw * 0.5),
                Vec3::new(hx + hw * 0.5, hh, hz + hw * 0.5),
                2.0,
                0.0,
                Vec3::new(0.26, 0.22, 0.20),
                0.06,
            );
            push_box(
                Vec3::new(hx - hw * 0.65, hh, hz - hw * 0.65),
                Vec3::new(hx + hw * 0.65, hh + 2.2, hz + hw * 0.65),
                3.0,
                1.0,
                Vec3::new(0.18, 0.20, 0.26),
                0.04,
            );
        }

        // -------------------------------------------------------------------
        // 6. SIDE-COURTYARD VERMILION TORII GATE (framing the west garden, NOT blocking the Pagoda!)
        // -------------------------------------------------------------------
        let tx = -12.5;
        let tz = 3.5;
        push_box(
            Vec3::new(tx - 0.35, 0.0, tz - 3.2),
            Vec3::new(tx + 0.35, 6.8, tz - 2.5),
            4.0,
            0.0,
            Vec3::new(0.86, 0.16, 0.10),
            0.18,
        );
        push_box(
            Vec3::new(tx - 0.35, 0.0, tz + 2.5),
            Vec3::new(tx + 0.35, 6.8, tz + 3.2),
            4.0,
            0.0,
            Vec3::new(0.86, 0.16, 0.10),
            0.18,
        );
        push_box(
            Vec3::new(tx - 0.6, 6.5, tz - 4.4),
            Vec3::new(tx + 0.6, 7.35, tz + 4.4),
            4.0,
            0.0,
            Vec3::new(0.88, 0.15, 0.10),
            0.22,
        );

        // -------------------------------------------------------------------
        // 7. STREET-LEVEL KYOTO MICRO-PROPS: Bamboo Inuyarai fences, Bridge Piers & Overhead Lantern Strings
        // -------------------------------------------------------------------
        for px in [-3.4f32, 0.0f32, 3.4f32] {
            push_box(
                Vec3::new(px - 0.35, -0.35, -16.2),
                Vec3::new(px + 0.35, 0.55, -15.3),
                4.0,
                0.0,
                Vec3::new(0.36, 0.35, 0.34),
                0.0,
            );
        }
        // Traditional curved bamboo fences (犬矢来 Inuyarai) lining the base of Machiya fronts
        for side in [-1.0f32, 1.0f32] {
            let fx = side * 5.25;
            for fz in [-33.0f32, -27.5, -22.5, -9.0, -3.5, 2.0] {
                push_box(
                    Vec3::new(fx - 0.28, 0.0, fz),
                    Vec3::new(fx + 0.28, 0.85, fz + 3.2),
                    6.0,
                    0.0,
                    Vec3::new(0.46, 0.36, 0.22),
                    0.0,
                );
            }
        }
        // Festive overhead lantern strings spanning across Hanamikoji street
        for sz in [-24.0f32, -7.5f32, 3.5f32] {
            push_box(
                Vec3::new(-5.5, 5.85, sz - 0.04),
                Vec3::new(5.5, 5.93, sz + 0.04),
                2.0,
                0.0,
                Vec3::new(0.10, 0.10, 0.12),
                0.0,
            );
            for k in -2i32..=2i32 {
                let lx = k as f32 * 2.1;
                let sag = 0.32 * (1.0 - (lx / 5.5).powi(2));
                let ly = 5.45 - sag;
                let col = if k % 2 == 0 {
                    Vec3::new(1.0, 0.68, 0.30)
                } else {
                    Vec3::new(1.0, 0.42, 0.24)
                };
                push_box(
                    Vec3::new(lx - 0.20, ly - 0.28, sz - 0.20),
                    Vec3::new(lx + 0.20, ly + 0.28, sz + 0.20),
                    8.0,
                    0.0,
                    col,
                    2.6,
                );
            }
        }

        // -------------------------------------------------------------------
        // 8. SHIRAKAWA MOORED WOODEN RIVERBOAT (屋形船) & WHITE-PLASTER TEMPLE COURTYARD WALLS (白壁土塀)
        // -------------------------------------------------------------------
        push_box(
            Vec3::new(6.8, -0.05, -16.8),
            Vec3::new(12.2, 0.55, -14.8),
            6.0,
            0.0,
            Vec3::new(0.32, 0.22, 0.14),
            0.0,
        );
        push_box(
            Vec3::new(7.6, 0.55, -16.6),
            Vec3::new(11.4, 1.55, -15.0),
            3.0,
            0.0,
            Vec3::new(0.22, 0.20, 0.22),
            0.0,
        );
        push_box(
            Vec3::new(6.6, 0.65, -16.05),
            Vec3::new(7.1, 1.25, -15.55),
            8.0,
            0.0,
            Vec3::new(1.0, 0.68, 0.28),
            3.0,
        );
        for side in [-1.0f32, 1.0f32] {
            let wx0 = if side < 0.0 { -16.0 } else { 6.2 };
            let wx1 = if side < 0.0 { -6.2 } else { 16.0 };
            push_box(
                Vec3::new(wx0, 0.0, 10.2),
                Vec3::new(wx1, 2.35, 10.85),
                4.0,
                0.0,
                Vec3::new(0.82, 0.80, 0.75),
                0.05,
            );
            push_box(
                Vec3::new(wx0 - 0.2, 2.35, 9.95),
                Vec3::new(wx1 + 0.2, 2.75, 11.10),
                3.0,
                0.0,
                Vec3::new(0.20, 0.22, 0.26),
                0.0,
            );
        }

        Self {
            boxes,
            tris,
            label: "京都祇园白川·朱红桥·八坂五重塔".to_string(),
        }
    }
}

/// Displaced icosphere (subdivision 2, 320 faces) for one sakura crown. `sem` 7 = sakura.
fn crown_mesh(out: &mut Vec<GpuTri>, center: Vec3, r: f32, seed: u32) {
    let t = (1.0 + 5f32.sqrt()) * 0.5;
    let mut verts: Vec<Vec3> = [
        (-1.0, t, 0.0), (1.0, t, 0.0), (-1.0, -t, 0.0), (1.0, -t, 0.0),
        (0.0, -1.0, t), (0.0, 1.0, t), (0.0, -1.0, -t), (0.0, 1.0, -t),
        (t, 0.0, -1.0), (t, 0.0, 1.0), (-t, 0.0, -1.0), (-t, 0.0, 1.0),
    ]
    .iter()
    .map(|&(x, y, z)| Vec3::new(x, y, z).normalize())
    .collect();
    let mut faces: Vec<[usize; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    for _ in 0..2 {
        let mut mid = std::collections::HashMap::new();
        let mut next = Vec::with_capacity(faces.len() * 4);
        let mut midpoint = |a: usize, b: usize, verts: &mut Vec<Vec3>| -> usize {
            *mid.entry((a.min(b), a.max(b))).or_insert_with(|| {
                verts.push(((verts[a] + verts[b]) * 0.5).normalize());
                verts.len() - 1
            })
        };
        for [a, b, c] in faces {
            let ab = midpoint(a, b, &mut verts);
            let bc = midpoint(b, c, &mut verts);
            let ca = midpoint(c, a, &mut verts);
            next.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        faces = next;
    }

    // Smooth lobes from a few random "blossom clump" directions give an organic, bumpy silhouette
    let hash = |k: u32| -> f32 {
        let mut h = seed.wrapping_mul(0x9E37_79B9) ^ k.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B_3C6D);
        h ^= h >> 12;
        (h & 0xFFFF) as f32 / 65535.0
    };
    let lobes: Vec<(Vec3, f32)> = (0..7u32)
        .map(|i| {
            let d = Vec3::new(hash(i * 4) * 2.0 - 1.0, hash(i * 4 + 1) * 1.4 - 0.4, hash(i * 4 + 2) * 2.0 - 1.0);
            (d.normalize_or_zero(), 0.12 + 0.16 * hash(i * 4 + 3))
        })
        .collect();
    let world: Vec<Vec3> = verts
        .iter()
        .map(|&d| {
            let bump: f32 = lobes.iter().map(|&(ld, amp)| amp * d.dot(ld).max(0.0).powi(6)).sum();
            let squash = Vec3::new(1.0, 0.78, 1.0); // crowns are wider than tall
            let flat_bottom = if d.y < -0.35 { 0.82 } else { 1.0 };
            center + d * squash * r * (0.88 + bump) * flat_bottom
        })
        .collect();

    for [a, b, c] in faces {
        let (p0, p1, p2) = (world[a], world[b], world[c]);
        let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        out.push(GpuTri {
            v0: [p0.x, p0.y, p0.z, 7.0],
            v1: [p1.x, p1.y, p1.z, 0.0],
            v2: [p2.x, p2.y, p2.z, 0.0],
            normal: [n.x, n.y, n.z, 0.0],
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_scene_fits_gpu_buffers() {
        let scene = KyotoScene::load_or_default(None);
        assert!(!scene.boxes.is_empty() && scene.boxes.len() <= MAX_BOXES);
        assert!(scene.tris.len() <= MAX_TRIS);
        for b in &scene.boxes {
            for a in 0..3 {
                assert!(b.min_p[a] <= b.max_p[a], "inverted box {:?}", b);
            }
        }
    }

    #[test]
    fn loads_minimal_obj_quad() {
        let path = std::env::temp_dir().join(format!("kyoto_obj_test_{}.obj", std::process::id()));
        std::fs::write(&path, "v 0 0 0\nv 10 0 0\nv 10 8 0\nv 0 8 0\nf 1 2 3\nf 1 3 4\n").unwrap();
        let scene = KyotoScene::load_or_default(path.to_str());
        std::fs::remove_file(&path).ok();
        assert_eq!(scene.tris.len(), 2);
        assert!(scene.label.starts_with("PLATEAU OBJ"));
    }

    #[test]
    fn sakura_crown_mesh_is_closed_and_outward_facing() {
        let mut tris = Vec::new();
        let center = Vec3::new(3.0, 5.0, -2.0);
        crown_mesh(&mut tris, center, 2.5, 7);
        assert_eq!(tris.len(), 320);
        for t in &tris {
            assert_eq!(t.v0[3], 7.0);
            let c = (Vec3::from_slice(&t.v0[..3]) + Vec3::from_slice(&t.v1[..3]) + Vec3::from_slice(&t.v2[..3])) / 3.0;
            assert!(Vec3::from_slice(&t.normal[..3]).dot(c - center) > 0.0, "inward-facing face");
            assert!(c.distance(center) < 2.5 * 1.6);
        }
    }

    #[test]
    fn missing_obj_falls_back_to_builtin_district() {
        let scene = KyotoScene::load_or_default(Some("/nonexistent/kyoto.obj"));
        assert!(!scene.boxes.is_empty());
    }
}
