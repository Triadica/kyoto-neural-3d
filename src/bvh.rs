use crate::types::{GpuBox, GpuTri};

/// Flattened BVH node (32 bytes, matches `BvhNode` in kyoto_shader.metal).
/// Leaf: `count > 0`, prims are `prim_idx[left_first .. left_first + count]`.
/// Interior: `count == 0`, children are `left_first` and `left_first + 1`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuBvhNode {
    pub bmin: [f32; 3],
    pub left_first: u32,
    pub bmax: [f32; 3],
    pub count: u32,
}

pub struct Bvh {
    pub nodes: Vec<GpuBvhNode>,
    /// Primitive refs: `< box_count` is a box index, otherwise `box_count + tri index`.
    pub prim_idx: Vec<u32>,
}

const LEAF_SIZE: usize = 4;

struct Prim {
    bmin: [f32; 3],
    bmax: [f32; 3],
    centroid: [f32; 3],
}

impl Bvh {
    /// Object-median split on the widest centroid axis keeps the tree balanced
    /// (depth ~ log2(N / LEAF_SIZE)), so the shader's fixed 32-entry stack never overflows.
    pub fn build(boxes: &[GpuBox], tris: &[GpuTri]) -> Self {
        let mut prims: Vec<Prim> = Vec::with_capacity(boxes.len() + tris.len());
        for b in boxes {
            let bmin = [b.min_p[0], b.min_p[1], b.min_p[2]];
            let bmax = [b.max_p[0], b.max_p[1], b.max_p[2]];
            prims.push(Prim { bmin, bmax, centroid: mid(bmin, bmax) });
        }
        for t in tris {
            let mut bmin = [f32::INFINITY; 3];
            let mut bmax = [f32::NEG_INFINITY; 3];
            for v in [t.v0, t.v1, t.v2] {
                for a in 0..3 {
                    bmin[a] = bmin[a].min(v[a]);
                    bmax[a] = bmax[a].max(v[a]);
                }
            }
            prims.push(Prim { bmin, bmax, centroid: mid(bmin, bmax) });
        }

        let mut bvh = Bvh {
            nodes: Vec::with_capacity(prims.len() * 2 / LEAF_SIZE + 1),
            prim_idx: (0..prims.len() as u32).collect(),
        };
        if prims.is_empty() {
            // Inverted bounds: rays never enter this node.
            bvh.nodes.push(GpuBvhNode {
                bmin: [1.0; 3],
                left_first: 0,
                bmax: [-1.0; 3],
                count: 1,
            });
            return bvh;
        }
        bvh.nodes.push(empty_node());
        bvh.subdivide(0, 0, prims.len(), &prims);
        bvh
    }

    fn subdivide(&mut self, node: usize, first: usize, count: usize, prims: &[Prim]) {
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        let mut cmin = [f32::INFINITY; 3];
        let mut cmax = [f32::NEG_INFINITY; 3];
        for &pi in &self.prim_idx[first..first + count] {
            let p = &prims[pi as usize];
            for a in 0..3 {
                bmin[a] = bmin[a].min(p.bmin[a]);
                bmax[a] = bmax[a].max(p.bmax[a]);
                cmin[a] = cmin[a].min(p.centroid[a]);
                cmax[a] = cmax[a].max(p.centroid[a]);
            }
        }
        self.nodes[node].bmin = bmin;
        self.nodes[node].bmax = bmax;

        if count <= LEAF_SIZE {
            self.nodes[node].left_first = first as u32;
            self.nodes[node].count = count as u32;
            return;
        }

        let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0
        } else if ext[1] >= ext[2] {
            1
        } else {
            2
        };
        let half = count / 2;
        self.prim_idx[first..first + count].select_nth_unstable_by(half, |&a, &b| {
            prims[a as usize].centroid[axis].total_cmp(&prims[b as usize].centroid[axis])
        });

        let left = self.nodes.len();
        self.nodes.push(empty_node());
        self.nodes.push(empty_node());
        self.nodes[node].left_first = left as u32;
        self.nodes[node].count = 0;
        self.subdivide(left, first, half, prims);
        self.subdivide(left + 1, first + half, count - half, prims);
    }
}

fn mid(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5]
}

fn empty_node() -> GpuBvhNode {
    GpuBvhNode {
        bmin: [0.0; 3],
        left_first: 0,
        bmax: [0.0; 3],
        count: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_box(min: [f32; 3], max: [f32; 3]) -> GpuBox {
        GpuBox {
            min_p: [min[0], min[1], min[2], 0.0],
            max_p: [max[0], max[1], max[2], 0.0],
            color: [0.0; 4],
        }
    }

    /// Small deterministic LCG so tests need no extra crates.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
        }
        fn range(&mut self, a: f32, b: f32) -> f32 {
            a + (b - a) * self.next()
        }
    }

    fn random_boxes(n: usize, rng: &mut Rng) -> Vec<GpuBox> {
        (0..n)
            .map(|_| {
                let c = [rng.range(-50.0, 50.0), rng.range(0.0, 20.0), rng.range(-50.0, 50.0)];
                let h = [rng.range(0.2, 4.0), rng.range(0.2, 6.0), rng.range(0.2, 4.0)];
                make_box([c[0] - h[0], c[1] - h[1], c[2] - h[2]], [c[0] + h[0], c[1] + h[1], c[2] + h[2]])
            })
            .collect()
    }

    fn slab(ro: [f32; 3], inv: [f32; 3], bmin: [f32; 3], bmax: [f32; 3]) -> (f32, f32) {
        let mut tn = f32::NEG_INFINITY;
        let mut tf = f32::INFINITY;
        for a in 0..3 {
            let t0 = (bmin[a] - ro[a]) * inv[a];
            let t1 = (bmax[a] - ro[a]) * inv[a];
            tn = tn.max(t0.min(t1));
            tf = tf.min(t0.max(t1));
        }
        (tn, tf)
    }

    fn box_hit(ro: [f32; 3], inv: [f32; 3], b: &GpuBox) -> Option<f32> {
        let (tn, tf) = slab(ro, inv, [b.min_p[0], b.min_p[1], b.min_p[2]], [b.max_p[0], b.max_p[1], b.max_p[2]]);
        (tn <= tf && tf >= 0.0 && tn > 0.02).then_some(tn)
    }

    /// Mirrors the closest-hit traversal in kyoto_shader.metal.
    fn traverse(bvh: &Bvh, boxes: &[GpuBox], ro: [f32; 3], inv: [f32; 3]) -> f32 {
        let mut best = f32::INFINITY;
        let mut stack = vec![0u32];
        while let Some(ni) = stack.pop() {
            let n = bvh.nodes[ni as usize];
            let (tn, tf) = slab(ro, inv, n.bmin, n.bmax);
            if !(tf >= tn.max(0.0) && tn < best) {
                continue;
            }
            if n.count == 0 {
                stack.push(n.left_first + 1);
                stack.push(n.left_first);
                continue;
            }
            for k in 0..n.count {
                let p = bvh.prim_idx[(n.left_first + k) as usize] as usize;
                if let Some(t) = box_hit(ro, inv, &boxes[p]) {
                    best = best.min(t);
                }
            }
            assert!(stack.len() < 32, "shader stack (32) would overflow");
        }
        best
    }

    #[test]
    fn every_primitive_is_referenced_exactly_once() {
        let boxes = random_boxes(207, &mut Rng(7));
        let bvh = Bvh::build(&boxes, &[]);
        let mut seen = vec![0u32; boxes.len()];
        for n in &bvh.nodes {
            if n.count > 0 {
                for k in 0..n.count {
                    seen[bvh.prim_idx[(n.left_first + k) as usize] as usize] += 1;
                }
            } else {
                assert!((n.left_first as usize) + 1 < bvh.nodes.len());
            }
        }
        assert!(seen.iter().all(|&c| c == 1));
    }

    #[test]
    fn closest_hit_matches_brute_force() {
        let mut rng = Rng(42);
        let boxes = random_boxes(300, &mut rng);
        let bvh = Bvh::build(&boxes, &[]);
        for _ in 0..2000 {
            let ro = [rng.range(-60.0, 60.0), rng.range(1.0, 25.0), rng.range(-60.0, 60.0)];
            let mut rd = [rng.range(-1.0, 1.0), rng.range(-0.6, 0.6), rng.range(-1.0, 1.0)];
            let len = (rd[0] * rd[0] + rd[1] * rd[1] + rd[2] * rd[2]).sqrt().max(1e-3);
            rd.iter_mut().for_each(|v| *v /= len);
            let inv = rd.map(|v| 1.0 / if v.abs() < 1e-6 { 1e-6 } else { v });
            let brute = boxes
                .iter()
                .filter_map(|b| box_hit(ro, inv, b))
                .fold(f32::INFINITY, f32::min);
            assert_eq!(traverse(&bvh, &boxes, ro, inv), brute);
        }
    }

    #[test]
    fn large_triangle_scene_stays_shallow() {
        let mut rng = Rng(3);
        let tris: Vec<GpuTri> = (0..crate::types::MAX_TRIS)
            .map(|_| {
                let c = [rng.range(-100.0, 100.0), rng.range(0.0, 40.0), rng.range(-100.0, 100.0)];
                GpuTri {
                    v0: [c[0], c[1], c[2], 0.0],
                    v1: [c[0] + 1.0, c[1], c[2], 0.0],
                    v2: [c[0], c[1] + 1.0, c[2], 0.0],
                    normal: [0.0, 0.0, 1.0, 0.0],
                }
            })
            .collect();
        let bvh = Bvh::build(&[], &tris);
        fn depth(nodes: &[GpuBvhNode], i: usize) -> usize {
            let n = nodes[i];
            if n.count > 0 {
                1
            } else {
                1 + depth(nodes, n.left_first as usize).max(depth(nodes, n.left_first as usize + 1))
            }
        }
        // DFS stack peaks at roughly the tree depth; the shader's stack holds 32 entries
        assert!(depth(&bvh.nodes, 0) < 24);
    }

    #[test]
    fn empty_scene_root_is_never_hit() {
        let bvh = Bvh::build(&[], &[]);
        assert_eq!(bvh.nodes.len(), 1);
        let n = bvh.nodes[0];
        let (tn, tf) = slab([0.0, 1.0, -5.0], [1e6, 1e6, 1.0], n.bmin, n.bmax);
        assert!(!(tf >= tn.max(0.0)));
    }
}
