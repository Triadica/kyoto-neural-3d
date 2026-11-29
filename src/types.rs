pub const NEURAL_W: u32 = 1024;
pub const NEURAL_H: u32 = 576;
pub const MAX_BOXES: usize = 768;
pub const MAX_TRIS: usize = 32_768;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CameraPose {
    pub pos: [f32; 4],
    pub forward: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
}

impl Default for CameraPose {
    fn default() -> Self {
        Self {
            pos: [0.0, 3.5, -34.0, 0.0],
            forward: [0.0, 0.0, 1.0, 0.0],
            right: [1.0, 0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FrameUniforms {
    pub width: u32,
    pub height: u32,
    pub box_count: u32,
    pub tri_count: u32,
    pub view_mode: u32,      // 0=Traditional 3D, 1=Depth, 2=Normal+Semantic, 3=Neural Render
    pub split_screen: u32,   // 0=off, 1=left 3D / right Neural
    pub neural_ready: u32,   // 1 if live frame received from Python neural server
    pub style_idx: u32,      // 0=Rainy Neon, 1=Snowy Machiya, 2=Sunset Sakura, 3=Ukiyo-e Ink
    pub time: f32,
    pub fov: f32,
    pub neural_w: u32,
    pub neural_h: u32,
    pub neural_blend: f32,   // 0..1 smooth crossfade from prev AI frame to curr AI frame
    pub has_prev_ai: u32,    // 1 if prev AI frame buffer is valid
    pub _pad0: u32,
    pub _pad1: u32,
    pub curr_cam: CameraPose,
    pub ai_curr_cam: CameraPose,
    pub ai_prev_cam: CameraPose,
}

/// Axis-aligned building / bridge / pagoda / tree / lantern block for fast Metal raycasting
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuBox {
    pub min_p: [f32; 4], // xyz = min corner, w = semantic_id
    pub max_p: [f32; 4], // xyz = max corner, w = roof_slope
    pub color: [f32; 4], // rgb = base albedo, w = emissive
}

/// Optional triangle mesh loaded from real Project PLATEAU Kyoto City .obj files
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuTri {
    pub v0: [f32; 4],     // xyz = pos, w = semantic_id
    pub v1: [f32; 4],     // xyz = pos, w = 0
    pub v2: [f32; 4],     // xyz = pos, w = 0
    pub normal: [f32; 4], // xyz = unit normal, w = 0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// These structs are bound directly as Metal buffers; sizes must match kyoto_shader.metal.
    #[test]
    fn gpu_struct_layouts_match_shader() {
        assert_eq!(std::mem::size_of::<CameraPose>(), 64);
        assert_eq!(std::mem::size_of::<FrameUniforms>(), 16 * 4 + 3 * 64);
        assert_eq!(std::mem::offset_of!(FrameUniforms, curr_cam), 64);
        assert_eq!(std::mem::size_of::<GpuBox>(), 48);
        assert_eq!(std::mem::size_of::<GpuTri>(), 64);
        assert_eq!(std::mem::size_of::<crate::bvh::GpuBvhNode>(), 32);
    }

    #[test]
    fn neural_resolution_is_latent_aligned() {
        assert_eq!(NEURAL_W % 64, 0);
        assert_eq!(NEURAL_H % 64, 0);
    }
}
