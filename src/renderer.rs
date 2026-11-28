use std::ffi::c_void;
use std::path::Path;
use std::ptr::NonNull;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_core_foundation::CGSize;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLDrawable, MTLLibrary, MTLOrigin, MTLPixelFormat,
    MTLResourceOptions, MTLSize, MTLStorageMode, MTLTexture, MTLTextureDescriptor,
    MTLTextureUsage,
};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use raw_window_metal::Layer;
use winit::window::Window;

use crate::bvh::{Bvh, GpuBvhNode};
use crate::types::{FrameUniforms, GpuBox, GpuTri, MAX_BOXES, MAX_TRIS, NEURAL_H, NEURAL_W};

pub struct KyotoMetalRenderer {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    layer: Retained<CAMetalLayer>,

    gbuffer_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    downsample_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    composite_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,

    box_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    tri_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    bvh_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    prim_idx_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    cond_out_buf: Retained<ProtocolObject<dyn MTLBuffer>>,     // GPU -> CPU 640x384 RGB+Depth
    neural_curr_buf: Retained<ProtocolObject<dyn MTLBuffer>>,  // CPU -> GPU latest AI RGBA
    neural_prev_buf: Retained<ProtocolObject<dyn MTLBuffer>>,  // Previous AI RGBA for smooth crossfade

    color_tex: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    depth_norm_tex: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    sem_tex: Option<Retained<ProtocolObject<dyn MTLTexture>>>,

    pub render_size: (u32, u32),
    max_render_h: f32,
    drawable_size: (u32, u32),
    pub box_count: u32,
    pub tri_count: u32,
}

impl KyotoMetalRenderer {
    pub fn new(window: &Window, boxes: &[GpuBox], tris: &[GpuTri], max_render_h: u32) -> Self {
        let device = MTLCreateSystemDefaultDevice().expect("No Apple Metal GPU device found");
        let queue = device
            .newCommandQueue()
            .expect("Failed to create Metal command queue");

        let mem_gb = device.recommendedMaxWorkingSetSize() as f64 / (1024.0 * 1024.0 * 1024.0);
        eprintln!(
            "[INIT] GPU={} | UnifiedMemBudget={:.1}GB",
            device.name(),
            mem_gb
        );

        let raw_layer = match window.window_handle().unwrap().as_raw() {
            RawWindowHandle::AppKit(handle) => unsafe { Layer::from_ns_view(handle.ns_view) },
            _ => panic!("Unsupported platform: macOS AppKit required"),
        };
        let layer_ptr: *mut CAMetalLayer = raw_layer.into_raw().as_ptr().cast();
        let layer: Retained<CAMetalLayer> = unsafe {
            Retained::from_raw(layer_ptr).expect("Failed to wrap CAMetalLayer")
        };
        layer.setDevice(Some(&device));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        layer.setFramebufferOnly(false);

        let phys = window.inner_size();
        let dw = phys.width.max(1);
        let dh = phys.height.max(1);
        layer.setDrawableSize(CGSize::new(dw as f64, dh as f64));

        let shader_path = if Path::new("shaders/kyoto_shader.metal").exists() {
            "shaders/kyoto_shader.metal"
        } else {
            "/Users/chenyong/ai-lectures/kyoto-neural-3d/shaders/kyoto_shader.metal"
        };
        let t0 = Instant::now();
        let shader_src = std::fs::read_to_string(shader_path)
            .expect("Failed to read shaders/kyoto_shader.metal");
        let opts = MTLCompileOptions::new();
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(&shader_src), Some(&opts))
            .expect("Metal shader compilation failed");

        let make_pipe = |name: &str| -> Retained<ProtocolObject<dyn MTLComputePipelineState>> {
            let fn_obj = library
                .newFunctionWithName(&NSString::from_str(name))
                .unwrap_or_else(|| panic!("Missing Metal kernel '{}'", name));
            device
                .newComputePipelineStateWithFunction_error(&fn_obj)
                .unwrap_or_else(|e| panic!("Pipeline '{}' creation failed: {:?}", name, e))
        };

        let gbuffer_pipe = make_pipe("renderKyotoGBuffer");
        let downsample_pipe = make_pipe("downsampleCondition");
        let composite_pipe = make_pipe("compositeDisplay");
        eprintln!("[INIT] ShaderCompile={:.2}s", t0.elapsed().as_secs_f64());

        let box_bytes = MAX_BOXES.max(1) * std::mem::size_of::<GpuBox>();
        let tri_bytes = MAX_TRIS.max(1) * std::mem::size_of::<GpuTri>();
        let neural_bytes = (NEURAL_W * NEURAL_H * 4) as usize;

        let box_buf = device
            .newBufferWithLength_options(box_bytes, MTLResourceOptions::StorageModeShared)
            .expect("Failed to allocate box buffer");
        let tri_buf = device
            .newBufferWithLength_options(tri_bytes, MTLResourceOptions::StorageModeShared)
            .expect("Failed to allocate tri buffer");
        let cond_out_buf = device
            .newBufferWithLength_options(neural_bytes, MTLResourceOptions::StorageModeShared)
            .expect("Failed to allocate conditioning output buffer");
        let neural_curr_buf = device
            .newBufferWithLength_options(neural_bytes, MTLResourceOptions::StorageModeShared)
            .expect("Failed to allocate curr neural buffer");
        let neural_prev_buf = device
            .newBufferWithLength_options(neural_bytes, MTLResourceOptions::StorageModeShared)
            .expect("Failed to allocate prev neural buffer");

        let box_count = boxes.len().min(MAX_BOXES);
        let tri_count = tris.len().min(MAX_TRIS);
        let t_bvh = Instant::now();
        let bvh = Bvh::build(&boxes[..box_count], &tris[..tri_count]);
        eprintln!(
            "[INIT] Scene boxes={} tris={} | BVH nodes={} built in {:.1}ms",
            box_count,
            tri_count,
            bvh.nodes.len(),
            t_bvh.elapsed().as_secs_f64() * 1000.0
        );
        let make_shared = |ptr: *const u8, len: usize, what: &str| {
            let buf = device
                .newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared)
                .unwrap_or_else(|| panic!("Failed to allocate {what} buffer"));
            unsafe { std::ptr::copy_nonoverlapping(ptr, buf.contents().as_ptr() as *mut u8, len) };
            buf
        };
        let bvh_buf = make_shared(
            bvh.nodes.as_ptr() as *const u8,
            bvh.nodes.len() * std::mem::size_of::<GpuBvhNode>(),
            "BVH node",
        );
        let prim_idx_buf = make_shared(
            bvh.prim_idx.as_ptr() as *const u8,
            bvh.prim_idx.len() * 4,
            "BVH prim index",
        );
        unsafe {
            if box_count > 0 {
                std::ptr::copy_nonoverlapping(
                    boxes.as_ptr(),
                    box_buf.contents().as_ptr() as *mut GpuBox,
                    box_count,
                );
            }
            if tri_count > 0 {
                std::ptr::copy_nonoverlapping(
                    tris.as_ptr(),
                    tri_buf.contents().as_ptr() as *mut GpuTri,
                    tri_count,
                );
            }
        }

        let mut r = Self {
            device,
            queue,
            layer,
            gbuffer_pipe,
            downsample_pipe,
            composite_pipe,
            box_buf,
            tri_buf,
            bvh_buf,
            prim_idx_buf,
            cond_out_buf,
            neural_curr_buf,
            neural_prev_buf,
            color_tex: None,
            depth_norm_tex: None,
            sem_tex: None,
            render_size: (0, 0),
            max_render_h: max_render_h.max(180) as f32,
            drawable_size: (dw, dh),
            box_count: box_count as u32,
            tri_count: tri_count as u32,
        };
        r.ensure_targets();
        r
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        self.drawable_size = (w, h);
        self.layer.setDrawableSize(CGSize::new(w as f64, h as f64));
        self.ensure_targets();
    }

    fn make_tex(&self, w: u32, h: u32) -> Retained<ProtocolObject<dyn MTLTexture>> {
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::RGBA16Float,
                w as usize,
                h as usize,
                false,
            )
        };
        desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        desc.setStorageMode(MTLStorageMode::Private);
        self.device
            .newTextureWithDescriptor(&desc)
            .expect("Failed to allocate RGBA16Float texture")
    }

    fn ensure_targets(&mut self) {
        let dw = self.drawable_size.0.max(1) as f32;
        let dh = self.drawable_size.1.max(1) as f32;
        // Internal G-Buffer height cap (--render-height, default 1080p); lower frees GPU time for the neural server.
        // One uniform scale keeps the G-buffer aspect equal to the drawable's even when the 320x180 floor applies.
        let scale = (self.max_render_h / dh).min(1.0).max(320.0 / dw).max(180.0 / dh);
        let rw = (((dw * scale).round() as u32).max(2) + 1) & !1;
        let rh = (((dh * scale).round() as u32).max(2) + 1) & !1;
        if self.render_size == (rw, rh) && self.color_tex.is_some() {
            return;
        }
        self.render_size = (rw, rh);
        self.color_tex = Some(self.make_tex(rw, rh));
        self.depth_norm_tex = Some(self.make_tex(rw, rh));
        self.sem_tex = Some(self.make_tex(rw, rh));
    }

    pub fn conditioning_bytes(&self) -> &[u8] {
        let len = (NEURAL_W * NEURAL_H * 4) as usize;
        unsafe { std::slice::from_raw_parts(self.cond_out_buf.contents().as_ptr() as *const u8, len) }
    }

    pub fn promote_and_write_neural(&mut self, incoming_rgba: &[u8]) {
        std::mem::swap(&mut self.neural_prev_buf, &mut self.neural_curr_buf);
        let len = (NEURAL_W * NEURAL_H * 4) as usize;
        if incoming_rgba.len() == len {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    incoming_rgba.as_ptr(),
                    self.neural_curr_buf.contents().as_ptr() as *mut u8,
                    len,
                );
            }
        }
    }

    pub fn neural_output_bytes(&self) -> &[u8] {
        let len = (NEURAL_W * NEURAL_H * 4) as usize;
        unsafe { std::slice::from_raw_parts(self.neural_curr_buf.contents().as_ptr() as *const u8, len) }
    }

    /// Renders one frame. When `capture` is set, also reads back the presented BGRA8 frame
    /// (blocking until the GPU finishes) and returns `(width, height, bgra_bytes)`.
    pub fn render_frame(
        &mut self,
        uniforms: &FrameUniforms,
        capture: bool,
    ) -> Option<(u32, u32, Vec<u8>)> {
        self.ensure_targets();
        let drawable = self.layer.nextDrawable()?;
        let (Some(color_tex), Some(depth_norm_tex), Some(sem_tex)) = (
            self.color_tex.as_ref(),
            self.depth_norm_tex.as_ref(),
            self.sem_tex.as_ref(),
        ) else {
            return None;
        };

        let rw = color_tex.width();
        let rh = color_tex.height();
        let out_tex = drawable.texture();
        let ow = out_tex.width();
        let oh = out_tex.height();
        let tg16 = MTLSize { width: 16, height: 16, depth: 1 };

        let cb = self.queue.commandBuffer()?;

        if let Some(enc) = cb.computeCommandEncoder() {
            let u_ptr = NonNull::new(uniforms as *const FrameUniforms as *mut c_void).unwrap();
            let u_len = std::mem::size_of::<FrameUniforms>();

            // Pass 1: Render Kyoto 3D G-Buffer (Color + Depth + Normal + World hitT)
            enc.setComputePipelineState(&self.gbuffer_pipe);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&self.box_buf), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&self.tri_buf), 0, 1);
                enc.setBytes_length_atIndex(u_ptr, u_len, 2);
                enc.setBuffer_offset_atIndex(Some(&self.bvh_buf), 0, 3);
                enc.setBuffer_offset_atIndex(Some(&self.prim_idx_buf), 0, 4);
                enc.setTexture_atIndex(Some(color_tex), 0);
                enc.setTexture_atIndex(Some(depth_norm_tex), 1);
                enc.setTexture_atIndex(Some(sem_tex), 2);
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize { width: rw, height: rh, depth: 1 },
                    tg16,
                );
            }

            // Pass 2: Closed-loop 3D-reprojected 640x384 sRGB+Depth conditioning buffer
            enc.setComputePipelineState(&self.downsample_pipe);
            unsafe {
                enc.setTexture_atIndex(Some(color_tex), 0);
                enc.setTexture_atIndex(Some(depth_norm_tex), 1);
                enc.setTexture_atIndex(Some(sem_tex), 2);
                enc.setBuffer_offset_atIndex(Some(&self.cond_out_buf), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&self.neural_curr_buf), 0, 1);
                enc.setBytes_length_atIndex(u_ptr, u_len, 2);
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize { width: NEURAL_W as usize, height: NEURAL_H as usize, depth: 1 },
                    tg16,
                );
            }

            // Pass 3: 60 FPS 3D-Reprojected AI Composite + Smooth Double-Buffered Crossfade
            enc.setComputePipelineState(&self.composite_pipe);
            unsafe {
                enc.setTexture_atIndex(Some(color_tex), 0);
                enc.setTexture_atIndex(Some(depth_norm_tex), 1);
                enc.setTexture_atIndex(Some(sem_tex), 2);
                enc.setTexture_atIndex(Some(&out_tex), 3);
                enc.setBuffer_offset_atIndex(Some(&self.neural_curr_buf), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&self.neural_prev_buf), 0, 1);
                enc.setBytes_length_atIndex(u_ptr, u_len, 2);
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize { width: ow, height: oh, depth: 1 },
                    tg16,
                );
            }

            enc.endEncoding();
        }

        let readback = if capture {
            let bpr = ow * 4;
            let buf = self
                .device
                .newBufferWithLength_options(bpr * oh, MTLResourceOptions::StorageModeShared);
            if let (Some(buf), Some(blit)) = (buf, cb.blitCommandEncoder()) {
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                        &out_tex,
                        0,
                        0,
                        MTLOrigin { x: 0, y: 0, z: 0 },
                        MTLSize { width: ow, height: oh, depth: 1 },
                        &buf,
                        0,
                        bpr,
                        bpr * oh,
                    );
                }
                blit.endEncoding();
                Some(buf)
            } else {
                None
            }
        } else {
            None
        };

        let mtl_drawable: &ProtocolObject<dyn MTLDrawable> = ProtocolObject::from_ref(&*drawable);
        cb.presentDrawable(mtl_drawable);
        cb.commit();

        readback.map(|buf| {
            cb.waitUntilCompleted();
            let gpu_ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1000.0;
            eprintln!("[CAPTURE] Metal frame GPU time {gpu_ms:.2} ms (render {rw}x{rh} -> {ow}x{oh})");
            let len = ow * oh * 4;
            let bytes =
                unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const u8, len) };
            (ow as u32, oh as u32, bytes.to_vec())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader is compiled from source at runtime, so catch Metal compile errors in CI.
    /// Skips (passes) on machines without a Metal device, e.g. some virtualized runners.
    #[test]
    fn shader_compiles_with_all_kernels() {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            eprintln!("No Metal device; skipping shader compile check");
            return;
        };
        let src = include_str!("../shaders/kyoto_shader.metal");
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(src), Some(&MTLCompileOptions::new()))
            .unwrap_or_else(|e| panic!("Metal shader compile failed: {e:?}"));
        for name in ["renderKyotoGBuffer", "downsampleCondition", "compositeDisplay"] {
            let f = library
                .newFunctionWithName(&NSString::from_str(name))
                .unwrap_or_else(|| panic!("missing kernel {name}"));
            device
                .newComputePipelineStateWithFunction_error(&f)
                .unwrap_or_else(|e| panic!("pipeline {name} failed: {e:?}"));
        }
    }
}
