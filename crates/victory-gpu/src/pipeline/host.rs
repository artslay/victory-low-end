//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`victory_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::ffi::{CStr, CString};
use std::sync::Arc;

use victory_shader::emit::{MESH_EMU_SPACE, ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    pub(super) blend: D3D12_BLEND_DESC,
    pub(super) sample_mask: u32,
    pub(super) rasterizer: D3D12_RASTERIZER_DESC,
    pub(super) depth: D3D12_DEPTH_STENCIL_DESC,
    pub(super) depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    pub(super) inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    pub(super) names: Vec<CString>,
    pub(super) strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    pub(super) depth_format: DXGI_FORMAT,
    pub(super) samples: DXGI_SAMPLE_DESC,
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
#[cfg_attr(not(test), allow(dead_code))]
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

impl GraphicsState {
    /// Whether the draws are a pass over the screen: no vertex input, no
    /// depth or stencil, a target. Such passes fill tables once; their shaders
    /// are few. (After upstream 18e57db8.)
    pub(crate) fn screen_pass(&self) -> bool {
        self.inputs.is_empty()
            && (self.depth_format == DXGI_FORMAT_UNKNOWN
                || !self.depth.DepthEnable.as_bool() && !self.depth.StencilEnable.as_bool())
            && self.targets.NumRenderTargets > 0
            && self.topology == D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers).
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => {}
            }
        }
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// the library and of the key a title pipeline is started early by.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // An appended element starts at the next multiple of
                // min(4, its size) after the previous one, where D3D12 (and
                // vkd3d) place it; the host pipeline gets the title's
                // descriptions, so the offsets read here must match.
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                        .checked_next_multiple_of(bytes.clamp(1, 4))
                        .unwrap_or(u32::MAX)
                } else {
                    e.AlignedByteOffset
                };
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// Whether the title's root SRVs are bound as one-view tables of the
/// buffer's host copy, whose reads past its end return zeros, rather than
/// as root descriptors, which have no size: a mesh shader's vertex fetch
/// has no record limit, and a read past the copy reaches whatever the host
/// placed after it (memory it has freed: the device is removed, upstream
/// PR #493). `VICTORY_ROOT_SRV_DIRECT=1` goes back to root descriptors.
pub(crate) fn bounded_root_srvs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ROOT_SRV_DIRECT").is_none())
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables like the SRVs (or root descriptors with
    /// `VICTORY_ROOT_SRV_DIRECT=1`).
    pub(crate) root_uavs: Vec<(u8, u32)>,
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        self.shader
            .translated()
            .expect("host pipelines are made from translated shaders")
    }
}

/// Emulated mesh stage: a compute pass writing transformed primitives/vertices into a
/// shared scratch buffer paired with the pass-through vertex stage in [`HostPipeline::pso`].
pub(crate) struct EmulatedMeshPipeline {
    pub(crate) cs_stage: Stage,
    pub(crate) cs_pso: ID3D12PipelineState,
    pub(crate) cs_root: ID3D12RootSignature,
    pub(crate) cs_ctrl_param: u32,
    pub(crate) cs_out_uav_param: u32,
    pub(crate) cs_meta_uav_param: u32,
    pub(crate) vs_srv_param: u32,
    pub(crate) max_primitives: u32,
    pub(crate) group_stride_bytes: u32,
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// Present when `mesh` is lowered to compute + pass-through VS (`MeshShaderTier == 0`).
    pub(crate) mesh_emu: Option<EmulatedMeshPipeline>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`victory_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "no host pipeline: {reason} (logged once)");
    }
    None
}

/// Clears rasterizer modes the host GPU or render-target configuration forbids.
fn sanitize_rasterizer_for(
    mut r: D3D12_RASTERIZER_DESC,
    conservative_ok: bool,
    depth_or_stencil: bool,
    num_rtvs: u32,
) -> (D3D12_RASTERIZER_DESC, bool, bool) {
    let mut cleared_conservative = false;
    if !conservative_ok && r.ConservativeRaster != D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF {
        r.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;
        cleared_conservative = true;
    }
    let mut cleared_forced = false;
    if r.ForcedSampleCount != 0 && (depth_or_stencil || num_rtvs > 0) {
        r.ForcedSampleCount = 0;
        cleared_forced = true;
    }
    (r, cleared_conservative, cleared_forced)
}

fn sanitize_rasterizer(host: &crate::host::Host, g: &GraphicsState) -> D3D12_RASTERIZER_DESC {
    let (r, cleared_conservative, cleared_forced) = sanitize_rasterizer_for(
        g.rasterizer,
        host.conservative_raster(),
        g.depth.DepthEnable.as_bool() || g.depth.StencilEnable.as_bool(),
        g.targets.NumRenderTargets,
    );
    if cleared_conservative {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!("cleared ConservativeRaster on pipeline (host lacks support)");
        });
    }
    if cleared_forced {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!("cleared ForcedSampleCount on pipeline with RTVs or depth/stencil");
        });
    }
    r
}

/// Clears `BlendEnable` on render target slots whose format is not blendable on the host
/// (e.g., integer RTV formats like `R8_UINT`, which D3D12.X accepts with `MAX` blend ops
/// while PC D3D12 refuses `CreateGraphicsPipelineState` with `E_INVALIDARG`).
fn sanitize_blend_for(
    mut b: D3D12_BLEND_DESC,
    num_rtvs: u32,
    blendable: &[bool; 8],
) -> (D3D12_BLEND_DESC, bool) {
    let count = num_rtvs.min(8) as usize;
    let mut cleared = false;
    let independent = b.IndependentBlendEnable.as_bool();
    let any_disallowed = (0..count).any(|i| {
        let slot = if independent { i } else { 0 };
        b.RenderTarget[slot].BlendEnable.as_bool() && !blendable[i]
    });
    if any_disallowed {
        if !independent {
            let rt0 = b.RenderTarget[0];
            for slot in &mut b.RenderTarget[1..count] {
                *slot = rt0;
            }
            if count > 1 {
                b.IndependentBlendEnable = true.into();
            }
        }
        for i in 0..count {
            if !blendable[i] && b.RenderTarget[i].BlendEnable.as_bool() {
                b.RenderTarget[i].BlendEnable = false.into();
                cleared = true;
            }
        }
    }
    (b, cleared)
}

fn sanitize_blend(host: &crate::host::Host, g: &GraphicsState) -> D3D12_BLEND_DESC {
    let count = g.targets.NumRenderTargets.min(8) as usize;
    let mut blendable = [true; 8];
    for (i, slot) in blendable.iter_mut().enumerate().take(count) {
        let fmt = g.targets.RTFormats[i];
        if fmt == DXGI_FORMAT_UNKNOWN {
            continue;
        }
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: fmt,
            ..Default::default()
        };
        // SAFETY: plain D3D12 format support query into stack struct.
        let ok = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        }
        .is_ok();
        *slot = ok && (support.Support1.0 & D3D12_FORMAT_SUPPORT1_BLENDABLE.0 != 0);
    }
    let (b, cleared) = sanitize_blend_for(g.blend, g.targets.NumRenderTargets, &blendable);
    if cleared {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!("cleared BlendEnable on non-blendable render target format");
        });
        if render_state_diag_on() {
            static REPORTED: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            let independent = g.blend.IndependentBlendEnable.as_bool();
            for i in 0..count {
                let slot = if independent { i } else { 0 };
                let requested = &g.blend.RenderTarget[slot];
                if requested.BlendEnable.as_bool() && !blendable[i] {
                    let n = REPORTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if n < 32 {
                        tracing::warn!(
                            target_slot = i,
                            format = g.targets.RTFormats[i].0,
                            src_blend = requested.SrcBlend.0,
                            dst_blend = requested.DestBlend.0,
                            blend_op = requested.BlendOp.0,
                            src_blend_alpha = requested.SrcBlendAlpha.0,
                            dst_blend_alpha = requested.DestBlendAlpha.0,
                            blend_op_alpha = requested.BlendOpAlpha.0,
                            "render-state diagnostic: host sanitizer disabled blending for this target"
                        );
                    }
                }
            }
        }
    }
    b
}

fn resolve_depth_bounds(host: &crate::host::Host, g: &GraphicsState) -> bool {
    if g.depth_bounds {
        if host.depth_bounds() {
            true
        } else {
            static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                tracing::warn!(
                    "a pipeline enables the depth bounds test, which the host GPU does not support: its draws pass at every depth"
                );
            }
            false
        }
    } else {
        false
    }
}

fn format_state(
    g: &GraphicsState,
    depth_bounds: bool,
    blend: &D3D12_BLEND_DESC,
) -> String {
    let (d, r) = (&g.depth, &g.rasterizer);
    let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
        format!(
            "fail {} depth-fail {} pass {} func {}",
            f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
        )
    };
    let bounds = if depth_bounds { " bounds true" } else { "" };
    let independent = blend.IndependentBlendEnable.as_bool();
    let targets = (0..g.targets.NumRenderTargets.min(8) as usize)
        .map(|i| {
            let b = &blend.RenderTarget[if independent { i } else { 0 }];
            format!(
                "rt{i}:fmt={} blend={} src={} dst={} op={} src_a={} dst_a={} op_a={} mask={:#x}",
                g.targets.RTFormats[i].0,
                b.BlendEnable.as_bool(),
                b.SrcBlend.0,
                b.DestBlend.0,
                b.BlendOp.0,
                b.SrcBlendAlpha.0,
                b.DestBlendAlpha.0,
                b.BlendOpAlpha.0,
                b.RenderTargetWriteMask
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "dsv={} depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; independent-blend {}; targets [{targets}]",
        g.depth_format.0,
        d.DepthEnable.as_bool(),
        d.DepthWriteMask.0,
        d.DepthFunc.0,
        d.StencilEnable.as_bool(),
        d.StencilReadMask,
        d.StencilWriteMask,
        face(&d.FrontFace),
        face(&d.BackFace),
        r.CullMode.0,
        r.FrontCounterClockwise.as_bool(),
        independent
    )
}

fn render_state_diag_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_RENDER_STATE_DIAG").is_some_and(|v| v == "1")
    })
}

fn diagnose_graphics_state(
    shaders: &[Arc<Shader>],
    g: &GraphicsState,
    depth_bounds: bool,
    effective_blend: &D3D12_BLEND_DESC,
    emulated_mesh: bool,
) {
    if !render_state_diag_on() {
        return;
    }
    static REPORTED: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);
    let n = REPORTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 128 {
        tracing::info!(
            ?shaders,
            emulated_mesh,
            raw_state = %format_state(g, depth_bounds, &g.blend),
            host_state = %format_state(g, depth_bounds, effective_blend),
            "render-state diagnostic: graphics pipeline inputs"
        );
    }
}

fn add_stage_bindings(
    shader: &Arc<Shader>,
    visibility: D3D12_SHADER_VISIBILITY,
    aniso_point_mip_supported: bool,
    params: &mut Vec<D3D12_ROOT_PARAMETER1>,
    ranges: &mut Vec<Box<D3D12_DESCRIPTOR_RANGE1>>,
    samplers: &mut Vec<D3D12_STATIC_SAMPLER_DESC>,
) -> Option<Stage> {
    let t = &shader.translated()?.host;
    let mut stage = Stage {
        shader: shader.clone(),
        user_data: None,
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
    };
    let dwords = t.user_data_dwords();
    if dwords > 0 {
        stage.user_data = Some((params.len() as u32, dwords));
        params.push(D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: USER_DATA_SPACE,
                    Num32BitValues: dwords,
                },
            },
            ShaderVisibility: visibility,
        });
    }
    for (slots, kind, out) in [
        (&t.root_cbvs, D3D12_ROOT_PARAMETER_TYPE_CBV, &mut stage.root_cbvs),
        (&t.root_srvs, D3D12_ROOT_PARAMETER_TYPE_SRV, &mut stage.root_srvs),
        (&t.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV, &mut stage.root_uavs),
    ] {
        for &slot in slots {
            let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
            let ours = if uav {
                slot == victory_shader::emit::SLOT_FAULTS
                    || slot == victory_shader::emit::SLOT_WAVE_SCRATCH
            } else {
                slot == victory_shader::emit::SLOT_STRIDES
                    || slot == victory_shader::emit::SLOT_MEMORY
            };
            if (uav || kind == D3D12_ROOT_PARAMETER_TYPE_SRV) && !ours && bounded_root_srvs() {
                ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                    RangeType: if uav {
                        D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                    } else {
                        D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                    },
                    NumDescriptors: 1,
                    BaseShaderRegister: u32::from(slot),
                    RegisterSpace: ROOT_CBV_SPACE,
                    Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                        | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                    OffsetInDescriptorsFromTableStart: 0,
                }));
                let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                out.push((slot, params.len() as u32));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                            NumDescriptorRanges: 1,
                            pDescriptorRanges: range,
                        },
                    },
                    ShaderVisibility: visibility,
                });
                continue;
            }
            out.push((slot, params.len() as u32));
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: kind,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: u32::from(slot),
                        RegisterSpace: ROOT_CBV_SPACE,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
                ShaderVisibility: visibility,
            });
        }
    }
    for (n, s) in t.static_samplers.iter().enumerate() {
        samplers.push(D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER(s.filter_for_host(aniso_point_mip_supported) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
            MipLODBias: s.mip_lod_bias,
            MaxAnisotropy: s.max_anisotropy,
            ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
            BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
            MinLOD: s.min_lod,
            MaxLOD: s.max_lod,
            ShaderRegister: n as u32,
            RegisterSpace: SAMPLER_SPACE,
            ShaderVisibility: visibility,
        });
    }
    Some(stage)
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<HostPipeline> {
        // For the report when the host device is removed: what this thread
        // has in the library from here on.
        super::library::label(format!("{shaders:?}"));
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL)));
            stages
        };
        {
            let _shaders = crate::timeline::span("pipeline: get translated shaders");
            for (s, _) in &stages {
                s.translated()?;
            }
        }
        let emu = mesh
            .and_then(|ms| ms.translated())
            .and_then(|t| t.host.mesh_emulation.clone());
        let host = host()?;
        if mesh.is_some() && !host.mesh_shaders() && emu.is_none() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }

        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
        // SAFETY: the feature query writes the structure of the given size.
        // Older runtimes may not recognize OPTIONS19; that means no support.
        let aniso_point_mip_supported = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS19,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        }
        .is_ok()
            && options.AnisoFilterWithPointMipSupported.as_bool();
        // Static samplers in the cache's order (`VICTORY_SAMPLER_ORDER`, cool_fox f867ce7).
        for (s, _) in &stages {
            if let Some(t) = s.translated() {
                super::samplers::know(&host.device, &t.host.static_samplers, aniso_point_mip_supported);
            }
        }

        if let (Some(ms), Some(emu)) = (mesh, emu) {
            let Some(g) = g else {
                return refuse("graphics state not kept (plain description)", shaders);
            };
            let depth_bounds = resolve_depth_bounds(host, g);
            let rasterizer = sanitize_rasterizer(host, g);
            let blend = sanitize_blend(host, g);
            diagnose_graphics_state(shaders, g, depth_bounds, &blend, true);
            let lib_state = format!(
                "{} db={depth_bounds} cr={} fs={} blend={:?}",
                g.describe(),
                rasterizer.ConservativeRaster.0,
                rasterizer.ForcedSampleCount,
                blend
            );
            let mut cs_params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
            let mut cs_ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
            let mut cs_samplers = Vec::new();
            let cs_stage = add_stage_bindings(
                ms,
                D3D12_SHADER_VISIBILITY_ALL,
                aniso_point_mip_supported,
                &mut cs_params,
                &mut cs_ranges,
                &mut cs_samplers,
            )?;
            let cs_ctrl_param = cs_params.len() as u32;
            cs_params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: MESH_EMU_SPACE,
                        Num32BitValues: 4,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
            let cs_out_uav_param = cs_params.len() as u32;
            cs_params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: 0,
                        RegisterSpace: MESH_EMU_SPACE,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
            let cs_meta_uav_param = cs_params.len() as u32;
            cs_params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: 1,
                        RegisterSpace: MESH_EMU_SPACE,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
            let (cs_root, cs_root_blob) =
                match root_signature(&host.device, &cs_params, &cs_samplers, true) {
                    Ok(root) => root,
                    Err(e) => {
                        tracing::warn!(error = %e, ?shaders, "host emulated-mesh compute root refused");
                        return None;
                    }
                };
            let cs_code = D3D12_SHADER_BYTECODE {
                pShaderBytecode: ms.translated()?.host.dxil.as_ptr().cast(),
                BytecodeLength: ms.translated()?.host.dxil.len(),
            };
            let cs_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&cs_root) },
                CS: cs_code,
                ..Default::default()
            };
            let cs_name = super::library::name(
                "emulated-mesh-cs",
                &cs_root_blob,
                &[&code_bytes(&cs_code)],
                "",
            );
            let cs_pso = {
                let _profile = crate::timeline::span("pipeline: SM6.6 fallback compute PSO");
                match super::library::pipeline(
                    &cs_name,
                    // SAFETY: description points at live data.
                    |library, name| unsafe { library.LoadComputePipeline(name, &cs_desc) },
                    // SAFETY: as above.
                    || unsafe { host.device.CreateComputePipelineState(&cs_desc) },
                ) {
                    Ok(pso) => pso,
                    Err(e) => {
                        tracing::warn!(error = %e, ?shaders, "host emulated-mesh compute pipeline refused");
                        host.log_messages();
                        return None;
                    }
                }
            };

            let vs_srv_param = 0u32;
            let mut gfx_params = vec![D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: 0,
                        RegisterSpace: MESH_EMU_SPACE,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_VERTEX,
            }];
            let mut gfx_ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
            let mut gfx_samplers = Vec::new();
            let mut gfx_stages = Vec::new();
            let mut custom_vs_dxil: Option<Vec<u8>> = None;
            let ps_code = if let Some(ps) = find("pixel") {
                gfx_stages.push(add_stage_bindings(
                    ps,
                    D3D12_SHADER_VISIBILITY_PIXEL,
                    aniso_point_mip_supported,
                    &mut gfx_params,
                    &mut gfx_ranges,
                    &mut gfx_samplers,
                )?);
                let t = &ps.translated()?.host;
                if victory_shader::emit::pascal_bary_on()
                    && !victory_shader::emit::barycentrics_supported()
                {
                    let _profile = crate::timeline::span(
                        "pipeline: SM6.6 fallback pass-through VS synthesis",
                    );
                    match victory_shader::emit::mesh_emu_vs_for_ps(ms.container(), &emu, &t.dxil) {
                        Ok(Some(vs)) => custom_vs_dxil = Some(vs),
                        Ok(None) => {}
                        Err(e) => {
                            tracing::warn!(error = %e, ?shaders, "pascal barycentrics passthrough VS build failed");
                        }
                    }
                }
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: t.dxil.as_ptr().cast(),
                    BytecodeLength: t.dxil.len(),
                }
            } else {
                D3D12_SHADER_BYTECODE::default()
            };
            let (root, root_blob) =
                match root_signature(&host.device, &gfx_params, &gfx_samplers, false) {
                    Ok(root) => root,
                    Err(e) => {
                        tracing::warn!(error = %e, ?shaders, "host emulated-mesh graphics root refused");
                        return None;
                    }
                };
            let vs_bytes: &[u8] = custom_vs_dxil.as_deref().unwrap_or(&emu.vs_dxil);
            let vs_code = D3D12_SHADER_BYTECODE {
                pShaderBytecode: vs_bytes.as_ptr().cast(),
                BytecodeLength: vs_bytes.len(),
            };
            let gfx_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                // SAFETY: borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                VS: vs_code,
                PS: ps_code,
                BlendState: blend,
                SampleMask: g.sample_mask,
                RasterizerState: rasterizer,
                DepthStencilState: g.depth,
                InputLayout: D3D12_INPUT_LAYOUT_DESC::default(),
                IBStripCutValue: g.strip_cut,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: g.targets.NumRenderTargets,
                RTVFormats: g.targets.RTFormats,
                DSVFormat: g.depth_format,
                SampleDesc: g.samples,
                ..Default::default()
            };
            let gfx_name = super::library::name(
                "emulated-mesh-gfx",
                &root_blob,
                &[&code_bytes(&vs_code), &code_bytes(&ps_code)],
                &lib_state,
            );
            let made_gfx = {
                let _profile = crate::timeline::span("pipeline: SM6.6 fallback graphics PSO");
                if depth_bounds {
                    graphics_depth_bounds_pipeline(&host.device, &root, &gfx_desc, g.depth1(), &gfx_name)
                } else {
                    super::library::pipeline(
                        &gfx_name,
                        // SAFETY: description points at live data.
                        |library, name| unsafe { library.LoadGraphicsPipeline(name, &gfx_desc) },
                        // SAFETY: as above.
                        || unsafe { host.device.CreateGraphicsPipelineState(&gfx_desc) },
                    )
                }
            };
            let pso = match made_gfx {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, state = %g.describe(), "host emulated-mesh graphics pipeline refused");
                    diagnose_refused_emu_mesh_gfx(
                        &host.device,
                        &root,
                        &gfx_desc,
                        &emu.vs_dxil,
                        find("pixel"),
                        &gfx_params,
                        &gfx_samplers,
                        depth_bounds,
                        g,
                        shaders,
                    );
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host emulated mesh pipeline");
            if victory_shader::emit::host_settings()[0] == 32 {
                static EMU_MS_OK: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(0);
                let ok = EMU_MS_OK.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if matches!(ok, 1 | 5 | 10 | 25 | 50 | 100) || ok % 100 == 0 {
                    let (emulated_ms, lowered, still_wave64, fast, full) =
                        victory_shader::emit::wave32_mesh_stats();
                    tracing::info!(
                        emulated_ms,
                        lowered,
                        still_wave64,
                        fast,
                        full,
                        pipelines_ok = ok,
                        "wave32 mesh lowering summary"
                    );
                }
            }
            // The strides seen, the largest so far logged: how many groups of
            // a draw fit in a slot (`VICTORY_MESH_SLOT_MB`).
            static LARGEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let stride = emu.group_stride_bytes;
            if LARGEST.fetch_max(stride, std::sync::atomic::Ordering::Relaxed) < stride {
                tracing::info!(
                    stride,
                    fit_8mb = (8u64 << 20) / u64::from(stride.max(1)),
                    fit_32mb = (32u64 << 20) / u64::from(stride.max(1)),
                    "emulated mesh group stride, the largest so far"
                );
            }
            crate::host::name(&cs_pso, || format!("{shaders:?} (emu ms cs)"));
            crate::host::name(&pso, || format!("{shaders:?} (emu ms gfx)"));
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                root,
                stages: gfx_stages,
                mesh_emu: Some(EmulatedMeshPipeline {
                    cs_stage,
                    cs_pso,
                    cs_root,
                    cs_ctrl_param,
                    cs_out_uav_param,
                    cs_meta_uav_param,
                    vs_srv_param,
                    max_primitives: emu.max_primitives,
                    group_stride_bytes: emu.group_stride_bytes,
                }),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                name: format!("{shaders:?}"),
                state: format_state(g, depth_bounds, &blend),
            });
        }

        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        // The ranges table parameters point at, alive until the root
        // signature is made.
        let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut samplers = Vec::new();
        let mut bound = Vec::new();
        for &(shader, visibility) in &stages {
            bound.push(add_stage_bindings(
                shader,
                visibility,
                aniso_point_mip_supported,
                &mut params,
                &mut ranges,
                &mut samplers,
            )?);
        }
        let (root, root_blob) = match root_signature(&host.device, &params, &samplers, compute.is_some()) {
            Ok(root) => root,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature refused");
                return None;
            }
        };
        let code = |i: usize| {
            stages.get(i).and_then(|(s, _)| s.translated()).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |t| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: t.host.dxil.as_ptr().cast(),
                    BytecodeLength: t.host.dxil.len(),
                },
            )
        };
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::library::name("compute", &root_blob, &[&code_bytes(&code(0))], "");
            let made = super::library::pipeline(
                &name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadComputePipeline(name, &desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateComputePipelineState(&desc) },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host pipeline");
            if victory_shader::emit::host_settings()[0] == 32 {
                use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
                static CS_OK: AtomicU64 = AtomicU64::new(0);
                let cs_ok = CS_OK.fetch_add(1, Relaxed) + 1;
                if matches!(cs_ok, 1 | 5 | 10 | 25 | 50 | 100) || cs_ok % 100 == 0 {
                    let (lowered_wave32, still_wave64) =
                        victory_shader::emit::wave32_compute_stats();
                    let f = victory_shader::emit::wave32_compute_form_stats();
                    tracing::info!(
                        compute_pipelines_ok = cs_ok,
                        lowered_wave32,
                        still_wave64,
                        plain = f.plain,
                        local_idiom = f.local_idiom,
                        pair_meet = f.pair_meet,
                        single_wave = f.single_wave,
                        local_approx = f.local_approx,
                        local_approx_any = f.local_approx_any,
                        lds_lockstep = f.lds_lockstep,
                        wide_last = f.wide_last,
                        exact64 = f.exact64,
                        "wave32 compute lowering summary"
                    );
                }
            }
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                pso,
                root,
                stages: bound,
                mesh_emu: None,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = resolve_depth_bounds(host, g);
        let rasterizer = sanitize_rasterizer(host, g);
        let blend = sanitize_blend(host, g);
        diagnose_graphics_state(shaders, g, depth_bounds, &blend, false);
        let state = format!(
            "{} db={depth_bounds} cr={} fs={} blend={:?}",
            g.describe(),
            rasterizer.ConservativeRaster.0,
            rasterizer.ForcedSampleCount,
            blend
        );
        if mesh.is_some() {
            // "triangles": the stream names its topology since it did not
            // load from the library without one (see `mesh_pipeline`); a
            // new name keeps such entries, stored before, from being
            // looked up again.
            let name = super::library::name(
                "mesh triangles",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            );
            let pso = match mesh_pipeline(
                &host.device,
                &root,
                code(0),
                code(1),
                g,
                blend,
                rasterizer,
                depth_bounds,
                &name,
            ) {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host mesh pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                root,
                stages: bound,
                mesh_emu: None,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: format_state(g, depth_bounds, &blend),
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES {
            let ps = stages.get(1).and_then(|(s, _)| s.translated());
            let vs = &stages[0].0.translated()?.host.dxil;
            match victory_shader::emit::rect_list_gs(vs, ps.map(|t| &t.host.dxil[..])) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "no rectangle geometry stage"),
            }
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: blend,
            SampleMask: g.sample_mask,
            RasterizerState: rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // A pipeline with the geometry stage has a name of its own in the
        // library; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::library::name(
                "graphics rectangles",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1)), &gs[..]],
                &state,
            ),
            None => super::library::name(
                "graphics",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            ),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::library::pipeline(
                name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadGraphicsPipeline(name, desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateGraphicsPipelineState(desc) },
            )
        };
        let mut made = make(&desc, &name(rect_gs.as_ref()));
        if made.is_err() && rect_gs.is_some() {
            // The host refused the geometry stage: once more without it.
            tracing::warn!(?shaders, "host pipeline refused with the rectangle geometry stage");
            host.log_messages();
            desc.GS = D3D12_SHADER_BYTECODE::default();
            rect_gs = None;
            made = make(&desc, &name(None));
        }
        let pso = match made {
            Ok(pso) => pso,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, state = %g.describe(), "host pipeline refused");
                host.log_messages();
                return None;
            }
        };
        tracing::info!(?shaders, "host pipeline");
        crate::host::name(&pso, || format!("{shaders:?}"));
        tracing::debug!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host graphics state"
        );
        Some(HostPipeline {
            compute: false,
            mesh: false,
            pso,
            root,
            stages: bound,
            mesh_emu: None,
            name: format!("{shaders:?}"),
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some(),
            state: format_state(g, depth_bounds, &blend),
        })
    }
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device = device.cast::<ID3D12Device2>()?;
    super::library::pipeline(
        name,
        // SAFETY: the stream holds whole subobjects pointing at live data.
        |library, name| unsafe { library.LoadPipeline(name, &desc) },
        // SAFETY: as above.
        || unsafe { device.CreatePipelineState(&desc) },
    )
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name)
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name)
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader: without it the pipeline library refuses to load a stored
/// pipeline with the very stream it was made from (`E_INVALIDARG`; debug
/// layer message 972, "does not match the one used to create the PSO"), so
/// every mesh pipeline was compiled again, and its store then refused (970,
/// "already exists"). The translation makes triangle mesh shaders only
/// (`mesh_prologue` refuses others), and the debug layer wants the two to
/// agree (1323).
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    blend: D3D12_BLEND_DESC,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, blend),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, rasterizer),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name)
    };
    if depth_bounds {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, blend),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name)
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

/// The bytes of shader code (none for an absent stage).
fn code_bytes(code: &D3D12_SHADER_BYTECODE) -> Vec<u8> {
    if code.pShaderBytecode.is_null() {
        return Vec::new();
    }
    // SAFETY: a translation's own bytes, alive while its shader is.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }.to_vec()
}

fn summarize_sig(part: &[u8]) -> String {
    let u32_at = |o: usize| -> Option<u32> {
        let b: [u8; 4] = part.get(o..o + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(b))
    };
    let (Some(count), Some(base)) = (u32_at(0), u32_at(4)) else {
        return "bad-sig".into();
    };
    let mut items = Vec::new();
    for i in 0..count as usize {
        let at = base as usize + 32 * i;
        let (Some(name_at), Some(idx), Some(sv), Some(comp), Some(row)) = (
            u32_at(at + 4),
            u32_at(at + 8),
            u32_at(at + 12),
            u32_at(at + 16),
            u32_at(at + 20),
        ) else {
            break;
        };
        let (Some(&mask), Some(&rw)) = (part.get(at + 24), part.get(at + 25)) else {
            break;
        };
        let name = part
            .get(name_at as usize..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .and_then(|s| std::str::from_utf8(s).ok())
            .unwrap_or("?");
        let row_s = if row == u32::MAX { "-1".into() } else { row.to_string() };
        items.push(format!("{name}#{idx}:r{row_s}:m{mask:#x}:rw{rw:#x}:sv{sv}:c{comp}"));
    }
    items.join(",")
}

fn summarize_psv(mut data: &[u8], outputs: bool) -> String {
    fn take<'a>(d: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
        let (h, t) = d.split_at_checked(n)?;
        *d = t;
        Some(h)
    }
    fn take_u32(d: &mut &[u8]) -> Option<usize> {
        Some(u32::from_le_bytes(take(d, 4)?.try_into().ok()?) as usize)
    }
    let Some(info_size) = take_u32(&mut data) else { return "bad-psv".into() };
    let Some(info) = take(&mut data, info_size) else { return "bad-info".into() };
    if info.len() < 36 {
        return format!("psv-v0(len={})", info.len());
    }
    let stage = info[24];
    let in_cnt = usize::from(info[28]);
    let out_cnt = usize::from(info[29]);
    let Some(res_cnt) = take_u32(&mut data) else { return "bad-res".into() };
    if res_cnt != 0 {
        let Some(res_stride) = take_u32(&mut data) else { return "bad-rs".into() };
        if take(&mut data, res_cnt * res_stride).is_none() { return "bad-rb".into(); }
    }
    let Some(str_len) = take_u32(&mut data) else { return "bad-str".into() };
    if take(&mut data, str_len).is_none() { return "bad-sb".into(); }
    let Some(idx_cnt) = take_u32(&mut data) else { return "bad-idx".into() };
    if take(&mut data, idx_cnt * 4).is_none() { return "bad-ib".into(); }
    let total = in_cnt + out_cnt + usize::from(info[30]);
    if total == 0 {
        return format!("st={stage} empty");
    }
    let Some(stride) = take_u32(&mut data) else { return "bad-es".into() };
    if stride < 16 { return format!("st={stage} stride={stride}"); }
    let Some(elems) = take(&mut data, (in_cnt + out_cnt) * stride) else { return "bad-eb".into() };
    let slice = elems.chunks_exact(stride);
    let picked: Vec<String> = if outputs {
        slice.skip(in_cnt).take(out_cnt)
            .map(|r| {
                let p = r[10];
                format!("r{}..+{},c{},n{},a{},k{},t{},i{}", r[9], r[8], (p >> 4) & 3, p & 15, (p >> 6) & 1, r[11], r[12], r[13])
            })
            .collect()
    } else {
        slice.take(in_cnt)
            .map(|r| {
                let p = r[10];
                format!("r{}..+{},c{},n{},a{},k{},t{},i{}", r[9], r[8], (p >> 4) & 3, p & 15, (p >> 6) & 1, r[11], r[12], r[13])
            })
            .collect()
    };
    format!("st={stage} [{}]", picked.join("; "))
}

#[allow(clippy::too_many_arguments)]
fn diagnose_refused_emu_mesh_gfx(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    gfx_desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    vs_dxil: &[u8],
    ps: Option<&Arc<Shader>>,
    gfx_params: &[D3D12_ROOT_PARAMETER1],
    gfx_samplers: &[D3D12_STATIC_SAMPLER_DESC],
    depth_bounds: bool,
    g: &GraphicsState,
    shaders: &[Arc<Shader>],
) {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ENABLED.get_or_init(|| {
        std::env::var_os("VICTORY_EMU_MESH_DIAG").is_some_and(|v| v != "0")
    });
    if !on {
        return;
    }
    static LOGGED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 8 {
        return;
    }
    let fmt_res = |r: windows::core::Result<ID3D12PipelineState>| -> String {
        match r {
            Ok(_) => "Ok".into(),
            Err(e) => format!("Err({e})"),
        }
    };
    // Probe 1: VS only (no PS, 0 render targets) with gfx root.
    let mut p1 = gfx_desc.clone();
    p1.PS = D3D12_SHADER_BYTECODE::default();
    p1.NumRenderTargets = 0;
    p1.RTVFormats = Default::default();
    // SAFETY: valid device/desc for temporary probe PSO.
    let vs_only = fmt_res(unsafe { device.CreateGraphicsPipelineState(&p1) });

    // Probe 2: stub_vs + PS using PS-only root parameters.
    let mut ps_dxil_ref: Option<Vec<u8>> = None;
    let stub_vs_with_ps = if let Some(ps_shader) = ps
        && let Some(t) = ps_shader.translated()
    {
        ps_dxil_ref = Some(t.host.dxil.clone());
        match victory_shader::emit::host::stub_vs(&t.host) {
            Ok(stub) => match root_signature(device, &gfx_params[1..], gfx_samplers, false) {
                Ok((ps_root, _)) => {
                    let mut p2 = gfx_desc.clone();
                    // SAFETY: borrowed pointer lives for the call.
                    p2.pRootSignature = unsafe { std::mem::transmute_copy(&ps_root) };
                    p2.VS = D3D12_SHADER_BYTECODE {
                        pShaderBytecode: stub.dxil.as_ptr().cast(),
                        BytecodeLength: stub.dxil.len(),
                    };
                    // SAFETY: valid device/desc for temporary probe PSO.
                    fmt_res(unsafe { device.CreateGraphicsPipelineState(&p2) })
                }
                Err(e) => format!("stub-root-err({e})"),
            },
            Err(e) => format!("stub-vs-err({e})"),
        }
    } else {
        "no-ps".into()
    };

    // Probe 3: plain CreateGraphicsPipelineState when depth_bounds was used via stream.
    let plain_no_db = if depth_bounds {
        // SAFETY: valid device/desc for temporary probe PSO.
        fmt_res(unsafe { device.CreateGraphicsPipelineState(gfx_desc) })
    } else {
        let _ = root;
        "n/a".into()
    };

    let parse_info = |bytes: &[u8], out: bool| -> (String, String, String) {
        let Ok(c) = victory_shader::Container::parse(bytes) else {
            return ("bad".into(), "bad".into(), "bad".into());
        };
        let sfi0 = c
            .part(victory_shader::FourCC::SFI0)
            .and_then(|p| p.data.try_into().ok())
            .map(|b: [u8; 8]| format!("{:#x}", u64::from_le_bytes(b)))
            .unwrap_or_else(|| "none".into());
        let sig_cc = if out { victory_shader::FourCC::OSG1 } else { victory_shader::FourCC::ISG1 };
        let sig = c.part(sig_cc).map(|p| summarize_sig(p.data)).unwrap_or_else(|| "none".into());
        let psv = c.part(victory_shader::FourCC::PSV0).map(|p| summarize_psv(p.data, out)).unwrap_or_else(|| "none".into());
        (sfi0, sig, psv)
    };
    let (vs_sfi0, vs_osg1, vs_psv0) = parse_info(vs_dxil, true);
    let (ps_sfi0, ps_isg1, ps_psv0) = ps_dxil_ref
        .as_deref()
        .map_or_else(|| ("none".into(), "none".into(), "none".into()), |b| parse_info(b, false));
    let nrt = (gfx_desc.NumRenderTargets as usize).min(8);
    let rtvs: Vec<u32> = gfx_desc.RTVFormats[..nrt].iter().map(|f| f.0 as u32).collect();
    tracing::warn!(
        ?shaders,
        %vs_only,
        %stub_vs_with_ps,
        %plain_no_db,
        depth_bounds,
        num_rt = gfx_desc.NumRenderTargets,
        ?rtvs,
        dsv = gfx_desc.DSVFormat.0,
        params = gfx_params.len(),
        samplers = gfx_samplers.len(),
        cull = g.rasterizer.CullMode.0,
        %vs_sfi0,
        %ps_sfi0,
        %vs_osg1,
        %ps_isg1,
        %vs_psv0,
        %ps_psv0,
        "EMU_MESH_DIAG"
    );
}

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<(ID3D12RootSignature, Vec<u8>)> {
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("root signature: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        Ok((device.CreateRootSignature(0, bytes)?, bytes.to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::Ordering;

    use super::*;

    /// A triangle mesh shader of our own and a pixel shader for it.
    const MS: &str = "struct V { float4 p : SV_Position; };
        [outputtopology(\"triangle\")] [numthreads(1, 1, 1)]
        void main(out vertices V v[3], out indices uint3 t[1]) {
            SetMeshOutputCounts(3, 1);
            v[0].p = float4(0, 0, 0, 1);
            v[1].p = float4(1, 0, 0, 1);
            v[2].p = float4(0, 1, 0, 1);
            t[0] = uint3(0, 1, 2);
        }";
    const PS: &str = "float4 main() : SV_Target { return 1; }";

    /// The PC `dxc.exe` (`VICTORY_PC_DXC`, else the newest Windows SDK's).
    fn dxc() -> Option<PathBuf> {
        let dxc = match std::env::var_os("VICTORY_PC_DXC") {
            Some(p) => PathBuf::from(p),
            None => victory_shader::emit::validator::Validator::default_path()?
                .with_file_name("dxc.exe"),
        };
        dxc.exists().then_some(dxc)
    }

    fn compile(dxc: &Path, dir: &Path, src: &str, profile: &str) -> Vec<u8> {
        let (hlsl, out) = (
            dir.join(format!("{profile}.hlsl")),
            dir.join(format!("{profile}.dxil")),
        );
        std::fs::write(&hlsl, src).unwrap();
        let status = std::process::Command::new(dxc)
            .args(["-nologo", "-T", profile, "-E", "main", "-Fo"])
            .arg(&out)
            .arg(&hlsl)
            .status()
            .unwrap();
        assert!(status.success(), "dxc failed for {profile}");
        std::fs::read(out).unwrap()
    }

    fn code(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
        D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        }
    }

    /// A mesh pipeline made once is loaded from the library the next time,
    /// not compiled again (a stream without a topology never loads).
    #[test]
    fn a_mesh_pipeline_loads_from_the_library() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        if !host.mesh_shaders() {
            eprintln!("no host mesh shader support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let ms = compile(&dxc, dir.path(), MS, "ms_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(&host.device, &[], &[], false).unwrap();
        let mut g = GraphicsState::default();
        // This pipeline has only a color target, with no depth buffer.
        g.depth.DepthEnable = false.into();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let name = super::super::library::name("mesh test", &root_blob, &[&ms, &ps], &g.describe());
        mesh_pipeline(&host.device, &root, code(&ms), code(&ps), &g, g.blend, g.rasterizer, false, &name).expect("made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        mesh_pipeline(&host.device, &root, code(&ms), code(&ps), &g, g.blend, g.rasterizer, false, &name).expect("made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the mesh pipeline was compiled again instead of loaded from the library"
        );
    }

    fn targets(formats: &[DXGI_FORMAT]) -> D3D12_RT_FORMAT_ARRAY {
        let mut t = D3D12_RT_FORMAT_ARRAY {
            NumRenderTargets: formats.len() as u32,
            ..Default::default()
        };
        t.RTFormats[..formats.len()].copy_from_slice(formats);
        t
    }

    fn blending(independent: bool) -> D3D12_BLEND_DESC {
        let mut b = GraphicsState::default().blend;
        b.IndependentBlendEnable = independent.into();
        for t in &mut b.RenderTarget {
            t.BlendEnable = true.into();
            t.SrcBlend = D3D12_BLEND_SRC_ALPHA;
            t.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        }
        b
    }

    #[test]
    fn integer_targets_do_not_blend() {
        let t = targets(&[
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R8_UINT,
        ]);
        for independent in [false, true] {
            let host = host_blend(&blending(independent), &t);
            assert!(host.IndependentBlendEnable.as_bool());
            assert!(host.RenderTarget[0].BlendEnable.as_bool());
            assert!(host.RenderTarget[1].BlendEnable.as_bool());
            assert!(!host.RenderTarget[2].BlendEnable.as_bool());
            // The rest of the target's state is the title's.
            assert_eq!(host.RenderTarget[2].SrcBlend, D3D12_BLEND_SRC_ALPHA);
            assert_eq!(host.RenderTarget[0].DestBlend, D3D12_BLEND_INV_SRC_ALPHA);
        }
    }

    #[test]
    fn blend_states_without_integer_blending_are_kept() {
        // No integer target.
        let b = blending(false);
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R11G11B10_FLOAT]);
        assert_eq!(host_blend(&b, &t), b);
        // An integer target that does not blend.
        let mut b = blending(true);
        b.RenderTarget[1].BlendEnable = false.into();
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT]);
        assert_eq!(host_blend(&b, &t), b);
        // Integer formats past the targets in use.
        let mut t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM]);
        t.RTFormats[1] = DXGI_FORMAT_R8_UINT;
        assert_eq!(host_blend(&blending(false), &t), blending(false));
    }

    const VS: &str = "float4 main(uint i : SV_VertexID) : SV_Position {
        float2 p = float2((i << 1) & 2, i & 2);
        return float4(p * 2.0 - 1.0, 0.5, 1.0);
    }";

    /// A graphics pipeline with `DepthBoundsTestEnable` loads back from the
    /// pipeline library and culls or passes fragments according to
    /// `OMSetDepthBounds` (including across a command-list cut).
    #[test]
    fn depth_bounds_pipeline_loads_and_filters_draws() {
        let Some(host) = host() else {
            return;
        };
        if !host.depth_bounds() {
            eprintln!("no host depth bounds support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let vs = compile(&dxc, dir.path(), VS, "vs_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(&host.device, &[], &[], false).unwrap();

        let mut g = GraphicsState::default();
        // Subobject 21 (`DEPTH_STENCIL1`) with `DepthBoundsTestEnable = true`,
        // depth test itself off so only depth bounds gates the draw.
        #[repr(C, align(8))]
        struct Sub21(u32, D3D12_DEPTH_STENCIL_DESC1);
        let sub = Sub21(
            21,
            D3D12_DEPTH_STENCIL_DESC1 {
                DepthEnable: false.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                DepthBoundsTestEnable: true.into(),
                ..Default::default()
            },
        );
        // SAFETY: `sub` is a complete subobject 21.
        unsafe { g.read(21, (&raw const sub).cast()) };
        assert!(g.depth_bounds);
        assert!(g.describe().contains("depth-bounds"));
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;

        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: borrowed pointer, never released by the descriptor.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(&vs),
            PS: code(&ps),
            BlendState: g.blend,
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            IBStripCutValue: g.strip_cut,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        let name = super::super::library::name(
            "graphics depth-bounds test",
            &root_blob,
            &[&vs, &ps],
            &g.describe(),
        );
        let pso = graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
            .expect("depth-bounds PSO made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
            .expect("depth-bounds PSO made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the depth-bounds pipeline was compiled again instead of loaded from the library"
        );

        // Execute two draws against a depth buffer cleared to 0.5:
        // 1) bounds [0.6, 1.0] -> rejected (target stays 0)
        // 2) bounds [0.4, 0.6] replayed onto a fresh HostList -> passes (target becomes 255)
        let make_tex = |format, flags, state, clear: D3D12_CLEAR_VALUE| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: flags,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid heap and resource descriptions.
            unsafe {
                host.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, state, Some(&clear), &mut out)
                    .unwrap();
            }
            out.unwrap()
        };
        let color = make_tex(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
            },
        );
        let depth = make_tex(
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_D32_FLOAT,
                Anonymous: D3D12_CLEAR_VALUE_0 {
                    DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                        Depth: 0.5,
                        Stencil: 0,
                    },
                },
            },
        );
        let readback = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid readback buffer description.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &rd,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut out,
                    )
                    .unwrap();
            }
            out.unwrap()
        };

        let run_draw = |min: f32, max: f32| -> u8 {
            let mut state = crate::draw::State::default();
            let first_list = host.new_list().unwrap();
            state.set_depth_bounds(&first_list, min, max);
            first_list.close();
            // Replay onto a second host list, exercising `State::replay`.
            let list = host.new_list().unwrap();
            state.replay(&list);
            let rtv = host.rtv(Some(&color), None);
            let dsv = host.dsv(&depth, None);
            let vp = D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            let rect = windows::Win32::Foundation::RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            };
            // SAFETY: open command list, live resources and views.
            unsafe {
                list.list.ClearRenderTargetView(rtv, &[0.0; 4], None);
                list.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.5, 0, None);
                list.list.OMSetRenderTargets(1, Some(&rtv), false, Some(&dsv));
                list.list.RSSetViewports(&[vp]);
                list.list.RSSetScissorRects(&[rect]);
                list.list.SetGraphicsRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list
                    .IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.list.DrawInstanced(3, 1, 0, 0);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: 4,
                                Height: 4,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&color),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
            }
            list.close();
            host.execute(&[&list]);
            let mut ptr = std::ptr::null_mut();
            // SAFETY: `execute` waited for the GPU; readback holds 1024 bytes.
            unsafe {
                readback.Map(0, None, Some(&mut ptr)).unwrap();
                let pixel = *ptr.cast::<u8>();
                readback.Unmap(0, None);
                pixel
            }
        };

        assert_eq!(run_draw(0.6, 1.0), 0, "depth 0.5 outside [0.6, 1.0] must be rejected");
        assert_eq!(run_draw(0.4, 0.6), 255, "depth 0.5 inside [0.4, 0.6] must pass");
    }

    fn element(format: DXGI_FORMAT, offset: u32) -> D3D12_INPUT_ELEMENT_DESC {
        D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(c"TEXCOORD".as_ptr().cast()),
            SemanticIndex: 0,
            Format: format,
            InputSlot: 0,
            AlignedByteOffset: offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }
    }

    fn offsets(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Vec<u32> {
        let state = GraphicsState {
            inputs: inputs.to_vec(),
            ..GraphicsState::default()
        };
        state.elements().iter().map(|e| e.offset).collect()
    }

    /// An appended element after one of 1 or 2 bytes started right after
    /// it; D3D12 aligns it to min(4, its size), so the rectangle expansion
    /// read its vertices from the wrong bytes.
    #[test]
    fn appended_elements_are_aligned() {
        const APPEND: u32 = D3D12_APPEND_ALIGNED_ELEMENT;
        // RG8 (2 bytes) then RG32 float: 4, not 2.
        let a = [
            element(DXGI_FORMAT_R8G8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&a), [0, 4]);
        // R8 then R16 float: 2, not 1; then R8 packs right after it.
        let b = [
            element(DXGI_FORMAT_R8_UNORM, 0),
            element(DXGI_FORMAT_R16_FLOAT, APPEND),
            element(DXGI_FORMAT_R8_UNORM, APPEND),
        ];
        assert_eq!(offsets(&b), [0, 2, 4]);
        // Already aligned layouts are unchanged.
        let c = [
            element(DXGI_FORMAT_R8G8B8A8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
            element(DXGI_FORMAT_R32G32B32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&c), [0, 4, 12]);
    }

    /// An explicit offset near 4 GiB overflowed the next appended offset
    /// (a panic in debug builds).
    #[test]
    fn a_huge_explicit_offset_does_not_overflow() {
        let inputs = [
            element(DXGI_FORMAT_R32G32B32A32_FLOAT, u32::MAX - 8),
            element(DXGI_FORMAT_R32_FLOAT, D3D12_APPEND_ALIGNED_ELEMENT),
        ];
        let _ = offsets(&inputs);
    }

    #[test]
    fn sanitizes_conservative_raster_and_forced_sample_count() {
        let desc = D3D12_RASTERIZER_DESC {
            ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON,
            ForcedSampleCount: 4,
            ..Default::default()
        };
        let (clean, c, f) = sanitize_rasterizer_for(desc, false, true, 1);
        assert!(c && f);
        assert_eq!(clean.ConservativeRaster, D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF);
        assert_eq!(clean.ForcedSampleCount, 0);
        let (keep, c2, f2) = sanitize_rasterizer_for(desc, true, false, 0);
        assert!(!c2 && !f2);
        assert_eq!(keep.ConservativeRaster, D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON);
        assert_eq!(keep.ForcedSampleCount, 4);
    }

    #[test]
    fn sanitizes_blend_enable_on_non_blendable_rtv() {
        let mut blend = D3D12_BLEND_DESC::default();
        blend.IndependentBlendEnable = true.into();
        blend.RenderTarget[0].BlendEnable = true.into();
        blend.RenderTarget[1].BlendEnable = true.into();
        blend.RenderTarget[2].BlendEnable = true.into();
        let blendable = [true, true, false, true, true, true, true, true];
        let (clean, cleared) = sanitize_blend_for(blend, 3, &blendable);
        assert!(cleared);
        assert!(clean.RenderTarget[0].BlendEnable.as_bool());
        assert!(clean.RenderTarget[1].BlendEnable.as_bool());
        assert!(!clean.RenderTarget[2].BlendEnable.as_bool());

        let mut shared = D3D12_BLEND_DESC::default();
        shared.RenderTarget[0].BlendEnable = true.into();
        let (clean2, cleared2) = sanitize_blend_for(shared, 3, &blendable);
        assert!(cleared2);
        assert!(clean2.IndependentBlendEnable.as_bool());
        assert!(clean2.RenderTarget[0].BlendEnable.as_bool());
        assert!(clean2.RenderTarget[1].BlendEnable.as_bool());
        assert!(!clean2.RenderTarget[2].BlendEnable.as_bool());
    }
}
