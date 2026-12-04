//! Dual-GPU Intel iGPU Frame Generation (`VICTORY_IGPU_FG=2|3`).
//!
//! Renders 100% of the game on the primary GPU (e.g. AMD RX 580), asynchronously
//! reads back only the finished SDR swap-chain surface (typically 720p = 3.5 MiB)
//! through a 3-slot ring without blocking the primary GPU, and runs coarse-to-fine
//! optical-flow motion estimation + HUD-masked bidirectional frame interpolation
//! and swap-chain presentation on a secondary GPU (preferring Intel UHD iGPU).
//!
//! When `VICTORY_IGPU_FG` is unset/`0`, or if no secondary GPU supports the format,
//! initialization returns `Err` and the presenter falls back seamlessly to direct
//! primary-GPU presentation.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{HANDLE, HWND, LUID, RECT};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};
use windows::core::{Interface, PCSTR, s};

use crate::host::{Host, transition};

const BUFFERS: u32 = 2;
const READBACK_SLOTS: usize = 3;
#[cfg(test)]
const FLOW_DIV: u32 = 4;
const PYR_LEVELS: usize = 6; // 1/2, 1/4, 1/8, 1/16, 1/32, 1/64
const HFLOW_LEVELS: usize = 5; // 1/64, 1/32, 1/16, 1/8, 1/4 (raw)
const MAX_FLOW_UV_X: f32 = 0.25; // +-320 px at 1280 wide (covers +-200 px target)
const MAX_FLOW_UV_Y: f32 = 0.25; // +-180 px at 720 tall (covers +-120 px target)

static ACTIVE_MULTIPLIER: AtomicU32 = AtomicU32::new(0);
static DISPLAY_FPS_X10: AtomicU32 = AtomicU32::new(0);

/// Requested multiplier from `VICTORY_IGPU_FG` (`0` = disabled, `2` or `3` = active).
pub(crate) fn requested_multiplier() -> u32 {
    parse_multiplier(std::env::var("VICTORY_IGPU_FG").ok().as_deref())
}

pub(crate) fn parse_multiplier(raw: Option<&str>) -> u32 {
    match raw.map(str::trim).and_then(|s| s.parse::<u32>().ok()) {
        Some(n) if n >= 2 => n.min(3),
        _ => 0,
    }
}

/// Flow pipeline selector from `VICTORY_IGPU_FG_FLOW` (`1`/unset = new hierarchical flow, `0` = original).
pub(crate) fn use_hierarchical_flow() -> bool {
    parse_flow_mode(std::env::var("VICTORY_IGPU_FG_FLOW").ok().as_deref())
}

pub(crate) fn parse_flow_mode(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some("0") => false,
        _ => true,
    }
}

/// Estimated UHD 630 (Gen9.5, 24 EU, ~1.5 G bilinear texels/s sustained in LLC)
/// cost from exact sample counts at `width x height`: `(flow_ms_per_real_frame, warp_ms_per_present)`.
fn estimate_uhd630_budget_ms(width: u32, height: u32, hierarchical: bool) -> (f32, f32) {
    let w = f64::from(width.max(1));
    let h = f64::from(height.max(1));
    if !hierarchical {
        let flow_px = (w / 4.0) * (h / 4.0);
        let flow_taps = flow_px * 440.0;
        let warp_taps = w * h * 9.0;
        // Original reads full-res RGBA8 (more LLC misses: ~0.9 G taps/s).
        return ((flow_taps / 0.9e9 * 1000.0) as f32, (warp_taps / 1.5e9 * 1000.0) as f32);
    }
    let mut pyr_px = 0.0;
    let (mut lw, mut lh) = (width, height);
    let mut dims = [(0.0f64, 0.0f64); PYR_LEVELS];
    for slot in &mut dims {
        lw = lw.div_ceil(2).max(1);
        lh = lh.div_ceil(2).max(1);
        *slot = (f64::from(lw), f64::from(lh));
        pyr_px += slot.0 * slot.1;
    }
    // Pyramid (4 taps/px, curr only)
    // + L5 1/64: 71 cands * sad13 (26 taps)
    // + L4 1/32: 9 coarse + (7 seeds + 44 zero-scan + 12 sep) * sad9 (18 taps)
    // + L3 1/16: 9 coarse + (6 seeds + 12 sep) * sad9 (18 taps)
    // + L2 1/8:  5 coarse + (5 seeds + 12 sep) * sad5 (10 taps)
    // + L1 1/4:  5 coarse + (5 seeds + 4 sep-4 + 4 sep-2 + 4 sep-1) * sad5 (10 taps)
    // + Smooth 1/4: 9 taps/px.
    let flow_taps = pyr_px * 4.0
        + dims[5].0 * dims[5].1 * (71.0 * 26.0)
        + dims[4].0 * dims[4].1 * (9.0 + 63.0 * 18.0)
        + dims[3].0 * dims[3].1 * (9.0 + 18.0 * 18.0)
        + dims[2].0 * dims[2].1 * (5.0 + 17.0 * 10.0)
        + dims[1].0 * dims[1].1 * (5.0 + 17.0 * 10.0)
        + dims[1].0 * dims[1].1 * 9.0;
    // Warp: 1 center + 4 neighbor flow + 2 endpoint flow + 2 warped RGB (+ ~0.2 fallback) = ~9.2 taps/px.
    let warp_taps = w * h * 9.2;
    // Calibrated against live Intel UHD 630 (Gen9.5, 24 EU): ~2.7 G cached pyramid taps/s, ~4.2 G full-res warp taps/s.
    let flow_ms = (flow_taps / 2.7e9 * 1000.0) as f32;
    let warp_ms = (warp_taps / 4.2e9 * 1000.0) as f32;
    (flow_ms, warp_ms)
}

/// The multiplier asked for while the title runs (0: the started one; 1: no
/// made frames, the real ones alone; up to the started one), by the line
/// `@fg=<1|2|3>` of the file `VICTORY_SKIP_FILE` names. The title is started
/// with the bridge (`VICTORY_IGPU_FG=2|3`) or there is nothing to switch.
static LIVE_MULTIPLIER: AtomicU32 = AtomicU32::new(0);

/// The line `@fg=<1|2|3>` of `text`.
pub(crate) fn read_live(text: &str) {
    let given = text.lines().find_map(|l| l.trim().strip_prefix("@fg=")?.trim().parse::<u32>().ok());
    LIVE_MULTIPLIER.store(given.filter(|n| (1..=3).contains(n)).unwrap_or(0), Ordering::Relaxed);
}

/// Active dual-GPU frame generation multiplier (`0` when inactive, `2` or `3` when running).
pub(crate) fn active_multiplier() -> u32 {
    ACTIVE_MULTIPLIER.load(Ordering::Relaxed)
}

/// Real displayed output FPS from the secondary GPU swap chain (if active and measured).
pub(crate) fn display_fps() -> Option<f64> {
    let v = DISPLAY_FPS_X10.load(Ordering::Relaxed);
    (v > 0).then(|| f64::from(v) / 10.0)
}

fn format_supported(format: DXGI_FORMAT) -> bool {
    matches!(
        format,
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_R10G10B10A2_UNORM
    )
}

const FLOW_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0, visibility=SHADER_VISIBILITY_PIXEL), DescriptorTable(SRV(t0, numDescriptors=2), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer Params : register(b0) {
    float inv_w;
    float inv_h;
    float pad0;
    float pad1;
};
Texture2D<float4> prev_tex : register(t0);
Texture2D<float4> curr_tex : register(t1);
SamplerState lin : register(s0);
struct V { float4 at : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.at = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
float luma(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }
float patch_sad(float2 uv, float2 d) {
    float2 o = float2(2.0 * inv_w, 2.0 * inv_h);
    float2 p = saturate(uv - 0.5 * d);
    float2 c = saturate(uv + 0.5 * d);
    float s = 0.0;
    s += abs(luma(prev_tex.SampleLevel(lin, p, 0).rgb) - luma(curr_tex.SampleLevel(lin, c, 0).rgb));
    s += abs(luma(prev_tex.SampleLevel(lin, p + float2(o.x, 0), 0).rgb) - luma(curr_tex.SampleLevel(lin, c + float2(o.x, 0), 0).rgb));
    s += abs(luma(prev_tex.SampleLevel(lin, p - float2(o.x, 0), 0).rgb) - luma(curr_tex.SampleLevel(lin, c - float2(o.x, 0), 0).rgb));
    s += abs(luma(prev_tex.SampleLevel(lin, p + float2(0, o.y), 0).rgb) - luma(curr_tex.SampleLevel(lin, c + float2(0, o.y), 0).rgb));
    s += abs(luma(prev_tex.SampleLevel(lin, p - float2(0, o.y), 0).rgb) - luma(curr_tex.SampleLevel(lin, c - float2(0, o.y), 0).rgb));
    return s * 0.2;
}
[RootSignature(RS)]
float2 flow_ps(V v) : SV_Target {
    float2 px = float2(inv_w, inv_h);
    float2 best = float2(0, 0);
    float best_cost = patch_sad(v.uv, float2(0, 0));
    [loop] for (int gy = -2; gy <= 2; gy++) {
        [loop] for (int gx = -2; gx <= 2; gx++) {
            float2 cand = float2(gx * 4.0, gy * 4.0) * px;
            float cost = patch_sad(v.uv, cand) + 0.008 * length(float2(gx, gy));
            if (cost < best_cost) {
                best_cost = cost;
                best = cand;
            }
        }
    }
    float2 center = best;
    [loop] for (int my = -1; my <= 1; my++) {
        [loop] for (int mx = -1; mx <= 1; mx++) {
            float2 cand = center + float2(mx * 2.0, my * 2.0) * px;
            float cost = patch_sad(v.uv, cand) + 0.0025 * length(cand / px);
            if (cost < best_cost) {
                best_cost = cost;
                best = cand;
            }
        }
    }
    center = best;
    [loop] for (int fy = -1; fy <= 1; fy++) {
        [loop] for (int fx = -1; fx <= 1; fx++) {
            float2 cand = center + float2((float)fx, (float)fy) * px;
            float cost = patch_sad(v.uv, cand) + 0.0015 * length(cand / px);
            if (cost < best_cost) {
                best_cost = cost;
                best = cand;
            }
        }
    }
    return best;
}
"#;

const WARP_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0, visibility=SHADER_VISIBILITY_PIXEL), DescriptorTable(SRV(t0, numDescriptors=3), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer Params : register(b0) {
    float t;
    float hud_x1;
    float hud_y1;
    float inv_fw;
};
Texture2D<float4> prev_tex : register(t0);
Texture2D<float4> curr_tex : register(t1);
Texture2D<float2> flow_tex : register(t2);
SamplerState lin : register(s0);
struct V { float4 at : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.at = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
[RootSignature(RS)]
float4 warp_ps(V v) : SV_Target {
    if (t >= 0.999) {
        return float4(curr_tex.SampleLevel(lin, v.uv, 0).rgb, 1.0);
    }
    if (v.uv.x < hud_x1 && v.uv.y < hud_y1) {
        return float4(curr_tex.SampleLevel(lin, v.uv, 0).rgb, 1.0);
    }
    float2 mv_c = flow_tex.SampleLevel(lin, v.uv, 0).xy;
    float2 mv_r = flow_tex.SampleLevel(lin, v.uv + float2(inv_fw, 0), 0).xy;
    float2 mv_l = flow_tex.SampleLevel(lin, v.uv - float2(inv_fw, 0), 0).xy;
    float2 mv_d = flow_tex.SampleLevel(lin, v.uv + float2(0, inv_fw), 0).xy;
    float2 mv_u = flow_tex.SampleLevel(lin, v.uv - float2(0, inv_fw), 0).xy;
    float2 mv = mv_c * 0.5 + (mv_r + mv_l + mv_d + mv_u) * 0.125;
    float spread = length(mv_r - mv_l) + length(mv_d - mv_u);
    float coh = 1.0 - saturate((spread - 0.0025) / 0.005);
    mv *= coh;
    float mv_len = length(mv);
    if (mv_len > 0.012) {
        mv *= (0.012 / mv_len);
    }
    float3 c0 = prev_tex.SampleLevel(lin, saturate(v.uv - mv * t), 0).rgb;
    float3 c1 = curr_tex.SampleLevel(lin, saturate(v.uv + mv * (1.0 - t)), 0).rgb;
    float3 warped = lerp(c0, c1, t);
    float diff = dot(abs(c0 - c1), float3(0.3333, 0.3334, 0.3333));
    float fallback_w = max(1.0 - coh, saturate((diff - 0.035) / 0.045));
    if (fallback_w > 0.001) {
        float3 p0 = prev_tex.SampleLevel(lin, v.uv, 0).rgb;
        float3 c_now = curr_tex.SampleLevel(lin, v.uv, 0).rgb;
        warped = lerp(warped, lerp(p0, c_now, t), fallback_w);
    }
    return float4(warped, 1.0);
}
"#;

const DOWN_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0, visibility=SHADER_VISIBILITY_PIXEL), DescriptorTable(SRV(t0, numDescriptors=1), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer Params : register(b0) {
    float inv_w;
    float inv_h;
    float pad0;
    float pad1;
};
Texture2D<float4> src_tex : register(t0);
SamplerState lin : register(s0);
struct V { float4 at : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.at = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
float2 rgb_to_yc(float3 c) {
    float y = dot(c, float3(0.299, 0.587, 0.114));
    float ch = saturate(0.5 + 0.5 * (c.r - c.b));
    return float2(y, ch);
}
[RootSignature(RS)]
float2 down_rgb_ps(V v) : SV_Target {
    float2 h = float2(0.5 * inv_w, 0.5 * inv_h);
    float3 c0 = src_tex.SampleLevel(lin, v.uv + float2(-h.x, -h.y), 0).rgb;
    float3 c1 = src_tex.SampleLevel(lin, v.uv + float2( h.x, -h.y), 0).rgb;
    float3 c2 = src_tex.SampleLevel(lin, v.uv + float2(-h.x,  h.y), 0).rgb;
    float3 c3 = src_tex.SampleLevel(lin, v.uv + float2( h.x,  h.y), 0).rgb;
    return rgb_to_yc((c0 + c1 + c2 + c3) * 0.25);
}
[RootSignature(RS)]
float2 down_pyr_ps(V v) : SV_Target {
    float2 h = float2(0.5 * inv_w, 0.5 * inv_h);
    float2 c0 = src_tex.SampleLevel(lin, v.uv + float2(-h.x, -h.y), 0).xy;
    float2 c1 = src_tex.SampleLevel(lin, v.uv + float2( h.x, -h.y), 0).xy;
    float2 c2 = src_tex.SampleLevel(lin, v.uv + float2(-h.x,  h.y), 0).xy;
    float2 c3 = src_tex.SampleLevel(lin, v.uv + float2( h.x,  h.y), 0).xy;
    return (c0 + c1 + c2 + c3) * 0.25;
}
"#;

const HFLOW_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0, visibility=SHADER_VISIBILITY_PIXEL), DescriptorTable(SRV(t0, numDescriptors=5), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP), StaticSampler(s1, filter=FILTER_MIN_MAG_MIP_POINT, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer Params : register(b0) {
    float inv_w;
    float inv_h;
    float coarse_inv_w;
    float coarse_inv_h;
    float fine_inv_w;
    float fine_inv_h;
    float mode;
    float pad0;
};
Texture2D<float2> prev_lvl : register(t0);
Texture2D<float2> curr_lvl : register(t1);
Texture2D<float2> coarse_flow : register(t2);
Texture2D<float2> prev_fine : register(t3);
Texture2D<float2> curr_fine : register(t4);
SamplerState lin : register(s0);
SamplerState pt : register(s1);
struct V { float4 at : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.at = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
float yc_diff(float2 a, float2 b) {
    float2 d = abs(a - b);
    return d.x + 0.35 * d.y;
}
bool oob(float2 uv) {
    return uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0;
}
float oob_pen(float2 p, float2 c) {
    bool op = oob(p);
    bool oc = oob(c);
    if (op && oc) return 0.15;
    if (op || oc) return 0.02;
    return 0.0;
}
void swap_pair(inout float a, inout float b) {
    float mn = min(a, b);
    float mx = max(a, b);
    a = mn;
    b = mx;
}
float median9(float v[9]) {
    swap_pair(v[1], v[2]); swap_pair(v[4], v[5]); swap_pair(v[7], v[8]);
    swap_pair(v[0], v[1]); swap_pair(v[3], v[4]); swap_pair(v[6], v[7]);
    swap_pair(v[1], v[2]); swap_pair(v[4], v[5]); swap_pair(v[7], v[8]);
    swap_pair(v[0], v[3]); swap_pair(v[5], v[8]); swap_pair(v[4], v[7]);
    swap_pair(v[3], v[6]); swap_pair(v[1], v[4]); swap_pair(v[2], v[5]);
    swap_pair(v[4], v[7]); swap_pair(v[4], v[2]); swap_pair(v[6], v[4]);
    swap_pair(v[4], v[2]);
    return v[4];
}
// 13-tap +-2 diamond/box patch for 1/64 coarse search: ignores OOB clamped pairs so
// screen borders never create false low-SAD stripes under large +-200 px shifts.
float sad13(float2 uv, float2 d) {
    static const float2 OFFS[13] = {
        float2( 0,  0),
        float2(-1,  0), float2( 1,  0), float2( 0, -1), float2( 0,  1),
        float2(-1, -1), float2( 1, -1), float2(-1,  1), float2( 1,  1),
        float2(-2,  0), float2( 2,  0), float2( 0, -2), float2( 0,  2)
    };
    float2 px = float2(inv_w, inv_h);
    float2 p = uv - 0.5 * d;
    float2 c = uv + 0.5 * d;
    float s = 0.0;
    float valid = 0.0;
    [loop] for (int i = 0; i < 13; i++) {
        float2 o = OFFS[i] * px;
        float2 po = p + o;
        float2 co = c + o;
        if (!oob(po) && !oob(co)) {
            s += yc_diff(prev_lvl.SampleLevel(lin, po, 0), curr_lvl.SampleLevel(lin, co, 0));
            valid += 1.0;
        }
    }
    if (valid < 4.0) return 1.0;
    return (s / valid) + 0.004 * ((13.0 - valid) / 13.0);
}
float sad9(float2 uv, float2 d) {
    float2 px = float2(inv_w, inv_h);
    float2 p = uv - 0.5 * d;
    float2 c = uv + 0.5 * d;
    float s = 0.0;
    [unroll] for (int oy = -1; oy <= 1; oy++) {
        [unroll] for (int ox = -1; ox <= 1; ox++) {
            float2 o = float2((float)ox, (float)oy) * px;
            s += yc_diff(prev_lvl.SampleLevel(lin, saturate(p + o), 0), curr_lvl.SampleLevel(lin, saturate(c + o), 0));
        }
    }
    return s * (1.0 / 9.0) + oob_pen(p, c);
}
float sad5(float2 uv, float2 d) {
    // 1.5-texel cross widens the support footprint at zero extra texture taps,
    // preventing aperture drift inside smooth or diagonally-striped regions.
    float2 px = 1.5 * float2(inv_w, inv_h);
    float2 p = uv - 0.5 * d;
    float2 c = uv + 0.5 * d;
    float s = yc_diff(prev_lvl.SampleLevel(lin, saturate(p), 0), curr_lvl.SampleLevel(lin, saturate(c), 0));
    s += yc_diff(prev_lvl.SampleLevel(lin, saturate(p + float2( px.x, 0)), 0), curr_lvl.SampleLevel(lin, saturate(c + float2( px.x, 0)), 0));
    s += yc_diff(prev_lvl.SampleLevel(lin, saturate(p + float2(-px.x, 0)), 0), curr_lvl.SampleLevel(lin, saturate(c + float2(-px.x, 0)), 0));
    s += yc_diff(prev_lvl.SampleLevel(lin, saturate(p + float2(0,  px.y)), 0), curr_lvl.SampleLevel(lin, saturate(c + float2(0,  px.y)), 0));
    s += yc_diff(prev_lvl.SampleLevel(lin, saturate(p + float2(0, -px.y)), 0), curr_lvl.SampleLevel(lin, saturate(c + float2(0, -px.y)), 0));
    return s * 0.2 + oob_pen(p, c);
}
float sad5_fine(float2 uv, float2 d) {
    // 2.0-texel cross at 1/2 res (+-4 full-res px) for crisp sub-pixel lock without aperture drift.
    float2 px = 2.0 * float2(fine_inv_w, fine_inv_h);
    float2 p = uv - 0.5 * d;
    float2 c = uv + 0.5 * d;
    float s = yc_diff(prev_fine.SampleLevel(lin, saturate(p), 0), curr_fine.SampleLevel(lin, saturate(c), 0));
    s += yc_diff(prev_fine.SampleLevel(lin, saturate(p + float2( px.x, 0)), 0), curr_fine.SampleLevel(lin, saturate(c + float2( px.x, 0)), 0));
    s += yc_diff(prev_fine.SampleLevel(lin, saturate(p + float2(-px.x, 0)), 0), curr_fine.SampleLevel(lin, saturate(c + float2(-px.x, 0)), 0));
    s += yc_diff(prev_fine.SampleLevel(lin, saturate(p + float2(0,  px.y)), 0), curr_fine.SampleLevel(lin, saturate(c + float2(0,  px.y)), 0));
    s += yc_diff(prev_fine.SampleLevel(lin, saturate(p + float2(0, -px.y)), 0), curr_fine.SampleLevel(lin, saturate(c + float2(0, -px.y)), 0));
    return s * 0.2 + oob_pen(p, c);
}
float2 clamp_mv(float2 d) {
    return clamp(d, float2(-0.25, -0.25), float2(0.25, 0.25));
}
[RootSignature(RS)]
float2 coarse_ps(V v) : SV_Target {
    // 1/64 level (20x12 at 720p): 1-texel grid (9x7 = 63 cands covering +-256x+-180 px)
    // with 13-tap +-2 patch, followed by 3x3 +-0.5-texel (+-32 px) local refinement.
    float2 px = float2(inv_w, inv_h);
    float2 best = float2(0, 0);
    float best_cost = sad13(v.uv, best);
    [loop] for (int gy = -3; gy <= 3; gy++) {
        [loop] for (int gx = -4; gx <= 4; gx++) {
            if (gx == 0 && gy == 0) continue;
            float2 cand = clamp_mv(float2((float)gx, (float)gy) * px);
            float cost = sad13(v.uv, cand) + 0.002 * length(cand);
            if (cost < best_cost) {
                best_cost = cost;
                best = cand;
            }
        }
    }
    float2 center = best;
    float2 half_px = 0.5 * px;
    [loop] for (int oy = -1; oy <= 1; oy++) {
        [loop] for (int ox = -1; ox <= 1; ox++) {
            if (ox == 0 && oy == 0) continue;
            float2 cand = clamp_mv(center + float2((float)ox, (float)oy) * half_px);
            float cost = sad13(v.uv, cand) + 0.002 * length(cand);
            if (cost < best_cost) {
                best_cost = cost;
                best = cand;
            }
        }
    }
    return clamp_mv(best);
}
float2 sample_coarse_med(float2 uv, float2 cpx, out float2 s_c, out float2 s_r, out float2 s_l, out float2 s_d, out float2 s_u) {
    float xs[9];
    float ys[9];
    int idx = 0;
    s_c = float2(0, 0);
    s_r = float2(0, 0);
    s_l = float2(0, 0);
    s_d = float2(0, 0);
    s_u = float2(0, 0);
    [unroll] for (int oy = -1; oy <= 1; oy++) {
        [unroll] for (int ox = -1; ox <= 1; ox++) {
            float2 f = coarse_flow.SampleLevel(pt, saturate(uv + float2((float)ox, (float)oy) * cpx), 0);
            xs[idx] = f.x;
            ys[idx] = f.y;
            if (ox == 0 && oy == 0) s_c = f;
            else if (ox == 1 && oy == 0) s_r = f;
            else if (ox == -1 && oy == 0) s_l = f;
            else if (ox == 0 && oy == 1) s_d = f;
            else if (ox == 0 && oy == -1) s_u = f;
            idx++;
        }
    }
    return float2(median9(xs), median9(ys));
}
[RootSignature(RS)]
float2 mid_ps(V v) : SV_Target {
    float2 px = float2(inv_w, inv_h);
    float2 cpx = float2(coarse_inv_w, coarse_inv_h);
    bool use9 = (mode > 0.5);

    float2 best;
    float2 prior;
    float best_cost;
    if (use9) {
        // 1/32 and 1/16: 3x3 median scrubs any isolated coarse outliers.
        float2 s_c, s_r, s_l, s_d, s_u;
        float2 med = sample_coarse_med(v.uv, cpx, s_c, s_r, s_l, s_d, s_u);
        prior = med;
        float2 seeds[6] = { med, s_c, s_r, s_l, s_d, s_u };
        best = seeds[0];
        best_cost = sad9(v.uv, best) + 0.001 * length(best);
        [loop] for (int i = 1; i < 6; i++) {
            float2 s = seeds[i];
            float c = sad9(v.uv, s) + 0.001 * length(s) + 0.008 * length(s - prior);
            if (c < best_cost) { best_cost = c; best = s; }
        }
        // At 1/32 (mode > 1.5), also test (0,0) and +-4x+-2 around zero (+-128x+-64 px)
        // so moving foreground objects over static backgrounds are discovered cleanly.
        if (mode > 1.5) {
            float cz = sad9(v.uv, float2(0, 0)) + 0.008 * length(prior);
            if (cz < best_cost) { best_cost = cz; best = float2(0, 0); }
            [loop] for (int gy = -2; gy <= 2; gy++) {
                [loop] for (int gx = -4; gx <= 4; gx++) {
                    if (gx == 0 && gy == 0) continue;
                    float2 cand = float2((float)gx, (float)gy) * px;
                    float c = sad9(v.uv, cand) + 0.0015 * length(cand) + 0.008 * length(cand - prior);
                    if (c < best_cost) { best_cost = c; best = cand; }
                }
            }
        }
        // Separable +-2, +-1, +-0.5 texel refinement (12 evals, resolves half-texel shifts).
        static const float STEPS[3] = { 2.0, 1.0, 0.5 };
        [loop] for (int s = 0; s < 3; s++) {
            float st = STEPS[s];
            float2 bx = best;
            float2 cx0 = clamp_mv(bx + float2(-st * px.x, 0));
            float2 cx1 = clamp_mv(bx + float2( st * px.x, 0));
            float k0 = sad9(v.uv, cx0) + 0.001 * length(cx0) + 0.008 * length(cx0 - prior);
            float k1 = sad9(v.uv, cx1) + 0.001 * length(cx1) + 0.008 * length(cx1 - prior);
            if (k0 < best_cost) { best_cost = k0; best = cx0; }
            if (k1 < best_cost) { best_cost = k1; best = cx1; }
            float2 by = best;
            float2 cy0 = clamp_mv(by + float2(0, -st * px.y));
            float2 cy1 = clamp_mv(by + float2(0,  st * px.y));
            float m0 = sad9(v.uv, cy0) + 0.001 * length(cy0) + 0.008 * length(cy0 - prior);
            float m1 = sad9(v.uv, cy1) + 0.001 * length(cy1) + 0.008 * length(cy1 - prior);
            if (m0 < best_cost) { best_cost = m0; best = cy0; }
            if (m1 < best_cost) { best_cost = m1; best = cy1; }
        }
    } else {
        // 1/8 level: 5 coarse seeds + separable +-2, +-1, +-0.5 using widened sad5.
        float2 s_c = coarse_flow.SampleLevel(pt, v.uv, 0);
        float2 s_r = coarse_flow.SampleLevel(pt, saturate(v.uv + float2( cpx.x, 0)), 0);
        float2 s_l = coarse_flow.SampleLevel(pt, saturate(v.uv + float2(-cpx.x, 0)), 0);
        float2 s_d = coarse_flow.SampleLevel(pt, saturate(v.uv + float2(0,  cpx.y)), 0);
        float2 s_u = coarse_flow.SampleLevel(pt, saturate(v.uv + float2(0, -cpx.y)), 0);
        prior = s_c;
        float2 seeds[5] = { s_c, s_r, s_l, s_d, s_u };
        best = seeds[0];
        best_cost = sad5(v.uv, best) + 0.001 * length(best);
        [loop] for (int i = 1; i < 5; i++) {
            float2 s = seeds[i];
            float c = sad5(v.uv, s) + 0.001 * length(s) + 0.008 * length(s - prior);
            if (c < best_cost) { best_cost = c; best = s; }
        }
        static const float STEPS[3] = { 2.0, 1.0, 0.5 };
        [loop] for (int s = 0; s < 3; s++) {
            float st = STEPS[s];
            float2 bx = best;
            float2 cx0 = clamp_mv(bx + float2(-st * px.x, 0));
            float2 cx1 = clamp_mv(bx + float2( st * px.x, 0));
            float k0 = sad5(v.uv, cx0) + 0.001 * length(cx0) + 0.008 * length(cx0 - prior);
            float k1 = sad5(v.uv, cx1) + 0.001 * length(cx1) + 0.008 * length(cx1 - prior);
            if (k0 < best_cost) { best_cost = k0; best = cx0; }
            if (k1 < best_cost) { best_cost = k1; best = cx1; }
            float2 by = best;
            float2 cy0 = clamp_mv(by + float2(0, -st * px.y));
            float2 cy1 = clamp_mv(by + float2(0,  st * px.y));
            float m0 = sad5(v.uv, cy0) + 0.001 * length(cy0) + 0.008 * length(cy0 - prior);
            float m1 = sad5(v.uv, cy1) + 0.001 * length(cy1) + 0.008 * length(cy1 - prior);
            if (m0 < best_cost) { best_cost = m0; best = cy0; }
            if (m1 < best_cost) { best_cost = m1; best = cy1; }
        }
    }
    return clamp_mv(best);
}
[RootSignature(RS)]
float2 fine_ps(V v) : SV_Target {
    float2 px = float2(inv_w, inv_h);
    float2 cpx = float2(coarse_inv_w, coarse_inv_h);
    float2 fpx = float2(fine_inv_w, fine_inv_h);

    float2 s_c = coarse_flow.SampleLevel(pt, v.uv, 0);
    float2 s_r = coarse_flow.SampleLevel(pt, saturate(v.uv + float2( cpx.x, 0)), 0);
    float2 s_l = coarse_flow.SampleLevel(pt, saturate(v.uv + float2(-cpx.x, 0)), 0);
    float2 s_d = coarse_flow.SampleLevel(pt, saturate(v.uv + float2(0,  cpx.y)), 0);
    float2 s_u = coarse_flow.SampleLevel(pt, saturate(v.uv + float2(0, -cpx.y)), 0);
    float2 prior = s_c;
    float2 seeds[5] = { s_c, s_r, s_l, s_d, s_u };

    float2 best = seeds[0];
    float best_cost = sad5(v.uv, best) + 0.001 * length(best);
    [loop] for (int i = 1; i < 5; i++) {
        float2 s = seeds[i];
        float c = sad5(v.uv, s) + 0.001 * length(s) + 0.01 * length(s - prior);
        if (c < best_cost) {
            best_cost = c;
            best = s;
        }
    }
    // Pass 1: separable +-1 texel at 1/4 res (+-4 full-res px).
    float2 bx = best;
    [unroll] for (int ox = -1; ox <= 1; ox += 2) {
        float2 cand = clamp_mv(bx + float2((float)ox, 0) * px);
        float c = sad5(v.uv, cand) + 0.001 * length(cand) + 0.01 * length(cand - prior);
        if (c < best_cost) { best_cost = c; best = cand; }
    }
    float2 by = best;
    [unroll] for (int oy = -1; oy <= 1; oy += 2) {
        float2 cand = clamp_mv(by + float2(0, (float)oy) * px);
        float c = sad5(v.uv, cand) + 0.001 * length(cand) + 0.01 * length(cand - prior);
        if (c < best_cost) { best_cost = c; best = cand; }
    }
    // Pass 2: separable +-1 texel at 1/2 res (+-2 full-res px) using widened half-res pyramid.
    float c0 = sad5_fine(v.uv, best);
    best_cost = c0 + 0.001 * length(best) + 0.01 * length(best - prior);
    bx = best;
    [unroll] for (int fx = -1; fx <= 1; fx += 2) {
        float2 cand = clamp_mv(bx + float2((float)fx, 0) * fpx);
        float sc = sad5_fine(v.uv, cand);
        float c = sc + 0.001 * length(cand) + 0.01 * length(cand - prior);
        if (c < best_cost) { best_cost = c; c0 = sc; best = cand; }
    }
    by = best;
    [unroll] for (int fy = -1; fy <= 1; fy += 2) {
        float2 cand = clamp_mv(by + float2(0, (float)fy) * fpx);
        float sc = sad5_fine(v.uv, cand);
        float c = sc + 0.001 * length(cand) + 0.01 * length(cand - prior);
        if (c < best_cost) { best_cost = c; c0 = sc; best = cand; }
    }
    // Pass 3: +-0.5 texel at 1/2 res (+-1 full-res px) + parabolic sub-pixel fit.
    float2 center = best;
    float2 half_fpx = 0.5 * fpx;
    float cl = sad5_fine(v.uv, clamp_mv(center - float2(half_fpx.x, 0)));
    float cr = sad5_fine(v.uv, clamp_mv(center + float2(half_fpx.x, 0)));
    float cu = sad5_fine(v.uv, clamp_mv(center - float2(0, half_fpx.y)));
    float cd = sad5_fine(v.uv, clamp_mv(center + float2(0, half_fpx.y)));
    float dx_sub = 0.0;
    float dy_sub = 0.0;
    if (cl < c0 && cl <= cr) {
        dx_sub = -1.0;
    } else if (cr < c0 && cr < cl) {
        dx_sub = 1.0;
    } else {
        float denom = cl - 2.0 * c0 + cr;
        if (denom > 1e-4) dx_sub = clamp(0.5 * (cl - cr) / denom, -0.5, 0.5);
    }
    if (cu < c0 && cu <= cd) {
        dy_sub = -1.0;
    } else if (cd < c0 && cd < cu) {
        dy_sub = 1.0;
    } else {
        float denom = cu - 2.0 * c0 + cd;
        if (denom > 1e-4) dy_sub = clamp(0.5 * (cu - cd) / denom, -0.5, 0.5);
    }
    return clamp_mv(center + float2(dx_sub, dy_sub) * half_fpx);
}
[RootSignature(RS)]
float2 smooth_ps(V v) : SV_Target {
    float2 px = float2(inv_w, inv_h);
    float xs[9];
    float ys[9];
    float2 vals[9];
    int idx = 0;
    [unroll] for (int oy = -1; oy <= 1; oy++) {
        [unroll] for (int ox = -1; ox <= 1; ox++) {
            float2 f = prev_lvl.SampleLevel(lin, saturate(v.uv + float2((float)ox, (float)oy) * px), 0);
            vals[idx] = f;
            xs[idx] = f.x;
            ys[idx] = f.y;
            idx++;
        }
    }
    float2 med = float2(median9(xs), median9(ys));
    // Edge-preserving bilateral smooth around the 3x3 median.
    float2 acc = med * 2.0;
    float wsum = 2.0;
    [unroll] for (int k = 0; k < 9; k++) {
        float d = length(vals[k] - med);
        float w = saturate(1.0 - d / 0.004);
        acc += vals[k] * w;
        wsum += w;
    }
    return clamp_mv(acc / wsum);
}
"#;

const WARP_NEW_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0, visibility=SHADER_VISIBILITY_PIXEL), DescriptorTable(SRV(t0, numDescriptors=3), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer Params : register(b0) {
    float t;
    float hud_x1;
    float hud_y1;
    float inv_fw;
    float inv_fh;
    float max_uv_x;
    float max_uv_y;
    float pad0;
};
Texture2D<float4> prev_tex : register(t0);
Texture2D<float4> curr_tex : register(t1);
Texture2D<float2> flow_tex : register(t2);
SamplerState lin : register(s0);
struct V { float4 at : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.at = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
// How badly the two frames agree along `m`, with the patch's own change of
// brightness taken out: a picture that fades in or out, standing still, agrees
// best along zero. (Without that a dark fade matched random patches, and the
// loading screen's picture came out in smears.)
float mismatch(float2 uv, float2 m) {
    float2 o = 0.75 * float2(inv_fw, inv_fh);
    float2 k[5] = { float2(0, 0), float2(o.x, o.y), float2(-o.x, o.y), float2(o.x, -o.y), float2(-o.x, -o.y) };
    float2 a = uv - m * t;
    float2 b = uv + m * (1.0 - t);
    float3 P[5];
    float3 C[5];
    float3 mp = 0;
    float3 mc = 0;
    [unroll] for (int i = 0; i < 5; i++) {
        P[i] = prev_tex.SampleLevel(lin, saturate(a + k[i]), 0).rgb;
        C[i] = curr_tex.SampleLevel(lin, saturate(b + k[i]), 0).rgb;
        mp += P[i];
        mc += C[i];
    }
    mp *= 0.2;
    mc *= 0.2;
    // A fade scales the picture: its contrast too.
    const float3 L = float3(0.299, 0.587, 0.114);
    float g = clamp((dot(mc, L) + 0.01) / (dot(mp, L) + 0.01), 0.6, 1.6667);
    float3 e = 0;
    [unroll] for (int j = 0; j < 5; j++) e += abs((P[j] - mp) * g - (C[j] - mc));
    return dot(e, L) * 0.2 + 0.1 * dot(abs(mp * g - mc), L);
}
[RootSignature(RS)]
float4 warp_ps(V v) : SV_Target {
    if (t >= 0.999) {
        return float4(curr_tex.SampleLevel(lin, v.uv, 0).rgb, 1.0);
    }
    if (v.uv.x < hud_x1 && v.uv.y < hud_y1) {
        return float4(curr_tex.SampleLevel(lin, v.uv, 0).rgb, 1.0);
    }
    float2 mv = clamp(flow_tex.SampleLevel(lin, v.uv, 0).xy, float2(-max_uv_x, -max_uv_y), float2(max_uv_x, max_uv_y));
    float2 mv_r = flow_tex.SampleLevel(lin, saturate(v.uv + float2( inv_fw, 0)), 0).xy;
    float2 mv_l = flow_tex.SampleLevel(lin, saturate(v.uv + float2(-inv_fw, 0)), 0).xy;
    float2 mv_d = flow_tex.SampleLevel(lin, saturate(v.uv + float2(0,  inv_fh)), 0).xy;
    float2 mv_u = flow_tex.SampleLevel(lin, saturate(v.uv + float2(0, -inv_fh)), 0).xy;

    // At silhouettes the foreground's motion: the neighbour that moves most.
    float2 nb = mv;
    float best = dot(mv, mv);
    float2 cand_r = mv_r, cand_l = mv_l, cand_d = mv_d, cand_u = mv_u;
    float s_r = dot(cand_r, cand_r); if (s_r > best * 1.3) { best = s_r; nb = cand_r; }
    float s_l = dot(cand_l, cand_l); if (s_l > best * 1.3) { best = s_l; nb = cand_l; }
    float s_d = dot(cand_d, cand_d); if (s_d > best * 1.3) { best = s_d; nb = cand_d; }
    float s_u = dot(cand_u, cand_u); if (s_u > best * 1.3) { best = s_u; nb = cand_u; }
    float e_mv = mismatch(v.uv, mv);
    // Taken only where the frames agree better along it.
    [branch] if (dot(nb - mv, nb - mv) > 1e-8) {
        float e_nb = mismatch(v.uv, nb);
        float take = smoothstep(-0.002, 0.006, e_mv - e_nb);
        mv = lerp(mv, nb, take);
        e_mv = lerp(e_mv, e_nb, take);
    }
    float e_0 = mismatch(v.uv, float2(0, 0));

    float2 uv_p = v.uv - mv * t;
    float2 uv_c = v.uv + mv * (1.0 - t);
    bool in_p = (uv_p.x >= 0.0 && uv_p.x <= 1.0 && uv_p.y >= 0.0 && uv_p.y <= 1.0);
    bool in_c = (uv_c.x >= 0.0 && uv_c.x <= 1.0 && uv_c.y >= 0.0 && uv_c.y <= 1.0);

    // Soft weights instead of a per-pixel choice: a hard choice between the
    // two warped frames broke silhouettes (feet, arms) into blocks.
    float mv_mag = length(mv);
    float tol = max(0.005, 0.25 * mv_mag);
    float2 mv_at_p = flow_tex.SampleLevel(lin, saturate(uv_p), 0).xy;
    float2 mv_at_c = flow_tex.SampleLevel(lin, saturate(uv_c), 0).xy;
    float wp = (in_p ? 1.0 : 0.0) * (1.0 - smoothstep(tol, 3.0 * tol, length(mv_at_p - mv)));
    float wc = (in_c ? 1.0 : 0.0) * (1.0 - smoothstep(tol, 3.0 * tol, length(mv_at_c - mv)));

    float spread = length(mv_r - mv_l) + length(mv_d - mv_u);
    float lim = max(0.014, 0.45 * mv_mag);
    float coh = 1.0 - smoothstep(lim, 3.0 * lim, spread);

    float3 c0 = prev_tex.SampleLevel(lin, saturate(uv_p), 0).rgb;
    float3 c1 = curr_tex.SampleLevel(lin, saturate(uv_c), 0).rgb;
    float diff = dot(abs(c0 - c1), float3(0.299, 0.587, 0.114));

    // One side off the screen: the other alone.
    float tp = (1.0 - t) * wp + 1e-4 * (in_p ? 1.0 : 0.0);
    float tc = t * wc + 1e-4 * (in_c ? 1.0 : 0.0);
    float3 both = (c0 * tp + c1 * tc) / max(tp + tc, 1e-5);

    // Sides that disagree: the one with the larger weight, eased over.
    float3 one = lerp(c0, c1, smoothstep(0.35, 0.65, tc / max(tp + tc, 1e-5)));
    float3 warped = lerp(both, one, smoothstep(0.06, 0.16, diff));

    // Where neither side is trusted, or moving explains the frames no better
    // than standing still: the frames where they stand, blended; the nearest
    // alone where they differ much (no ghosts).
    float3 p_0 = prev_tex.SampleLevel(lin, v.uv, 0).rgb;
    float3 c_0 = curr_tex.SampleLevel(lin, v.uv, 0).rgb;
    float still = dot(abs(p_0 - c_0), float3(0.299, 0.587, 0.114));
    float3 near_real = lerp(lerp(p_0, c_0, t), t < 0.5 ? p_0 : c_0, smoothstep(0.06, 0.16, still));
    float trust = max(max(wp, wc), coh * 0.5) * (mv_mag < 0.0005 ? 1.0 : saturate(coh + 0.35));
    trust = saturate(trust * 1.4) * smoothstep(0.0005 + 0.04 * e_0, 0.002 + 0.18 * e_0, e_0 - e_mv);
    return float4(lerp(near_real, warped, trust), 1.0);
}
"#;

fn compile_hlsl(source: &str, name: PCSTR, entry: PCSTR, target: PCSTR) -> windows::core::Result<ID3DBlob> {
    // Explicit D3DCOMPILE_OPTIMIZATION_LEVEL1 (0) keeps FXC compile times well under 0.5 s
    // while maintaining full GPU performance alongside `[loop]` outer search bounds.
    const D3DCOMPILE_OPTIMIZATION_LEVEL1: u32 = 0;
    let mut code: Option<ID3DBlob> = None;
    let mut err: Option<ID3DBlob> = None;
    // SAFETY: static ASCII HLSL source, valid out pointers.
    let res = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            name,
            None,
            None,
            entry,
            target,
            D3DCOMPILE_OPTIMIZATION_LEVEL1,
            0,
            &mut code,
            Some(&mut err),
        )
    };
    if let Err(e) = res {
        if let Some(blob) = err {
            // SAFETY: valid D3D error blob.
            let msg = unsafe {
                let s = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
                String::from_utf8_lossy(s).into_owned()
            };
            tracing::warn!(shader = %msg.trim(), "iGPU FG HLSL compile error");
        }
        return Err(e);
    }
    code.ok_or_else(windows::core::Error::empty)
}

struct ReadbackSlot {
    buf: ID3D12Resource,
    mapped: NonNull<u8>,
    fence_val: u64,
    in_use: bool,
}

// SAFETY: only accessed cleanly via synchronization between presenter and handoff thread.
unsafe impl Send for ReadbackSlot {}

struct FramePacket {
    width: u32,
    height: u32,
    row_pitch: u32,
    format: DXGI_FORMAT,
    hud_rect: [u32; 4],
    bytes: Vec<u8>,
}

struct SharedState {
    latest: Option<FramePacket>,
    recycle: Option<Vec<u8>>,
    resize: Option<(u32, u32, DXGI_FORMAT)>,
    stopped: bool,
}

struct HandoffJob {
    slot_idx: usize,
    fence_val: u64,
    width: u32,
    height: u32,
    row_pitch: u32,
    format: DXGI_FORMAT,
    hud_rect: [u32; 4],
    mapped_ptr: usize,
}

struct HandoffInner {
    jobs: Vec<HandoffJob>,
    busy: bool,
    stopped: bool,
}

struct HandoffQueue {
    inner: Mutex<HandoffInner>,
    cv: Condvar,
    idle_cv: Condvar,
}

/// Primary-GPU bridge that asynchronously feeds finished frames to the Intel iGPU presenter thread.
pub(crate) struct IgpuBridge {
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    row_pitch: u32,
    pub(crate) target: ID3D12Resource,
    slots: Vec<ReadbackSlot>,
    next_slot: usize,
    rx_fence: ID3D12Fence,
    pace_event: HANDLE,
    seq: u64,
    handoff_q: Arc<HandoffQueue>,
    completed_slots: Arc<Mutex<[bool; READBACK_SLOTS]>>,
    shared: Arc<(Mutex<SharedState>, Condvar)>,
    handoff_thread: Option<JoinHandle<()>>,
    igpu_thread: Option<JoinHandle<()>>,
}

/// Pre-compiled Intel iGPU device, queue, and pipelines built off the title thread.
pub(crate) struct PreparedIgpu {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    pipes: FgPipelines,
    adapter_name: String,
    vendor_id: u32,
    format: DXGI_FORMAT,
    hierarchical: bool,
    multiplier: u32,
    compile_ms: f32,
}

// SAFETY: D3D12 devices, queues, root signatures, and PSOs are free-threaded.
unsafe impl Send for PreparedIgpu {}

/// Non-blocking handle for background iGPU device + shader initialization.
pub(crate) struct PendingIgpuInit {
    rx: std::sync::mpsc::Receiver<anyhow::Result<PreparedIgpu>>,
}

impl PendingIgpuInit {
    /// Spawns background iGPU device creation and shader compilation so the
    /// title/present thread never stalls waiting on `D3DCompile`.
    pub(crate) fn spawn(host: &Host, format: DXGI_FORMAT) -> Option<Self> {
        let multiplier = requested_multiplier();
        if multiplier < 2 || !format_supported(format) {
            return None;
        }
        // SAFETY: valid primary D3D12 device.
        let primary_luid = unsafe { host.device.GetAdapterLuid() };
        let hierarchical = use_hierarchical_flow();
        let (tx, rx) = std::sync::mpsc::sync_channel::<anyhow::Result<PreparedIgpu>>(1);
        let spawned = std::thread::Builder::new()
            .name("victory-igpu-init".into())
            .spawn(move || {
                let res = prepare_igpu_background(primary_luid, format, hierarchical, multiplier);
                let _ = tx.send(res);
            });
        match spawned {
            Ok(_) => Some(Self { rx }),
            Err(error) => {
                tracing::warn!(%error, "could not spawn iGPU FG init thread");
                None
            }
        }
    }

    /// Non-blocking poll: returns `Some(Ok(prepared))` once ready, `Some(Err)` on failure,
    /// or `None` while compilation is still running in the background.
    pub(crate) fn try_take(&self) -> Option<anyhow::Result<PreparedIgpu>> {
        match self.rx.try_recv() {
            Ok(res) => Some(res),
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                Some(Err(anyhow::anyhow!("iGPU FG init thread exited unexpectedly")))
            }
        }
    }
}

fn prepare_igpu_background(
    primary_luid: LUID,
    format: DXGI_FORMAT,
    hierarchical: bool,
    multiplier: u32,
) -> anyhow::Result<PreparedIgpu> {
    let t0 = Instant::now();
    let Some((adapter, adapter_name, vendor_id)) = select_secondary_adapter(primary_luid) else {
        anyhow::bail!("no secondary hardware GPU (Intel iGPU) found");
    };
    // SAFETY: valid secondary DXGI adapter and D3D12 device/queue creation.
    unsafe {
        let mut dev_opt: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev_opt)?;
        let device = dev_opt.ok_or_else(|| anyhow::anyhow!("D3D12CreateDevice returned None"))?;
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let pipes = FgPipelines::new(&device, format, hierarchical)?;
        let compile_ms = t0.elapsed().as_secs_f32() * 1000.0;
        Ok(PreparedIgpu {
            device,
            queue,
            pipes,
            adapter_name,
            vendor_id,
            format,
            hierarchical,
            multiplier,
            compile_ms,
        })
    }
}

// SAFETY: D3D12 resources are free-threaded; slot access is strictly ordered by fence + completed flags.
unsafe impl Send for IgpuBridge {}

fn make_rx_target(device: &ID3D12Device, width: u32, height: u32, format: DXGI_FORMAT) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: valid device & resource description.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut res,
        )?;
    }
    res.ok_or_else(windows::core::Error::empty)
}

fn make_readback_slots(device: &ID3D12Device, width: u32, height: u32) -> windows::core::Result<(u32, Vec<ReadbackSlot>)> {
    let row_pitch = (width * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let size = u64::from(row_pitch) * u64::from(height);
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut slots = Vec::with_capacity(READBACK_SLOTS);
    for _ in 0..READBACK_SLOTS {
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: valid READBACK buffer creation + persistent Map.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut res,
            )?;
            let buf = res.ok_or_else(windows::core::Error::empty)?;
            let mut ptr: *mut c_void = std::ptr::null_mut();
            buf.Map(0, None, Some(&mut ptr))?;
            let mapped = NonNull::new(ptr.cast::<u8>()).ok_or_else(windows::core::Error::empty)?;
            slots.push(ReadbackSlot { buf, mapped, fence_val: 0, in_use: false });
        }
    }
    Ok((row_pitch, slots))
}

fn select_secondary_adapter(primary_luid: LUID) -> Option<(IDXGIAdapter1, String, u32)> {
    let filter = std::env::var("VICTORY_IGPU_ADAPTER")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    // SAFETY: plain DXGI enumeration.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let mut best: Option<(u32, IDXGIAdapter1, String, u32)> = None;
        let mut i = 0u32;
        while let Ok(adapter) = factory.EnumAdapters1(i) {
            i += 1;
            let Ok(desc) = adapter.GetDesc1() else { continue };
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                continue;
            }
            if desc.AdapterLuid.LowPart == primary_luid.LowPart
                && desc.AdapterLuid.HighPart == primary_luid.HighPart
            {
                continue;
            }
            let name = String::from_utf16_lossy(&desc.Description)
                .trim_end_matches('\0')
                .to_owned();
            if let Some(sub) = &filter
                && !name.to_ascii_lowercase().contains(sub)
            {
                continue;
            }
            let priority = if desc.VendorId == 0x8086 { 2 } else { 1 };
            if best.as_ref().is_none_or(|(p, ..)| priority > *p) {
                best = Some((priority, adapter, name, desc.VendorId));
            }
        }
        best.map(|(_, a, n, v)| (a, n, v))
    }
}

impl IgpuBridge {
    /// Attaches a pre-compiled [`PreparedIgpu`] to `hwnd` without stalling on shader compilation.
    pub(crate) fn from_prepared(
        host: &Host,
        hwnd: HWND,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        prepared: PreparedIgpu,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            format_supported(format),
            "format {} is unsupported by dual-GPU iGPU FG",
            format.0
        );
        let multiplier = prepared.multiplier;
        let hierarchical = prepared.hierarchical;
        let adapter_name = prepared.adapter_name.clone();
        let vendor_id = prepared.vendor_id;
        let compile_ms = prepared.compile_ms;

        let target = make_rx_target(&host.device, width, height, format)?;
        let (row_pitch, slots) = make_readback_slots(&host.device, width, height)?;
        // SAFETY: valid primary device and event creation.
        let rx_fence: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        let rx_event = unsafe { CreateEventW(None, false, false, None)? };
        let pace_event = unsafe { CreateEventW(None, false, false, None)? };

        let shared = Arc::new((
            Mutex::new(SharedState {
                latest: None,
                recycle: None,
                resize: None,
                stopped: false,
            }),
            Condvar::new(),
        ));
        let completed_slots = Arc::new(Mutex::new([false; READBACK_SLOTS]));
        let handoff_q = Arc::new(HandoffQueue {
            inner: Mutex::new(HandoffInner {
                jobs: Vec::new(),
                busy: false,
                stopped: false,
            }),
            cv: Condvar::new(),
            idle_cv: Condvar::new(),
        });

        DISPLAY_FPS_X10.store(0, Ordering::Relaxed);
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<anyhow::Result<()>>(1);
        let hwnd_raw = hwnd.0 as usize;
        let shared_igpu = shared.clone();
        let igpu_thread = std::thread::Builder::new()
            .name("victory-igpu-fg".into())
            .spawn(move || {
                let hwnd = HWND(hwnd_raw as *mut c_void);
                match IgpuWorker::from_prepared(prepared, hwnd, width, height, format) {
                    Ok(mut worker) => {
                        let _ = init_tx.send(Ok(()));
                        worker.run(shared_igpu);
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                    }
                }
            })?;

        match init_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                let _ = igpu_thread.join();
                return Err(e);
            }
            Err(_) => {
                let _ = igpu_thread.join();
                anyhow::bail!("iGPU presenter thread failed during swap-chain attach");
            }
        }

        let rx_fence_clone = rx_fence.clone();
        let rx_event_raw = rx_event.0 as usize;
        let handoff_q_c = handoff_q.clone();
        let completed_c = completed_slots.clone();
        let shared_c = shared.clone();
        let handoff_thread = std::thread::Builder::new()
            .name("victory-igpu-handoff".into())
            .spawn(move || {
                let event = HANDLE(rx_event_raw as *mut c_void);
                loop {
                    let job = {
                        let mut st = handoff_q_c.inner.lock().unwrap_or_else(|e| e.into_inner());
                        while st.jobs.is_empty() {
                            if st.stopped {
                                st.busy = false;
                                handoff_q_c.idle_cv.notify_all();
                                return;
                            }
                            st = handoff_q_c.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                        st.busy = true;
                        st.jobs.remove(0)
                    };
                    // SAFETY: waiting on RX 580 copy completion before reading mapped READBACK slot.
                    unsafe {
                        if rx_fence_clone.GetCompletedValue() < job.fence_val
                            && rx_fence_clone.SetEventOnCompletion(job.fence_val, event).is_ok()
                        {
                            let _ = WaitForSingleObject(event, INFINITE);
                        }
                    }
                    let byte_len = job.row_pitch as usize * job.height as usize;
                    let mut buf = {
                        let mut st = shared_c.0.lock().unwrap_or_else(|e| e.into_inner());
                        st.recycle.take().unwrap_or_else(|| Vec::with_capacity(byte_len))
                    };
                    buf.resize(byte_len, 0);
                    // SAFETY: fence completed; slot remains untouched until `completed_slots[idx] = true`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            job.mapped_ptr as *const u8,
                            buf.as_mut_ptr(),
                            byte_len,
                        );
                    }
                    {
                        let mut flags = completed_c.lock().unwrap_or_else(|e| e.into_inner());
                        flags[job.slot_idx] = true;
                    }
                    {
                        let mut st = handoff_q_c.inner.lock().unwrap_or_else(|e| e.into_inner());
                        st.busy = false;
                        if st.jobs.is_empty() {
                            handoff_q_c.idle_cv.notify_all();
                        }
                    }
                    let (mtx, cv) = &*shared_c;
                    let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(old) = st.latest.take() {
                        st.recycle = Some(old.bytes);
                    }
                    st.latest = Some(FramePacket {
                        width: job.width,
                        height: job.height,
                        row_pitch: job.row_pitch,
                        format: job.format,
                        hud_rect: job.hud_rect,
                        bytes: buf,
                    });
                    cv.notify_one();
                }
            })?;

        ACTIVE_MULTIPLIER.store(multiplier, Ordering::Relaxed);
        let (est_flow_ms, est_warp_ms) = estimate_uhd630_budget_ms(width, height, hierarchical);
        tracing::info!(
            adapter = %adapter_name,
            vendor = format_args!("{:#06x}", vendor_id),
            multiplier,
            width,
            height,
            flow = if hierarchical { "hierarchical" } else { "original" },
            init_ms = format_args!("{compile_ms:.0}"),
            est_flow_ms = format_args!("{est_flow_ms:.2}"),
            est_warp_ms = format_args!("{est_warp_ms:.2}"),
            "dual-GPU iGPU Frame Generation active"
        );
        Ok(IgpuBridge {
            width,
            height,
            format,
            row_pitch,
            target,
            slots,
            next_slot: 0,
            rx_fence,
            pace_event,
            seq: 0,
            handoff_q,
            completed_slots,
            shared,
            handoff_thread: Some(handoff_thread),
            igpu_thread: Some(igpu_thread),
        })
    }

    pub(crate) fn resize(
        &mut self,
        host: &Host,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(format_supported(format), "unsupported format {}", format.0);
        // Drain pending readbacks cleanly before replacing slots.
        if self.seq > 0 {
            // SAFETY: fence wait ensures all RX readback slots are idle.
            unsafe {
                if self.rx_fence.GetCompletedValue() < self.seq {
                    let ev = CreateEventW(None, false, false, None)?;
                    if self.rx_fence.SetEventOnCompletion(self.seq, ev).is_ok() {
                        let _ = WaitForSingleObject(ev, INFINITE);
                    }
                    let _ = windows::Win32::Foundation::CloseHandle(ev);
                }
            }
        }
        {
            let mut st = self.handoff_q.inner.lock().unwrap_or_else(|e| e.into_inner());
            while !st.jobs.is_empty() || st.busy {
                st = self.handoff_q.idle_cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
        self.target = make_rx_target(&host.device, width, height, format)?;
        let (row_pitch, slots) = make_readback_slots(&host.device, width, height)?;
        self.width = width;
        self.height = height;
        self.format = format;
        self.row_pitch = row_pitch;
        self.slots = slots;
        self.next_slot = 0;
        {
            let mut flags = self.completed_slots.lock().unwrap_or_else(|e| e.into_inner());
            *flags = [false; READBACK_SLOTS];
        }
        let (mtx, cv) = &*self.shared;
        let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
        st.latest = None;
        st.recycle = None;
        st.resize = Some((width, height, format));
        cv.notify_one();
        Ok(())
    }

    /// Reclaims completed slots and records a non-blocking copy from `target` (`COPY_DEST` -> `COPY_SOURCE` -> `COMMON`)
    /// into a free `READBACK` slot. Returns `Some(slot_idx)` if a slot was queued.
    pub(crate) fn record_readback(&mut self, list: &ID3D12GraphicsCommandList) -> Option<usize> {
        {
            let mut flags = self.completed_slots.lock().unwrap_or_else(|e| e.into_inner());
            for (idx, done) in flags.iter_mut().enumerate() {
                if *done {
                    self.slots[idx].in_use = false;
                    *done = false;
                }
            }
        }
        let mut chosen = None;
        for off in 0..READBACK_SLOTS {
            let idx = (self.next_slot + off) % READBACK_SLOTS;
            if !self.slots[idx].in_use {
                chosen = Some(idx);
                break;
            }
        }
        let idx = chosen?;
        self.next_slot = (idx + 1) % READBACK_SLOTS;
        self.slots[idx].in_use = true;
        // SAFETY: valid target and readback buffer; caller puts `target` in `COPY_DEST`.
        unsafe {
            list.ResourceBarrier(&[transition(
                &self.target,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&self.slots[idx].buf),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: self.format,
                            Width: self.width,
                            Height: self.height,
                            Depth: 1,
                            RowPitch: self.row_pitch,
                        },
                    },
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&self.target),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.ResourceBarrier(&[transition(
                &self.target,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        Some(idx)
    }

    /// Transitions `target` back to `COMMON` without a readback copy (used when all 3 slots are still busy).
    pub(crate) fn finish_without_readback(&self, list: &ID3D12GraphicsCommandList) {
        // SAFETY: `target` is in `COPY_DEST`.
        unsafe {
            list.ResourceBarrier(&[transition(
                &self.target,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// Signals `rx_fence` on `host.queue` and hands the queued slot to the background copy thread.
    pub(crate) fn notify_submitted(&mut self, host: &Host, slot_idx: usize, hud_rect: [u32; 4]) {
        self.seq += 1;
        let fence_val = self.seq;
        self.slots[slot_idx].fence_val = fence_val;
        // SAFETY: `host.queue()` and `self.rx_fence` belong to `host.device`.
        unsafe {
            let _ = host.queue().Signal(&self.rx_fence, fence_val);
        }
        let mut st = self.handoff_q.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.jobs.push(HandoffJob {
            slot_idx,
            fence_val,
            width: self.width,
            height: self.height,
            row_pitch: self.row_pitch,
            format: self.format,
            hud_rect,
            mapped_ptr: self.slots[slot_idx].mapped.as_ptr() as usize,
        });
        self.handoff_q.cv.notify_one();
    }

    /// Enforces 2-frame GPU backpressure matching DXGI `BUFFERS = 2` swap-chain Present pacing,
    /// preventing descriptor-heap exhaustion and dropped draws when the primary GPU is saturated.
    pub(crate) fn pace_frame(&self) {
        if self.seq <= 1 {
            return;
        }
        let target = self.seq - 1;
        // SAFETY: `rx_fence` and `pace_event` belong to this bridge; called from presenter lock.
        unsafe {
            if self.rx_fence.GetCompletedValue() < target
                && self.rx_fence.SetEventOnCompletion(target, self.pace_event).is_ok()
            {
                let _ = WaitForSingleObject(self.pace_event, INFINITE);
            }
        }
    }
}

impl Drop for IgpuBridge {
    fn drop(&mut self) {
        ACTIVE_MULTIPLIER.store(0, Ordering::Relaxed);
        DISPLAY_FPS_X10.store(0, Ordering::Relaxed);
        {
            let mut st = self.handoff_q.inner.lock().unwrap_or_else(|e| e.into_inner());
            st.stopped = true;
        }
        self.handoff_q.cv.notify_all();
        {
            let (mtx, cv) = &*self.shared;
            mtx.lock().unwrap_or_else(|e| e.into_inner()).stopped = true;
            cv.notify_all();
        }
        if let Some(h) = self.handoff_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.igpu_thread.take() {
            let _ = h.join();
        }
        // SAFETY: `pace_event` is no longer waited on after joining threads.
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.pace_event);
        }
    }
}

struct OrigPipelines {
    flow_root: ID3D12RootSignature,
    flow_pso: ID3D12PipelineState,
    warp_root: ID3D12RootSignature,
    warp_pso: ID3D12PipelineState,
}

struct HierPipelines {
    down_root: ID3D12RootSignature,
    down_rgb_pso: ID3D12PipelineState,
    down_pyr_pso: ID3D12PipelineState,
    hflow_root: ID3D12RootSignature,
    coarse_pso: ID3D12PipelineState,
    mid_pso: ID3D12PipelineState,
    fine_pso: ID3D12PipelineState,
    smooth_pso: ID3D12PipelineState,
    warp_root: ID3D12RootSignature,
    warp_pso: ID3D12PipelineState,
}

struct FgPipelines {
    orig: Option<OrigPipelines>,
    hier: Option<HierPipelines>,
}

fn create_pso_with_vs(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    vs: &ID3DBlob,
    source: &str,
    name: PCSTR,
    ps_entry: PCSTR,
    rtv_format: DXGI_FORMAT,
) -> windows::core::Result<ID3D12PipelineState> {
    let ps = compile_hlsl(source, name, ps_entry, s!("ps_5_1"))?;
    // SAFETY: valid compiled DXBC blobs, root signature, and device.
    unsafe {
        let code = |b: &ID3DBlob| D3D12_SHADER_BYTECODE {
            pShaderBytecode: b.GetBufferPointer(),
            BytecodeLength: b.GetBufferSize(),
        };
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            VS: code(vs),
            PS: code(&ps),
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        desc.RTVFormats[0] = rtv_format;
        desc.BlendState.RenderTarget[0].RenderTargetWriteMask =
            D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        device.CreateGraphicsPipelineState(&desc)
    }
}

fn create_root_and_vs(
    device: &ID3D12Device,
    source: &str,
    name: PCSTR,
) -> windows::core::Result<(ID3D12RootSignature, ID3DBlob)> {
    let vs = compile_hlsl(source, name, s!("vs"), s!("vs_5_1"))?;
    // SAFETY: valid compiled DXBC blob containing embedded root signature.
    let root: ID3D12RootSignature = unsafe {
        let bytes = std::slice::from_raw_parts(vs.GetBufferPointer().cast::<u8>(), vs.GetBufferSize());
        device.CreateRootSignature(0, bytes)?
    };
    Ok((root, vs))
}

impl OrigPipelines {
    fn new(device: &ID3D12Device, format: DXGI_FORMAT) -> windows::core::Result<Self> {
        let (flow_root, flow_vs) = create_root_and_vs(device, FLOW_HLSL, s!("igpu_flow"))?;
        let flow_pso = create_pso_with_vs(
            device,
            &flow_root,
            &flow_vs,
            FLOW_HLSL,
            s!("igpu_flow"),
            s!("flow_ps"),
            DXGI_FORMAT_R16G16_FLOAT,
        )?;
        let (warp_root, warp_vs) = create_root_and_vs(device, WARP_HLSL, s!("igpu_warp"))?;
        let warp_pso = create_pso_with_vs(
            device,
            &warp_root,
            &warp_vs,
            WARP_HLSL,
            s!("igpu_warp"),
            s!("warp_ps"),
            format,
        )?;
        Ok(Self { flow_root, flow_pso, warp_root, warp_pso })
    }
}

impl HierPipelines {
    fn new(device: &ID3D12Device, format: DXGI_FORMAT) -> windows::core::Result<Self> {
        let (down_root, down_vs) = create_root_and_vs(device, DOWN_HLSL, s!("igpu_down"))?;
        let down_rgb_pso = create_pso_with_vs(
            device,
            &down_root,
            &down_vs,
            DOWN_HLSL,
            s!("igpu_down"),
            s!("down_rgb_ps"),
            DXGI_FORMAT_R8G8_UNORM,
        )?;
        let down_pyr_pso = create_pso_with_vs(
            device,
            &down_root,
            &down_vs,
            DOWN_HLSL,
            s!("igpu_down"),
            s!("down_pyr_ps"),
            DXGI_FORMAT_R8G8_UNORM,
        )?;
        let (hflow_root, hflow_vs) = create_root_and_vs(device, HFLOW_HLSL, s!("igpu_hflow"))?;
        let coarse_pso = create_pso_with_vs(
            device,
            &hflow_root,
            &hflow_vs,
            HFLOW_HLSL,
            s!("igpu_hflow"),
            s!("coarse_ps"),
            DXGI_FORMAT_R16G16_FLOAT,
        )?;
        let mid_pso = create_pso_with_vs(
            device,
            &hflow_root,
            &hflow_vs,
            HFLOW_HLSL,
            s!("igpu_hflow"),
            s!("mid_ps"),
            DXGI_FORMAT_R16G16_FLOAT,
        )?;
        let fine_pso = create_pso_with_vs(
            device,
            &hflow_root,
            &hflow_vs,
            HFLOW_HLSL,
            s!("igpu_hflow"),
            s!("fine_ps"),
            DXGI_FORMAT_R16G16_FLOAT,
        )?;
        let smooth_pso = create_pso_with_vs(
            device,
            &hflow_root,
            &hflow_vs,
            HFLOW_HLSL,
            s!("igpu_hflow"),
            s!("smooth_ps"),
            DXGI_FORMAT_R16G16_FLOAT,
        )?;
        let (warp_root, warp_vs) = create_root_and_vs(device, WARP_NEW_HLSL, s!("igpu_warp_new"))?;
        let warp_pso = create_pso_with_vs(
            device,
            &warp_root,
            &warp_vs,
            WARP_NEW_HLSL,
            s!("igpu_warp_new"),
            s!("warp_ps"),
            format,
        )?;
        Ok(Self {
            down_root,
            down_rgb_pso,
            down_pyr_pso,
            hflow_root,
            coarse_pso,
            mid_pso,
            fine_pso,
            smooth_pso,
            warp_root,
            warp_pso,
        })
    }
}

impl FgPipelines {
    fn new(device: &ID3D12Device, format: DXGI_FORMAT, hierarchical: bool) -> windows::core::Result<Self> {
        if hierarchical {
            Ok(Self { orig: None, hier: Some(HierPipelines::new(device, format)?) })
        } else {
            Ok(Self { orig: Some(OrigPipelines::new(device, format)?), hier: None })
        }
    }

    #[cfg(test)]
    fn new_all(device: &ID3D12Device, format: DXGI_FORMAT) -> windows::core::Result<Self> {
        Ok(Self {
            orig: Some(OrigPipelines::new(device, format)?),
            hier: Some(HierPipelines::new(device, format)?),
        })
    }

    fn rebuild_warp_for_format(&mut self, device: &ID3D12Device, format: DXGI_FORMAT) -> windows::core::Result<()> {
        if let Some(orig) = &mut self.orig {
            let (root, vs) = create_root_and_vs(device, WARP_HLSL, s!("igpu_warp"))?;
            let pso = create_pso_with_vs(device, &root, &vs, WARP_HLSL, s!("igpu_warp"), s!("warp_ps"), format)?;
            orig.warp_root = root;
            orig.warp_pso = pso;
        }
        if let Some(hier) = &mut self.hier {
            let (root, vs) = create_root_and_vs(device, WARP_NEW_HLSL, s!("igpu_warp_new"))?;
            let pso = create_pso_with_vs(device, &root, &vs, WARP_NEW_HLSL, s!("igpu_warp_new"), s!("warp_ps"), format)?;
            hier.warp_root = root;
            hier.warp_pso = pso;
        }
        Ok(())
    }
}

struct IgpuResources {
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    row_pitch: u32,
    upload: ID3D12Resource,
    upload_ptr: *mut u8,
    tex_a: ID3D12Resource,
    tex_b: ID3D12Resource,
    pyr_dims: [(u32, u32); PYR_LEVELS],
    pyr_a: Vec<ID3D12Resource>,
    pyr_b: Vec<ID3D12Resource>,
    hflow: Vec<ID3D12Resource>, // stage 0..5 => 1/64, 1/32, 1/16, 1/8, 1/4 raw
    flow_tex: ID3D12Resource,   // final 1/4 smoothed (or original)
    flow_w: u32,
    flow_h: u32,
    srv_heap: ID3D12DescriptorHeap,
    rtv_heap: ID3D12DescriptorHeap,
    backs: Vec<ID3D12Resource>,
    rtv_pyr_a_base: usize,
    rtv_pyr_b_base: usize,
    rtv_hflow_base: usize,
    /// Read back of the 1/32 flow level after each real frame: how far the
    /// whole picture moved (fast camera turns: no made frame, see `FAST_STAGE`).
    motion_rb: ID3D12Resource,
    motion_ptr: *const u8,
    motion_pitch: u32,
    motion_dims: (u32, u32),
}

/// Flow level read back for the fast-motion check (1 = 1/32 of the picture).
const FAST_STAGE: usize = 1;

/// `VICTORY_IGPU_FG_FAST_PX`: when half of the picture moved more than this many
/// output pixels between two real frames (a fast camera turn), the made frame is
/// left out and the real one shown: the flow cannot follow such a jump and the
/// made frame came out as a torn collage. 0 = always make frames. Default 48.
fn fast_motion_px() -> f32 {
    std::env::var("VICTORY_IGPU_FG_FAST_PX")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(48.0)
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = i32::from((h >> 10) & 0x1f);
    let frac = f32::from(h & 0x3ff);
    match exp {
        0 => sign * frac * (1.0 / 16_777_216.0),
        31 => sign * f32::INFINITY,
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}

struct IgpuWorker {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    swap_chain: IDXGISwapChain3,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    fence_val: u64,
    event: HANDLE,
    pipes: FgPipelines,
    hierarchical: bool,
    srv_step: usize,
    rtv_step: usize,
    res: IgpuResources,
    multiplier: u32,
    parity: usize,
    has_prev: bool,
    disp_since: Instant,
    disp_frames: u32,
    fast_px: f32,
    /// Median motion of the picture between the last two real frames, output pixels.
    motion_px: f32,
    fast_skipped: u32,
    fast_made: u32,
    fast_log: Instant,
}

fn build_igpu_resources_with_backs(
    device: &ID3D12Device,
    backs: Vec<ID3D12Resource>,
    srv_step: usize,
    rtv_step: usize,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
) -> anyhow::Result<IgpuResources> {
    let row_pitch = (width * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let upload_bytes = u64::from(row_pitch) * u64::from(height);
    let mut pyr_dims = [(1u32, 1u32); PYR_LEVELS];
    let (mut lw, mut lh) = (width, height);
    for slot in &mut pyr_dims {
        lw = lw.div_ceil(2).max(1);
        lh = lh.div_ceil(2).max(1);
        *slot = (lw, lh);
    }
    let (flow_w, flow_h) = pyr_dims[1]; // 1/4 res

    // SAFETY: valid D3D12 resource/heap creation on Intel device.
    unsafe {
        let up_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
        let up_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: upload_bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut up_opt: Option<ID3D12Resource> = None;
        device.CreateCommittedResource(
            &up_heap,
            D3D12_HEAP_FLAG_NONE,
            &up_desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut up_opt,
        )?;
        let upload = up_opt.ok_or_else(|| anyhow::anyhow!("missing upload buf"))?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut ptr))?;

        let def_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let make_tex = |w: u32, h: u32, fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, init: D3D12_RESOURCE_STATES| -> anyhow::Result<ID3D12Resource> {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(w),
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: fmt,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: flags,
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &desc, init, None, &mut r)?;
            Ok(r.ok_or_else(|| anyhow::anyhow!("missing texture"))?)
        };

        let tex_a = make_tex(width, height, format, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)?;
        let tex_b = make_tex(width, height, format, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)?;
        let mut pyr_a = Vec::with_capacity(PYR_LEVELS);
        let mut pyr_b = Vec::with_capacity(PYR_LEVELS);
        for &(pw, ph) in &pyr_dims {
            pyr_a.push(make_tex(
                pw,
                ph,
                DXGI_FORMAT_R8G8_UNORM,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )?);
            pyr_b.push(make_tex(
                pw,
                ph,
                DXGI_FORMAT_R8G8_UNORM,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )?);
        }
        let mut hflow = Vec::with_capacity(HFLOW_LEVELS);
        for stage in 0..HFLOW_LEVELS {
            let (fw, fh) = pyr_dims[PYR_LEVELS - 1 - stage];
            hflow.push(make_tex(
                fw,
                fh,
                DXGI_FORMAT_R16G16_FLOAT,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )?);
        }
        let flow_tex = make_tex(
            flow_w,
            flow_h,
            DXGI_FORMAT_R16G16_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        )?;

        let motion_dims = pyr_dims[PYR_LEVELS - 1 - FAST_STAGE];
        let motion_pitch = (motion_dims.0 * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let rb_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let rb_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(motion_pitch) * u64::from(motion_dims.1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut motion_rb: Option<ID3D12Resource> = None;
        device.CreateCommittedResource(&rb_heap, D3D12_HEAP_FLAG_NONE, &rb_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut motion_rb)?;
        let motion_rb = motion_rb.ok_or_else(|| anyhow::anyhow!("iGPU motion readback buffer"))?;
        let mut motion_map: *mut c_void = std::ptr::null_mut();
        motion_rb.Map(0, None, Some(&mut motion_map))?;
        // Zero motion until the first flow lands.
        std::ptr::write_bytes(motion_map.cast::<u8>(), 0, rb_desc.Width as usize);

        let num_backs = backs.len();
        let rtv_pyr_a_base = 1 + num_backs;
        let rtv_pyr_b_base = rtv_pyr_a_base + PYR_LEVELS;
        let rtv_hflow_base = rtv_pyr_b_base + PYR_LEVELS;
        let total_rtvs = (rtv_hflow_base + HFLOW_LEVELS) as u32;
        // SRV layout:
        //  0..3:   parity 0 [tex_a, tex_b, flow_tex]
        //  3..6:   parity 1 [tex_b, tex_a, flow_tex]
        //  6..12:  pyr A downsample sources [tex_a, pyr_a[0..5]]
        // 12..18:  pyr B downsample sources [tex_b, pyr_b[0..5]]
        // 18..68:  hierarchical flow 5-SRV tables (2 parities * 5 stages * 5 SRVs)
        // 68..73:  smooth 5-SRV table [hflow[4], dummy...]
        let total_srvs: u32 = 73;

        let srv_heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: total_srvs,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?;
        let rtv_heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            NumDescriptors: total_rtvs,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        })?;

        let srv_cpu = srv_heap.GetCPUDescriptorHandleForHeapStart();
        let make_srv = |slot: usize, res: &ID3D12Resource, fmt: DXGI_FORMAT| {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: fmt,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            };
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: srv_cpu.ptr + slot * srv_step };
            device.CreateShaderResourceView(Some(res), Some(&desc), handle);
        };
        // Parity 0: prev=A, curr=B, flow=flow_tex
        make_srv(0, &tex_a, format);
        make_srv(1, &tex_b, format);
        make_srv(2, &flow_tex, DXGI_FORMAT_R16G16_FLOAT);
        // Parity 1: prev=B, curr=A, flow=flow_tex
        make_srv(3, &tex_b, format);
        make_srv(4, &tex_a, format);
        make_srv(5, &flow_tex, DXGI_FORMAT_R16G16_FLOAT);
        // Pyramid downsample inputs
        make_srv(6, &tex_a, format);
        make_srv(12, &tex_b, format);
        for k in 0..(PYR_LEVELS - 1) {
            make_srv(7 + k, &pyr_a[k], DXGI_FORMAT_R8G8_UNORM);
            make_srv(13 + k, &pyr_b[k], DXGI_FORMAT_R8G8_UNORM);
        }
        // Hierarchical flow tables (5 SRVs per stage per parity)
        for parity in 0..2 {
            let (prev_p, curr_p) = if parity == 0 { (&pyr_a, &pyr_b) } else { (&pyr_b, &pyr_a) };
            for stage in 0..HFLOW_LEVELS {
                let base = 18 + (parity * HFLOW_LEVELS + stage) * 5;
                let pyr_idx = PYR_LEVELS - 1 - stage;
                let coarse = if stage == 0 { &flow_tex } else { &hflow[stage - 1] };
                make_srv(base, &prev_p[pyr_idx], DXGI_FORMAT_R8G8_UNORM);
                make_srv(base + 1, &curr_p[pyr_idx], DXGI_FORMAT_R8G8_UNORM);
                make_srv(base + 2, coarse, DXGI_FORMAT_R16G16_FLOAT);
                make_srv(base + 3, &prev_p[0], DXGI_FORMAT_R8G8_UNORM);
                make_srv(base + 4, &curr_p[0], DXGI_FORMAT_R8G8_UNORM);
            }
        }
        // Smooth pass table: t0 = hflow[4] (1/4 raw flow), t1..t4 = harmless live PSR resources
        make_srv(68, &hflow[HFLOW_LEVELS - 1], DXGI_FORMAT_R16G16_FLOAT);
        for k in 1..5 {
            make_srv(68 + k, &pyr_a[0], DXGI_FORMAT_R8G8_UNORM);
        }

        let rtv_cpu = rtv_heap.GetCPUDescriptorHandleForHeapStart();
        let make_rtv = |slot: usize, res: &ID3D12Resource| {
            let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_cpu.ptr + slot * rtv_step };
            device.CreateRenderTargetView(Some(res), None, at);
        };
        make_rtv(0, &flow_tex);
        for (bi, back) in backs.iter().enumerate() {
            make_rtv(1 + bi, back);
        }
        for k in 0..PYR_LEVELS {
            make_rtv(rtv_pyr_a_base + k, &pyr_a[k]);
            make_rtv(rtv_pyr_b_base + k, &pyr_b[k]);
        }
        for stage in 0..HFLOW_LEVELS {
            make_rtv(rtv_hflow_base + stage, &hflow[stage]);
        }

        Ok(IgpuResources {
            width,
            height,
            format,
            row_pitch,
            upload,
            upload_ptr: ptr.cast(),
            tex_a,
            tex_b,
            pyr_dims,
            pyr_a,
            pyr_b,
            hflow,
            flow_tex,
            flow_w,
            flow_h,
            srv_heap,
            rtv_heap,
            backs,
            rtv_pyr_a_base,
            rtv_pyr_b_base,
            rtv_hflow_base,
            motion_rb,
            motion_ptr: motion_map.cast::<u8>().cast_const(),
            motion_pitch,
            motion_dims,
        })
    }
}

fn build_igpu_resources(
    device: &ID3D12Device,
    swap_chain: &IDXGISwapChain3,
    srv_step: usize,
    rtv_step: usize,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
) -> anyhow::Result<IgpuResources> {
    let mut backs = Vec::with_capacity(BUFFERS as usize);
    // SAFETY: valid swap chain buffers.
    unsafe {
        for bi in 0..BUFFERS {
            backs.push(swap_chain.GetBuffer(bi)?);
        }
    }
    build_igpu_resources_with_backs(device, backs, srv_step, rtv_step, width, height, format)
}

unsafe fn set_viewport_scissor(list: &ID3D12GraphicsCommandList, w: u32, h: u32) {
    // SAFETY: caller ensures open command list.
    unsafe {
        list.RSSetViewports(&[D3D12_VIEWPORT {
            Width: w as f32,
            Height: h as f32,
            MaxDepth: 1.0,
            ..Default::default()
        }]);
        list.RSSetScissorRects(&[RECT {
            left: 0,
            top: 0,
            right: w as i32,
            bottom: h as i32,
        }]);
    }
}

/// Records upload of `res.upload` into `curr_tex` (`parity == 0 => tex_b`, `parity == 1 => tex_a`)
/// plus optional pyramid build and optical flow estimation (`hierarchical = true` vs Simo's original).
unsafe fn record_upload_and_flow(
    list: &ID3D12GraphicsCommandList,
    pipes: &FgPipelines,
    res: &IgpuResources,
    srv_step: usize,
    rtv_step: usize,
    parity: usize,
    has_prev: bool,
    hierarchical: bool,
) {
    // SAFETY: caller ensures open list, idle resources, and valid mapped upload contents.
    unsafe {
        let curr_is_b = parity == 0;
        let curr_tex = if curr_is_b { &res.tex_b } else { &res.tex_a };

        list.ResourceBarrier(&[transition(
            curr_tex,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&res.upload),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: res.format,
                        Width: res.width,
                        Height: res.height,
                        Depth: 1,
                        RowPitch: res.row_pitch,
                    },
                },
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(curr_tex),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        list.ResourceBarrier(&[transition(
            curr_tex,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        )]);

        list.SetDescriptorHeaps(&[Some(res.srv_heap.clone())]);
        list.IASetPrimitiveTopology(
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        );
        let srv_start = res.srv_heap.GetGPUDescriptorHandleForHeapStart();
        let rtv_start = res.rtv_heap.GetCPUDescriptorHandleForHeapStart();
        let srv_at = |slot: usize| D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: srv_start.ptr + (slot * srv_step) as u64,
        };
        let rtv_at = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: rtv_start.ptr + slot * rtv_step,
        };

        if !hierarchical {
            if !has_prev {
                return;
            }
            let Some(orig) = &pipes.orig else {
                return;
            };
            list.ResourceBarrier(&[transition(
                &res.flow_tex,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
            let rtv = rtv_at(0);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.SetGraphicsRootSignature(&orig.flow_root);
            list.SetPipelineState(&orig.flow_pso);
            let c = [1.0f32 / res.width as f32, 1.0f32 / res.height as f32, 0.0, 0.0];
            list.SetGraphicsRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
            list.SetGraphicsRootDescriptorTable(1, srv_at(parity * 3));
            set_viewport_scissor(list, res.flow_w, res.flow_h);
            list.DrawInstanced(3, 1, 0, 0);
            list.ResourceBarrier(&[transition(
                &res.flow_tex,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )]);
            return;
        }

        let Some(hier) = &pipes.hier else {
            return;
        };

        // 1) Always build the 6-level luma+chroma pyramid for `curr` so `prev`'s pyramid
        //    is ready on the next real frame without rebuilding it.
        let curr_pyr = if curr_is_b { &res.pyr_b } else { &res.pyr_a };
        let rtv_base = if curr_is_b { res.rtv_pyr_b_base } else { res.rtv_pyr_a_base };
        let srv_base = if curr_is_b { 12usize } else { 6usize };
        list.SetGraphicsRootSignature(&hier.down_root);
        let (mut src_w, mut src_h) = (res.width, res.height);
        for lvl in 0..PYR_LEVELS {
            let (dst_w, dst_h) = res.pyr_dims[lvl];
            list.ResourceBarrier(&[transition(
                &curr_pyr[lvl],
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
            let rtv = rtv_at(rtv_base + lvl);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.SetPipelineState(if lvl == 0 { &hier.down_rgb_pso } else { &hier.down_pyr_pso });
            let c = [1.0f32 / src_w as f32, 1.0f32 / src_h as f32, 0.0, 0.0];
            list.SetGraphicsRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
            list.SetGraphicsRootDescriptorTable(1, srv_at(srv_base + lvl));
            set_viewport_scissor(list, dst_w, dst_h);
            list.DrawInstanced(3, 1, 0, 0);
            list.ResourceBarrier(&[transition(
                &curr_pyr[lvl],
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )]);
            src_w = dst_w;
            src_h = dst_h;
        }

        if !has_prev {
            return;
        }

        // 2) Coarse-to-fine hierarchical optical flow: 1/64 -> 1/32 -> 1/16 -> 1/8 -> 1/4.
        list.SetGraphicsRootSignature(&hier.hflow_root);
        let (fine_w, fine_h) = res.pyr_dims[0]; // 1/2 res for fine pass
        for stage in 0..HFLOW_LEVELS {
            let pyr_idx = PYR_LEVELS - 1 - stage;
            let (fw, fh) = res.pyr_dims[pyr_idx];
            let (cw, ch) = if stage == 0 { (fw, fh) } else { res.pyr_dims[pyr_idx + 1] };
            let target = &res.hflow[stage];
            list.ResourceBarrier(&[transition(
                target,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
            let rtv = rtv_at(res.rtv_hflow_base + stage);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            let (pso, mode) = match stage {
                0 => (&hier.coarse_pso, 0.0f32),
                1 => (&hier.mid_pso, 2.0f32), // 1/32: coarse seeds + +-4x+-2 zero search + sep refine
                2 => (&hier.mid_pso, 1.0f32), // 1/16: coarse seeds + sep refine
                3 => (&hier.mid_pso, 0.0f32), // 1/8:  coarse seeds + sep refine
                _ => (&hier.fine_pso, 0.0f32), // 1/4: coarse seeds + +-4/+-2/+-1 px + parabolic sub-px
            };
            list.SetPipelineState(pso);
            let c = [
                1.0f32 / fw as f32,
                1.0f32 / fh as f32,
                1.0f32 / cw as f32,
                1.0f32 / ch as f32,
                1.0f32 / fine_w as f32,
                1.0f32 / fine_h as f32,
                mode,
                0.0,
            ];
            list.SetGraphicsRoot32BitConstants(0, 8, c.as_ptr().cast(), 0);
            let table_slot = 18 + (parity * HFLOW_LEVELS + stage) * 5;
            list.SetGraphicsRootDescriptorTable(1, srv_at(table_slot));
            set_viewport_scissor(list, fw, fh);
            list.DrawInstanced(3, 1, 0, 0);
            list.ResourceBarrier(&[transition(
                target,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )]);
        }

        // 3) 3x3 median + edge-preserving smooth into final `flow_tex` (1/4 res).
        list.ResourceBarrier(&[transition(
            &res.flow_tex,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        )]);
        let rtv = rtv_at(0);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.SetPipelineState(&hier.smooth_pso);
        let c = [1.0f32 / res.flow_w as f32, 1.0f32 / res.flow_h as f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        list.SetGraphicsRoot32BitConstants(0, 8, c.as_ptr().cast(), 0);
        list.SetGraphicsRootDescriptorTable(1, srv_at(68));
        set_viewport_scissor(list, res.flow_w, res.flow_h);
        list.DrawInstanced(3, 1, 0, 0);
        list.ResourceBarrier(&[transition(
            &res.flow_tex,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        )]);

        // 4) The coarse flow to the CPU for the fast-motion check (~4 KiB).
        let coarse = &res.hflow[FAST_STAGE];
        list.ResourceBarrier(&[transition(
            coarse,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&res.motion_rb),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R16G16_FLOAT,
                        Width: res.motion_dims.0,
                        Height: res.motion_dims.1,
                        Depth: 1,
                        RowPitch: res.motion_pitch,
                    },
                },
            },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(coarse),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        list.ResourceBarrier(&[transition(
            coarse,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        )]);
    }
}

/// Records the warp draw into `res.backs[back_idx]` (caller transitions `back` before/after).
unsafe fn record_warp_draw(
    list: &ID3D12GraphicsCommandList,
    pipes: &FgPipelines,
    res: &IgpuResources,
    srv_step: usize,
    rtv_step: usize,
    parity: usize,
    back_idx: usize,
    t: f32,
    hud_rect: [u32; 4],
    hierarchical: bool,
) {
    // SAFETY: caller ensures open list and `backs[back_idx]` in `RENDER_TARGET`.
    unsafe {
        let mut rtv = res.rtv_heap.GetCPUDescriptorHandleForHeapStart();
        rtv.ptr += (1 + back_idx) * rtv_step;
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.SetDescriptorHeaps(&[Some(res.srv_heap.clone())]);
        let hud_x1 = if hud_rect[2] > 0 {
            (hud_rect[2] + 4) as f32 / res.width as f32
        } else {
            0.0
        };
        let hud_y1 = if hud_rect[3] > 0 {
            (hud_rect[3] + 4) as f32 / res.height as f32
        } else {
            0.0
        };
        if hierarchical {
            let Some(hier) = &pipes.hier else {
                return;
            };
            list.SetGraphicsRootSignature(&hier.warp_root);
            list.SetPipelineState(&hier.warp_pso);
            let c = [
                t,
                hud_x1,
                hud_y1,
                1.0f32 / res.flow_w as f32,
                1.0f32 / res.flow_h as f32,
                MAX_FLOW_UV_X,
                MAX_FLOW_UV_Y,
                0.0,
            ];
            list.SetGraphicsRoot32BitConstants(0, 8, c.as_ptr().cast(), 0);
        } else {
            let Some(orig) = &pipes.orig else {
                return;
            };
            list.SetGraphicsRootSignature(&orig.warp_root);
            list.SetPipelineState(&orig.warp_pso);
            let c = [t, hud_x1, hud_y1, 1.0f32 / res.flow_w as f32];
            list.SetGraphicsRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
        }
        let mut srv_gpu = res.srv_heap.GetGPUDescriptorHandleForHeapStart();
        srv_gpu.ptr += (parity * 3 * srv_step) as u64;
        list.SetGraphicsRootDescriptorTable(1, srv_gpu);
        list.IASetPrimitiveTopology(
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        );
        set_viewport_scissor(list, res.width, res.height);
        list.DrawInstanced(3, 1, 0, 0);
    }
}

impl IgpuWorker {
    fn from_prepared(
        mut prepared: PreparedIgpu,
        hwnd: HWND,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> anyhow::Result<Self> {
        // SAFETY: valid pre-built Intel D3D12 device/queue, HWND, and swap-chain creation.
        unsafe {
            let device = prepared.device;
            let queue = prepared.queue;
            if prepared.format != format {
                prepared.pipes.rebuild_warp_for_format(&device, format)?;
            }
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            let swap_chain = factory
                .CreateSwapChainForHwnd(&queue, hwnd, &sc_desc, None, None)?
                .cast::<IDXGISwapChain3>()?;

            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            list.Close()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            let srv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let rtv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let res = build_igpu_resources(&device, &swap_chain, srv_step, rtv_step, width, height, format)?;

            Ok(IgpuWorker {
                device,
                queue,
                swap_chain,
                alloc,
                list,
                fence,
                fence_val: 0,
                event,
                pipes: prepared.pipes,
                hierarchical: prepared.hierarchical,
                srv_step,
                rtv_step,
                res,
                multiplier: prepared.multiplier,
                parity: 0,
                has_prev: false,
                disp_since: Instant::now(),
                disp_frames: 0,
                fast_px: fast_motion_px(),
                motion_px: 0.0,
                fast_skipped: 0,
                fast_made: 0,
                fast_log: Instant::now(),
            })
        }
    }

    fn execute_and_wait(&mut self) {
        // SAFETY: command list was recorded on this thread.
        unsafe {
            let _ = self.list.Close();
            self.queue.ExecuteCommandLists(&[Some(self.list.cast::<ID3D12CommandList>().unwrap())]);
            self.fence_val += 1;
            let _ = self.queue.Signal(&self.fence, self.fence_val);
            if self.fence.GetCompletedValue() < self.fence_val
                && self.fence.SetEventOnCompletion(self.fence_val, self.event).is_ok()
            {
                let _ = WaitForSingleObject(self.event, INFINITE);
            }
        }
    }

    fn handle_resize(&mut self, width: u32, height: u32, format: DXGI_FORMAT) -> anyhow::Result<()> {
        if (self.res.width, self.res.height, self.res.format) == (width, height, format) {
            return Ok(());
        }
        self.res.backs.clear();
        // SAFETY: all prior work waited before ResizeBuffers.
        unsafe {
            self.swap_chain.ResizeBuffers(BUFFERS, width, height, format, DXGI_SWAP_CHAIN_FLAG(0))?;
            if self.res.format != format {
                self.pipes.rebuild_warp_for_format(&self.device, format)?;
            }
        }
        self.res = build_igpu_resources(
            &self.device,
            &self.swap_chain,
            self.srv_step,
            self.rtv_step,
            width,
            height,
            format,
        )?;
        self.has_prev = false;
        Ok(())
    }

    fn upload_and_estimate_flow(&mut self, pkt: &FramePacket) {
        let len = (pkt.row_pitch as usize * pkt.height as usize).min(self.res.row_pitch as usize * self.res.height as usize);
        // SAFETY: mapped upload buffer fits frame size cleanly.
        unsafe {
            std::ptr::copy_nonoverlapping(pkt.bytes.as_ptr(), self.res.upload_ptr, len);
            let _ = self.alloc.Reset();
            let _ = self.list.Reset(&self.alloc, None);
            // Flip parity so `curr` becomes previous and the newly uploaded slot becomes `curr`.
            self.parity ^= 1;
            record_upload_and_flow(
                &self.list,
                &self.pipes,
                &self.res,
                self.srv_step,
                self.rtv_step,
                self.parity,
                self.has_prev,
                self.hierarchical,
            );
        }
        self.execute_and_wait();
        if self.hierarchical && self.has_prev {
            self.motion_px = self.read_motion_px();
        }
    }

    /// Median length of the coarse flow, in output pixels (the flow is in UV).
    fn read_motion_px(&self) -> f32 {
        let (w, h) = self.res.motion_dims;
        let (sw, sh) = (self.res.width as f32, self.res.height as f32);
        let mut lens = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            // SAFETY: mapped readback buffer of `motion_pitch * h` bytes, written by the waited copy.
            let row = unsafe {
                std::slice::from_raw_parts(
                    self.res.motion_ptr.add((y * self.res.motion_pitch) as usize).cast::<u16>(),
                    (w * 2) as usize,
                )
            };
            for x in 0..w as usize {
                let (u, v) = (f16_to_f32(row[2 * x]) * sw, f16_to_f32(row[2 * x + 1]) * sh);
                let l = (u * u + v * v).sqrt();
                if l.is_finite() {
                    lens.push(l);
                }
            }
        }
        if lens.is_empty() {
            return 0.0;
        }
        let mid = lens.len() / 2;
        *lens.select_nth_unstable_by(mid, f32::total_cmp).1
    }

    fn present_frame(&mut self, t: f32, hud_rect: [u32; 4]) {
        // SAFETY: valid iGPU swapchain backbuffer and warp pipeline.
        unsafe {
            let idx = self.swap_chain.GetCurrentBackBufferIndex() as usize;
            let back = &self.res.backs[idx];
            let _ = self.alloc.Reset();
            let _ = self.list.Reset(&self.alloc, None);
            self.list.ResourceBarrier(&[transition(
                back,
                D3D12_RESOURCE_STATE_PRESENT,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
            record_warp_draw(
                &self.list,
                &self.pipes,
                &self.res,
                self.srv_step,
                self.rtv_step,
                self.parity,
                idx,
                t,
                hud_rect,
                self.hierarchical,
            );
            self.list.ResourceBarrier(&[transition(
                back,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PRESENT,
            )]);
        }
        self.execute_and_wait();
        // SAFETY: valid DXGI swapchain.
        unsafe {
            if self.swap_chain.Present(0, DXGI_PRESENT(0)).is_ok() {
                self.disp_frames += 1;
                let elapsed = self.disp_since.elapsed();
                if elapsed >= Duration::from_millis(450) {
                    let fps = f64::from(self.disp_frames) / elapsed.as_secs_f64();
                    DISPLAY_FPS_X10.store(
                        (fps * 10.0).round().clamp(1.0, 9999.0) as u32,
                        Ordering::Relaxed,
                    );
                    self.disp_since = Instant::now();
                    self.disp_frames = 0;
                }
            }
        }
    }

    fn run(&mut self, shared: Arc<(Mutex<SharedState>, Condvar)>) {
        let mut ewma_dt = Duration::from_millis(140);
        let mut last_arrival: Option<Instant> = None;
        loop {
            let (pkt, resize, stopped) = {
                let (mtx, cv) = &*shared;
                let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                while st.latest.is_none() && st.resize.is_none() && !st.stopped {
                    st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
                (st.latest.take(), st.resize.take(), st.stopped)
            };
            if stopped {
                break;
            }
            if let Some((w, h, f)) = resize {
                if let Err(e) = self.handle_resize(w, h, f) {
                    tracing::warn!(%e, "iGPU swap chain resize failed");
                }
            }
            let Some(pkt) = pkt else { continue };
            if (pkt.width, pkt.height, pkt.format) != (self.res.width, self.res.height, self.res.format) {
                if let Err(e) = self.handle_resize(pkt.width, pkt.height, pkt.format) {
                    tracing::warn!(%e, "iGPU swap chain match-resize failed");
                    let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                    st.recycle = Some(pkt.bytes);
                    continue;
                }
            }

            let now = Instant::now();
            if let Some(prev) = last_arrival {
                let dt = now.duration_since(prev).clamp(Duration::from_millis(16), Duration::from_millis(300));
                ewma_dt = Duration::from_secs_f64(ewma_dt.as_secs_f64() * 0.7 + dt.as_secs_f64() * 0.3);
            }
            last_arrival = Some(now);

            let hud_rect = pkt.hud_rect;
            self.upload_and_estimate_flow(&pkt);
            {
                let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                st.recycle = Some(pkt.bytes);
            }

            if !self.has_prev {
                self.present_frame(1.0, hud_rect);
                self.has_prev = true;
                continue;
            }

            let multiplier = match LIVE_MULTIPLIER.load(Ordering::Relaxed) {
                0 => self.multiplier,
                asked => asked.min(self.multiplier),
            };
            let step_wait = (ewma_dt / multiplier).min(Duration::from_millis(140));
            // A fast camera turn: the real frame alone (see `fast_motion_px`).
            let fast = self.fast_px > 0.0 && self.motion_px > self.fast_px;
            if multiplier > 1 {
                if fast {
                    self.fast_skipped += 1;
                } else {
                    self.fast_made += 1;
                }
            }
            if self.fast_log.elapsed() >= Duration::from_secs(10) {
                if self.fast_skipped > 0 {
                    tracing::info!(skipped = self.fast_skipped, made = self.fast_made, limit_px = self.fast_px,
                        last_motion_px = self.motion_px, "iGPU FG: fast turns shown as real frames only");
                }
                self.fast_skipped = 0;
                self.fast_made = 0;
                self.fast_log = Instant::now();
            }
            let multiplier = if fast { 1 } else { multiplier };
            for step in 1..multiplier {
                let t = step as f32 / multiplier as f32;
                self.present_frame(t, hud_rect);
                let (mtx, cv) = &*shared;
                let st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                if st.latest.is_some() || st.stopped {
                    break;
                }
                let (guard, _) = cv.wait_timeout(st, step_wait).unwrap_or_else(|e| e.into_inner());
                if guard.latest.is_some() || guard.stopped {
                    break;
                }
            }
            self.present_frame(1.0, hud_rect);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn igpu_fg_switch_parses_and_clamps() {
        assert_eq!(parse_multiplier(None), 0);
        assert_eq!(parse_multiplier(Some("0")), 0);
        assert_eq!(parse_multiplier(Some("1")), 0);
        assert_eq!(parse_multiplier(Some("2")), 2);
        assert_eq!(parse_multiplier(Some(" 3 ")), 3);
        assert_eq!(parse_multiplier(Some("6")), 3);
        assert!(parse_flow_mode(None));
        assert!(parse_flow_mode(Some("1")));
        assert!(!parse_flow_mode(Some("0")));
        let (est_flow, est_warp) = estimate_uhd630_budget_ms(1280, 720, true);
        assert!(est_flow <= 8.0, "estimated flow {est_flow:.2} ms > 8 ms");
        assert!(est_warp <= 4.0, "estimated warp {est_warp:.2} ms > 4 ms");
    }

    #[test]
    fn flow_and_warp_shaders_compile() {
        let cases: &[(&str, &str, PCSTR, PCSTR, PCSTR)] = &[
            ("orig_flow_vs", FLOW_HLSL, s!("igpu_flow"), s!("vs"), s!("vs_5_1")),
            ("orig_flow_ps", FLOW_HLSL, s!("igpu_flow"), s!("flow_ps"), s!("ps_5_1")),
            ("orig_warp_vs", WARP_HLSL, s!("igpu_warp"), s!("vs"), s!("vs_5_1")),
            ("orig_warp_ps", WARP_HLSL, s!("igpu_warp"), s!("warp_ps"), s!("ps_5_1")),
            ("down_vs", DOWN_HLSL, s!("igpu_down"), s!("vs"), s!("vs_5_1")),
            ("down_rgb_ps", DOWN_HLSL, s!("igpu_down"), s!("down_rgb_ps"), s!("ps_5_1")),
            ("down_pyr_ps", DOWN_HLSL, s!("igpu_down"), s!("down_pyr_ps"), s!("ps_5_1")),
            ("hflow_vs", HFLOW_HLSL, s!("igpu_hflow"), s!("vs"), s!("vs_5_1")),
            ("coarse_ps", HFLOW_HLSL, s!("igpu_hflow"), s!("coarse_ps"), s!("ps_5_1")),
            ("mid_ps", HFLOW_HLSL, s!("igpu_hflow"), s!("mid_ps"), s!("ps_5_1")),
            ("fine_ps", HFLOW_HLSL, s!("igpu_hflow"), s!("fine_ps"), s!("ps_5_1")),
            ("smooth_ps", HFLOW_HLSL, s!("igpu_hflow"), s!("smooth_ps"), s!("ps_5_1")),
            ("new_warp_vs", WARP_NEW_HLSL, s!("igpu_warp_new"), s!("vs"), s!("vs_5_1")),
            ("new_warp_ps", WARP_NEW_HLSL, s!("igpu_warp_new"), s!("warp_ps"), s!("ps_5_1")),
        ];
        let mut total_ms = 0.0;
        let mut hier_ms = 0.0;
        for &(label, src, name, entry, target) in cases {
            let t0 = Instant::now();
            compile_hlsl(src, name, entry, target).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            total_ms += ms;
            if !label.starts_with("orig_") {
                hier_ms += ms;
            }
            eprintln!("D3DCompile {label:<14}: {ms:7.2} ms");
        }
        eprintln!("D3DCompile total (all 14): {total_ms:.2} ms | active hierarchical (10): {hier_ms:.2} ms");
    }

    fn f16_to_f32(bits: u16) -> f32 {
        let sign = u32::from((bits >> 15) & 1) << 31;
        let exp = u32::from((bits >> 10) & 0x1f);
        let frac = u32::from(bits & 0x3ff);
        if exp == 0 {
            if frac == 0 {
                return f32::from_bits(sign);
            }
            let mut f = frac;
            let mut e = 127i32 - 14;
            while (f & 0x400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            return f32::from_bits(sign | ((e as u32) << 23) | (f << 13));
        }
        if exp == 31 {
            return f32::from_bits(sign | (0xff << 23) | (frac << 13));
        }
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (frac << 13))
    }

    fn select_intel_test_adapter() -> Option<(IDXGIAdapter1, String)> {
        // SAFETY: plain DXGI enumeration.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let mut best: Option<(u32, IDXGIAdapter1, String)> = None;
            let mut i = 0u32;
            while let Ok(adapter) = factory.EnumAdapters1(i) {
                i += 1;
                let Ok(desc) = adapter.GetDesc1() else { continue };
                if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                    continue;
                }
                let name = String::from_utf16_lossy(&desc.Description)
                    .trim_end_matches('\0')
                    .to_owned();
                let prio = if desc.VendorId == 0x8086 { 2 } else { 1 };
                if best.as_ref().is_none_or(|(p, ..)| prio > *p) {
                    best = Some((prio, adapter, name));
                }
            }
            best.map(|(_, a, n)| (a, n))
        }
    }

    /// Rich multi-frequency non-periodic textured scene (smooth + medium + sharp features)
    /// evaluated at continuous world coordinates `(wx, wy)`.
    fn sample_bg(wx: f32, wy: f32) -> [u8; 4] {
        let cell_x = (wx / 48.0).floor() as i32;
        let cell_y = (wy / 48.0).floor() as i32;
        let mut h = (cell_x.wrapping_mul(374_761_393))
            .wrapping_add(cell_y.wrapping_mul(668_265_263)) as u32;
        h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        h ^= h >> 16;
        let b_r = ((h & 0xff) as f32) / 255.0;
        let b_g = (((h >> 8) & 0xff) as f32) / 255.0;
        let b_b = (((h >> 16) & 0xff) as f32) / 255.0;
        let fx = (wx / 48.0).fract().abs();
        let fy = (wy / 48.0).fract().abs();
        let border = if fx < 0.08 || fy < 0.08 { 0.35 } else { 1.0 };
        let w1 = 0.5 + 0.5 * (wx * 0.017 + wy * 0.011).sin();
        let w2 = 0.5 + 0.5 * (wx * 0.073 - wy * 0.059 + (wx * 0.009).cos() * 2.0).sin();
        let w3 = 0.5 + 0.5 * (wx * 0.21 + wy * 0.19).cos();
        let r = ((0.45 * b_r + 0.25 * w1 + 0.20 * w2 + 0.10 * w3) * border).clamp(0.0, 1.0);
        let g = ((0.45 * b_g + 0.25 * (1.0 - w1) + 0.20 * w3 + 0.10 * w2) * border).clamp(0.0, 1.0);
        let b = ((0.45 * b_b + 0.25 * w2 + 0.20 * w1 + 0.10 * (1.0 - w3)) * border).clamp(0.0, 1.0);
        [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8, 255]
    }

    /// Distinct high-contrast textured foreground object evaluated in local `(lx, ly)`.
    fn sample_obj(lx: f32, ly: f32) -> [u8; 4] {
        let diag = (lx * 0.18 + ly * 0.14).sin() * 0.5 + 0.5;
        let grid = if ((lx as i32 / 16) + (ly as i32 / 16)) & 1 == 0 { 1.0 } else { 0.45 };
        let ring = ((lx - 90.0).hypot(ly - 70.0) * 0.22).cos() * 0.5 + 0.5;
        let r = (0.75 * grid + 0.25 * ring).clamp(0.0, 1.0);
        let g = (0.20 + 0.65 * diag * grid).clamp(0.0, 1.0);
        let b = (0.15 + 0.55 * (1.0 - ring)).clamp(0.0, 1.0);
        [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8, 255]
    }

    struct Canvas {
        w: u32,
        ox: i32,
        oy: i32,
        data: Vec<u8>,
    }

    impl Canvas {
        fn build(w: u32, h: u32, ox: i32, oy: i32) -> Self {
            let mut data = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                let row = (y * w * 4) as usize;
                let wy = (y as i32 - oy) as f32;
                for x in 0..w {
                    let wx = (x as i32 - ox) as f32;
                    let p = sample_bg(wx, wy);
                    let at = row + (x * 4) as usize;
                    data[at..at + 4].copy_from_slice(&p);
                }
            }
            Self { w, ox, oy, data }
        }

        fn crop(&self, w: u32, h: u32, pitch: u32, shift_x: i32, shift_y: i32) -> Vec<u8> {
            let mut buf = vec![0u8; pitch as usize * h as usize];
            let sx = (self.ox - shift_x) as usize;
            let sy = (self.oy - shift_y) as usize;
            let row_bytes = (w * 4) as usize;
            for y in 0..h as usize {
                let src_at = ((sy + y) * self.w as usize + sx) * 4;
                let dst_at = y * pitch as usize;
                buf[dst_at..dst_at + row_bytes].copy_from_slice(&self.data[src_at..src_at + row_bytes]);
            }
            buf
        }
    }

    fn render_moving_obj_frame(
        bg: &[u8],
        w: u32,
        h: u32,
        pitch: u32,
        obj_x0: u32,
        obj_y0: u32,
        obj_w: u32,
        obj_h: u32,
    ) -> Vec<u8> {
        let mut buf = bg.to_vec();
        for ly in 0..obj_h {
            let y = obj_y0 + ly;
            if y >= h {
                continue;
            }
            let row = y as usize * pitch as usize;
            for lx in 0..obj_w {
                let x = obj_x0 + lx;
                if x >= w {
                    continue;
                }
                let p = sample_obj(lx as f32, ly as f32);
                let at = row + x as usize * 4;
                buf[at..at + 4].copy_from_slice(&p);
            }
        }
        buf
    }

    fn psnr_region(got: &[u8], gt: &[u8], pitch: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> f64 {
        let mut sse = 0.0f64;
        let mut count = 0u64;
        for y in y0..y1 {
            let row = y as usize * pitch as usize;
            for x in x0..x1 {
                let at = row + x as usize * 4;
                for c in 0..3 {
                    let d = f64::from(got[at + c]) - f64::from(gt[at + c]);
                    sse += d * d;
                }
                count += 3;
            }
        }
        let mse = sse / count.max(1) as f64;
        if mse < 1e-12 {
            99.9
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }

    struct OfflineHarness {
        queue: ID3D12CommandQueue,
        alloc: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        fence_val: u64,
        event: HANDLE,
        pipes: FgPipelines,
        res: IgpuResources,
        srv_step: usize,
        rtv_step: usize,
        out_rb: ID3D12Resource,
        out_rb_ptr: *const u8,
        out_pitch: u32,
        flow_rb: ID3D12Resource,
        flow_rb_ptr: *const u8,
        flow_pitch: u32,
        parity: usize,
    }

    impl OfflineHarness {
        fn new(adapter: &IDXGIAdapter1, w: u32, h: u32) -> Self {
            let fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
            // SAFETY: standalone offline test device and resources.
            unsafe {
                let mut dev_opt: Option<ID3D12Device> = None;
                D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &mut dev_opt).unwrap();
                let device = dev_opt.unwrap();
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .unwrap();
                let alloc: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                    .unwrap();
                list.Close().unwrap();
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                let event = CreateEventW(None, false, false, None).unwrap();
                let pipes = FgPipelines::new_all(&device, fmt).unwrap();
                let srv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
                let rtv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;

                let def_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let out_desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(w),
                    Height: h,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: fmt,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                };
                let mut out_opt: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &def_heap,
                        D3D12_HEAP_FLAG_NONE,
                        &out_desc,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        None,
                        &mut out_opt,
                    )
                    .unwrap();
                let out_tex = out_opt.unwrap();
                let res = build_igpu_resources_with_backs(&device, vec![out_tex], srv_step, rtv_step, w, h, fmt).unwrap();

                let make_rb = |bytes: u64| -> (ID3D12Resource, *const u8) {
                    let rb_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                    let rb_desc = D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: bytes,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    };
                    let mut r: Option<ID3D12Resource> = None;
                    device
                        .CreateCommittedResource(
                            &rb_heap,
                            D3D12_HEAP_FLAG_NONE,
                            &rb_desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut r,
                        )
                        .unwrap();
                    let buf = r.unwrap();
                    let mut p: *mut c_void = std::ptr::null_mut();
                    buf.Map(0, None, Some(&mut p)).unwrap();
                    (buf, p.cast())
                };

                let out_pitch = (w * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
                let (out_rb, out_rb_ptr) = make_rb(u64::from(out_pitch) * u64::from(h));
                let flow_pitch = (res.flow_w * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
                let (flow_rb, flow_rb_ptr) = make_rb(u64::from(flow_pitch) * u64::from(res.flow_h));

                Self {
                    queue,
                    alloc,
                    list,
                    fence,
                    fence_val: 0,
                    event,
                    pipes,
                    res,
                    srv_step,
                    rtv_step,
                    out_rb,
                    out_rb_ptr,
                    out_pitch,
                    flow_rb,
                    flow_rb_ptr,
                    flow_pitch,
                    parity: 0,
                }
            }
        }

        fn submit_and_wait(&mut self) -> f64 {
            let t0 = Instant::now();
            // SAFETY: open command list recorded by this harness.
            unsafe {
                self.list.Close().unwrap();
                self.queue.ExecuteCommandLists(&[Some(self.list.cast::<ID3D12CommandList>().unwrap())]);
                self.fence_val += 1;
                self.queue.Signal(&self.fence, self.fence_val).unwrap();
                if self.fence.GetCompletedValue() < self.fence_val {
                    self.fence.SetEventOnCompletion(self.fence_val, self.event).unwrap();
                    WaitForSingleObject(self.event, INFINITE);
                }
            }
            t0.elapsed().as_secs_f64() * 1000.0
        }

        fn run_pair(
            &mut self,
            prev: &[u8],
            curr: &[u8],
            t: f32,
            hierarchical: bool,
        ) -> (Vec<[f32; 2]>, Vec<u8>, f64, f64) {
            let frame_bytes = self.res.row_pitch as usize * self.res.height as usize;
            // SAFETY: upload buffer & resources belong to this harness and are idle between waits.
            unsafe {
                // Frame 0 (prev): upload + build pyramid only.
                std::ptr::copy_nonoverlapping(prev.as_ptr(), self.res.upload_ptr, frame_bytes);
                self.alloc.Reset().unwrap();
                self.list.Reset(&self.alloc, None).unwrap();
                self.parity ^= 1;
                record_upload_and_flow(
                    &self.list,
                    &self.pipes,
                    &self.res,
                    self.srv_step,
                    self.rtv_step,
                    self.parity,
                    false,
                    hierarchical,
                );
                self.submit_and_wait();

                // Frame 1 (curr): upload + pyramid + flow (timed!).
                std::ptr::copy_nonoverlapping(curr.as_ptr(), self.res.upload_ptr, frame_bytes);
                self.alloc.Reset().unwrap();
                self.list.Reset(&self.alloc, None).unwrap();
                self.parity ^= 1;
                record_upload_and_flow(
                    &self.list,
                    &self.pipes,
                    &self.res,
                    self.srv_step,
                    self.rtv_step,
                    self.parity,
                    true,
                    hierarchical,
                );
                let flow_ms = self.submit_and_wait();

                // Warp at t (timed!).
                self.alloc.Reset().unwrap();
                self.list.Reset(&self.alloc, None).unwrap();
                self.list.ResourceBarrier(&[transition(
                    &self.res.backs[0],
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
                record_warp_draw(
                    &self.list,
                    &self.pipes,
                    &self.res,
                    self.srv_step,
                    self.rtv_step,
                    self.parity,
                    0,
                    t,
                    [0; 4],
                    hierarchical,
                );
                self.list.ResourceBarrier(&[transition(
                    &self.res.backs[0],
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let warp_ms = self.submit_and_wait();

                // Readback flow_tex and warped output.
                self.alloc.Reset().unwrap();
                self.list.Reset(&self.alloc, None).unwrap();
                self.list.ResourceBarrier(&[transition(
                    &self.res.flow_tex,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let dst_out = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&self.out_rb),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: self.res.format,
                                Width: self.res.width,
                                Height: self.res.height,
                                Depth: 1,
                                RowPitch: self.out_pitch,
                            },
                        },
                    },
                };
                let src_out = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&self.res.backs[0]),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                self.list.CopyTextureRegion(&dst_out, 0, 0, 0, &src_out, None);

                let dst_flow = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&self.flow_rb),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R16G16_FLOAT,
                                Width: self.res.flow_w,
                                Height: self.res.flow_h,
                                Depth: 1,
                                RowPitch: self.flow_pitch,
                            },
                        },
                    },
                };
                let src_flow = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&self.res.flow_tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                self.list.CopyTextureRegion(&dst_flow, 0, 0, 0, &src_flow, None);
                self.list.ResourceBarrier(&[transition(
                    &self.res.flow_tex,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )]);
                self.submit_and_wait();

                let mut out_img = vec![0u8; self.out_pitch as usize * self.res.height as usize];
                std::ptr::copy_nonoverlapping(self.out_rb_ptr, out_img.as_mut_ptr(), out_img.len());

                let mut flow = Vec::with_capacity((self.res.flow_w * self.res.flow_h) as usize);
                for y in 0..self.res.flow_h {
                    let row = self.flow_rb_ptr.add(y as usize * self.flow_pitch as usize);
                    for x in 0..self.res.flow_w {
                        let p = row.add(x as usize * 4);
                        let ux = u16::from_le_bytes([*p, *p.add(1)]);
                        let uy = u16::from_le_bytes([*p.add(2), *p.add(3)]);
                        flow.push([
                            f16_to_f32(ux) * self.res.width as f32,
                            f16_to_f32(uy) * self.res.height as f32,
                        ]);
                    }
                }
                (flow, out_img, flow_ms, warp_ms)
            }
        }
    }

    #[test]
    fn hierarchical_flow_and_warp_benchmark_on_igpu() {
        let Some((adapter, name)) = select_intel_test_adapter() else {
            eprintln!("no hardware adapter available; skipping offline iGPU FG test");
            return;
        };
        let (w, h) = (1280u32, 720u32);
        let mut harn = OfflineHarness::new(&adapter, w, h);
        let pitch = harn.res.row_pitch;
        let (fw, fh) = (harn.res.flow_w, harn.res.flow_h);
        eprintln!("=== Offline iGPU FG Test on {name} ({w}x{h}, flow {fw}x{fh}) ===");

        let canvas = Canvas::build(w + 512, h + 320, 256, 160);
        let base = canvas.crop(w, h, pitch, 0, 0);
        // Warm up GPU clocks once.
        let _ = harn.run_pair(&base, &base, 0.5, true);
        let _ = harn.run_pair(&base, &base, 0.5, false);

        let shifts: &[(i32, i32)] = &[
            (0, 0),
            (10, 0),
            (50, 0),
            (120, 0),
            (200, 0),
            (0, 120),
        ];
        let mut shift_results = Vec::new();
        for &(dx_i, dy_i) in shifts {
            let (dx, dy) = (dx_i as f32, dy_i as f32);
            let prev = &base;
            let curr = canvas.crop(w, h, pitch, dx_i, dy_i);
            let gt = canvas.crop(w, h, pitch, dx_i / 2, dy_i / 2);

            let (flow_new, out_new, flow_ms_new, warp_ms_new) = harn.run_pair(prev, &curr, 0.5, true);
            let (flow_old, out_old, flow_ms_old, warp_ms_old) = harn.run_pair(prev, &curr, 0.5, false);

            let mx = (dx_i.unsigned_abs() / 2) + 16;
            let my = (dy_i.unsigned_abs() / 2) + 16;
            let epe = |flow: &[[f32; 2]]| -> f64 {
                let mut sum = 0.0;
                let mut n = 0u64;
                let fx0 = (mx / FLOW_DIV).min(fw / 2);
                let fy0 = (my / FLOW_DIV).min(fh / 2);
                for y in fy0..(fh - fy0) {
                    for x in fx0..(fw - fx0) {
                        let [vx, vy] = flow[(y * fw + x) as usize];
                        sum += f64::from((vx - dx).hypot(vy - dy));
                        n += 1;
                    }
                }
                sum / n.max(1) as f64
            };
            let epe_new = epe(&flow_new);
            let epe_old = epe(&flow_old);
            let psnr_new = psnr_region(&out_new, &gt, pitch, mx, my, w - mx, h - my);
            let psnr_old = psnr_region(&out_old, &gt, pitch, mx, my, w - mx, h - my);
            let psnr_full_new = psnr_region(&out_new, &gt, pitch, 0, 0, w, h);
            let psnr_full_old = psnr_region(&out_old, &gt, pitch, 0, 0, w, h);
            eprintln!(
                "shift ({dx:5.0},{dy:5.0}) px | NEW: EPE={epe_new:5.2}px PSNR(int/full)={psnr_new:5.2}/{psnr_full_new:5.2} dB flow={flow_ms_new:5.2}ms warp={warp_ms_new:4.2}ms | ORIG: EPE={epe_old:6.2}px PSNR(int/full)={psnr_old:5.2}/{psnr_full_old:5.2} dB flow={flow_ms_old:5.2}ms warp={warp_ms_old:4.2}ms"
            );
            shift_results.push((dx_i, dy_i, epe_new, psnr_new, psnr_old));
        }

        // Moving textured object (180x140) shifting +96 px horizontally over static textured background.
        let (ox0, oy0, ow, oh, odx) = (400u32, 280u32, 180u32, 140u32, 96u32);
        let prev_m = render_moving_obj_frame(&base, w, h, pitch, ox0, oy0, ow, oh);
        let curr_m = render_moving_obj_frame(&base, w, h, pitch, ox0 + odx, oy0, ow, oh);
        let gt_m = render_moving_obj_frame(&base, w, h, pitch, ox0 + odx / 2, oy0, ow, oh);

        let (flow_mn, out_mn, flow_ms_mn, warp_ms_mn) = harn.run_pair(&prev_m, &curr_m, 0.5, true);
        let (flow_mo, out_mo, flow_ms_mo, warp_ms_mo) = harn.run_pair(&prev_m, &curr_m, 0.5, false);

        // Object interior at t=0.5: [ox0 + 48 + 16 .. ox0 + 48 + ow - 16]
        let (ix0, iy0) = (ox0 + odx / 2 + 16, oy0 + 16);
        let (ix1, iy1) = (ox0 + odx / 2 + ow - 16, oy0 + oh - 16);
        let obj_epe = |flow: &[[f32; 2]]| -> f64 {
            let mut sum = 0.0;
            let mut n = 0u64;
            for y in (iy0 / FLOW_DIV)..(iy1 / FLOW_DIV) {
                for x in (ix0 / FLOW_DIV)..(ix1 / FLOW_DIV) {
                    let [vx, vy] = flow[(y * fw + x) as usize];
                    sum += f64::from((vx - odx as f32).hypot(vy));
                    n += 1;
                }
            }
            sum / n.max(1) as f64
        };
        let bg_epe = |flow: &[[f32; 2]]| -> f64 {
            let mut sum = 0.0;
            let mut n = 0u64;
            for y in 4..(fh - 4) {
                for x in 4..(fw - 4) {
                    let px = x * FLOW_DIV;
                    let py = y * FLOW_DIV;
                    if px >= ox0 - 24 && px <= ox0 + odx + ow + 24 && py >= oy0 - 24 && py <= oy0 + oh + 24 {
                        continue;
                    }
                    let [vx, vy] = flow[(y * fw + x) as usize];
                    sum += f64::from(vx.hypot(vy));
                    n += 1;
                }
            }
            sum / n.max(1) as f64
        };
        let obj_epe_new = obj_epe(&flow_mn);
        let obj_epe_old = obj_epe(&flow_mo);
        let bg_epe_new = bg_epe(&flow_mn);
        let bg_epe_old = bg_epe(&flow_mo);
        let psnr_obj_new = psnr_region(&out_mn, &gt_m, pitch, ix0, iy0, ix1, iy1);
        let psnr_obj_old = psnr_region(&out_mo, &gt_m, pitch, ix0, iy0, ix1, iy1);
        let psnr_all_new = psnr_region(&out_mn, &gt_m, pitch, 16, 16, w - 16, h - 16);
        let psnr_all_old = psnr_region(&out_mo, &gt_m, pitch, 16, 16, w - 16, h - 16);
        eprintln!(
            "moving obj (+96px)    | NEW: objEPE={obj_epe_new:5.2}px bgEPE={bg_epe_new:4.2}px PSNR(obj/all)={psnr_obj_new:5.2}/{psnr_all_new:5.2} dB flow={flow_ms_mn:5.2}ms warp={warp_ms_mn:4.2}ms | ORIG: objEPE={obj_epe_old:6.2}px bgEPE={bg_epe_old:4.2}px PSNR(obj/all)={psnr_obj_old:5.2}/{psnr_all_old:5.2} dB flow={flow_ms_mo:5.2}ms warp={warp_ms_mo:4.2}ms"
        );
        let mut fades = Vec::new();
        // A dark picture that stands still and fades in (the loading screen): the
        // frame between is the mean of the two.
        for (from, to) in [(0.10f32, 0.13f32), (0.13, 0.10), (0.30, 0.40), (0.10, 0.105)] {
            let dim = |k: f32| base.iter().map(|&v| (f32::from(v) * k + 8.0).round() as u8).collect::<Vec<u8>>();
            let (prev_f, curr_f, gt_f) = (dim(from), dim(to), dim((from + to) * 0.5));
            let (_, out_fn, _, warp_ms_f) = harn.run_pair(&prev_f, &curr_f, 0.5, true);
            let (_, out_fo, _, _) = harn.run_pair(&prev_f, &curr_f, 0.5, false);
            let psnr_fn = psnr_region(&out_fn, &gt_f, pitch, 16, 16, w - 16, h - 16);
            let psnr_fo = psnr_region(&out_fo, &gt_f, pitch, 16, 16, w - 16, h - 16);
            eprintln!("still fade {from:.3}->{to:.3} | NEW: PSNR={psnr_fn:5.2} dB warp={warp_ms_f:4.2}ms | ORIG: PSNR={psnr_fo:5.2} dB");
            fades.push((from, to, psnr_fn));
        }
        for (dx_i, dy_i, epe_new, psnr_new, psnr_old) in shift_results {
            assert!(
                epe_new < 2.0,
                "new flow EPE too high for shift ({dx_i},{dy_i}): {epe_new:.2} px"
            );
            if dx_i.abs() >= 50 || dy_i.abs() >= 50 {
                assert!(
                    psnr_new > psnr_old + 8.0,
                    "expected new PSNR ({psnr_new:.2}) >> orig ({psnr_old:.2}) on shift ({dx_i},{dy_i})"
                );
            }
        }
        for (from, to, psnr) in fades {
            assert!(psnr > 45.0, "a still fade {from:.3}->{to:.3} comes out smeared: {psnr:.2} dB");
        }
        assert!(obj_epe_new < 3.0, "moving object EPE too high: {obj_epe_new:.2} px");
        assert!(bg_epe_new < 0.5, "static background EPE too high: {bg_epe_new:.2} px");
        assert!(
            psnr_obj_new > psnr_obj_old + 8.0,
            "expected new object PSNR ({psnr_obj_new:.2}) >> orig ({psnr_obj_old:.2})"
        );
    }
}
