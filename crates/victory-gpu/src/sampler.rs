//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use windows::Win32::Graphics::Direct3D12::*;

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn host(&self) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        let min_lod = finite_lod(self.min_lod, 0.0);
        // Without a mip filter the console clamps sampling to `min_lod`.
        let max_lod = if self.mip == 0 {
            min_lod
        } else {
            finite_lod(self.max_lod, min_lod).max(min_lod)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: address_mode(self.address[0]),
            AddressV: address_mode(self.address[1]),
            AddressW: address_mode(self.address[2]),
            MipLODBias: if self.bias.is_nan() {
                0.0
            } else {
                self.bias
                    .clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
            },
            MaxAnisotropy: if aniso {
                self.anisotropy.clamp(1, 16)
            } else {
                1
            },
            ComparisonFunc: if reduction == 1 {
                D3D12_COMPARISON_FUNC(self.compare as i32)
            } else {
                D3D12_COMPARISON_FUNC_NEVER
            },
            BorderColor: self.border,
            MinLOD: min_lod,
            MaxLOD: max_lod,
        }
    }
}

/// Maps a console address mode (`1..=5`) to host D3D12, falling back to `CLAMP`.
fn address_mode(mode: u32) -> D3D12_TEXTURE_ADDRESS_MODE {
    match mode {
        1..=5 => D3D12_TEXTURE_ADDRESS_MODE(mode as i32),
        _ => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
    }
}

/// Sanitizes an LOD bound for D3D12, substituting `fallback` for `NaN` and clamping infinities.
fn finite_lod(value: f32, fallback: f32) -> f32 {
    if value.is_nan() {
        fallback
    } else {
        value.clamp(-D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX)
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: f(11),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host()
}

/// Optional minimum anisotropy (`VICTORY_ANISO=2..=16`) for plain trilinear /
/// anisotropic multi-mip material samplers (never touches point, comparison,
/// min/max reduction, or single-mip LUT/post-process samplers).
fn forced_aniso() -> Option<u32> {
    static SET: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        let v = std::env::var("VICTORY_ANISO")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| v >= 2)
            .map(|v| v.clamp(2, 16));
        if let Some(aniso) = v {
            tracing::info!(aniso, "material sampler anisotropy floor active (VICTORY_ANISO)");
        }
        v
    })
}

/// Optional additive mip LOD bias (`VICTORY_MIP_BIAS`, e.g. `-0.45`, clamped to
/// `-3.0..=3.0`) for plain multi-mip trilinear/anisotropic material samplers.
fn extra_mip_bias() -> f32 {
    static SET: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        let v = std::env::var("VICTORY_MIP_BIAS")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && v.abs() > 1e-4)
            .map_or(0.0, |v| v.clamp(-3.0, 3.0));
        if v.abs() > 1e-4 {
            tracing::info!(bias = v, "material sampler mip LOD bias active (VICTORY_MIP_BIAS)");
        }
        v
    })
}

/// Applies opt-in `VICTORY_ANISO` / `VICTORY_MIP_BIAS` tuning to a plain
/// multi-mip trilinear or anisotropic sampler description.
fn tune_fields(
    filter: &mut D3D12_FILTER,
    max_anisotropy: &mut u32,
    mip_lod_bias: &mut f32,
    min_lod: f32,
    max_lod: f32,
    aniso: Option<u32>,
    bias: f32,
) {
    // Only plain trilinear (0x15) or plain anisotropic (0x55) samplers with a
    // real mip range: never alters point, comparison, min/max, or 1-mip samplers.
    let f = filter.0 as u32;
    let plain_mip_linear = f == 0x15 || f == 0x55;
    let multi_mip = max_lod > min_lod + 0.5;
    if !plain_mip_linear || !multi_mip {
        return;
    }
    if let Some(floor) = aniso {
        *filter = D3D12_FILTER(0x55);
        *max_anisotropy = (*max_anisotropy).max(floor).clamp(1, 16);
    }
    if bias.abs() > 1e-4 {
        let base = if mip_lod_bias.is_finite() { *mip_lod_bias } else { 0.0 };
        *mip_lod_bias = (base + bias).clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX);
    }
}

pub(crate) fn tune_desc(desc: &mut D3D12_SAMPLER_DESC) {
    let aniso = forced_aniso();
    let bias = extra_mip_bias();
    if aniso.is_none() && bias == 0.0 {
        return;
    }
    let before = (desc.Filter.0, desc.MaxAnisotropy, desc.MipLODBias.to_bits());
    tune_fields(
        &mut desc.Filter,
        &mut desc.MaxAnisotropy,
        &mut desc.MipLODBias,
        desc.MinLOD,
        desc.MaxLOD,
        aniso,
        bias,
    );
    if (desc.Filter.0, desc.MaxAnisotropy, desc.MipLODBias.to_bits()) != before {
        static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n == 1 || n == 16 || n == 64 || n == 256 {
            tracing::info!(
                upgraded = n,
                aniso = desc.MaxAnisotropy,
                bias = desc.MipLODBias,
                "tuned heap material samplers (VICTORY_ANISO / VICTORY_MIP_BIAS)"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn console_descriptions_decode() {
        let mut w = [0u32; 27];
        w[1] = 1; // bilinear magnification
        w[2] = 0; // point minification
        w[3] = 2; // linear mips
        w[6..9].copy_from_slice(&[3, 3, 3]);
        w[10] = 1000.0f32.to_bits();
        let d = console(&w);
        assert_eq!(d.Filter.0, 0x5, "min point, mag and mip linear");
        assert_eq!(d.AddressW, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
        assert_eq!(d.MaxLOD, 1000.0);
        // A less-or-equal test makes a comparison sampler; never does not.
        w[16] = 4;
        assert_eq!(console(&w).Filter.0, 0x85);
        assert_eq!(console(&w).ComparisonFunc, D3D12_COMPARISON_FUNC_LESS_EQUAL);
        w[16] = 1;
        assert_eq!(console(&w).Filter.0, 0x5);
    }

    #[test]
    fn mip_none_clamps_to_min_lod_and_inverted_lod_range_clamps() {
        let mut w = [0u32; 27];
        w[3] = 0; // mip none
        w[9] = 3.0f32.to_bits();
        w[10] = 8.0f32.to_bits();
        let d = console(&w);
        assert_eq!((d.MinLOD, d.MaxLOD), (3.0, 3.0));

        w[9] = f32::NAN.to_bits();
        w[10] = 8.0f32.to_bits();
        let d = console(&w);
        assert_eq!((d.MinLOD, d.MaxLOD), (0.0, 0.0));

        w[9] = f32::INFINITY.to_bits();
        w[10] = 8.0f32.to_bits();
        let d = console(&w);
        assert_eq!((d.MinLOD, d.MaxLOD), (D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX));

        w[3] = 2; // linear mips
        w[9] = 4.0f32.to_bits();
        w[10] = 1.0f32.to_bits();
        let d = console(&w);
        assert_eq!((d.MinLOD, d.MaxLOD), (4.0, 4.0));

        w[9] = f32::NAN.to_bits();
        w[10] = f32::INFINITY.to_bits();
        let d = console(&w);
        assert_eq!((d.MinLOD, d.MaxLOD), (0.0, D3D12_FLOAT32_MAX));

        w[9] = 2.5f32.to_bits();
        w[10] = f32::NAN.to_bits();
        let d = console(&w);
        assert_eq!((d.MinLOD, d.MaxLOD), (2.5, 2.5));

        w[9] = f32::NEG_INFINITY.to_bits();
        w[10] = f32::NEG_INFINITY.to_bits();
        let d = console(&w);
        assert_eq!(
            (d.MinLOD, d.MaxLOD),
            (-D3D12_FLOAT32_MAX, -D3D12_FLOAT32_MAX)
        );
    }

    #[test]
    fn bias_address_and_comparison_stay_in_host_bounds() {
        let mut w = [0u32; 27];
        w[6..9].copy_from_slice(&[0, 6, 3]);
        w[11] = 24.0f32.to_bits();
        w[16] = 99;
        let d = console(&w);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MAX);
        assert_eq!(
            [d.AddressU, d.AddressV, d.AddressW],
            [D3D12_TEXTURE_ADDRESS_MODE_CLAMP; 3]
        );
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);

        w[11] = (-24.0f32).to_bits();
        w[5] = 1; // minimum reduction
        w[16] = 4; // less-or-equal, ignored when reduction != 1
        let d = console(&w);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MIN);
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);

        w[11] = f32::NAN.to_bits();
        w[5] = 0; // plain mode, reduction == 1 from compare == 4
        w[6..9].copy_from_slice(&[1, 4, 5]);
        w[16] = 4;
        let d = console(&w);
        assert_eq!(d.MipLODBias, 0.0);
        assert_eq!(
            [d.AddressU, d.AddressV, d.AddressW],
            [
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
            ]
        );
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_LESS_EQUAL);
    }

    #[test]
    fn tune_fields_upgrades_only_plain_multi_mip_samplers() {
        // Plain trilinear multi-mip -> upgraded to 16x aniso + bias.
        let (mut f, mut a, mut b) = (D3D12_FILTER(0x15), 1u32, 0.0f32);
        tune_fields(&mut f, &mut a, &mut b, 0.0, 12.0, Some(16), -0.5);
        assert_eq!(f.0, 0x55);
        assert_eq!(a, 16);
        assert_eq!(b, -0.5);

        // Single-mip post-process / LUT sampler -> untouched.
        let (mut f2, mut a2, mut b2) = (D3D12_FILTER(0x15), 1u32, 0.0f32);
        tune_fields(&mut f2, &mut a2, &mut b2, 0.0, 0.0, Some(16), -0.5);
        assert_eq!((f2.0, a2, b2), (0x15, 1, 0.0));

        // Shadow comparison sampler (0x95) -> untouched.
        let (mut f3, mut a3, mut b3) = (D3D12_FILTER(0x95), 1u32, 0.0f32);
        tune_fields(&mut f3, &mut a3, &mut b3, 0.0, 10.0, Some(16), -0.5);
        assert_eq!((f3.0, a3, b3), (0x95, 1, 0.0));

        // Point sampler (0x00) -> untouched.
        let (mut f4, mut a4, mut b4) = (D3D12_FILTER(0x00), 1u32, 0.0f32);
        tune_fields(&mut f4, &mut a4, &mut b4, 0.0, 10.0, Some(16), -0.5);
        assert_eq!((f4.0, a4, b4), (0x00, 1, 0.0));
    }
}
