//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it. Lowered, validated by
//! `dxil.dll` when present, and run on the host GPU when it takes waves of 32.

use std::collections::HashSet;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
fn lowered(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> Result<HostShader, ShaderError> {
    lowered_on(native, p, wide, 32)
}

/// [`lowered`] for a host whose waves have at most `host_wave` lanes.
fn lowered_on(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
) -> Result<HostShader, ShaderError> {
    lowered_counted(native, p, wide, host_wave, false)
}

fn lowered_counted(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
    counted: bool,
) -> Result<HostShader, ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let lowered = lower::lower_counted(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    }, counted);
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        mesh_emulation: None,
    })
}

#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    // thread t holds the 16-bit float with bits 0x3C00 + 37 t (1.0 and up, with odd
    // mantissas, so that additions round); all of them store the wave's sum
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "v_add_f16").count(), 6);
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide = |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    assert_ne!(tree[0], in_a_row, "these terms tell the tree from another order");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(out[0][0], u32::from(tree[0]), "tree {:#x}, in a row {in_a_row:#x}", tree[0]);
    eprintln!("ran on the hardware device: the sum {:#x} of the console's tree", tree[0]);
}

/// "Some lane is left" of a mask operation as a number: an upscaler's programs wait for
/// other groups in a loop that ends when every lane saw its flag, or after enough rounds:
/// both tests become -1 or 0 and SCC of `timeout | ~waiting` ends it.
#[test]
fn some_lane_of_a_mask_is_a_number_the_whole_wave_agrees_on() {
    let native = native(&[
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7D84_0200, // v_cmp_eq_u32 vcc, s0, v1
        0x8792_7E6A, // s_and_b64 s[18:19], vcc, exec
        0x8592_80C1, // s_cselect_b64 s[18:19], -1, 0
        0xBF09_8501, // s_cmp_ge_u32 s1, 5
        0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
        0x8B92_1214, // s_orn2_b64 s[18:19], s[20:21], s[18:19]
        0x8506_8081, // s_cselect_b32 s6, 1, 0
        0x7E04_0206, // v_mov_b32 v2, s6
        0xE070_0000,
        0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    // (lane s0 waits, if there is one; s1 rounds)
    for (wait, rounds, done) in [(0, 0, 0), (37, 4, 0), (63, 4, 0), (64, 0, 1), (37, 5, 1), (64, 9, 1)] {
        let Some(out) = dispatched(&shader, &[wait, rounds]) else {
            return;
        };
        assert_eq!(out, done, "lane {wait} after {rounds} rounds");
    }
}

/// `native` for a host of 64-lane waves.
fn on_64_lanes(native: &NativeProgram, p: &ir::Program) -> HostShader {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(64));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    assert_eq!(lowered.wave_size, Some(64));
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        mesh_emulation: None,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// Dword 0 of the UAV after `shader` ran with root constants `constants`; none without a
/// device that takes it.
fn dispatched(shader: &HostShader, constants: &[u32]) -> Option<u32> {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 64?): {e}; not run");
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Constants {
            ud[u.index as usize] = constants.get(u.dword as usize).copied().unwrap_or(0);
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// The same sum inside `if (t >= s0) { ... }` on a host of 64-lane waves: the lanes below s0
/// are elsewhere, and count as +0 in the console's tree.
#[test]
fn a_sum_of_halves_where_not_every_lane_runs_on_a_wave_of_64() {
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
        0x7D86_0000, // v_cmp_le_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23, // s_cbranch_execz to the restore of EXEC
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    let wide = |h: u16| match h {
        0 => 0.0,
        h => f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13),
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    for from in [0u32, 1, 5, 31, 32, 37, 63] {
        let mut tree: Vec<u16> = (0..64u16).map(|t| if u32::from(t) < from { 0 } else { 0x3C00 + 37 * t }).collect();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| narrow(wide(c[0]) + wide(c[1]))).collect();
        }
        let Some(out) = dispatched(&shader, &[from]) else {
            return;
        };
        assert_eq!(out, u32::from(tree[0]), "lanes from {from}");
    }
}

/// The console's 16-bit wave sum where the lanes at or past s0 have left the program (a
/// thread past the end of the data): on the console they add +0, and after each step of the
/// tree they hold their run's partial sum all the same. On a host of 64-lane waves (AMD) the
/// lanes that are here read each partner run's sum from a lane of it that is here.
#[test]
fn a_sum_of_halves_where_lanes_have_left_is_the_consoles_tree_bit_for_bit() {
    let mut words = vec![
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: the lanes below s0 stay
        0, // s_cbranch_execz to the end (filled in below)
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    // past every word after it, to the program's end
    words[1] = 0xBF88_0000 | (words.len() as u32 - 2);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 64).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let wide = |h: u16| {
        if h == 0 {
            0.0
        } else {
            f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13)
        }
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = false;
    for stay in [64u32, 63, 40, 33, 32, 17, 5, 1] {
        let terms: Vec<u16> = (0..64u32)
            .map(|t| if t < stay { (0x3C00 + 37 * t) as u16 } else { 0 })
            .collect();
        let mut tree = terms.clone();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
        }
        let Some(got) = on_the_card(&shader, [stay, 0]) else {
            return;
        };
        ran = true;
        // (the high half is lane 0's term's: zero)
        assert_eq!(got, u32::from(tree[0]), "{stay} lanes stay: got {got:#x}, the console's tree {:#x}", tree[0]);
    }
    if ran {
        eprintln!("ran on the hardware device: the console's tree with lanes gone, in every case");
    }
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `VICTORY_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_add_f16"));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &HashSet::new());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        a_wave_or_inside(skip, name);
    }
}

fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    whole_uav(shader, constants, 1).map(|out| out[0])
}

/// As [`on_the_card`], and gives the first `dwords` dwords of the UAV.
fn whole_uav(shader: &HostShader, constants: [u32; 2], dwords: u32) -> Option<Vec<u32>> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0].clone())
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, u32::MAX), (10, 0, 0x3FF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &lower::take_needs()), Some(vec![branch]));
    let shader = lowered(&native, &p, &HashSet::from([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [(0u32, 7u32, 1u32), (10, 7, 2), (10, 3, 1), (32, 3, 1), (32, 7, 2)] {
        let Some(got) = on_the_card(&shader, [below, s1]) else { return };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the inner test's SCC for every lane once some lane is inside");
}

/// A dispatch counted in threads: of the last group only the lanes below the
/// count store (after upstream bc3cd4b0).
#[test]
fn the_lanes_past_a_count_of_threads_do_not_run() {
    // Each lane that runs adds 1 to counter[local x].
    let native = native(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7e04_0281, // v_mov_b32 v2, 1
        0xe0c8_1000, 0x8002_0201, // buffer_atomic_add v2, v1, s[8:11], 0 offen
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let shader = lowered_counted(&native, &p, &HashSet::new(), 64, true).unwrap();
    let limit = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .unwrap();
    assert_eq!((limit.slot, limit.dword), (0, 64));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
    for count in [0u32, 1, 7, 63, 64, 65, 74, 77, 127, 128] {
        let mut constants = vec![0; shader.user_data_dwords() as usize];
        constants[limit.index as usize] = count;
        let result = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(constants))],
                views: &[View::RawUav(68)],
                samplers: &[],
                groups: [2, 1, 1],
            })
            .unwrap();
        let active = if count == 0 { 128 } else { count };
        for (i, &word) in result[0].iter().enumerate().take(64) {
            let i = i as u32;
            assert_eq!(word, u32::from(i < active) + u32::from(i + 64 < active), "count {count}, word {i}");
        }
    }
}

/// The prefix of wave totals the console's structure builder computes: each console
/// wave of a 256-thread group writes its total (10 + its index) to LDS, then, under
/// `if (id >> 6 != 0)`, loops over the totals of the waves before it with lanes leaving at their
/// own wave's index, reading the running sum's first lane (`v_readfirstlane`) every iteration.
/// (The total is read from the wave's last lane first, as the builder's scan does: a read
/// across the two host waves, which makes them exchange.)
/// The condition and the sum are the same in every lane of a console wave, so each host wave
/// takes its own first lane; before, the read was refused ("a first-lane read where not every
/// lane runs"), which kept the builder off on 32-lane GPUs. Every thread stores the sum of the
/// waves before its own: 0, 10, 10 + 11, 10 + 11 + 12.
fn wave_prefix_program(lane_dependent: bool) -> NativeProgram {
    let lds_address = if lane_dependent {
        0x3410_0082 // v_lshlrev_b32 v8, 2, v0
    } else {
        0x7E10_0210 // v_mov_b32 v8, s16
    };
    let words = [
        0x2C0E_0086, // v_lshrrev_b32 v7, 6, v0             (the console wave's index)
        0x3410_0E82, // v_lshlrev_b32 v8, 2, v7
        0x4A12_0E8A, // v_add_nc_u32 v9, 10, v7
        0xD760_0013,
        0x0201_7F09, // v_readlane_b32 s19, v9, 63   (the wave's last lane: the other host wave)
        0x7E12_0213, // v_mov_b32 v9, s19
        0xD834_0000,
        0x0000_0908, // ds_write_b32 v8, v9
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x7E10_0280, // v_mov_b32 v8, 0
        0xBE80_047E, // s_mov_b64 s[0:1], exec
        0x7DAA_0E80, // v_cmpx_ne_u32 0, v7
        0xBF88_0011, // s_cbranch_execz END
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0xBE92_0380, // s_mov_b32 s18, 0
        0xBE91_0380, // s_mov_b32 s17, 0
        0xBF82_0002, // s_branch BODY
        0x87FE_0614, // LOOPTOP: s_and_b64 exec, s[20:21], s[6:7]
        0x7E22_0508, // v_readfirstlane_b32 s17, v8
        0x8F10_8212, // BODY: s_lshl_b32 s16, s18, 2
        0x8112_8112, // s_add_i32 s18, s18, 1
        lds_address, // LDS address for the next subtotal
        0xD8D8_0000,
        0x0800_0008, // ds_read_b32 v8, v8
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A10_1011, // v_add_nc_u32 v8, s17, v8
        0xBE94_047E, // s_mov_b64 s[20:21], exec
        0x7DA4_0E12, // v_cmpx_eq_u32 s18, v7
        0x8A86_7E06, // s_andn2_b64 s[6:7], s[6:7], exec
        0xBF85_FFF3, // s_cbranch_scc1 LOOPTOP
        0xBEFE_0400, // END: s_mov_b64 exec, s[0:1]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE070_1000,
        0x8002_0801, // buffer_store_dword v8, v1, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, true, 256);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 2 << 15; // 1 KiB covers the lane-varying address as well.
    }
    native
}

#[test]
fn a_first_lane_read_of_a_wave_alike_sum_under_a_wave_alike_loop() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };

    let native = wave_prefix_program(false);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(
        p.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "v_readfirstlane_b32")
    );
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
        eprintln!("DXIL validator accepted the wave32 prefix shader");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the output has the layout and size required by OPTIONS1.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1,
            (&raw mut waves).cast(),
            size_of_val(&waves) as u32,
        )
    }.expect("query wave capabilities");
    if !(waves.WaveLaneCountMin..=waves.WaveLaneCountMax).contains(&32) {
        eprintln!("the device does not support wave32; hardware dispatch skipped");
        return;
    }
    let (root, pso) = host.compute_pipeline(&shader).expect("wave32 prefix pipeline");
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(256)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    let expected = |t: u32| (0..(t >> 6)).map(|w| 10 + w).sum::<u32>();
    let got: Vec<u32> = (0..256).map(|t| out[0][t]).collect();
    for t in 0..256u32 {
        assert_eq!(got[t as usize], expected(t), "thread {t}: {got:?}");
    }
    eprintln!("ran on the hardware device: every console wave got the sum of the waves before it");
}

#[test]
fn a_lane_dependent_prefix_cannot_take_its_own_first_lane() {
    let native = wave_prefix_program(true);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let Err(error) = lowered(&native, &p, &HashSet::new()) else {
        panic!("the two host waves may read different subtotals");
    };
    assert!(error.to_string().contains("a first-lane read where not every lane runs"), "{error}");
}

/// A wave64 program of 128 threads (two console waves) that leaves early when no lane of its
/// wave is below s0, as the console's compiler does when the end of the program is too far for
/// a branch: `s_cbranch_execnz` over a far jump to the end. `extra` are words that go into the
/// far jump's block before it, and `work_at_end` puts an instruction between the jump's target
/// and the end of the program. Then the gate: every thread stores 1, or 2 when some lane of its
/// console wave that is still running has the thread number s1 (the lanes that fail a test).
fn far_early_out(extra: &[u32], work_at_end: bool) -> NativeProgram {
    let gate = [
        0x7D84_0001, // v_cmp_eq_u32 vcc, s1, v0
        0xBE90_106A, // s_bcnt1_i32_b64 s16, vcc
        0xBF06_8010, // s_cmp_eq_u32 s16, 0
        0x8511_8281, // s_cselect_b32 s17, 1, 2
        0x7E02_0211, // v_mov_b32 v1, s17
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 1 << 8 | 2, // buffer_store_dword v1, v2, s[8:11], 0 offen
    ];
    let jump = [
        0xBE8E_1F00, // s_getpc_b64 s[14:15]
        0x800E_FF0E,
        4 * (4 + gate.len() as u32), // s_add_u32 s14, s14, the way to the end
        0x820F_800F, // s_addc_u32 s15, s15, 0
        0xBE80_200E, // s_setpc_b64 s[14:15]
    ];
    let mut words = vec![
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF89_0000 | (extra.len() + jump.len()) as u32, // s_cbranch_execnz over the jump
    ];
    words.extend_from_slice(extra);
    words.extend_from_slice(&jump);
    words.extend_from_slice(&gate);
    if work_at_end {
        words.push(0x7E06_0281); // v_mov_b32 v3, 1
    }
    native_of(&words, true, 128)
}

fn branches_named(p: &ir::Program, name: &str) -> usize {
    p.blocks.iter().filter(|b| b.insts.last().is_some_and(|i| i.name() == name)).count()
}

/// What the gate of [`far_early_out`] stores in each of 128 threads.
fn gate_expected(below: u32, failing: u32) -> Vec<u32> {
    (0..128u32)
        .map(|t| {
            let some_fail = failing < below && failing / 64 == t / 64;
            match (t < below, some_fail) {
                (false, _) => 0,
                (true, false) => 1,
                (true, true) => 2,
            }
        })
        .collect()
}

#[test]
fn a_far_early_out_is_left_out_and_the_gate_counts_the_lanes_of_both_halves() {
    let native = far_early_out(&[], false);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(branches_named(&p, "s_cbranch_execnz"), 1);
    lower::take_needs();
    let kept = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&kept, Err(ShaderError::Unsupported { what, .. }) if what.ends_with("where not every lane runs")),
        "{:?}",
        kept.err()
    );
    for (name, form) in [("early-outs", ir::without_early_outs(&p)), ("skips", ir::without_skips(&p, false))] {
        let form = form.unwrap_or_else(|| panic!("without {name}: the far early-out stays"));
        assert_eq!(branches_named(&form, "s_cbranch_execnz"), 0, "without {name}");
    }
    let form = ir::without_early_outs(&p).expect("left out");
    let shader = lowered(&native, &form, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (threads below s0 are in bounds; the one thread s1 fails the test) A failing thread of the
    // upper half gives 2 to the lower half's threads as well, and a failing thread out of
    // bounds counts for nothing
    for (below, failing) in [(128u32, 40u32), (128, 100), (128, 63), (40, 50), (40, 10), (33, 32), (1, 0), (0, 5)] {
        let Some(got) = whole_uav(&shader, [below, failing], 128) else { return };
        assert_eq!(got, gate_expected(below, failing), "{below} threads in bounds, thread {failing} fails");
    }
    eprintln!("ran on the hardware device: the gate's count over both halves of each console wave");
}

#[test]
fn a_far_jump_that_does_work_is_not_an_early_out() {
    // work in the jump's block, and work between the jump's target and the end
    for (name, native) in [
        ("work in the jump", far_early_out(&[0xBE94_0385], false)), // s_mov_b32 s20, 5
        ("work at the target", far_early_out(&[], true)),
    ] {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        assert_eq!(branches_named(&p, "s_cbranch_execnz"), 1, "{name}");
        assert!(ir::without_early_outs(&p).is_none(), "{name}");
        assert!(ir::without_skips(&p, false).is_none(), "{name}");
        assert!(ir::without_skips(&p, true).is_none(), "{name}");
    }
}

/// `if (t < s0) { park s[20:21]; if (s1 == 0) {..} else {..}; take it back }` and a read of
/// s[20:21] after the join, as the console's compiler leaves a parked scalar across an inner
/// branch. `then` is the inner branch's first arm; the second one leaves the parked scalar alone.
fn parked_across_an_inner_branch(then: u32) -> ir::Program {
    let body = [
        0xBE96_0414, // s_mov_b64 s[22:23], s[20:21]
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0002, // s_cbranch_scc1 to the second arm
        then,
        0xBF82_0001, // s_branch to the join
        0xBE98_0382, // s_mov_b32 s24, 2
        0xBE94_0416, // s_mov_b64 s[20:21], s[22:23]
    ];
    let mut words = vec![
        0xBE94_0406, // s_mov_b64 s[20:21], s[6:7]
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | body.len() as u32, // s_cbranch_execz past the body
    ];
    words.extend_from_slice(&body);
    words.extend_from_slice(&[
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E02_0214, // v_mov_b32 v1, s20
    ]);
    let native = native(&words);
    ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build")
}

#[test]
fn a_skip_whose_parked_scalars_pass_an_inner_branch_unchanged_is_left_out() {
    let p = parked_across_an_inner_branch(0xBE96_0314); // s_mov_b32 s22, s20
    assert_eq!(branches_named(&p, "s_cbranch_execz"), 1);
    // (s22 comes back through a phi of the inner join whose two arguments are copies of one
    // value: only `deep` follows it)
    assert!(ir::without_skips(&p, false).is_none());
    let deep = ir::without_skips(&p, true).expect("left out");
    assert_eq!(branches_named(&deep, "s_cbranch_execz"), 0);
}

#[test]
fn a_skip_whose_parked_scalar_an_inner_branch_changes_is_kept() {
    let p = parked_across_an_inner_branch(0xBE96_0387); // s_mov_b32 s22, 7
    assert_eq!(branches_named(&p, "s_cbranch_execz"), 1);
    assert!(ir::without_skips(&p, false).is_none());
    assert!(ir::without_skips(&p, true).is_none());
}

/// `v_writelane_b32 vN, sX, K`.
fn writelane(n: u32, x: u32, lane: u32) -> Vec<u32> {
    vec![0xD761_0000 | n, (128 + lane) << 9 | x]
}

/// `v_readlane_b32 sX, vN, K`.
fn readlane(x: u32, n: u32, lane: u32) -> Vec<u32> {
    vec![0xD760_0000 | x, (128 + lane) << 9 | (256 + n)]
}

fn parked(words: &[Vec<u32>]) -> ir::Program {
    let native = native(&words.concat());
    ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build")
}

fn instructions<'a>(p: &'a ir::Program, name: &str) -> Vec<&'a ir::Inst> {
    p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == name).collect()
}

fn regs<T>(of: &[(ir::Reg, T)]) -> Vec<ir::Reg> {
    of.iter().map(|r| r.0).collect()
}

#[test]
fn a_pair_parked_in_lanes_that_hold_other_scalars_elsewhere_moves_as_a_pair() {
    // s[20:21] goes into lanes 4 and 5 of v10 and comes back into s[22:23]; later lane 4
    // holds s30 for a while: no lane of the two is the pair's alone
    let p = parked(&[
        writelane(10, 20, 4),
        writelane(10, 21, 5),
        vec![0x7E04_0281], // v_mov_b32 v2, 1
        readlane(22, 10, 4),
        readlane(23, 10, 5),
        writelane(10, 30, 4),
        readlane(31, 10, 4),
    ]);
    let wide = instructions(&p, "s_mov_b64");
    let [save, restore] = wide[..] else { panic!("one pair save and one pair restore: {} moves", wide.len()) };
    assert_eq!(regs(&save.reads), [ir::Reg::S(20), ir::Reg::S(21)]);
    assert_eq!(regs(&restore.writes), [ir::Reg::S(22), ir::Reg::S(23)]);
    assert_eq!(regs(&restore.reads), regs(&save.writes));
    // the single scalar has its own lane register, not the pair's
    let narrow = instructions(&p, "s_mov_b32");
    let lone_save = narrow.iter().find(|i| regs(&i.reads) == [ir::Reg::S(30)]).expect("the save of s30");
    let lone_restore = narrow.iter().find(|i| regs(&i.writes) == [ir::Reg::S(31)]).expect("the restore into s31");
    assert_eq!(regs(&lone_restore.reads), regs(&lone_save.writes));
    assert!(regs(&lone_save.writes).iter().all(|r| !regs(&save.writes).contains(r)));
}

#[test]
fn a_parked_pair_another_save_or_restore_shares_stays_two_scalars() {
    let cases = [
        (
            "a lone restore of the lane",
            vec![
                writelane(10, 20, 4),
                writelane(10, 21, 5),
                readlane(22, 10, 4),
                readlane(23, 10, 5),
                readlane(24, 10, 4),
            ],
        ),
        (
            "another save of the lane on one path to the restore",
            vec![
                writelane(10, 20, 4),
                writelane(10, 21, 5),
                vec![0xBF06_8001, 0xBF85_0002], // s_cmp_eq_u32 s1, 0 and s_cbranch_scc1 over the save
                writelane(10, 30, 4),
                readlane(22, 10, 4),
                readlane(23, 10, 5),
            ],
        ),
    ];
    for (name, words) in cases {
        let p = parked(&words);
        assert!(instructions(&p, "s_mov_b64").is_empty(), "{name}");
        assert!(!instructions(&p, "s_mov_b32").is_empty(), "{name}");
    }
}

/// A spilled 64-thread wave64 compute program in a partial final group
/// (`partial`, `USER_DISPATCH_THREADS_X`), as the structure builder's Box
/// rehydration kernels are: it reads `s_bcnt1_i32_b64(exec)` on entry,
/// takes a whole-wave OR of `1 << (lane >> 1)` (which crosses the 32-lane
/// halves), and stores `(count, or)` at `uav[lane * 2..+2]` for every lane.
///
/// On a host of 32-lane waves it must run as two host waves (waves of 32,
/// so the pipeline is made: NVIDIA refuses `WaveSize(64)`), and both must
/// stay alive for the barriers of the halves' exchange while the lanes past
/// the limit count for nothing and store nothing (adapted from
/// upstream#646's test).
#[test]
fn partial_dispatch_with_a_cross_half_wave_op_runs_in_32_lane_waves() {
    let mut words = vec![
        // Read descriptor-table offset (user_data 16) from spilled table s[0:1] + 0.
        0x8703_FF01,
        0x0000_00FF, // s_and_b32 s3, s1, 0xff
        0xBE82_0300, // s_mov_b32 s2, s0
        0x3D << 26 | 4 << 6 | 1,
        125 << 25, // s_load_dword s4, s[2:3], 0
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBE86_107E, // s_bcnt1_i32_b64 s6, exec
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x3402_0083, // v_lshlrev_b32 v1, 3, v0 (lane * 8 bytes)
        0x7E04_0206, // v_mov_b32 v2, s6 (popcnt(exec))
        0x7E06_0207, // v_mov_b32 v3, s7 (wave OR)
        0x38 << 26 | 0x1D << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 2 << 8 | 1, // buffer_store_dwordx2 v[2:3], v1, s[8:11], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 16,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 16,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = crate::spill::build(&native).expect("spill::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower(
        &lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.unwrap_or_else(|e| panic!("lower: {e}"));
    // NVIDIA (32 lanes) refuses WaveSize(64): the program must not keep the console's.
    assert_eq!(lowered.wave_size, Some(32), "the partial program kept 64-lane waves");
    let limit = *lowered
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .expect("USER_DISPATCH_THREADS_X");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        mesh_emulation: None,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).unwrap_or_else(|e| panic!("DXIL validation: {e}"));
    }
    if super::valu_tests::hw_min_wave() >= 64 {
        eprintln!("skipped hardware Wave32 execution on Wave64-only adapter (WaveLaneCountMin >= 64)");
        return;
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    let (root, pso) = host.compute_pipeline(&shader).expect("the host makes the 32-lane pipeline");
    for (count, active, expected_or) in [(45u32, 45usize, 0x007F_FFFFu32), (1, 1, 1), (33, 33, 0x1_FFFF), (0, 64, u32::MAX)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        ud[limit.index as usize] = count;
        let out = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(128)],
                samplers: &[],
                groups: [1, 1, 1],
            })
            .unwrap_or_else(|e| panic!("dispatch (count {count}): {e}"));
        for lane in 0..64 {
            let got = (out[0][lane * 2], out[0][lane * 2 + 1]);
            let want = if lane < active { (active as u32, expected_or) } else { (0, 0) };
            assert_eq!(got, want, "count {count}, lane {lane}");
        }
    }
    eprintln!("ran on the hardware device: partial counts 45, 1, 33, 0 exact in 32-lane waves");
}

/// One console wave of 64 threads with 512 bytes of LDS. The threads clear
/// the flag, then the threads below s0 raise it and read it back inside
/// their branch. Every thread stores the final flag plus one at its own
/// UAV offset. `second` adds another write in the branch after the read.
fn flag_program(second: Option<u32>) -> NativeProgram {
    let mut body = vec![
        0x7E12_0280, // v_mov_b32 v9, 0
    ];
    body.extend_from_slice(&ds(DS_WRITE_B32, 0, 9, 9)); // ds_write_b32 v9, v9
    let mut branch = vec![0x7E04_0281]; // v_mov_b32 v2, 1
    branch.extend_from_slice(&ds(DS_WRITE_B32, 0, 9, 2)); // ds_write_b32 v9, v2
    // (a scalar exit from the branch makes it blocks of their own, which only its lanes run)
    let mut rest = ds(DS_READ_B32, 3, 9, 0).to_vec(); // ds_read_b32 v3, v9
    if let Some(k) = second {
        rest.push(0x7E0C_02FF); // v_mov_b32 v6, lit
        rest.push(k);
        rest.extend_from_slice(&ds(DS_WRITE_B32, 0, 9, 6)); // ds_write_b32 v9, v6
    }
    branch.extend_from_slice(&[
        0xBF07_8001,                       // s_cmp_lg_u32 s1, 0
        0xBF85_0000 | rest.len() as u32, // s_cbranch_scc1 past the rest
    ]);
    branch.extend_from_slice(&rest);
    body.extend_from_slice(&[
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | branch.len() as u32, // s_cbranch_execz past the branch
    ]);
    body.extend_from_slice(&branch);
    body.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    body.extend_from_slice(&ds(DS_READ_B32, 5, 9, 0)); // ds_read_b32 v5, v9
    body.extend_from_slice(&[
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 1, // buffer_store_dword v5, v1, s[8:11], 0 offen
    ]);
    let mut native = native(&body);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    native
}

/// DS `op vdst, addr, data0` at offset 0.
const fn ds(op: u8, vdst: u8, addr: u8, data0: u8) -> [u32; 2] {
    [0x36 << 26 | (op as u32) << 18, (vdst as u32) << 24 | (data0 as u32) << 8 | addr as u32]
}

const DS_WRITE_B32: u8 = 0x0D;
const DS_READ_B32: u8 = 0x36;

/// The wave size `native` lowers to on a host of 32-lane waves.
fn flag_wave(native: &NativeProgram) -> Option<u32> {
    let p = crate::spill::build(native).expect("build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    lowered.expect("lower").wave_size
}

#[test]
fn a_branch_that_only_raises_an_lds_flag_runs_in_waves_of_32() {
    // a read that misses the other host wave's write changes nothing the branch leaves behind
    assert_eq!(flag_wave(&flag_program(None)), Some(32));
    // after the read the branch writes the flag again, with the same constant
    assert_eq!(flag_wave(&flag_program(Some(1))), Some(32));
}

#[test]
fn a_branch_that_writes_lds_two_different_values_keeps_64_lanes() {
    // a second value after the read: what the flag ends up holding depends on what was read
    assert_eq!(flag_wave(&flag_program(Some(2))), Some(64));
}

#[test]
fn both_host_waves_observe_the_lds_flag_after_the_join() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };

    let native = flag_program(Some(1));
    let p = crate::spill::build(&native).expect("build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut validator) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut dxil = shader.dxil.clone();
        validator.validate(&mut dxil).expect("validate the split wave shader");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware adapter, skipping flag dispatches");
        return;
    };
    let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the output points at a feature structure of the specified size.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1,
            (&raw mut waves).cast(),
            size_of_val(&waves) as u32,
        )
    }
    .expect("query host wave sizes");
    if !waves.WaveOps.as_bool() || waves.WaveLaneCountMax != 32 {
        eprintln!("not a 32-lane host, skipping flag dispatches");
        return;
    }
    let (root, pso) = host.compute_pipeline(&shader).expect("create the split wave pipeline");
    for active in [0, 1, 31, 32, 33, 63, 64] {
        // Exercise both sides of the branch's scalar skip.
        for skip in [0, 1] {
            let mut ud = vec![0; shader.user_data_dwords() as usize];
            for u in &shader.user_data {
                if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
                    ud[u.index as usize] = [active, skip][d as usize];
                }
            }
            let out = host
                .dispatch(&root, &pso, &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                })
                .expect("dispatch the split wave pipeline");
            assert_eq!(out[0], [1 + u32::from(active != 0); 64], "{active} active lanes, skip {skip}");
        }
    }
    eprintln!("all 14 flag dispatches passed on a 32-lane hardware adapter");
}

#[test]
fn single_lane_and_disjoint_masked_lds_lower_to_wave32_and_leave_wave64_untouched() {
    let lower_wave = |native: &NativeProgram, host_wave: u32| -> Option<u32> {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, native).expect("io::raise");
        let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
        let out = lower::lower(&lower::Parts {
            native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        lower::TEST_HOST_WAVE.set(was);
        out.wave_size
    };

    // 1. Single-lane (`v0 == 0`) read-modify-write of LDS dword 0 inside a 64-thread wave64 CS.
    let single_lane = [
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE82_246A, // s_and_saveexec_b64 s[2:3], vcc
        0xBF88_0007, // s_cbranch_execz DONE
        0x7E02_0280, // v_mov_b32 v1, 0
        0xD8D8_0000,
        0x0200_0001, // ds_read_b32 v2, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A04_0481, // v_add_nc_u32 v2, 1, v2
        0xD834_0000,
        0x0000_0201, // ds_write_b32 v1, v2
        0xBEFE_0402, // DONE: s_mov_b64 exec, s[2:3]
    ];
    let mut native = native_of(&single_lane, true, 64);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15;
    }
    assert_eq!(lower_wave(&native, 32), Some(32));
    // On AMD (`host_max_wave == 64`), wave64 stays untouched at 64.
    assert_eq!(lower_wave(&native, 64), Some(64));

    // 2. Masked dynamic LDS read at `offset:16` (`(v0 & 0x1ffffffc) + 16 >= 16`)
    //    paired with constant LDS write at `offset:4` (`[4, 8)`) in one lane branch.
    let disjoint_masked = [
        0x7D8A_0080, // v_cmp_ne_u32 vcc, 0, v0
        0xBE82_246A, // s_and_saveexec_b64 s[2:3], vcc
        0xBF88_0009, // s_cbranch_execz DONE
        0x3604_00FF,
        0x1FFF_FFFC, // v_and_b32 v2, lit(0x1ffffffc), v0
        0xD8D8_0010,
        0x0200_0002, // ds_read_b32 v2, v2 offset:16
        0x7E06_0280, // v_mov_b32 v3, 0
        0xD834_0004,
        0x0000_0203, // ds_write_b32 v3, v2 offset:4
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBEFE_0402, // DONE: s_mov_b64 exec, s[2:3]
    ];
    let mut native2 = native_of(&disjoint_masked, true, 64);
    if let StageIo::Cs(cs) = &mut native2.io {
        cs.rsrc2 |= 2 << 15;
    }
    assert_eq!(lower_wave(&native2, 32), Some(32));
    assert_eq!(lower_wave(&native2, 64), Some(64));
}

#[test]
fn dead_wqm_live_mask_skip_is_elided_by_deep_without_skips() {
    // Entry saves EXEC into s[40:41], enters an outer `s_cbranch_execz`, then
    // checks `s_and_saveexec_b64 s[20:21], s[40:41]; s_cbranch_execz` around
    // a scalar change (`s_mov_b32 s0, 7`) read after the join.
    let words: [u32; 12] = [
        0xBEA8_047E, // 0: s_mov_b64 s[40:41], exec
        0xBEFE_0A7E, // 1: s_wqm_b64 exec, exec
        0x7D88_0080, // 2: v_cmp_gt_u32 vcc, 0, v0
        0xBE80_246A, // 3: s_and_saveexec_b64 s[0:1], vcc
        0xBF88_0006, // 4: s_cbranch_execz EXIT (word 11 = 4 + 1 + 6)
        0xBE94_2428, // 5: s_and_saveexec_b64 s[20:21], s[40:41]
        0xBF88_0001, // 6: s_cbranch_execz JOIN (word 8 = 6 + 1 + 1)
        0xBE80_0387, // 7: s_mov_b32 s0, 7
        0xBEFE_0414, // 8: JOIN: s_mov_b64 exec, s[20:21]
        0x7E02_0200, // 9: v_mov_b32 v1, s0
        0xBEFE_0400, // 10: s_mov_b64 exec, s[0:1]
        0xBF81_0000, // 11: EXIT: s_endpgm
    ];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&bytes, true, 4).expect("ir::build");
    let deep = ir::without_skips(&p, true).expect("deep without_skips elides dead WQM skip");
    let remaining_execz = deep
        .blocks
        .iter()
        .filter(|b| b.insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .count();
    assert_eq!(remaining_execz, 0);
}

/// Every console wave loops `wave_id + 1` times. Only lanes >= `s0` write and read
/// the first active lane's value on each visit, so different waves meet different
/// numbers of times in the same group.
fn independently_looping_waves(threads: u32) -> NativeProgram {
    let mut words = vec![
        0x340A_0082, // v_lshlrev_b32 v5, 2, v0: output address
        0x2C0C_0086, // v_lshrrev_b32 v6, 6, v0: console wave id
        0x7E20_0506, // v_readfirstlane_b32 s16, v6
        0x8011_8110, // s_add_u32 s17, s16, 1: loop count
        0xBE92_0380, // s_mov_b32 s18, 0: iteration
        0xBE93_107E, // s_bcnt1_i32_b64 s19, exec: wave64 lane count
        0x360E_00BF, // v_and_b32 v7, 63, v0: console lane
        0x7D86_0E00, // v_cmp_le_u32 vcc, s0, v7
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000, // s_cbranch_execz to restore
    ];
    let skip = words.len() - 1;
    let head = words.len();
    words.extend([
        0x4A04_0012, // v_add_nc_u32 v2, s18, v0
        0x7E28_0502, // v_readfirstlane_b32 s20, v2
        0x7E04_0214, // v_mov_b32 v2, s20
        0x4A04_0413, // v_add_nc_u32 v2, s19, v2
        0xE070_1000,
        0x8002_0205, // buffer_store_dword v2, v5, s[8:11]
        0x8012_8112, // s_add_u32 s18, s18, 1
        0xBF0A_1112, // s_cmp_lt_u32 s18, s17
    ]);
    let back = (head as i32 - (words.len() as i32 + 1)) as i16;
    words.push(0xBF85_0000 | u32::from(back as u16)); // s_cbranch_scc1
    words[skip] |= (words.len() - skip - 1) as u32;
    words.push(0xBEFE_040C); // restore EXEC
    native_of(&words, true, threads)
}

#[test]
fn independent_wave_loops_translate_and_validate() {
    let c = crate::dxbc::build(&[]);
    let container = crate::Container::parse(&c).expect("test container");
    for threads in [128, 256] {
        let native = independently_looping_waves(threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("native IR");
        let was = lower::TEST_HOST_WAVE.replace(Some(32));
        let mut shader = lower::with_half_meets(|| super::widen(&container, &native, &p, false))
            .map(|(shader, _)| shader)
            .expect("independent wave64 control flow");
        lower::TEST_HOST_WAVE.set(was);
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut shader.dxil)
                .expect("independent waves validate");
        }
        assert!(shader.root_uavs.is_empty(), "fits in LDS without scratch UAV");
    }
}

#[test]
fn full_lds_scratch_validates() {
    let mut native = independently_looping_waves(128);
    let StageIo::Cs(cs) = &mut native.io else {
        unreachable!()
    };
    cs.rsrc2 = (64 << 15) | (7 << 7) | (20 << 1); // 32 KiB guest LDS
    let program = ir::build(&native.code, true, native.vgprs).expect("ir::build");
    let bytes = crate::dxbc::build(&[]);
    let container = crate::Container::parse(&bytes).expect("test container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let shader = super::lds_lockstep(&container, &native, &program);
    lower::TEST_HOST_WAVE.set(was);
    let mut shader = shader.expect("full 32 KiB LDS spills private words to SLOT_WAVE_SCRATCH");
    assert_eq!(shader.root_uavs, [super::SLOT_WAVE_SCRATCH]);
    assert!(shader.user_data.iter().any(|u| u.root == RootType::Other(super::USER_GROUPS_X)));
    assert!(shader.user_data.iter().any(|u| u.root == RootType::Other(super::USER_GROUPS_Y)));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil)
            .expect("full LDS with UAV scratch validates");
    }
}

#[test]
fn empty_half_loop_lockstep_validates() {
    let write = 0x36 << 26 | 0x0d << 18;
    let read = 0x36 << 26 | 0x36 << 18;
    for retire_after_first in [false, true] {
        let mut body = vec![
            0x340a_0082,
            0x7e06_0280,
            write,
            3 << 8 | 5,
            0x3a04_00a0,
            0x3404_0482,
            0xbe92_0380,
        ];
        if retire_after_first {
            body.extend([0xbe90_0380, 0xbe8c_047e, 0x7d86_0010, 0xbe8e_246a, 0xbf88_0009]);
        } else {
            body.extend([0x7d86_0001, 0xbe8c_246a, 0xbf88_0008]);
        }
        body.extend([read, 3 << 24 | 5, 0x4a06_0681, write, 3 << 8 | 5]);
        if retire_after_first {
            body.push(0xbe90_0301);
        }
        body.extend([
            0x8012_8112,
            0xbf0a_0012,
            if retire_after_first { 0xbf85_fff4 } else { 0xbf85_fff8 },
            0xbefe_040c,
            read,
            3 << 24 | 2,
            0xe070_1000,
            0x8002_0305,
        ]);
        let mut native = native_of(&body, true, 64);
        let StageIo::Cs(cs) = &mut native.io else {
            unreachable!()
        };
        cs.rsrc2 |= 1 << 15;
        let program = ir::build(&native.code, true, native.vgprs).expect("ir::build");
        let bytes = crate::dxbc::build(&[]);
        let container = crate::Container::parse(&bytes).expect("test container");
        let was = lower::TEST_HOST_WAVE.replace(Some(32));
        let mut shader = super::lds_lockstep(&container, &native, &program).expect("lockstep LDS loop");
        lower::TEST_HOST_WAVE.set(was);
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut shader.dxil).expect("lockstep loop validates");
        }
    }
}

#[test]
fn with_shader_scopes_hash_and_skips_formula_operation() {
    assert!(!super::pair_skipped());
    super::with_shader(super::PAIR_SKIP_DEFAULT, || {
        assert!(super::pair_skipped());
        super::with_shader("fedcba9876543210", || {
            assert!(!super::pair_skipped());
        });
        assert!(super::pair_skipped());
    });
    assert!(!super::pair_skipped());
}

#[test]
fn exact64_list_and_wide_skip_defaults_work() {
    assert_eq!(super::exact64_list(None), Some(vec![]));
    assert_eq!(super::exact64_list(Some("1")), Some(vec![]));
    assert_eq!(super::exact64_list(Some("0")), None);
    assert_eq!(super::exact64_list(Some("")), None);
    assert_eq!(
        super::exact64_list(Some("71883E40, 7168dd78+")),
        Some(vec!["71883e40".to_owned(), "7168dd78".to_owned()])
    );
    // Reflection / screen-probe hashes are in WIDE_SKIP_DEFAULT.
    assert!(!super::wide_fallback_skipped());
    super::with_shader("71883e40620a567a", || {
        assert!(super::wide_fallback_skipped());
    });
    super::with_shader("02384a60fda6f2d0", || {
        assert!(!super::wide_fallback_skipped());
    });
    // exact64() is strictly wave32-only (false on AMD wave64).
    let was = lower::TEST_HOST_WAVE.replace(Some(64));
    assert!(!super::exact64());
    lower::TEST_HOST_WAVE.set(Some(32));
    assert!(super::exact64());
    lower::TEST_HOST_WAVE.set(was);
}

#[test]
fn folded_with_exact_lds_translates_and_validates() {
    // One console wave of 64 threads with divergent LDS read+write folded onto a 32-lane warp
    // with `with_exact_lds` (`VICTORY_EXACT64`): must emit valid Wave32 DXIL with ordered LDS.
    let native = flag_program(Some(2));
    let bytes = crate::dxbc::build(&[]);
    let container = crate::Container::parse(&bytes).expect("test container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let mut shader = lower::with_exact_lds(|| super::folded(&container, &native, false))
        .expect("folded with exact LDS");
    lower::TEST_HOST_WAVE.set(was);
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil)
            .expect("folded exact64 DXIL validates");
    }
    let c = crate::Container::parse(&shader.dxil).expect("dxil container");
    let psv = c.part(crate::FourCC(*b"PSV0")).expect("PSV0").data;
    let wave_min = u32::from_le_bytes(psv[20..24].try_into().unwrap());
    let wave_max = u32::from_le_bytes(psv[24..28].try_into().unwrap());
    let threads_x = u32::from_le_bytes(psv[40..44].try_into().unwrap());
    assert_eq!((wave_min, wave_max), (32, 32));
    assert_eq!(threads_x, 32);
}

/// Builds a synthetic console `wave64` mesh shader container + `NativeProgram`
/// with `SV_Position` output.
fn wave64_mesh_program(words: &[u32], threads: u32, lds_bytes: u32) -> (Vec<u8>, NativeProgram) {
    let position = super::container::SigElement {
        name: "SV_Position".into(),
        index: 0,
        kind: 3,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0xF,
        half: false,
    };
    let osg1 = super::container::signature(&[position], false);
    let bytes = crate::dxbc::build(&[(crate::dxbc::FourCC::OSG1, &osg1)]);
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 12,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(crate::native::MeshIo {
            outputs: vec![],
            clip_cntl: 0,
            threads,
            max_vertices: threads,
            max_primitives: threads,
            topology: 2,
            lds_bytes,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    (bytes, native)
}

fn translate_mesh_on(
    bytes: &[u8],
    native: &NativeProgram,
    host_wave: u32,
    emulate_mesh: bool,
) -> Result<HostShader, ShaderError> {
    let c = crate::Container::parse(bytes).expect("test container");
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native)?;
    let was_wave = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let was_emu = lower::TEST_EMULATE_MESH.replace(Some(emulate_mesh));
    let r = super::emit(&c, native, &p, &st, &io, &res);
    lower::TEST_HOST_WAVE.set(was_wave);
    lower::TEST_EMULATE_MESH.set(was_emu);
    r
}

fn psv0_wave_and_threads(dxil: &[u8]) -> (u32, u32, u32) {
    let c = crate::Container::parse(dxil).expect("dxil container");
    let psv = c.part(crate::FourCC(*b"PSV0")).expect("PSV0").data;
    let wave_min = u32::from_le_bytes(psv[20..24].try_into().unwrap());
    let wave_max = u32::from_le_bytes(psv[24..28].try_into().unwrap());
    let threads_x = u32::from_le_bytes(psv[40..44].try_into().unwrap());
    (wave_min, wave_max, threads_x)
}

#[test]
fn emulated_wave64_mesh_ballot_readlane_lowers_to_wave32() {
    // 64-thread console wave64 mesh shader using ballot (`v_cmp_gt_u32` +
    // `v_mbcnt_lo/hi`) AND cross-half `v_readlane_b32` (lane 40 from the upper
    // 32-lane half, lane 5 from the lower 32-lane half) to pack primitive indices:
    //   prim[t] = min(t, 48) | (40 << 10) | (5 << 20)
    let mut words = vec![
        0x7D88_00B0, // v_cmp_gt_u32 vcc, 48, v0        (lanes 0..47 active across both halves)
        0xD765_0001, // v_mbcnt_lo_u32_b32 v1, vcc_lo, 0
        0x0001_006A,
        0xD766_0001, // v_mbcnt_hi_u32_b32 v1, vcc_hi, v1
        0x0002_026B,
    ];
    words.extend_from_slice(&readlane(2, 0, 40)); // v_readlane_b32 s2, v0, 40 (upper half)
    words.extend_from_slice(&readlane(3, 0, 5));  // v_readlane_b32 s3, v0, 5  (lower half)
    words.extend_from_slice(&[
        0x8F02_8A02, // s_lshl_b32 s2, s2, 10
        0x8F03_9403, // s_lshl_b32 s3, s3, 20
        0x3812_0202, // v_or_b32 v9, s2, v1
        0x3812_1203, // v_or_b32 v9, s3, v9
        0x7E08_02F0, // v_mov_b32 v4, 0.5
        0x7E0A_02F0, // v_mov_b32 v5, 0.5
        0x7E0C_02F0, // v_mov_b32 v6, 0.5
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0xF800_0941, // exp prim v9, off, off, off done
        0x0000_0009,
        0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
        0x0706_0504,
        S_ENDPGM,
    ]);
    let (bytes, native) = wave64_mesh_program(&words, 64, 0);
    let (emu_before, lowered_before, stuck_before, _, full_before) = super::wave32_mesh_stats();
    let mut shader = translate_mesh_on(&bytes, &native, 32, true)
        .expect("wave64 emulated MS with ballot+readlane lowers on wave32");
    let (emu_after, lowered_after, stuck_after, _, full_after) = super::wave32_mesh_stats();
    assert!(emu_after >= emu_before + 1);
    assert!(lowered_after >= lowered_before + 1);
    assert!(full_after >= full_before + 1);
    assert_eq!(stuck_after, stuck_before);

    assert_eq!(psv0_wave_and_threads(&shader.dxil), (32, 32, 64));
    let mut emu = shader.mesh_emulation.clone().expect("mesh_emulation");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil)
            .expect("lowered wave32 emulated-mesh CS DXIL validates");
        v.validate(&mut emu.vs_dxil)
            .expect("emulated-mesh pass-through VS DXIL validates");
    }

    // Verify wave64 (AMD) emulated-mesh output still declares WaveSize=(64, 64)
    // and never touches wave32 mesh stats.
    let (emu_amd_before, lowered_amd_before, _, _, _) = super::wave32_mesh_stats();
    let mut amd_shader = translate_mesh_on(&bytes, &native, 64, true)
        .expect("wave64 emulated MS on wave64 host");
    let (emu_amd_after, lowered_amd_after, _, _, _) = super::wave32_mesh_stats();
    assert_eq!(psv0_wave_and_threads(&amd_shader.dxil), (64, 64, 64));
    assert_eq!((emu_amd_after, lowered_amd_after), (emu_amd_before, lowered_amd_before));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut amd_shader.dxil)
            .expect("wave64 emulated-mesh CS DXIL validates");
    }

    // Execute the lowered wave32 emulated-mesh CS on D3D12 (hardware or WARP)
    // and verify every single one of the 64 primitive index slots matches the
    // exact 64-lane expected value.
    let expected: Vec<u32> = (0..64u32)
        .map(|t| t.min(48) | (40 << 10) | (5 << 20))
        .collect();
    for (label, warp) in [("hardware", false), ("WARP", true)] {
        let Ok(host) = Host::new(warp) else {
            continue;
        };
        match host.dispatch_emulated_mesh(&shader, 1) {
            Ok(out) => {
                assert_eq!(&out[..64], &expected[..], "{label}: lowered wave32 MS prim indices mismatch");
                eprintln!("{label}: wave32 emulated-mesh ballot+readlane 64/64 prims exact");
            }
            Err(e) => {
                // Wave64-only hardware rejects WaveSize(32) CS PSOs; WARP runs it.
                eprintln!("{label}: skipped wave32 emulated-mesh dispatch: {e}");
            }
        }
    }
}

#[test]
fn emulated_wave64_mesh_intra_wave_lds_lowers_to_wave32() {
    // 64-thread console wave64 mesh shader sharing LDS across lanes 0..31 and
    // 32..63 WITHOUT an explicit `s_barrier` (relies on console 64-lane lockstep):
    //   lds[v0] = v0; prim[v0] = lds[v0 ^ 32]
    let mut words = vec![
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0          (v1 = v0 * 4)
    ];
    words.extend_from_slice(&ds(DS_WRITE_B32, 0, 1, 0)); // ds_write_b32 v1, v0
    words.extend_from_slice(&[
        0x3A04_00A0, // v_xor_b32 v2, 32, v0             (v2 = v0 ^ 32)
        0x3404_0482, // v_lshlrev_b32 v2, 2, v2          (v2 = (v0 ^ 32) * 4)
    ]);
    words.extend_from_slice(&ds(DS_READ_B32, 9, 2, 0)); // ds_read_b32 v9, v2
    words.extend_from_slice(&[
        0x7E08_02F0, // v_mov_b32 v4, 0.5
        0x7E0A_02F0, // v_mov_b32 v5, 0.5
        0x7E0C_02F0, // v_mov_b32 v6, 0.5
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0xF800_0941, // exp prim v9, off, off, off done
        0x0000_0009,
        0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
        0x0706_0504,
        S_ENDPGM,
    ]);
    let (bytes, native) = wave64_mesh_program(&words, 64, 256);
    let mut shader = translate_mesh_on(&bytes, &native, 32, true)
        .expect("wave64 emulated MS with intra-wave LDS lowers on wave32");
    assert_eq!(psv0_wave_and_threads(&shader.dxil), (32, 32, 64));
    let mut emu = shader.mesh_emulation.clone().expect("mesh_emulation");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil)
            .expect("lowered wave32 LDS emulated-mesh CS DXIL validates");
        v.validate(&mut emu.vs_dxil)
            .expect("emulated-mesh pass-through VS DXIL validates");
    }

    let expected: Vec<u32> = (0..64u32).map(|t| t ^ 32).collect();
    for (label, warp) in [("hardware", false), ("WARP", true)] {
        let Ok(host) = Host::new(warp) else {
            continue;
        };
        match host.dispatch_emulated_mesh(&shader, 1) {
            Ok(out) => {
                assert_eq!(&out[..64], &expected[..], "{label}: lowered wave32 LDS MS prim indices mismatch");
                eprintln!("{label}: wave32 emulated-mesh intra-wave LDS 64/64 prims exact");
            }
            Err(e) => {
                eprintln!("{label}: skipped wave32 LDS emulated-mesh dispatch: {e}");
            }
        }
    }
}

#[test]
fn emulated_wave64_mesh_divergent_branch_lowers_to_wave32() {
    // 64-thread console wave64 mesh shader whose cross-half ballot + readlane
    // sits inside a per-lane branch (`if (v0 < 48) { ... }`), exercising
    // `emit_forms` (`without_skips` / `widen`) on emulated mesh shaders.
    let mut words = vec![
        0x7E12_0280, // v_mov_b32 v9, 0
        0x7D88_00B0, // v_cmp_gt_u32 vcc, 48, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_000A, // s_cbranch_execz +10 (skips body to s_mov_b64 exec)
        0xD765_0001, // v_mbcnt_lo_u32_b32 v1, vcc_lo, 0
        0x0001_006A,
        0xD766_0001, // v_mbcnt_hi_u32_b32 v1, vcc_hi, v1
        0x0002_026B,
    ];
    words.extend_from_slice(&readlane(2, 0, 40)); // v_readlane_b32 s2, v0, 40 (2 words)
    words.extend_from_slice(&readlane(3, 0, 5));  // v_readlane_b32 s3, v0, 5  (2 words)
    words.extend_from_slice(&[
        0x8F02_8A02, // s_lshl_b32 s2, s2, 10
        0x3812_0202, // v_or_b32 v9, s2, v1
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E08_02F0, // v_mov_b32 v4, 0.5
        0x7E0A_02F0, // v_mov_b32 v5, 0.5
        0x7E0C_02F0, // v_mov_b32 v6, 0.5
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0xF800_0941, // exp prim v9, off, off, off done
        0x0000_0009,
        0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
        0x0706_0504,
        S_ENDPGM,
    ]);
    let (bytes, native) = wave64_mesh_program(&words, 64, 0);
    let mut shader = translate_mesh_on(&bytes, &native, 32, true)
        .expect("divergent wave64 emulated MS lowers on wave32");
    assert_eq!(psv0_wave_and_threads(&shader.dxil), (32, 32, 64));
    let mut emu = shader.mesh_emulation.clone().expect("mesh_emulation");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil)
            .expect("divergent wave32 emulated-mesh CS DXIL validates");
        v.validate(&mut emu.vs_dxil)
            .expect("divergent emulated-mesh pass-through VS DXIL validates");
        eprintln!("dxil.dll=OK (divergent emulated-mesh CS + VS)");
    }
}

#[test]
fn emulated_wave64_mesh_lane_id_uses_wave_independent_fast_path_and_culls_oob_prims() {
    // Standard 64-thread console wave64 mesh shader (the GabeGTA6 / GTA VI pattern):
    // uses `v_mbcnt_lo/hi(-1, ...)` only to obtain its 0..63 lane index plus explicit
    // `s_barrier` around LDS. On wave32 hosts, this must take the wave-independent
    // fast path (`WaveSize = None`, `lane = flat & 63`, zero wave_base/split_lds overhead)
    // and cull out-of-range vertex indices, while leaving AMD (`host_max_wave = 64`)
    // completely unchanged (`WaveSize = (64, 64)`).
    let mut words = vec![
        0xD765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        0xD766_0001, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x0002_02C1,
        0x3402_0282, // v_lshlrev_b32 v2, 2, v1
    ];
    words.extend_from_slice(&ds(DS_WRITE_B32, 0, 2, 1)); // ds_write_b32 v2, v1
    words.push(0xBF8A_0000); // s_barrier
    words.extend_from_slice(&ds(DS_READ_B32, 9, 2, 0)); // ds_read_b32 v9, v2
    words.extend_from_slice(&[
        0x7E08_02F0, // v_mov_b32 v4, 0.5
        0x7E0A_02F0, // v_mov_b32 v5, 0.5
        0x7E0C_02F0, // v_mov_b32 v6, 0.5
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0xF800_0941, // exp prim v9, off, off, off done
        0x0000_0009,
        0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
        0x0706_0504,
        S_ENDPGM,
    ]);
    let (bytes, native) = wave64_mesh_program(&words, 64, 256);
    let (emu_before, lowered_before, stuck_before, fast_before, _) = super::wave32_mesh_stats();
    let mut shader = translate_mesh_on(&bytes, &native, 32, true)
        .expect("standard wave64 emulated MS translates on wave32 fast path");
    let (emu_after, lowered_after, stuck_after, fast_after, _) = super::wave32_mesh_stats();
    assert!(emu_after >= emu_before + 1);
    assert!(lowered_after >= lowered_before + 1);
    assert!(fast_after >= fast_before + 1);
    assert_eq!(stuck_after, stuck_before);
    // Wave-independent fast path declares no WaveSize (PSV0 wave_min == 0, wave_max == u32::MAX).
    assert_eq!(psv0_wave_and_threads(&shader.dxil), (0, u32::MAX, 64));
    let mut emu = shader.mesh_emulation.clone().expect("mesh_emulation");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil)
            .expect("fast-path emulated-mesh CS DXIL validates");
        v.validate(&mut emu.vs_dxil)
            .expect("fast-path emulated-mesh VS DXIL validates");
        eprintln!("dxil.dll=OK (GabeGTA6 wave-independent fast-path CS + VS)");
    }

    // AMD (`host_max_wave = 64`) must remain unchanged (`WaveSize = (64, 64)`).
    let amd_shader = translate_mesh_on(&bytes, &native, 64, true)
        .expect("wave64 emulated MS on AMD");
    assert_eq!(psv0_wave_and_threads(&amd_shader.dxil), (64, 64, 64));
}

#[test]
fn task31_mesh_ab_switches_fast_full_and_oob_cull_work() {
    // 1. Standard fast-path shader (`v_mbcnt(-1, 0)` + explicit `s_barrier` LDS):
    let mut fast_words = vec![
        0xD765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        0xD766_0001, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x0002_02C1,
        0x3402_0282, // v_lshlrev_b32 v2, 2, v1
    ];
    fast_words.extend_from_slice(&ds(DS_WRITE_B32, 0, 2, 1));
    fast_words.push(0xBF8A_0000); // s_barrier
    fast_words.extend_from_slice(&ds(DS_READ_B32, 9, 2, 0));
    fast_words.extend_from_slice(&[
        0x7E08_02F0, 0x7E0A_02F0, 0x7E0C_02F0, 0x7E0E_02F2,
        0xF800_0941, 0x0000_0009,
        0xF800_08CF, 0x0706_0504,
        S_ENDPGM,
    ]);
    let (fast_bytes, fast_native) = wave64_mesh_program(&fast_words, 64, 256);

    // `VICTORY_MESH_FAST=0`: forces standard MS onto full WaveSize=(32, 32) lowering.
    let prev_fast = lower::TEST_MESH_FAST.replace(Some(false));
    let mut forced_full = translate_mesh_on(&fast_bytes, &fast_native, 32, true)
        .expect("VICTORY_MESH_FAST=0 lowers standard MS via full wave32 path");
    lower::TEST_MESH_FAST.set(prev_fast);
    assert_eq!(psv0_wave_and_threads(&forced_full.dxil), (32, 32, 64));

    // `VICTORY_MESH_OOB_CULL=0`: disables wave32 OOB corner cull and still validates.
    let prev_cull = lower::TEST_MESH_OOB_CULL.replace(Some(false));
    let mut no_cull = translate_mesh_on(&fast_bytes, &fast_native, 32, true)
        .expect("VICTORY_MESH_OOB_CULL=0 translates cleanly");
    lower::TEST_MESH_OOB_CULL.set(prev_cull);
    assert_eq!(psv0_wave_and_threads(&no_cull.dxil), (0, u32::MAX, 64));
    let with_cull = translate_mesh_on(&fast_bytes, &fast_native, 32, true).unwrap();
    assert_ne!(no_cull.dxil, with_cull.dxil, "OOB cull toggle must change emitted DXIL");

    // 2. Real cross-lane shader (`v_readlane_b32` crossing halves):
    let mut full_words = vec![
        0x7D88_00B0, // v_cmp_gt_u32 vcc, 48, v0
        0xD765_0001, 0x0001_006A,
        0xD766_0001, 0x0002_026B,
    ];
    full_words.extend_from_slice(&readlane(2, 0, 40));
    full_words.extend_from_slice(&[
        0x3812_0202, // v_or_b32 v9, s2, v1
        0x7E08_02F0, 0x7E0A_02F0, 0x7E0C_02F0, 0x7E0E_02F2,
        0xF800_0941, 0x0000_0009,
        0xF800_08CF, 0x0706_0504,
        S_ENDPGM,
    ]);
    let (full_bytes, full_native) = wave64_mesh_program(&full_words, 64, 0);

    // `VICTORY_MESH_FULL=0`: fast-path shader still succeeds, full-path shader is refused.
    let prev_full = lower::TEST_MESH_FULL.replace(Some(false));
    let fast_ok = translate_mesh_on(&fast_bytes, &fast_native, 32, true);
    let full_refused = translate_mesh_on(&full_bytes, &full_native, 32, true);
    lower::TEST_MESH_FULL.set(prev_full);
    assert!(fast_ok.is_ok(), "fast-path MS must still succeed under VICTORY_MESH_FULL=0");
    assert!(
        matches!(full_refused, Err(ShaderError::Unsupported { .. })),
        "full-path MS must be refused under VICTORY_MESH_FULL=0, got: {full_refused:?}"
    );

    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut forced_full.dxil).expect("VICTORY_MESH_FAST=0 CS validates");
        v.validate(&mut no_cull.dxil).expect("VICTORY_MESH_OOB_CULL=0 CS validates");
        eprintln!("dxil.dll=OK (Task 31 A/B switches CS)");
    }
}

#[test]
fn wave32_cs_bisect_switches_and_form_stats_work() {
    // Defaults: T23 single-wave, LDS regions, and local-any ON; folded opt-in OFF.
    assert!(super::single_wave_enabled());
    assert!(super::lds_regions_enabled());
    assert!(super::local_any_enabled());
    let was = lower::TEST_HOST_WAVE.replace(Some(64));
    assert!(!super::wave_folded_on());
    lower::TEST_HOST_WAVE.set(Some(32));
    assert!(!super::wave_folded_on());

    // Translate a simple wave64 compute shader on wave32 and verify form telemetry
    // records both the thread-local form and the atomic form breakdown counter.
    let before = super::wave32_compute_form_stats();
    super::take_last_cs_form();
    let native = native_of(&[0x7E00_0280, S_ENDPGM], true, 64);
    let program = ir::build(&native.code, true, native.vgprs).expect("ir::build");
    let st = structure::structure(&program).expect("structure");
    let io = io::raise(&program, &native).expect("io::raise");
    let res = resource::track(&program, &native.layout, native.stage, Some(&st)).expect("resource");
    let bytes = crate::dxbc::build(&[]);
    let container = crate::Container::parse(&bytes).expect("test container");
    let _shader = super::emit(&container, &native, &program, &st, &io, &res).expect("emit wave64 cs");
    let form = super::take_last_cs_form();
    let after = super::wave32_compute_form_stats();
    lower::TEST_HOST_WAVE.set(was);

    assert_eq!(form, Some("plain"));
    assert!(
        after.plain > before.plain,
        "plain form counter must increment: before={before:?} after={after:?}"
    );
}

#[test]
fn wave32_dpp_rowmask_uses_console_lane_for_upper_half() {
    // Wave64 CS with VOP1 DPP16 (`v_mov_b32 v1, v0 row_shr:1`) whose `row_mask` differs
    // across the two 32-lane halves (`0xc` = rows 2..3 only) vs symmetric (`0xf`).
    let make = |row_mask: u32| {
        let dpp_word = (row_mask << 28) | (0xF << 24) | (1 << 19) | (0x111 << 8);
        native(&[
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7E02_02FA, // v_mov_b32 v1, dpp16
            dpp_word,
            0x38 << 26 | 0x1C << 18,
            0x80 << 24 | 2 << 16 | 1 << 8, // buffer_store_dword v1, off, s[8:11], 0
        ])
    };
    let asym = make(0xC);
    let sym = make(0xF);
    let emit_on = |n: &NativeProgram, host_wave: u32, fix: bool| {
        let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
        let prev = lower::TEST_W32_DPP_ROWMASK_FIX.replace(Some(fix));
        let p = ir::build(&n.code, true, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let io = io::raise(&p, n).expect("io::raise");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("resource");
        let bytes = crate::dxbc::build(&[]);
        let c = crate::Container::parse(&bytes).expect("container");
        let out = super::emit(&c, n, &p, &st, &io, &res).expect("emit");
        lower::TEST_W32_DPP_ROWMASK_FIX.set(prev);
        lower::TEST_HOST_WAVE.set(was);
        out
    };
    let mut asym32 = emit_on(&asym, 32, true);
    let asym32_off = emit_on(&asym, 32, false);
    let mut sym32 = emit_on(&sym, 32, true);
    let sym32_off = emit_on(&sym, 32, false);
    let mut asym64 = emit_on(&asym, 64, true);
    let asym64_off = emit_on(&asym, 64, false);

    assert_ne!(
        asym32.dxil, asym32_off.dxil,
        "row_mask:0xc on wave32 must emit console_thread & 63 via wave_base"
    );
    assert_eq!(
        sym32.dxil, sym32_off.dxil,
        "symmetric row_mask:0xf on wave32 must stay byte-identical"
    );
    assert_eq!(
        asym64.dxil, asym64_off.dxil,
        "AMD wave64 must stay 100% byte-identical"
    );

    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut asym32.dxil).expect("dpp row_mask:0xc wave32 validates");
        v.validate(&mut sym32.dxil).expect("dpp row_mask:0xf wave32 validates");
        v.validate(&mut asym64.dxil).expect("dpp row_mask:0xc wave64 validates");
    }
}

#[test]
fn wave32_nonuniform_readfirstlane_allocates_exchange() {
    // Non-uniform `v_readfirstlane_b32 s2, v0` (reads per-lane thread ID) with no other
    // cross-lane op: on wave32 it MUST allocate exchange LDS and emit barriers so both
    // 32-lane halves receive lane 0's value (not lane 0 vs lane 32).
    let nonuni = native(&[
        0x7E04_0500, // v_readfirstlane_b32 s2, v0
        0x7E02_0202, // v_mov_b32 v1, s2
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 1 << 8, // buffer_store_dword v1, off, s[8:11], 0
    ]);
    // Uniform `v_readfirstlane_b32 s2, v1` (from constant `v1 = 7`): must NOT allocate
    // exchange barriers on wave32.
    let uni = native(&[
        0x7E02_0287, // v_mov_b32 v1, 7
        0x7E04_0501, // v_readfirstlane_b32 s2, v1
        0x7E02_0202, // v_mov_b32 v1, s2
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 1 << 8, // buffer_store_dword v1, off, s[8:11], 0
    ]);
    let emit_on = |n: &NativeProgram, host_wave: u32, fix: bool| {
        let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
        let prev = lower::TEST_W32_FIRSTLANE_FIX.replace(Some(fix));
        let p = ir::build(&n.code, true, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let io = io::raise(&p, n).expect("io::raise");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("resource");
        let bytes = crate::dxbc::build(&[]);
        let c = crate::Container::parse(&bytes).expect("container");
        let out = super::emit(&c, n, &p, &st, &io, &res).expect("emit");
        lower::TEST_W32_FIRSTLANE_FIX.set(prev);
        lower::TEST_HOST_WAVE.set(was);
        out
    };
    let mut nonuni32 = emit_on(&nonuni, 32, true);
    let nonuni32_off = emit_on(&nonuni, 32, false);
    let mut uni32 = emit_on(&uni, 32, true);
    let uni32_off = emit_on(&uni, 32, false);
    let mut nonuni64 = emit_on(&nonuni, 64, true);
    let nonuni64_off = emit_on(&nonuni, 64, false);

    assert_ne!(
        nonuni32.dxil, nonuni32_off.dxil,
        "non-uniform v_readfirstlane on wave32 must allocate cross-half exchange"
    );
    assert_eq!(
        uni32.dxil, uni32_off.dxil,
        "uniform v_readfirstlane on wave32 must stay byte-identical"
    );
    assert_eq!(
        nonuni64.dxil, nonuni64_off.dxil,
        "AMD wave64 must stay 100% byte-identical"
    );

    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut nonuni32.dxil).expect("non-uniform v_readfirstlane wave32 validates");
        v.validate(&mut uni32.dxil).expect("uniform v_readfirstlane wave32 validates");
        v.validate(&mut nonuni64.dxil).expect("non-uniform v_readfirstlane wave64 validates");
    }
}

#[test]
fn wave32_plain_and_force_fold_switches_work() {
    use super::cost::{self, Rewrite};

    assert_eq!(super::parse_hash_opt(None), None);
    assert_eq!(super::parse_hash_opt(Some("")), None);
    assert_eq!(super::parse_hash_opt(Some("0")), None);
    assert_eq!(super::parse_hash_opt(Some("1")), Some(Vec::new()));
    assert_eq!(super::parse_hash_opt(Some("ALL")), Some(Vec::new()));
    assert_eq!(
        super::parse_hash_opt(Some("A929109552CE1E84, 488b12f581b37bfc+fecab3f5")),
        Some(vec![
            "a929109552ce1e84".into(),
            "488b12f581b37bfc".into(),
            "fecab3f5".into()
        ])
    );

    // `VICTORY_W32_PLAIN` disables exact float rewrites on wave32 and never affects AMD.
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    assert!(cost::on(Rewrite::MinMaxNonzero));
    assert!(cost::on(Rewrite::Med3Clamp));
    let prev_plain = super::TEST_W32_PLAIN.replace(Some(true));
    assert!(!cost::on(Rewrite::MinMaxNonzero));
    assert!(!cost::on(Rewrite::Med3Clamp));
    super::TEST_W32_PLAIN.set(prev_plain);

    // `VICTORY_W32_FORCE_FOLD` forces a wave64 CS to fold to 32 host threads (`exact64`).
    let n = native(&[
        0x7E02_0287, // v_mov_b32 v1, 7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 1 << 8, // buffer_store_dword v1, off, s[8:11], 0
    ]);
    let p = ir::build(&n.code, true, n.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let io = io::raise(&p, &n).expect("io::raise");
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("resource");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::Container::parse(&bytes).expect("container");
    let prev_fold = super::TEST_W32_FORCE_FOLD.replace(Some(true));
    super::take_last_cs_form();
    let mut folded_shader = super::emit(&c, &n, &p, &st, &io, &res).expect("force-fold emit");
    let form = super::take_last_cs_form();
    super::TEST_W32_FORCE_FOLD.set(prev_fold);
    lower::TEST_HOST_WAVE.set(was);

    assert_eq!(form, Some("exact64"));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut folded_shader.dxil).expect("force-fold wave32 CS validates");
    }
}
