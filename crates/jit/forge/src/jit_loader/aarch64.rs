//! AArch64 ELF and Mach-O relocation handling and instruction-cache flushing.

use super::RelocContext;
use evm2_jit_backend::{Result, eyre};
use object::{Architecture, RelocationFlags, elf, macho};
use std::ffi::c_void;

pub(super) const ARCH: Architecture = Architecture::Aarch64;

pub(super) const STUB_LEN: usize = 16;

#[inline]
pub(super) const fn needs_trampoline(flags: RelocationFlags) -> bool {
    match flags {
        RelocationFlags::Elf { r_type } => {
            matches!(r_type, elf::R_AARCH64_CALL26 | elf::R_AARCH64_JUMP26)
        }
        RelocationFlags::MachO { r_type, r_pcrel: true, r_length: 2 } => {
            matches!(r_type, macho::ARM64_RELOC_BRANCH26)
        }
        _ => false,
    }
}

#[inline]
pub(super) const fn needs_got_slot(flags: RelocationFlags) -> bool {
    match flags {
        RelocationFlags::Elf { r_type } => {
            matches!(r_type, elf::R_AARCH64_ADR_GOT_PAGE | elf::R_AARCH64_LD64_GOT_LO12_NC)
        }
        RelocationFlags::MachO { r_type, r_length: 2, .. } => matches!(
            r_type,
            macho::ARM64_RELOC_GOT_LOAD_PAGE21 | macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12
        ),
        _ => false,
    }
}

pub(super) fn reloc_write_width(flags: RelocationFlags) -> Result<usize> {
    match flags {
        RelocationFlags::Elf { r_type } => match r_type {
            elf::R_AARCH64_NONE => Ok(0),
            elf::R_AARCH64_ABS64 => Ok(8),
            elf::R_AARCH64_PREL32
            | elf::R_AARCH64_CALL26
            | elf::R_AARCH64_JUMP26
            | elf::R_AARCH64_ADR_PREL_PG_HI21
            | elf::R_AARCH64_ADR_GOT_PAGE
            | elf::R_AARCH64_ADD_ABS_LO12_NC
            | elf::R_AARCH64_LDST8_ABS_LO12_NC
            | elf::R_AARCH64_LDST16_ABS_LO12_NC
            | elf::R_AARCH64_LDST32_ABS_LO12_NC
            | elf::R_AARCH64_LDST64_ABS_LO12_NC
            | elf::R_AARCH64_LDST128_ABS_LO12_NC
            | elf::R_AARCH64_LD64_GOT_LO12_NC => Ok(4),
            _ => eyre::bail!("unsupported AArch64 ELF relocation type {r_type:?}"),
        },
        RelocationFlags::MachO { r_type, r_pcrel, r_length } => match (r_type, r_pcrel, r_length) {
            (macho::ARM64_RELOC_UNSIGNED, false, 3) => Ok(8),
            (macho::ARM64_RELOC_UNSIGNED, false, 2) => Ok(4),
            (macho::ARM64_RELOC_BRANCH26, true, 2)
            | (macho::ARM64_RELOC_PAGE21, true, 2)
            | (macho::ARM64_RELOC_PAGEOFF12, false, 2)
            | (macho::ARM64_RELOC_GOT_LOAD_PAGE21, true, 2)
            | (macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12, false, 2) => Ok(4),
            _ => eyre::bail!(
                "unsupported AArch64 Mach-O relocation (type={r_type}, pcrel={r_pcrel}, len={r_length})"
            ),
        },
        other => eyre::bail!("unsupported AArch64 relocation flags {other:?}"),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_relocation(
    flags: RelocationFlags,
    patch_ptr: *mut u8,
    patch_addr: usize,
    _sec_offset: usize,
    target_addr: usize,
    addend: i64,
    has_implicit_addend: bool,
    ctx: &mut RelocContext<'_>,
) -> Result<()> {
    let s = target_addr as i128;
    let a = addend as i128;
    let p = patch_addr as i128;

    match flags {
        RelocationFlags::Elf { r_type } => match r_type {
            elf::R_AARCH64_NONE => Ok(()),
            elf::R_AARCH64_ABS64 => {
                unsafe { patch_ptr.cast::<u64>().write_unaligned((s + a) as u64) };
                Ok(())
            }
            elf::R_AARCH64_PREL32 => {
                let val = i32::try_from(s + a - p)
                    .map_err(|_| eyre::eyre!("R_AARCH64_PREL32 overflow"))?;
                unsafe { patch_ptr.cast::<i32>().write_unaligned(val) };
                Ok(())
            }
            elf::R_AARCH64_CALL26 | elf::R_AARCH64_JUMP26 => {
                apply_branch26(patch_ptr, p, s, a, ctx)
            }
            elf::R_AARCH64_ADR_PREL_PG_HI21 => {
                let page_delta = (((s + a) & !0xFFF) - (p & !0xFFF)) >> 12;
                patch_adrp(patch_ptr, page_delta)
            }
            elf::R_AARCH64_ADR_GOT_PAGE => {
                eyre::ensure!(
                    addend == 0,
                    "unsupported non-zero addend {addend} on AArch64 GOT page"
                );
                let slot_addr = ctx.alloc_got_slot(target_addr)? as i128;
                let page_delta = ((slot_addr & !0xFFF) - (p & !0xFFF)) >> 12;
                patch_adrp(patch_ptr, page_delta)
            }
            elf::R_AARCH64_ADD_ABS_LO12_NC | elf::R_AARCH64_LDST8_ABS_LO12_NC => {
                patch_lo12_scaled(patch_ptr, s + a, 0)
            }
            elf::R_AARCH64_LDST16_ABS_LO12_NC => patch_lo12_scaled(patch_ptr, s + a, 1),
            elf::R_AARCH64_LDST32_ABS_LO12_NC => patch_lo12_scaled(patch_ptr, s + a, 2),
            elf::R_AARCH64_LDST64_ABS_LO12_NC => patch_lo12_scaled(patch_ptr, s + a, 3),
            elf::R_AARCH64_LDST128_ABS_LO12_NC => patch_lo12_scaled(patch_ptr, s + a, 4),
            elf::R_AARCH64_LD64_GOT_LO12_NC => {
                eyre::ensure!(
                    addend == 0,
                    "unsupported non-zero addend {addend} on AArch64 GOT lo12"
                );
                let slot_addr = ctx.alloc_got_slot(target_addr)? as i128;
                patch_lo12_scaled(patch_ptr, slot_addr, 3)
            }
            _ => eyre::bail!("unsupported AArch64 ELF relocation type {r_type:?}"),
        },
        RelocationFlags::MachO { r_type, r_pcrel, r_length } => match (r_type, r_pcrel, r_length) {
            (macho::ARM64_RELOC_UNSIGNED, false, 3) => {
                let implicit = if has_implicit_addend {
                    unsafe { patch_ptr.cast::<i64>().read_unaligned() as i128 }
                } else {
                    0
                };
                unsafe { patch_ptr.cast::<u64>().write_unaligned((s + a + implicit) as u64) };
                Ok(())
            }
            (macho::ARM64_RELOC_UNSIGNED, false, 2) => {
                let implicit = if has_implicit_addend {
                    unsafe { patch_ptr.cast::<i32>().read_unaligned() as i128 }
                } else {
                    0
                };
                let sum = s + a + implicit;
                let val = u32::try_from(sum)
                    .map_err(|_| eyre::eyre!("ARM64_RELOC_UNSIGNED(32) overflow for {sum:#x}"))?;
                unsafe { patch_ptr.cast::<u32>().write_unaligned(val) };
                Ok(())
            }
            (macho::ARM64_RELOC_BRANCH26, true, 2) => apply_branch26(patch_ptr, p, s, a, ctx),
            (macho::ARM64_RELOC_PAGE21, true, 2) => {
                let page_delta = (((s + a) & !0xFFF) - (p & !0xFFF)) >> 12;
                patch_adrp(patch_ptr, page_delta)
            }
            (macho::ARM64_RELOC_PAGEOFF12, false, 2) => {
                let insn = unsafe { patch_ptr.cast::<u32>().read_unaligned() };
                let shift = arm64_pageoff12_shift(insn)?;
                patch_lo12_scaled(patch_ptr, s + a, shift)
            }
            (macho::ARM64_RELOC_GOT_LOAD_PAGE21, true, 2) => {
                eyre::ensure!(
                    addend == 0,
                    "unsupported non-zero addend {addend} on ARM64_RELOC_GOT_LOAD_PAGE21"
                );
                let slot_addr = ctx.alloc_got_slot(target_addr)? as i128;
                let page_delta = ((slot_addr & !0xFFF) - (p & !0xFFF)) >> 12;
                patch_adrp(patch_ptr, page_delta)
            }
            (macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12, false, 2) => {
                eyre::ensure!(
                    addend == 0,
                    "unsupported non-zero addend {addend} on ARM64_RELOC_GOT_LOAD_PAGEOFF12"
                );
                let slot_addr = ctx.alloc_got_slot(target_addr)? as i128;
                patch_lo12_scaled(patch_ptr, slot_addr, 3)
            }
            _ => eyre::bail!(
                "unsupported AArch64 Mach-O relocation (type={r_type}, pcrel={r_pcrel}, len={r_length})"
            ),
        },
        other => eyre::bail!("unsupported AArch64 relocation flags {other:?}"),
    }
}

fn apply_branch26(
    patch_ptr: *mut u8,
    p: i128,
    s: i128,
    a: i128,
    ctx: &mut RelocContext<'_>,
) -> Result<()> {
    let mut disp = s + a - p;
    let min = -(1i128 << 27);
    let max = (1i128 << 27) - 4;
    if disp < min || disp > max || (disp & 3) != 0 {
        let real_target = (s + a) as usize;
        let stub_addr = if let Some(&addr) = ctx.stubs.get(&real_target) {
            addr
        } else {
            let off = *ctx.stub_cursor;
            let end = off.checked_add(STUB_LEN).ok_or_else(|| eyre::eyre!("stub overflow"))?;
            eyre::ensure!(end <= ctx.rx_total, "aarch64 stub budget exhausted");
            *ctx.stub_cursor = end;
            let stub_ptr = unsafe { ctx.rx_ptr.add(off) };
            // `ldr x16, #8; br x16; .quad target`
            let ldr_x16: u32 = 0x5800_0050;
            let br_x16: u32 = 0xD61F_0200;
            unsafe {
                stub_ptr.cast::<u32>().write_unaligned(ldr_x16);
                stub_ptr.add(4).cast::<u32>().write_unaligned(br_x16);
                stub_ptr.add(8).cast::<u64>().write_unaligned(real_target as u64);
            }
            let addr = stub_ptr as usize;
            ctx.stubs.insert(real_target, addr);
            addr
        };
        disp = (stub_addr as i128) - p;
        eyre::ensure!(
            (disp & 3) == 0 && disp >= min && disp <= max,
            "aarch64 branch/stub displacement out of 26-bit range: {disp}"
        );
    }
    let imm26 = ((disp >> 2) as u32) & 0x03FF_FFFF;
    let insn = unsafe { patch_ptr.cast::<u32>().read_unaligned() };
    unsafe { patch_ptr.cast::<u32>().write_unaligned((insn & !0x03FF_FFFF) | imm26) };
    Ok(())
}

fn arm64_pageoff12_shift(insn: u32) -> Result<u32> {
    // ADD (immediate): bits[28:24] == 0b10001
    if (insn & 0x1F00_0000) == 0x1100_0000 {
        return Ok(0);
    }
    // Load/Store register (unsigned immediate): bits[29:27] == 0b111, bits[25:24] == 0b01
    if (insn & 0x3B00_0000) == 0x3900_0000 {
        let size = (insn >> 30) & 3;
        let is_vec = ((insn >> 26) & 1) != 0;
        let opc = (insn >> 22) & 3;
        return Ok(if size == 0 && is_vec && (opc & 2) != 0 { 4 } else { size });
    }
    eyre::bail!("unsupported ARM64_RELOC_PAGEOFF12 instruction encoding {insn:#010x}")
}

fn patch_adrp(patch_ptr: *mut u8, page_delta: i128) -> Result<()> {
    let min = -(1i128 << 20);
    let max = (1i128 << 20) - 1;
    eyre::ensure!(
        page_delta >= min && page_delta <= max,
        "aarch64 ADRP page delta out of 21-bit signed range: {page_delta}"
    );
    let imm21 = (page_delta as u32) & 0x001F_FFFF;
    let immlo = (imm21 & 0x3) << 29;
    let immhi = ((imm21 >> 2) & 0x0007_FFFF) << 5;
    let mask = (0x3 << 29) | (0x0007_FFFF << 5);
    let insn = unsafe { patch_ptr.cast::<u32>().read_unaligned() };
    unsafe { patch_ptr.cast::<u32>().write_unaligned((insn & !mask) | immlo | immhi) };
    Ok(())
}

fn patch_lo12_scaled(patch_ptr: *mut u8, addr: i128, shift: u32) -> Result<()> {
    let align_mask = (1i128 << shift) - 1;
    eyre::ensure!(
        (addr & align_mask) == 0,
        "unaligned AArch64 LO12 relocation target {addr:#x} for shift {shift}"
    );
    let imm12 = ((addr as u32) & 0xFFF) >> shift;
    let insn = unsafe { patch_ptr.cast::<u32>().read_unaligned() };
    let mask = 0xFFF << 10;
    unsafe { patch_ptr.cast::<u32>().write_unaligned((insn & !mask) | ((imm12 & 0xFFF) << 10)) };
    Ok(())
}

pub(super) unsafe fn flush_icache(ptr: *mut u8, len: usize) {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sys_icache_invalidate(start: *mut c_void, len: usize);
        }
        unsafe { sys_icache_invalidate(ptr.cast(), len) };
    }
    #[cfg(not(target_os = "macos"))]
    {
        unsafe extern "C" {
            fn __clear_cache(start: *mut c_void, end: *mut c_void);
        }
        unsafe { __clear_cache(ptr.cast(), ptr.add(len).cast()) };
    }
}
