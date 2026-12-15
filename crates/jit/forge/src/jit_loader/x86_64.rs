//! x86_64 ELF and Mach-O relocation handling and instruction-cache no-op flush.

use super::RelocContext;
use evm2_jit_backend::{Result, eyre};
use object::{Architecture, RelocationFlags, elf, macho};

pub(super) const ARCH: Architecture = Architecture::X86_64;

pub(super) const STUB_LEN: usize = 14;

#[inline]
pub(super) const fn needs_trampoline(flags: RelocationFlags) -> bool {
    match flags {
        RelocationFlags::Elf { r_type } => {
            matches!(r_type, elf::R_X86_64_PLT32 | elf::R_X86_64_PC32)
        }
        RelocationFlags::MachO { r_type, r_pcrel: true, r_length: 2 } => {
            matches!(r_type, macho::X86_64_RELOC_BRANCH | macho::X86_64_RELOC_SIGNED)
        }
        _ => false,
    }
}

#[inline]
pub(super) const fn needs_got_slot(flags: RelocationFlags) -> bool {
    match flags {
        RelocationFlags::Elf { r_type } => matches!(
            r_type,
            elf::R_X86_64_GOTPCREL | elf::R_X86_64_GOTPCRELX | elf::R_X86_64_REX_GOTPCRELX
        ),
        RelocationFlags::MachO { r_type, r_pcrel: true, r_length: 2 } => {
            matches!(r_type, macho::X86_64_RELOC_GOT | macho::X86_64_RELOC_GOT_LOAD)
        }
        _ => false,
    }
}

pub(super) fn reloc_write_width(flags: RelocationFlags) -> Result<usize> {
    match flags {
        RelocationFlags::Elf { r_type } => match r_type {
            elf::R_X86_64_NONE => Ok(0),
            elf::R_X86_64_64 => Ok(8),
            elf::R_X86_64_32
            | elf::R_X86_64_32S
            | elf::R_X86_64_PC32
            | elf::R_X86_64_PLT32
            | elf::R_X86_64_GOTPCREL
            | elf::R_X86_64_GOTPCRELX
            | elf::R_X86_64_REX_GOTPCRELX => Ok(4),
            _ => eyre::bail!("unsupported x86_64 ELF relocation type {r_type:?}"),
        },
        RelocationFlags::MachO { r_type, r_pcrel, r_length } => match (r_type, r_pcrel, r_length) {
            (macho::X86_64_RELOC_UNSIGNED, false, 3) => Ok(8),
            (macho::X86_64_RELOC_UNSIGNED, false, 2) => Ok(4),
            (
                macho::X86_64_RELOC_BRANCH
                | macho::X86_64_RELOC_SIGNED
                | macho::X86_64_RELOC_SIGNED_1
                | macho::X86_64_RELOC_SIGNED_2
                | macho::X86_64_RELOC_SIGNED_4
                | macho::X86_64_RELOC_GOT
                | macho::X86_64_RELOC_GOT_LOAD,
                true,
                2,
            ) => Ok(4),
            _ => eyre::bail!(
                "unsupported x86_64 Mach-O relocation (type={r_type}, pcrel={r_pcrel}, len={r_length})"
            ),
        },
        other => eyre::bail!("unsupported x86_64 relocation flags {other:?}"),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_relocation(
    flags: RelocationFlags,
    patch_ptr: *mut u8,
    patch_addr: usize,
    sec_offset: usize,
    target_addr: usize,
    addend: i64,
    has_implicit_addend: bool,
    ctx: &mut RelocContext<'_>,
) -> Result<()> {
    let s = target_addr as i128;
    let p = patch_addr as i128;

    match flags {
        RelocationFlags::Elf { r_type } => {
            let a = addend as i128;
            match r_type {
                elf::R_X86_64_NONE => Ok(()),
                elf::R_X86_64_64 => {
                    unsafe { patch_ptr.cast::<u64>().write_unaligned((s + a) as u64) };
                    Ok(())
                }
                elf::R_X86_64_32 => {
                    let val = u32::try_from(s + a)
                        .map_err(|_| eyre::eyre!("R_X86_64_32 overflow for {:#x}", s + a))?;
                    unsafe { patch_ptr.cast::<u32>().write_unaligned(val) };
                    Ok(())
                }
                elf::R_X86_64_32S => {
                    let val = i32::try_from(s + a)
                        .map_err(|_| eyre::eyre!("R_X86_64_32S overflow for {:#x}", s + a))?;
                    unsafe { patch_ptr.cast::<i32>().write_unaligned(val) };
                    Ok(())
                }
                elf::R_X86_64_PC32 | elf::R_X86_64_PLT32 => apply_pc32_or_stub(
                    patch_ptr,
                    p,
                    sec_offset,
                    s,
                    a,
                    r_type == elf::R_X86_64_PLT32,
                    ctx,
                ),
                elf::R_X86_64_GOTPCREL | elf::R_X86_64_GOTPCRELX | elf::R_X86_64_REX_GOTPCRELX => {
                    apply_got_pc32(patch_ptr, p, target_addr, a, ctx)
                }
                _ => eyre::bail!("unsupported x86_64 ELF relocation type {r_type:?}"),
            }
        }
        RelocationFlags::MachO { r_type, r_pcrel, r_length } => match (r_type, r_pcrel, r_length) {
            (macho::X86_64_RELOC_UNSIGNED, false, 3) => {
                let implicit = if has_implicit_addend {
                    unsafe { patch_ptr.cast::<i64>().read_unaligned() as i128 }
                } else {
                    0
                };
                let val = (s + addend as i128 + implicit) as u64;
                unsafe { patch_ptr.cast::<u64>().write_unaligned(val) };
                Ok(())
            }
            (macho::X86_64_RELOC_UNSIGNED, false, 2) => {
                let implicit = if has_implicit_addend {
                    unsafe { patch_ptr.cast::<i32>().read_unaligned() as i128 }
                } else {
                    0
                };
                let sum = s + addend as i128 + implicit;
                let val = u32::try_from(sum)
                    .map_err(|_| eyre::eyre!("X86_64_RELOC_UNSIGNED(32) overflow for {sum:#x}"))?;
                unsafe { patch_ptr.cast::<u32>().write_unaligned(val) };
                Ok(())
            }
            (
                macho::X86_64_RELOC_BRANCH
                | macho::X86_64_RELOC_SIGNED
                | macho::X86_64_RELOC_SIGNED_1
                | macho::X86_64_RELOC_SIGNED_2
                | macho::X86_64_RELOC_SIGNED_4,
                true,
                2,
            ) => {
                let implicit = if has_implicit_addend {
                    unsafe { patch_ptr.cast::<i32>().read_unaligned() as i128 }
                } else {
                    0
                };
                let a = addend as i128 + implicit;
                apply_pc32_or_stub(
                    patch_ptr,
                    p,
                    sec_offset,
                    s,
                    a,
                    r_type == macho::X86_64_RELOC_BRANCH,
                    ctx,
                )
            }
            (macho::X86_64_RELOC_GOT | macho::X86_64_RELOC_GOT_LOAD, true, 2) => {
                let implicit = if has_implicit_addend {
                    unsafe { patch_ptr.cast::<i32>().read_unaligned() as i128 }
                } else {
                    0
                };
                let a = addend as i128 + implicit;
                apply_got_pc32(patch_ptr, p, target_addr, a, ctx)
            }
            _ => eyre::bail!(
                "unsupported x86_64 Mach-O relocation (type={r_type}, pcrel={r_pcrel}, len={r_length})"
            ),
        },
        other => eyre::bail!("unsupported x86_64 relocation flags {other:?}"),
    }
}

fn apply_pc32_or_stub(
    patch_ptr: *mut u8,
    p: i128,
    sec_offset: usize,
    s: i128,
    a: i128,
    is_branch_reloc: bool,
    ctx: &mut RelocContext<'_>,
) -> Result<()> {
    let disp = s + a - p;
    if let Ok(rel32) = i32::try_from(disp) {
        unsafe { patch_ptr.cast::<i32>().write_unaligned(rel32) };
        return Ok(());
    }
    // Out of 32-bit PC-relative range (e.g. external builtin >2 GiB away):
    // only redirect direct `call rel32` / `jmp rel32` (`a == -4`) through a
    // trampoline stub; never silently rewrite a data `lea`/`mov` to read stub bytes.
    let is_direct_branch =
        is_branch_reloc || (sec_offset >= 1 && matches!(unsafe { *patch_ptr.sub(1) }, 0xE8 | 0xE9));
    eyre::ensure!(
        a == -4 && is_direct_branch,
        "x86_64 PC-relative relocation out of 32-bit range (disp={disp}, addend={a})"
    );
    let real_target = (s + a + 4) as usize;
    let stub_addr = if let Some(&addr) = ctx.stubs.get(&real_target) {
        addr
    } else {
        let off = *ctx.stub_cursor;
        let end = off.checked_add(STUB_LEN).ok_or_else(|| eyre::eyre!("stub overflow"))?;
        eyre::ensure!(end <= ctx.rx_total, "x86_64 stub budget exhausted");
        *ctx.stub_cursor = end;
        let stub_ptr = unsafe { ctx.rx_ptr.add(off) };
        // `jmp qword ptr [rip + 0]` followed by 64-bit target address.
        let bytes: [u8; 6] = [0xFF, 0x25, 0x00, 0x00, 0x00, 0x00];
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), stub_ptr, 6);
            stub_ptr.add(6).cast::<u64>().write_unaligned(real_target as u64);
        }
        let addr = stub_ptr as usize;
        ctx.stubs.insert(real_target, addr);
        addr
    };
    let stub_disp = (stub_addr as i128) - 4 - p;
    let rel32 = i32::try_from(stub_disp)
        .map_err(|_| eyre::eyre!("x86_64 stub out of range: {stub_disp}"))?;
    unsafe { patch_ptr.cast::<i32>().write_unaligned(rel32) };
    Ok(())
}

fn apply_got_pc32(
    patch_ptr: *mut u8,
    p: i128,
    target_addr: usize,
    a: i128,
    ctx: &mut RelocContext<'_>,
) -> Result<()> {
    let slot_addr = ctx.alloc_got_slot(target_addr)?;
    let disp = (slot_addr as i128) + a - p;
    let rel32 =
        i32::try_from(disp).map_err(|_| eyre::eyre!("GOT slot out of PC32 range: {disp}"))?;
    unsafe { patch_ptr.cast::<i32>().write_unaligned(rel32) };
    Ok(())
}

pub(super) const unsafe fn flush_icache(ptr: *mut u8, len: usize) {
    let _ = (ptr, len);
}
