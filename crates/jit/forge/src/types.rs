//! Type, value, instruction, block, and stack slot handles for the Forge backend.

use alloy_primitives::U256;

/// Backend type representation for [`EvmForgeBackend`](crate::EvmForgeBackend).
///
/// Forge IR natively supports integers up to 128 bits (`i8`..`i128`). Wider EVM types (`i160`
/// addresses and `i256` words) are lowered in [`EvmForgeBuilder`](crate::EvmForgeBuilder) to
/// little-endian 64-bit limbs, while `i1` is represented as an `i8` constrained to `0` or `1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ForgeType {
    /// Void (no value).
    Void,
    /// Native pointer type (64-bit on 64-bit hosts).
    Ptr,
    /// 1-bit boolean (lowered to `i8` with `0`/`1` invariant).
    I1,
    /// 8-bit integer.
    I8,
    /// 16-bit integer.
    I16,
    /// 32-bit integer.
    I32,
    /// 64-bit integer.
    I64,
    /// 128-bit integer.
    I128,
    /// 160-bit Ethereum address (`[i64, i64, i32]` in little-endian limb order).
    I160,
    /// 256-bit EVM word (`[i64; 4]` in little-endian limb order).
    I256,
    /// Fixed-length homogeneous array (used for `gep` element stride and stack allocations).
    Array {
        /// Bit width of each element.
        elem_bits: u16,
        /// Number of elements.
        len: u32,
    },
}

impl ForgeType {
    /// Bit width of this type as reported by `TypeMethods::type_bit_width`.
    #[inline]
    pub const fn bit_width(self) -> u32 {
        match self {
            Self::Void => 0,
            Self::Ptr => usize::BITS,
            Self::I1 => 1,
            Self::I8 => 8,
            Self::I16 => 16,
            Self::I32 => 32,
            Self::I64 => 64,
            Self::I128 => 128,
            Self::I160 => 160,
            Self::I256 => 256,
            Self::Array { elem_bits, len } => (elem_bits as u32) * len,
        }
    }

    /// Size in bytes of this type in memory.
    #[inline]
    pub const fn size_bytes(self) -> u32 {
        match self {
            Self::Void => 0,
            Self::Ptr => std::mem::size_of::<usize>() as u32,
            Self::I1 | Self::I8 => 1,
            Self::I16 => 2,
            Self::I32 => 4,
            Self::I64 => 8,
            Self::I128 => 16,
            Self::I160 => 20,
            Self::I256 => 32,
            Self::Array { elem_bits, len } => elem_bits.div_ceil(8) as u32 * len,
        }
    }

    /// Natural alignment in bytes for stack slots and memory accesses.
    #[inline]
    pub const fn align_bytes(self) -> u32 {
        match self {
            Self::Void | Self::I1 | Self::I8 => 1,
            Self::I16 => 2,
            Self::I32 => 4,
            Self::Ptr | Self::I64 | Self::I128 | Self::I160 | Self::I256 => 8,
            Self::Array { elem_bits, .. } => match elem_bits {
                0..=8 => 1,
                9..=16 => 2,
                17..=32 => 4,
                _ => 8,
            },
        }
    }

    /// Converts scalar types to their native `forge_ir::Type`.
    ///
    /// Panics if called on composite/wide types (`Void`, `I160`, `I256`, `Array`).
    #[inline]
    pub(crate) const fn to_ir_scalar(self) -> forge_ir::Type {
        match self {
            Self::Ptr => forge_ir::Type::PTR,
            Self::I1 | Self::I8 => forge_ir::Type::I8,
            Self::I16 => forge_ir::Type::I16,
            Self::I32 => forge_ir::Type::I32,
            Self::I64 => forge_ir::Type::I64,
            Self::I128 => forge_ir::Type::I128,
            Self::Void | Self::I160 | Self::I256 | Self::Array { .. } => {
                panic!("type has no single Forge IR scalar representation")
            }
        }
    }

    /// Appends the lowered ABI parameter types of `self` to `out`.
    pub(crate) fn push_ir_types(self, out: &mut Vec<forge_ir::Type>) {
        match self {
            Self::Void => {}
            Self::I160 => {
                out.extend([forge_ir::Type::I64, forge_ir::Type::I64, forge_ir::Type::I32])
            }
            Self::I256 => out.extend([forge_ir::Type::I64; 4]),
            Self::Array { .. } => panic!("array types cannot be passed by value"),
            scalar => out.push(scalar.to_ir_scalar()),
        }
    }
}

/// Handle to a backend value inside [`EvmForgeBuilder`](crate::EvmForgeBuilder).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ForgeValue(pub(crate) u32);

/// Internal representation of a [`ForgeValue`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ValueRepr {
    Scalar { val: forge_ir::Value, ty: ForgeType },
    I160 { limbs: [forge_ir::Value; 3] },
    I256 { limbs: [forge_ir::Value; 4], known_const: Option<U256> },
}

impl ValueRepr {
    #[inline]
    pub(crate) const fn ty(&self) -> ForgeType {
        match self {
            Self::Scalar { ty, .. } => *ty,
            Self::I160 { .. } => ForgeType::I160,
            Self::I256 { .. } => ForgeType::I256,
        }
    }

    #[inline]
    pub(crate) fn as_scalar(&self) -> forge_ir::Value {
        match self {
            Self::Scalar { val, .. } => *val,
            _ => panic!("expected scalar ForgeValue, found {:?}", self.ty()),
        }
    }

    #[inline]
    pub(crate) fn as_i160(&self) -> [forge_ir::Value; 3] {
        match self {
            Self::I160 { limbs } => *limbs,
            _ => panic!("expected I160 ForgeValue, found {:?}", self.ty()),
        }
    }

    #[inline]
    pub(crate) fn as_i256(&self) -> [forge_ir::Value; 4] {
        match self {
            Self::I256 { limbs, .. } => *limbs,
            _ => panic!("expected I256 ForgeValue, found {:?}", self.ty()),
        }
    }

    pub(crate) fn push_ir_values(&self, out: &mut Vec<forge_ir::Value>) {
        match self {
            Self::Scalar { val, .. } => out.push(*val),
            Self::I160 { limbs } => out.extend_from_slice(limbs),
            Self::I256 { limbs, .. } => out.extend_from_slice(limbs),
        }
    }
}

/// Handle to a stack allocation in Forge IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ForgeStackSlot(pub(crate) forge_ir::StackSlot);

/// Handle to a basic block in Forge IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ForgeBlock(pub(crate) forge_ir::Block);

/// Handle to a declared or defined function in a Forge IR module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ForgeFunc {
    pub(crate) id: forge_ir::FuncId,
    pub(crate) ret: Option<ForgeType>,
}

/// Handle to up to four emitted Forge IR instructions (e.g. multi-limb `I256` relief stores).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForgeInst {
    pub(crate) block: forge_ir::Block,
    pub(crate) insts: [Option<forge_ir::Inst>; 4],
}

impl ForgeInst {
    pub(crate) const EMPTY: Self = Self { block: forge_ir::Block::INVALID, insts: [None; 4] };

    pub(crate) const fn single(block: forge_ir::Block, inst: forge_ir::Inst) -> Self {
        Self { block, insts: [Some(inst), None, None, None] }
    }
}
