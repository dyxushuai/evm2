#![allow(missing_docs)]

#[cfg(any(feature = "jit", feature = "forge"))]
fn main() {
    evm2_jit_build::emit();
}

#[cfg(not(any(feature = "jit", feature = "forge")))]
fn main() {}
