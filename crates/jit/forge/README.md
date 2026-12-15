# evm2-jit-forge

Forge compiler backend for `evm2-jit`.

Compiles EVM bytecode IR through the pure-Rust `0xtlt/forge` IR, optimizer, code generator, and
object writer without any LLVM dependency, and provides an in-memory ELF/Mach-O JIT loader.
