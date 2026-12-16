# Rejected JIT experiments

Experiments that did not pay off, so you don't repeat them blindly. Add new
ones here with the numbers that rejected them.

## Codegen

- Keeping the remaining gas in a local (`alloca`) synced with `ecx.gas` around
  calls: x86 turns `sub qword ptr [ecx], imm; jb` into `cmp`/`lea` on a
  register that stays live everywhere, so spills went up 72%.
- `preserve_most` stubs for host builtins (`SLOAD`, `CALL`, ...): fewer spills
  in some contracts, many more reloads in others, about neutral overall.
- Folding the memory offset range check into the resize branch: LLVM merges
  the conditions back into the same compare chain and the cold path grows.
- A never-taken entry edge into the dynamic jump table, which makes the
  function-wide loops irreducible: misses loops closed by internal-function
  return switches and raised compile cost by up to 50% on some contracts.
  `-sink-insts-to-avoid-spills` handles these loops instead.
- Storing the value last stored to a stack slot where codegen reloads the slot
  only to copy it to another slot, which LLVM does with a 256-bit vector load
  that stalls store forwarding from the four 64-bit stores: spills +57%,
  reloads +32%, JIT size +2.2% for 0.7% fewer runtime instructions. Using the
  stored value for every read of the slot also adds instructions; both save
  cycles in some Solidity loops and cost them in others. The `noimplicitfloat`
  function attribute, which keeps those copies in general-purpose registers,
  made a Solady string loop 13–50% slower in cycles.
- Dropping `relieve_vstack_pressure`, so the virtual stack only stores at
  section boundaries and builtin calls: i256 stores -23%, but JIT size +13%,
  spills ×6 and runtime instructions +9.6% (onchain_lm_v2 +13.5%).
- Making `single_error = false` the default, so the JIT reports the
  interpreter's halt reason instead of `OutOfGas`: `opt.s` changed in 23/31
  benchmarks, JIT size +4.0% total, compile instructions +10.7% total (geomean
  +6.1%) and runtime instructions +3.8% total (geomean +0.5%; `onchain_lm_v2`
  +4.3%, `burntpix` +4.2%, `snailtracer` +2.8%).
- Branch weights on the `MRESIZE` check (`then` block cold): moving the resize
  call out of line made `opt.s` change in 28/31 benchmarks, JIT size
  +1.8% total (geomean +1.3%), spills +3.9%, compile instructions +0.8% and
  runtime instructions +0.8% (cycles +1.4%).
- Marking compiled functions `"prefer-vector-width"="256"` and `"min-legal-vector-width"="0"`,
  so AVX-512 hosts copy stack words with 32-byte vectors instead of 64-byte loads that can't
  forward from 8-byte stores: `curve_stableswap` jit/run 54.4 -> 50.6 us on Zen 4 (other runs
  within noise), but `jit/compile` got 15-19% slower in CodSpeed and 12-18% slower locally
  (`fibonacci-calldata` 5.4 -> 6.3 ms, `eip2935` 6.2 -> 7.1 ms).

## Forge wide integers

At `8583e998` with Forge `5f47b075` on x86-64, we compared release builds
using `evm2 run --jit-only --backend forge -O 2 fibonacci-calldata 100000`.
Each result is the median change in execution time across six alternating
baseline/candidate pairs pinned to one CPU. Each binary also passed the
single-iteration interpreter comparison. We rejected all three changes.

- Computing each borrow in `x - 1` by testing whether all lower limbs were
  zero took 25.9% longer. The loop emitted three separate `sete` instructions.
- Adding the high 128 bits before the low half took 11.1% less time, but
  only 0.4% less on another CPU over ten pairs of 200,000 iterations.
  Counter, Uniswap V2 Pair, ERC20 Transfer and Factorial each changed by
  less than 0.5% in the second run.
- Combining two overflow flags with OR to compute the carry into bit 128
  took 40.8% longer. The low half lost its fused `add`/`adc` pair.

We also tried preventing x86-64 jump lowering from sinking high words that
read a carry or borrow in Forge `c47ce81c`. On the same evm2 tree with
block-local zero reuse and constant shift pruning, this restored two
`sub`/`sbb` pairs in Fibonacci. It did not form a four-limb carry chain.
Across six alternating release runs per benchmark at O2, median execution
time fell 10.46% for Fibonacci and 4.48% for Factorial. The geometric mean
fell only 0.68% across all 31 fixtures, below the 5% target for maintaining
a fork. Compiled function size totaled 3,101,062 bytes vs 3,101,342 upstream.
The pinned revision and unpatched upstream emitted identical entry-function
assembly on all 31 fixtures.

A follow-up matched the four-limb add and decrement sequences in the
x86-64 selector. Fibonacci emitted one ADD and three ADCs, then one SUB
and three SBBs. Its entry shrank from 598 to 520 bytes. Against unmodified
`c47ce81c`, six alternating pairs per case reduced median execution time
by 20.00% for Fibonacci and 8.01% for Factorial. Their geometric mean fell
14.21%, below the 15% arithmetic target. Across 31 fixtures the geometric
mean fell 1.19% in time, 1.27% in cycles and 1.48% in retired instructions.
Estimated entry code totaled 3,089,728 bytes. Keep the upstream pin. This
experiment covers a specific IR shape for addition and subtracting one,
not general four-limb subtraction.

On top of the four-limb selector, we tried emitting one register-register
`xchg` for each two-register swap through `r11`. This replaced 66 sequences
in 18 of 31 fixtures and saved 278 bytes across all entries. Fibonacci
shrunk from 520 to 496 bytes, but retiring 15.50% fewer instructions cost
7.70% more cycles. Its median time rose 4.85% in six alternating pairs.
On another core it rose from 2,140 to 2,302 ns (+7.56%), losing all six
pairs. The suite's geometric mean time rose 0.56%. Even the 13 unchanged
entries showed a 0.78% increase, so the small suite-wide difference is
inconclusive. Keep the three moves on this CPU.

Enabling Forge's branching-loop allocation heuristics on optimized x86-64
changed 22 of 31 entries, leaving Fibonacci and Factorial unchanged. Against
the four-limb selector, the geometric mean of median time rose 0.63% while
cycles fell 0.25% and retired instructions rose 0.05%. This gave no clear
reason to enable the heuristics.

We also tested two copies of the Fibonacci loop in synthetic bytecode.
Each copy kept both branches and the original per-iteration gas charges.
Alternating the roles of the two inputs removed all four register swaps
on the four-limb selector. At 1,000 iterations the median of six paired
runs fell from 2,171 to 1,836 ns, with entry size up from 520 to 702 bytes.
On the pinned Forge the same experiment took 2,503 vs 2,862 ns and grew
from 598 to 848 bytes. At 16 iterations the pinned build saved only 2.30%
in cycles, versus 1.19% even at zero iterations. The zero-execution CLI
cost increased 11.01% in cycles, including startup and compilation.
This probe changes the input program. It does not establish the benefit
of a compiler pass on unmodified contracts.

## Forge loop unrolling

With the original bytecode and pinned Forge `5f47b075`, we unrolled one
small loop after stack promotion at O2 on x86-64. The second iteration
uses the first back edge's arguments directly. Both iterations keep their
gas and termination checks. Copies leading to the cold exits pass the
current iteration's values as block arguments.

Only Fibonacci changed assembly among 31 entries. Its code grew from 598
to 823 bytes and zero-iteration CLI instructions rose 7.93%. Across six
alternating pairs, its execution time fell 13.05% and instructions fell
20.60%. The other 30 entries also ran 1.16% faster on average despite
identical assembly, so we cannot attribute the suite's 1.56% time decrease
to unrolling. The geometric mean of compile instructions rose 0.30%.

After the other checks finished, a separate six-pair sweep on another
core measured 2,851 vs 2,469 ns at 1,000 iterations and 7,618 vs 6,186 ns
at 4,096. At 16 iterations, cycles fell only 1.16%. Dividing the extra
zero-execution CLI cycles by the savings per call suggests about 233
calls to recover the cost at 1,000 iterations on this host. This includes
process startup and does not predict a production cache's hit rate.

## Memory cache refresh on x86-64

Commit `c7c65b18` separated the length and pointer loads after memory
growth to avoid store-forwarding stalls. With rust-forge 0.2.1 compiling
the Rust runtime, both SeqCst and Acquire compiler fences emitted an
`mfence` in `__revmc_builtin_mresize`. An AcqRel atomic fence kept the
scalar loads without emitting a hardware fence. LLVM emitted separate
loads without an `mfence` both before and after this change.

At O2 all 31 Forge JIT entries retained identical assembly. Across six
alternating pairs per fixture, the geometric mean of execution time fell
9.92% and cycles fell 8.94%. Other checks ran on separate cores during
this sweep. After they finished, eight pairs on two cores measured 9.08%
less time and 10.21% fewer cycles across seven Uniswap, Curve and Balancer
fixtures. Uniswap V3 fell from 7,123 to 5,662 ns per execution. These
measurements cover the local Rust host backend and include EVM setup
and commit. They do not establish a speedup for LLVM builds.

## Memory expansion and storage cache

We compared the default rust-forge host build and its LLVM build with
both Forge and LLVM compiling EVM bytecode at O2. All four combinations
ran the same seven Uniswap, Curve and Balancer fixtures. Each experiment
was compared independently with the memory-cache refresh baseline above.

For a quadratic memory divisor of 512, both host compilers emitted a
right shift after the saturating square. A separate twelve-pair test of
512 consecutive memory expansions saved 24.85% of cycles with a Forge
host and Forge JIT, but only 0.13% with the same host and LLVM JIT.
The LLVM host saved 5.86% and 4.47% respectively. Across the seven
fixtures, changes in geometric mean cycles ranged from -0.22% to +0.22%.
The expansion test does not establish a general contract speedup.

We also tried reserving eight slots on an account's first successful
storage cache miss. Reading eight distinct slots saved 13.45–16.60% of
cycles, while 512 reads of the same slot showed little change. Geometric
mean cycles on the seven fixtures fell 0.45–1.04%. After one insertion
the map held capacity for 14 entries instead of three. We kept the
existing allocation policy to avoid that cost on sparse accounts.

## Zeroing new memory

The Forge host compiled `Vec::resize(_, 0)` to a 32-byte vector loop over
all but the last byte, then stored the rest one byte at a time. A one-word
expansion therefore took 32 single-byte stores. On Uniswap V3 that loop
took about two thirds of the cycles in `resize_evm_cold`, which was 8.91%
of the total. We now reserve and call `write_bytes`, which becomes `memset`.

With Forge for both host and JIT, six rounds on one core alternated the
baseline, the candidate and a copy of the baseline. Across all 31 fixtures
the geometric mean fell 2.51% for cycles and 4.98% for instructions. The
baseline copy moved 0.01% in cycles. Ten rounds on a second core confirmed
SnailTracer (-14.50% cycles), Uniswap V3 (-10.89%), Balancer Vault (-4.07%)
and Curve 3pool (-3.92%). Factorial rose 0.35-0.44% in cycles and lost all
16 rounds. push0_proxy rose 0.99-1.41%, losing 11 of 16. With the LLVM host
and Forge JIT, cycles across ten fixtures changed by -0.05%, against -0.21%
for the baseline copy, so there is no measurable gain there.

## Dynamic unsigned division

With the memory cost change above, the seven DeFi fixtures averaged
107,781 instructions per execution with Forge compiling both the Rust
host and EVM bytecode. Switching only the host to LLVM reduced that to
84,342. Switching only the JIT to LLVM reduced it to 101,091. The host
includes the execution harness and builtins. These counts cannot all be
attributed to generated EVM code.

We tried unsigned 128-bit division when both operands fit, keeping the
existing checked U256 division otherwise. Inlining both paths increased
cycles by 20–26% on the LLVM host for batches of 64 full-width dividends
with 128- or 192-bit divisors. Keeping the wide path in a separate
function reduced that penalty to 0–2.2%. On a second core with new
inputs, the separate function cost 4.3–6.7% on the Forge host and
1.8–2.0% on LLVM for those cases. For 128-bit dividends and 64-bit
divisors it saved 8.6% and 17.7% respectively. These probes used Forge JIT.

We kept the separate function. Across four alternating pairs per DeFi
fixture, the geometric mean of the median changes was as follows.
Negative values indicate less work. Each fixture ran on one fixed core
for all four combinations. Other cores ran concurrent checks.

| Rust host | JIT | Instructions | Cycles | Elapsed time |
| --- | --- | ---: | ---: | ---: |
| Forge | Forge | -4.43% | -0.91% | -0.31% |
| Forge | LLVM | -5.32% | -1.81% | -1.86% |
| LLVM | Forge | -3.15% | -7.10% | -6.84% |
| LLVM | LLVM | -3.77% | -4.26% | -3.20% |

Eight more all-Forge pairs on different cores confirmed lower cycles
for Curve StableSwap (-7.01%) and higher cycles for Curve Tricrypto2
(+3.73%). Uniswap V4 moved +0.50%. Seven additional fixtures with
Forge JIT across both hosts saved only 0.39% of instructions and 1.00%
of cycles. The benefit depends on the frequency and width of DIV operands.

## Static narrowing of unsigned division

We rejected a translation peephole that traced each DIV operand back up
to 12 instructions along fallthrough edges, stopping at control-flow
joins. It used constant masks, shifts and bounded results to select
64- or 128-bit division. Dynamic divisors were replaced with one when
zero, then the result was selected back to zero. Forge emitted a native
`divq` for the masked 64-bit probe. Both widths removed the EVM DIV
builtin from the probe IR.

On a Forge host, six alternating pairs of 32 masked divisions reduced
median cycles by 5.57% and 5.47% for 64 and 128 bits with Forge JIT,
and 8.88% and 13.42% with LLVM JIT. Of 31 transaction fixtures only
BurntPix and Aggregation Router V6 triggered the peephole (nine and
two 64-bit sites). Neither saved more than 0.01% of execution
instructions with either JIT. Across the seven DeFi fixtures, four
pairs of zero-iteration CLI runs changed the geometric mean instruction
count by less than 0.01%. This includes setup and compilation.

A separate instrumented run counted 948 dynamic unsigned DIV builtin
calls across one execution of each of the seven DeFi fixtures. Both
operands fit in 64 bits for 65 calls and in 128 bits for another 409.
The local analysis proved neither bound at any site in these fixtures.
Of the remaining 474 calls, 449 had a dividend wider than 128 bits and
a divisor of at most 128 bits. Curve Tricrypto2 accounted for 235 of
those. These counts exclude divisions already folded or lowered to shifts.

## Three-limb dividends

Of those 449 mixed-width calls, 448 dividends fit in three 64-bit
limbs. After the existing 128-bit check, we pass three dividend limbs
and two divisor limbs to the safe slice division in ruint 1.21.1 when
the divisor is nonzero and neither operand loses any bits. The quotient
fits in three limbs. All other cases keep checked U256 division. The
slice function is outside ruint's stable API, so recheck it on upgrades.

Against the previous 128-bit path, four alternating pairs per fixture
gave the following geometric means of median changes across the seven
DeFi fixtures. Each fixture used one fixed core. Other cores ran checks
concurrently.

| Rust host | JIT | Instructions | Cycles | Elapsed time |
| --- | --- | ---: | ---: | ---: |
| Forge | Forge | -4.28% | -2.61% | -1.39% |
| Forge | LLVM | -4.86% | -0.10% | +0.69% |
| LLVM | Forge | -4.20% | -3.52% | -1.95% |
| LLVM | LLVM | -4.75% | -3.25% | -3.13% |

The seven additional fixtures with Forge JIT saved only 0.07% of
instructions and 0.39% of cycles across both hosts. In synthetic batches
of 64 divisions with 192-bit dividends and 128-bit divisors, cycles fell
4.38% on the Forge host and 10.63% on LLVM. The fallback has a cost.
With 256-bit dividends and 192-bit divisors on LLVM, instructions rose
3.16% and cycles rose 1.22%.

After the other jobs finished, we ran 12 rounds of Curve Tricrypto2
on one core with Forge for both host and JIT. Each of the six build
orders ran twice. Against the previous 128-bit path, instructions fell
11.20%, cycles fell 9.31% and time fell 9.28%. Against the original
checked U256 division, cycles fell 5.88% and time fell 5.97%.

## Hashing, modular arithmetic and signed division

One execution per transaction fixture (31 total) reached the KECCAK256
builtins 30,766 times, including 15,562 inputs of 32 bytes and 15,184
of 64 bytes. Only three fixtures reached MULMOD (16 calls total), and
none reached ADDMOD. These counts exclude inline and folded operations.
The locked ruint already reduces products modulo 2^256 - 1 by adding the
product halves with end-around carry.

We tried skipping the memory resize and cache refresh on hashes within
both allocated and paid memory. Across six alternating pairs on six
fixtures with Forge JIT and both hosts, instructions fell 0.13% but
cycles rose 0.20%. We dropped the extra check. The CLI enables Alloy's
global Keccak cache, so repeated inputs can have different costs in
applications without that feature.

On SnailTracer, sampling the Forge host and JIT attributed 17.27% of
cycles to i256_div and 10.17% to the SDIV entry point. We kept a signed
128-bit path for operands whose upper bits match the sign extension.
Checked division falls back to the original signed implementation on
zero or overflow, including -2^127 divided by -1.

Across four alternating pairs per fixture with the three-limb DIV
baseline, SnailTracer cycles fell 8.41–27.76% and Balancer Vault cycles
fell 2.47–8.99% across the four host/JIT combinations. The geometric
mean across the seven DeFi fixtures and four combinations fell 1.03%
for instructions and 0.99% for cycles. SnailTracer is separate. Other
checks ran concurrently. In a synthetic batch of 64 signed divisions
with 255-bit dividend magnitudes and 192-bit divisor magnitudes, cycles
rose 1.89% on the Forge host and fell 1.67% on LLVM with Forge JIT.

After the other jobs finished, eight alternating pairs on a single
core with Forge for both host and JIT measured 19.323 to 13.963 ms
per SnailTracer execution and 10.719 to 9.729 µs for Balancer Vault.
Cycles fell 28.03% and 9.20% respectively.

## Three-limb quotient writeback

The x86-64 Forge host stored the quotient in 64-bit pieces and reloaded
the first two together with `movups` before copying them to the EVM stack.
On little-endian targets we now save the divisor and divide in the
destination word. The fourth limb starts at zero and the division only
writes the lower three. This removes the final 16-byte reload. The
assembly and timing are consistent with a store-forwarding stall, but
sampling alone cannot establish the cause.

We compared the current memory-zeroing baseline, an identical copy and
the candidate in all six orders on each of two cores, using Forge JIT
at O2. Changes in median cycles per execution were as follows.

| Fixture | Forge host, CPU 2 | Forge host, CPU 4 | LLVM host, CPU 2 | LLVM host, CPU 4 |
| --- | ---: | ---: | ---: | ---: |
| Curve Tricrypto2 | -5.94% | -6.01% | -1.88% | -1.74% |
| Curve 3pool | -3.91% | -4.03% | -1.59% | -1.46% |
| Curve StableSwap | -2.61% | -2.58% | +0.27% | +0.09% |
| Uniswap V2 | -0.10% | +0.22% | +0.59% | +0.21% |

The identical copies differed by at most 0.07% on Tricrypto2. The
Uniswap V2 control varied by up to 0.60% between copies. We left
CALLDATALOAD unchanged because earlier Tricrypto2 and Balancer Vault
samples showed no comparable concentration after a wide load.

## Narrow remainder builtins

Rejected a combined u128 MOD and i128 SMOD fast path. Across one Forge
O2 execution of each of 31 fixtures, both operands fit in 128 bits for
24,434 of 24,436 runtime MOD calls and all 601 SMOD calls. BurntPix alone
accounted for 24,403 MOD calls. The seven DeFi fixtures made just 21 MOD
calls and one SMOD call, including one of each in Balancer Vault.

With six permutations of the baseline, prototype and identical baseline
copy, Balancer Vault median cycles changed by +0.49% and -0.23% on two
cores with the Forge host and +0.13% with the LLVM host. All missed the
1% reduction target. Both hosts used the Forge JIT. In six alternating
synthetic runs per variant, unsigned 191/127-bit and 255/192-bit inputs
increased median cycles by 1.15% and 1.08% on the Forge host and 31.20%
and 34.62% on the LLVM host, exceeding the 1% fallback budget.

## Optimization passes

- `early-cse<memssa>`: forwards stack loads across blocks but raises register
  pressure; erc20_transfer spills went from 12 to 87.
- More load forwarding of any kind: `gvn` (opt time ×67 on the mainnet corpus,
  spills ×3), `newgvn` (spills +78–94%, JIT size +2.7–4.1%), and
  `-available-load-scan-limit=24`, which forwards within blocks in
  `instcombine` and `jump-threading` (JIT size +1.0–1.6%). Reloading a stack
  slot after a call or store is cheaper than keeping an i256 in four registers
  across it.
- Dropping passes whose codegen effect looks neutral: the `simplifycfg` before
  the first `instcombine`, the `simplifycfg` and `instcombine` after LICM, and
  the last `instcombine` cut opt instructions by 19% at flat JIT size, but
  runtime instructions moved with register allocation: burntpix +1.4% to
  +5.8%, onchain_lm_v2 +4.1% without the last `instcombine`.
- `constraint-elimination`: JIT size -0.1% to -0.3% for 20–32% more opt time.
- LICM at every function size: opt instructions +75% on the mainnet corpus,
  JIT size +0.4%, reloads +12%. No LICM at all: JIT size -0.1%, but hash_10k
  runtime +1.2%.
- LICM at every size, and the old gate of 4000 blocks summed over the module (the
  largest function's block count plus two, on every benchmark). The gate is now
  `LICM_MAX_BLOCKS` in `optimize_module`: 1000 blocks in the largest function.
  Sweep: the pipeline with and without the LICM group (`EVM2_JIT_PASSES`) on the 31
  benchmarks and on the 1371 distinct contract codes of 32 bytes or more in the
  pre-state of `data/mainnet-25347446-25347455.bin.zst`, with compile instructions
  (`perf stat`, median of 3) and JIT size per contract, binned by the largest
  function's block count in `unopt.ll`. The last column is the mean per contract:

  | Largest function (blocks) | Contracts | Compile instructions | JIT size | Extra instructions |
  | --- | ---: | ---: | ---: | ---: |
  | ≤250 | 111 | +0.8% | +3.2% | 0M |
  | 251–500 | 33 | +3.5% | -0.0% | 4M |
  | 501–1000 | 91 | +5.2% | +0.5% | 12M |
  | 1001–2000 | 164 | +8.0% | +0.9% | 37M |
  | 2001–4000 | 217 | +8.8% | +1.0% | 87M |
  | 4001–8000 | 298 | +10.3% | +1.1% | 216M |
  | >8000 | 457 | +20.2% | +0.7% | 1170M |

  The extra cost per block rises from about 15k instructions at 500–1000 blocks to
  30–36k at 2000–8000 and 80k above 8000, so it is mildly super-linear and steepest
  in the largest functions. It is not a cliff: snailtracer (8007 blocks) pays +37%
  compile instructions, seaport (17620) +32%, balancer_vault (20019) +82%.

  Runtime instructions per execution with LICM, on the benchmarks: fibonacci -8.3%
  and factorial -7.8% (43 blocks), hash_10k -1.0% (133), bswap64 +0.9% and
  bswap64_opt +1.2% (about 250), every other function of at most 261 blocks within
  ±1%. From 897 blocks up (22 benchmarks) the median is +0.02% and the range -1.7%
  (balancer_vault) to +1.2% (curve_stableswap); burntpix (1248 blocks) and
  snailtracer (8007), the two compute loops in that range, change by +0.2% and
  +0.04%. JIT size is 0.5–1.1% larger with LICM above 500 blocks.

  So LICM pays only on loops in small functions. Above 1000 blocks it costs 8% or
  more compile instructions and about 1% more code for no measured runtime gain.
  Up to 1000 blocks it costs 3.5–5.2% (at most 12M instructions per contract) and
  stays: the benchmarks have no function between 262 and 896 blocks, so the
  runtime effect there is unmeasured, and a cutoff of 500 would save at most that
  5.2% on 91 contracts. Across the corpus the new gate saves almost no total
  compile cost against the old one (+0.0% over no LICM at all, against +0.7%,
  since the largest functions dominate the total) but removes the 8–9% cost from
  the 381 contracts with 1001–4000 blocks.
- `bdce`, `aggressive-instcombine`, `mldst-motion`, `dfa-jump-threading`, and
  `simplifycfg` with `switch-range-to-icmp`, `switch-to-arithmetic`,
  `forward-switch-cond` or `no-keep-loops` change at most one benchmark.
  `sink`, `reassociate`, a second `jump-threading` and
  `correlated-propagation`, and
  `simplifycfg<hoist-common-insts;sink-common-insts>` move JIT size by less
  than 0.5% for more opt time.
- DSE takes a quarter of opt time, but dropping it grows JIT size by 1%;
  `-dse-memoryssa-walklimit=30` saves 6% of opt instructions for +0.05% size.

- `separate-const-offset-from-gep` at the end: spills -12% and reloads -6% on
  the corpus, but JIT size grows on 33 of 132 contracts and runtime is flat.
  `memcpyopt`, which merges adjacent zero stack stores into a `memset`: JIT
  size -0.2% for +0.3% opt instructions, runtime flat.
- `gvn-sink`: JIT size -0.8% but spills +9%. `gvn-hoist` costs 85% more opt
  time, `load-store-vectorizer` grows JIT size by 6%, `loop(indvars)` raises
  reloads by 13%, and `-jump-threading-across-loop-headers` by 3%.
- `div-rem-pairs`, `speculative-execution`, `infer-alignment`,
  `vector-combine`, `callsite-splitting`, `dce`, `lower-constant-intrinsics`,
  `sroa<preserve-cfg>`, `simplifycfg<switch-to-lookup>`, the SimplifyCFG phi
  folding thresholds, and the DSE partial-store options change nothing;
  `slp-vectorizer`, `slsr`, and `nary-reassociate` change at most 8 contracts
  for 3–16% more opt time. `mem2reg` in place of `sroa` produces the same code
  for 1% fewer opt instructions.

## `llc` flags

- `-grow-region-complexity-budget=1000` raised snailtracer reloads 2.2×, and
  `-disable-machine-licm` changed 12 of 21 benchmarks with seaport JIT size
  +1.6%; `-sink-insts-to-avoid-spills` fixes the function-wide loops better.
- `-x86-cmov-converter=false` churns (big18 JIT size +2%, extra_663c2110
  -4.9%); `-enable-misched=false` raises reloads by 15%;
  `-misched-regpressure=false` raises spills by 4–9%;
  `-enable-tail-merge=false` grows code by 3.4% and
  `-combiner-store-merging=false` by 1%; `-pre-RA-sched=source` changes
  nothing.
- `-disable-lsr`: reloads -10% on the corpus, but fibonacci-calldata JIT size
  +8% and runtime +3.9%. On the function-wide loops LSR mostly adds
  loop-simplify blocks and LCSSA phis. `-lsr-drop-solution`,
  `-lsr-insns-cost=false`, `-lsr-exp-narrow`, and the LSR limits change little.
- `-disable-constant-hoisting`: ConstantHoisting keeps the saturated memory
  offset 2^63-1, which needs `movabs`, in a register across much of the
  function. Turning it off saves 0.8% of llc instructions and 0.1% of JIT
  size, but reloads move both ways: seaport +25%, hot47 +103%, hot12 -69%.
- `-jump-is-expensive` merges the gas and stack checks into one branch through
  `setcc`/`or`: reloads -18% and spills -10% on the corpus, but burntpix and
  curve_stableswap runtime +1.6–1.7% in every run.
- `-enable-machine-outliner`: JIT size -11.5%, runtime +1.2% geomean and
  onchain_lm_v2 +8.4%.
- `-fast-isel` grows JIT size by 4.5%, `-global-isel` falls back to
  SelectionDAG, and `-regalloc=basic` grows JIT size by 19%.
- Codegen level, with the IR pipeline fixed: `-O1` differs from `-O2` only by
  the post-RA scheduler, which X86 enables for some CPUs. On znver5 `-O1` gives
  the same code as `-post-RA-scheduler=false` and is what every level above
  `None` uses. Against `-O3` it cuts compile instructions by 5.5% and spills
  by 0.4% for 0.3% more JIT size and flat runtime (instructions -0.1%, cycles
  +1.6% on a loaded machine, then +0.1% and -0.1%), but the JIT size of
  push0_proxy grows 6.4%. On graniterapids, the CI runner, `-O1` and `-O2`
  give identical assembly. `-O2` and `-O3` produce the same code to 0.1% in
  JIT size and compile instructions, so `-O3` buys nothing. `-O0` grows JIT
  size by 71%, spills ×27, and runtime instructions by 16%, for 41% fewer
  compile instructions.
- `-enable-ext-tsp-block-placement`: JIT size -0.3% for 56% more llc time.
  `-combiner-global-alias-analysis`: llc +3.4% for no smaller code.
- Turning off `machine-cse`, `branch-fold`, block placement, `machine-cp`, the
  scheduling model, or post-RA machine sinking saves up to 1.7% of llc
  instructions but grows code by up to 0.6%; turning off `machine-sink`,
  `peephole`, stack slot coloring, or early tail duplication costs both, and
  turning off CodeGenPrepare nearly doubles spills.
  `-x86-machine-combiner=false` raises reloads by 8%.
- Flags that move spills and reloads both ways across contracts with little
  change in JIT size: `-split-spill-mode=size`,
  `-twoaddr-reschedule=false`, `-misched-prera-direction=bidirectional`,
  `-combiner-topological-sorting`, `-min-jump-table-entries=8` (JIT size
  -1.4% from fewer jump tables, reloads +0.9%), `-tail-dup-size`,
  `-tail-merge-size=1`, `-tail-dup-placement=false`,
  `-machine-sink-split=false`, `-x86-br-merging-base-cost`, and the greedy
  eviction and hint-split limits.
- No change on any contract: `-disable-early-ifcvt`, `-x86-early-ifcvt`,
  `-disable-select-optimize`, `-disable-complex-addr-modes`,
  `-disable-cgp-branch-opts`, `-enable-local-reassign`,
  `-enable-split-loopiv-heuristic`, `-terminal-rule`, `-join-splitedges`,
  `-join-globalcopies`, `-enable-shrink-wrap=false`, `-enable-post-misched`,
  `-misched-cluster=false`, and the CodeGenPrepare type-promotion and
  address-sinking options.

## Jump analysis

Measured with `evm2 run --parse-only` on the 26 contracts of
`data/mainnet-25347446-25347455.bin.zst` that stay unresolved with the folded
recursion mode (2292 dynamic jumps), and on a census of six Solar `-Ogas`
contracts (338 jumps, packed u16 jump tables).

- Making a jump to `Top` (or to a range too wide to resolve) reach every
  JUMPDEST with its state, so a converged fixpoint needs no invalidation: 2292
  -> 2275 jumps on mainnet, 338 -> 302 on Solar. The full-context fixpoint ran
  out of parts on every jump-table contract: the jump's state enters internal
  blocks with too short a stack, their returns turn `Top` and spread again, and
  the insensitive fallback leaves every jump `Top`.
- Keying the coarse mode on the top 2, 4 or 8 jump targets instead of 1, with
  the full-context budget: 2292 -> 2292 / 2280 / 2280 jumps, analysis
  instructions on those 26 contracts 14.84G -> 17.11G / 17.58G / 17.29G. The
  contexts still split on stack height, so it explodes like the full-context
  mode.
- Folded mode: folding shared return stubs (forwarders) from their 5th copy, or
  never, instead of the 3rd changes no contract. Where folding converged before
  it now hits the per-block part limit or keeps the same `Top`.
- Folded mode: `MAX_SEGS_BELOW` 128 or 1024 instead of 64 keeps the `Top` return
  through a shared stub (segments keep growing: 154 and 300 in
  0x20ca56F1...), and with 1024 the folded attempt no longer converges.
- Multiplying every full-context and folded budget by 4, 16 or 64: 2292 -> 1787
  jumps in all three cases. That is the three contracts resolved by raising
  the full-context block partition limit to 8192, plus 12 jumps of 0x50d3865a...
  that only resolve with a larger total part budget. Analysis instructions on
  the 26 contracts go 14.84G -> 76.90G at 16x and 265.02G at 64x. The other big
  contracts keep failing: their call stacks are 100-300 deep and contexts keep
  growing.
