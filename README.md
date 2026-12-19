# MeadowTorch

PyTorch for [Meadow](https://github.com/meadow-lang/meadow): tensors, autograd,
optimizers and the GPU, through a small C shim over libtorch.

```meadow
use Torch as T
use Std.Exn (toResult)

fun main () =
  println (toResult (\() -> T.run (\() -> T.scope (\() ->
    let x = T.requireGrad (T.fromFloats [3] [1.0, 2.0, 3.0]) in
    let _ = T.backward (T.sum (T.mul x x)) in
    match T.grad x with
    | Just g -> T.toFloats g
    | None -> []))))
```

```
Ok([2.0, 4.0, 6.0])
```

## AI disclosure

MeadowTorch is written with AI coding agents: Anthropic's Claude, through Claude
Code. Most of the code, the tests, the documentation and the commit messages in
this repository were written by an agent, under the direction of the project's
author, who decides the design and what goes in. Read it, and rely on it, with
that in mind.

## Requirements

- A Meadow whose `Std.Ffi` names its arguments `Arg.Int`, `Arg.Float`,
  `Arg.String` and `Arg.Ptr` (commit 0fcd21d or later). That is newer than the
  `0.1.0-alpha` release, so for now it means a build of Meadow from source.
  MeadowTorch 0.3.0 is the last version for the older `Arg.IntArg` names.
  `Std.Ffi` is an unstable feature, which this package asks for with
  `@!feature(ffi)` at the top of `src/Lib.mw`, so it needs a nightly Meadow or
  a build from a checkout, not a stable release.
- libtorch 2.x. No Python is needed.
- A C++20 compiler.
- macOS or Linux. Tested on aarch64 macOS (CPU and MPS) and on x86-64 Linux
  with CUDA, there against the libtorch inside a Python install of PyTorch 2.11.

## Setup

The Meadow code calls a shared library, `libmeadow_torch`, which you build once
from a checkout of this repository:

```sh
git clone https://github.com/meadow-lang/MeadowTorch && cd MeadowTorch
shim/build.sh install       # builds, then copies to ~/.local/lib
```

`build.sh` finds libtorch through `LIBTORCH` (a directory with `include/` and
`lib/`), or else in `~/.local/libtorch`. On aarch64 macOS it downloads libtorch
there if it is missing; on Linux, download the build for your CUDA version from
pytorch.org and set `LIBTORCH`. `PREFIX` replaces `~/.local` for both.

Then depend on the package:

```toml
[dependencies]
Torch = { git = "https://github.com/meadow-lang/MeadowTorch", version = "0.14.0" }

[profile.debug]
threads = 1

[profile.release]
threads = 1
```

At run time `T.run` opens the first of: `$MEADOW_TORCH_LIB` if set; otherwise
`shim/build/` under the working directory, then `~/.local/lib`.

## Things to know

- **Tensors are not garbage collected.** A tensor is a handle to C memory. Do
  the work inside `T.scope`: every tensor made in it is freed when it returns,
  except those passed to `T.keep`, which pass to the enclosing scope. A tensor
  used after its scope has exited, or freed twice, crashes in C.
- **One OS thread.** libtorch's grad mode and the shim's scopes are per OS
  thread, and a Meadow green thread can move between workers once a program
  spawns. Set `threads = 1` as above, and do not use Torch from two green
  threads at once. libtorch still uses its own threads for the math.
- **Errors raise.** A call libtorch rejects raises its message through
  `Std.Exn`; `toResult` turns it into an `Err`.
- **Calls are unchecked.** `Std.Ffi` does not check a call against the C
  signature, so the shim and `src/Lib.mw` must change together.

## What is covered

Creation (`zeros`, `ones`, `full`, `randn`, `randnOn`, `randnWith` and
`randWith` (in any floating dtype), `rand`, `randperm`, `arange`, `scalar`,
`fromFloats`, `fromInts`, `fromBytes`), inspection and reading back (`toFloats`,
`toInts`, `toBytes`), device and dtype conversion over `Float32`, `Float64`,
`Int64`, `Bool`, `UInt8`, `BFloat16` and `Float16`, shape operations (`permute`
among them), broadcasting arithmetic, `clamp`, `maximum`, `floor`, `round`,
`indexPut`, `maskedScatter`, linear solves, reductions (`amax` and `amin` among
them), comparisons (`lt`, `le`, `gt`, `ge` and their `…Scalar` forms) and
`selectWhere`, `isFinite`, `isNan`, `nanToNum`, `rsqrt`, `linear`, `embedding`,
`layerNorm` and `layerNormWith` (any eps, weight and bias optional), `rmsNorm`,
`groupNorm`, `dropout`, `attention` and `attentionMasked`, `silu`, `geluTanh`,
`pad`, `conv2d`, `convTranspose2d`, `avgPool2d`, `maxPool2d`, `interpolate`
(nearest, bilinear and bicubic) and `resizeAntialiased` (as Pillow resizes),
`crossEntropy` (with ignored targets), `mseLoss`, autograd (`backwardWith` too),
activation checkpointing (`checkpointSequential`), `clipGradNorm`, the SGD and
AdamW optimizers with `setLearningRate` for schedules and their state in a
checkpoint (`optimizerState`, `loadOptimizerState`), `lerpInPlace` for a moving
average of weights, `autocast` for mixed precision, `setFloat32MatmulPrecision`
for TensorFloat-32, images (`readImage`, `decodeImage`, `writePng`, `writeJpeg`,
by stb_image in the shim), and `.safetensors` files: reading one (`openWeights`,
`weight`, `storedWeight`) and writing one in each tensor's own dtype
(`saveWeights`). `src/Lib.mw` is the reference.

`fromBytes` and `toBytes` cross into Meadow a byte at a time, as `Std.Ffi` has
no way to hand over a whole `#[UInt8]`: fine for an image, slow for megabytes.
Data that only moves between files and tensors, a dataset shard or a
checkpoint, goes through `saveWeights` and `weight`, which stay in C.

Not yet: training across GPUs, operator overloading on tensors, and
anything else in libtorch that the shim does not expose.

## Developing

```sh
shim/build.sh test          # build the shim and run its C smoke test
meadow test                 # the Meadow tests, against shim/build/
meadow run examples/Xor     # a two-layer network learns XOR
```

## License

BSD 3-Clause. See [LICENSE](LICENSE).

`shim/third_party/stb/` is stb_image and stb_image_write by Sean Barrett,
under the MIT License or in the public domain; see its
[README](shim/third_party/stb/README.md).
