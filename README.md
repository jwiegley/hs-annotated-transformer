# The Annotated Transformer in Haskell

A line-by-line Haskell implementation of the Transformer architecture from
["Attention is All You Need"](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017).

This project is a port of Harvard NLP's excellent
[Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/)
tutorial, reimagined for functional programmers who prefer to learn through
Haskell's type system and pure functional idioms.

## Why Haskell?

The original Annotated Transformer uses PyTorch and provides invaluable
intuition through executable Python code. This Haskell version offers a
complementary perspective:

- **Types as documentation**: Function signatures reveal tensor shapes and
  data flow at a glance
- **Pure functions**: Most operations are pure, making the data flow explicit
- **Pattern matching**: Destructuring makes the structure of attention,
  encoders, and decoders clear
- **Referential transparency**: Easier to reason about what each component does
  in isolation

If you're comfortable with Haskell and want to deeply understand Transformers,
this implementation lets you leverage that familiarity.

## Quick Start

### Prerequisites

- [Nix](https://nixos.org/download.html) with flakes enabled
- Or: GHC 9.6+, cabal, and either hmatrix or Hasktorch dependencies

### Build and Run

```bash
# Clone the repository
git clone https://github.com/jwiegley/hs-annotated-transformer.git
cd hs-annotated-transformer

# Using Nix (recommended)
nix develop              # Enter HMatrix development shell
cabal build              # Build the project
cabal run                # Run the demo
cabal test               # Run tests

# Without Nix (requires hmatrix dependencies: BLAS/LAPACK)
cabal build
cabal run
```

The demo trains a small Transformer on a copy task, showing the complete
pipeline from data generation through loss computation.

## Two Backends

The implementation supports two tensor backends, selected at build time:

| Backend | Flag | Use Case |
|---------|------|----------|
| **HMatrix** (default) | none | Learning, CPU-only, no autograd |
| **Hasktorch** | `--flag=hasktorch` | Training, GPU support, autograd |

### HMatrix Backend

Uses BLAS/LAPACK via hmatrix. Great for understanding the architecture since
all operations are explicit. Does not support automatic differentiation, so
training requires manual gradient computation.

```bash
nix develop
cabal build
cabal run
```

### Hasktorch Backend

Uses PyTorch's libtorch via Hasktorch. Provides GPU acceleration and automatic
differentiation for actual training.

```bash
nix develop .#hasktorch
cabal build --flag=hasktorch
cabal run --flag=hasktorch
```

> **macOS Note**: Hasktorch requires code-signed libtorch binaries. See
> [macOS Setup](#macos-hasktorch-setup) below.

## Reading the Code

The module structure mirrors the paper's organization:

```
src/Transformer/
├── Types.hs              -- Core types: TransformerConfig, TrainState
├── Tensor/
│   ├── Class.hs          -- TensorBackend typeclass (backend abstraction)
│   ├── HMatrix.hs        -- HMatrix implementation
│   └── Hasktorch.hs      -- Hasktorch implementation
├── Attention.hs          -- Multi-head attention (Section 3.2)
├── Layers/
│   ├── Embedding.hs      -- Token embeddings (Section 3.4)
│   ├── Positional.hs     -- Sinusoidal position encoding (Section 3.5)
│   ├── LayerNorm.hs      -- Layer normalization
│   ├── FeedForward.hs    -- Position-wise FFN (Section 3.3)
│   ├── Encoder.hs        -- Encoder stack (Section 3.1)
│   └── Decoder.hs        -- Decoder stack (Section 3.1)
├── Model.hs              -- Full EncoderDecoder model
├── Training/
│   ├── Batch.hs          -- Batch creation and masking
│   ├── Loss.hs           -- Label smoothing, cross-entropy
│   ├── Optimizer.hs      -- Learning rate schedule
│   ├── Loop.hs           -- Training loop
│   └── Hasktorch.hs      -- Autograd-based training (Hasktorch only)
└── Inference.hs          -- Greedy decoding
```

### Suggested Reading Order

1. **`Types.hs`** - Start here. Understand `TransformerConfig` and how the
   model is parameterized.

2. **`Attention.hs`** - The heart of the Transformer. Follow how queries,
   keys, and values flow through `scaledDotProductAttention` and
   `multiHeadAttention`.

3. **`Layers/Encoder.hs`** and **`Layers/Decoder.hs`** - See how attention
   is composed with feed-forward layers and residual connections.

4. **`Model.hs`** - The full encoder-decoder architecture.

5. **`Training/`** - Loss computation, batching, and the training loop.

### Key Type Signatures

The type signatures document tensor shapes. For example:

```haskell
-- Attention: [batch, heads, seq_len, d_k] operations
scaledDotProductAttention
  :: Tensor    -- ^ Query  [batch, heads, seq_q, d_k]
  -> Tensor    -- ^ Key    [batch, heads, seq_k, d_k]
  -> Tensor    -- ^ Value  [batch, heads, seq_k, d_v]
  -> Tensor    -- ^ Mask   [batch, 1, seq_q, seq_k]
  -> TrainM Tensor  -- ^ Output [batch, heads, seq_q, d_v]
```

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        EncoderDecoder                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   Source Tokens ──► Embedding ──► Positional Encoding           │
│                            │                                    │
│                            ▼                                    │
│                    ┌──────────────┐                             │
│                    │   Encoder    │ × N layers                  │
│                    │  ┌────────┐  │                             │
│                    │  │  Self  │  │                             │
│                    │  │  Attn  │  │                             │
│                    │  └────────┘  │                             │
│                    │  ┌────────┐  │                             │
│                    │  │  FFN   │  │                             │
│                    │  └────────┘  │                             │
│                    └──────┬───────┘                             │
│                           │ Memory                              │
│                           ▼                                     │
│   Target Tokens ──► Embedding ──► Positional Encoding           │
│                            │                                    │
│                            ▼                                    │
│                    ┌──────────────┐                             │
│                    │   Decoder    │ × N layers                  │
│                    │  ┌────────┐  │                             │
│                    │  │ Masked │◄─┼─── Causal Mask              │
│                    │  │  Self  │  │                             │
│                    │  │  Attn  │  │                             │
│                    │  └────────┘  │                             │
│                    │  ┌────────┐  │                             │
│                    │  │ Cross  │◄─┼─── Memory from Encoder      │
│                    │  │  Attn  │  │                             │
│                    │  └────────┘  │                             │
│                    │  ┌────────┐  │                             │
│                    │  │  FFN   │  │                             │
│                    │  └────────┘  │                             │
│                    └──────┬───────┘                             │
│                           │                                     │
│                           ▼                                     │
│                      Generator                                  │
│                    (Linear + Softmax)                           │
│                           │                                     │
│                           ▼                                     │
│                    Output Probabilities                         │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## macOS Hasktorch Setup

On macOS, libtorch binaries from Nix require code signing. After building:

```bash
# Build first
nix develop .#hasktorch
cabal build --flag=hasktorch

# Get the libtorch path from the shell
LIBTORCH=/nix/store/...-libtorch-.../lib  # shown when entering shell

# Sign libtorch libraries
mkdir -p /tmp/libtorch-signed/lib
cp $LIBTORCH/*.dylib /tmp/libtorch-signed/lib/
for lib in /tmp/libtorch-signed/lib/*.dylib; do
  chmod +w "$lib"
  install_name_tool -id "$lib" "$lib" 2>/dev/null || true
  codesign -f -s - "$lib" 2>/dev/null || true
done

# Fix internal library references
install_name_tool -change $LIBTORCH/libc10.dylib \
  /tmp/libtorch-signed/lib/libc10.dylib \
  /tmp/libtorch-signed/lib/libtorch_cpu.dylib
codesign -f -s - /tmp/libtorch-signed/lib/libtorch_cpu.dylib

# Patch and sign the executable
EXE=dist-newstyle/build/.../annotated-transformer  # find actual path
cp "$EXE" /tmp/libtorch-signed/
install_name_tool -change $LIBTORCH/libc10.dylib \
  /tmp/libtorch-signed/lib/libc10.dylib \
  /tmp/libtorch-signed/annotated-transformer
install_name_tool -change $LIBTORCH/libtorch_cpu.dylib \
  /tmp/libtorch-signed/lib/libtorch_cpu.dylib \
  /tmp/libtorch-signed/annotated-transformer
codesign -f -s - /tmp/libtorch-signed/annotated-transformer

# Run
/tmp/libtorch-signed/annotated-transformer
```

## Key Differences from Python

| Python (PyTorch) | Haskell |
|------------------|---------|
| `class Foo(nn.Module)` | `data Foo = Foo { ... }` + `fooForward` |
| `self.param` | Field in record type |
| `nn.ModuleList` | `[Layer]` or `Vector Layer` |
| `model.train()` / `model.eval()` | `TrainM` monad with `isTraining` |
| Mutable state | Explicit state passing |
| `with torch.no_grad():` | Pure functions or `detach` |

## References

### Original Resources

- **Paper**: [Attention is All You Need](https://arxiv.org/abs/1706.03762)
  (Vaswani et al., NeurIPS 2017)
- **Tutorial**: [The Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/)
  (Rush et al., Harvard NLP)
- **Repository**: [harvardnlp/annotated-transformer](https://github.com/harvardnlp/annotated-transformer)

### Haskell Libraries

- [Hasktorch](https://hasktorch.github.io/) - Haskell bindings to PyTorch
- [hmatrix](https://hackage.haskell.org/package/hmatrix) - Linear algebra via BLAS/LAPACK

## Contributing

Contributions are welcome! Areas where help would be valuable:

- **Greedy/beam search decoding** - Complete inference implementation
- **Real datasets** - WMT translation data loading
- **Performance** - Profiling and optimization
- **Documentation** - More examples, visualizations
- **Tests** - Property-based tests for tensor operations

## License

MIT License. See [LICENSE](LICENSE) for details.

---

*"The Transformer follows this overall architecture using stacked self-attention
and point-wise, fully connected layers for both the encoder and decoder."*
— Vaswani et al., 2017
