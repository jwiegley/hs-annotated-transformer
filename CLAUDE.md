# The Annotated Transformer (Haskell)

Idiomatic Haskell port of "Attention is All You Need" (Vaswani et al., 2017).

## Build Commands

### With Nix Flake (Recommended)

```bash
cd haskell/
nix develop                      # Enter dev shell with GHC, cabal, HLS
cabal build                      # Build library and executable
cabal run annotated-transformer  # Run the example
cabal test                       # Run test suite
cabal repl                       # Interactive REPL
```

### First Build

The first `nix develop` downloads GHC 9.6, HLS, and all dependencies (~10-15 minutes).

```bash
nix develop --command cabal build all
```

## Tensor Backend

Uses **hmatrix** (BLAS/LAPACK) for real tensor operations:

```haskell
-- Tensor types for different ranks
data Tensor
  = Tensor2D !(Matrix R)      -- [rows, cols]
  | Tensor3D ![Matrix R]      -- [batch, rows, cols]
  | Tensor4D ![[Matrix R]]    -- [batch, heads, rows, cols]

-- Real operations via hmatrix
matmul :: Tensor -> Tensor -> Tensor     -- Uses BLAS gemm
softmax :: Int -> Tensor -> Tensor       -- Numerically stable
layerNorm :: Tensor -> Float -> Tensor   -- Welford's algorithm
```

## Architecture Overview

### Module Hierarchy

```
Transformer (re-exports all)
├── Types           -- TransformerConfig, TrainM monad, Batch, TrainState
├── Tensor          -- hmatrix-backed tensor operations
├── Attention       -- Linear, scaledDotProductAttention, MultiHeadAttention
├── Layers/
│   ├── Embedding   -- Token embeddings with √d_model scaling
│   ├── Positional  -- Sinusoidal positional encoding (real implementation)
│   ├── LayerNorm   -- Layer normalization
│   ├── FeedForward -- Position-wise FFN (d_model→d_ff→d_model)
│   ├── Encoder     -- SublayerConnection, EncoderLayer, Encoder stack
│   └── Decoder     -- DecoderLayer (3 sublayers), Decoder stack, subsequentMask
├── Model           -- Generator, EncoderDecoder, makeModel
├── Training/
│   ├── Batch       -- createBatch, masking utilities, dataGen
│   ├── Loss        -- LabelSmoothing, SimpleLossCompute
│   ├── Optimizer   -- LRSchedule, computeLearningRate, OptimizerConfig
│   └── Loop        -- runEpoch, trainModel
└── Inference       -- greedyDecode, decodeStep
```

### Key Types

```haskell
-- Configuration with paper defaults
data TransformerConfig = TransformerConfig
  { dModel, dFF, numHeads, numLayers :: Int
  , dropout :: Float, maxLen :: Int }

-- Training monad: ReaderT TrainingEnv IO
type TrainM = ReaderT TrainingEnv IO

-- Full model
data EncoderDecoder = EncoderDecoder
  { edEncoder, edDecoder :: ...
  , edSrcEmbed, edTgtEmbed :: (Embeddings, PositionalEncoding)
  , edGenerator :: Generator }
```

### Python → Haskell Patterns

| Python | Haskell |
|--------|---------|
| `class Foo(nn.Module)` | `data Foo = Foo { fields }` + `fooForward :: Foo -> Tensor -> ...` |
| `self.param = nn.Parameter(...)` | Field in record, passed explicitly |
| `nn.ModuleList([...])` | `[Layer]` list in record |
| `model.train()` / `model.eval()` | `TrainM` monad with `isTraining :: TrainM Bool` |
| Dropout randomness | `IO` in `TrainM` |

### Forward Pass Pattern

```haskell
-- Real tensor operations, IO only for dropout randomness
encoderLayerForward :: EncoderLayer -> Tensor -> Tensor -> TrainM Tensor
encoderLayerForward layer x mask = do
  -- Self-attention with residual (real matmul)
  x1 <- sublayerForward (elSublayer1 layer) x $ \t ->
    multiHeadAttentionForward (elSelfAttn layer) t t t (Just mask)
  -- FFN with residual
  sublayerForward (elSublayer2 layer) x1 $
    feedForwardForward (elFFN layer)
```

### Masking

- **Source mask**: Padding only `[batch, 1, src_len]`
- **Target mask**: Padding + causal `[batch, tgt_len, tgt_len]`
- `subsequentMask :: Int -> Tensor` creates lower-triangular causal mask

### Learning Rate Schedule

```haskell
-- From paper: warmup then inverse sqrt decay
computeLearningRate :: LRSchedule -> Int -> Float
-- lr = d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5))
```

## Key Implementation Notes

1. **Real tensor ops**: Uses hmatrix BLAS for matrix multiplication
2. **Numerically stable**: Softmax uses max-subtraction, layerNorm uses Welford
3. **Strict fields**: All record fields use `!` for predictable memory
4. **GHC2021**: Modern Haskell with DataKinds, GADTs, etc.
5. **Pre-norm architecture**: LayerNorm before sublayer for stability
6. **Label smoothing**: ε=0.1 distributed across vocabulary

## Nix Flake Details

The flake uses haskell.nix from IOHK:

```nix
inputs = {
  haskellNix.url = "github:input-output-hk/haskell.nix";
  nixpkgs.follows = "haskellNix/nixpkgs-unstable";
};
```

Dev shell includes:
- GHC 9.6
- cabal
- haskell-language-server
- pkg-config, openblas, lapack (for hmatrix)

## Future: Hasktorch/GPU Support

To upgrade to GPU-accelerated tensors:

1. Add Hasktorch to dependencies (requires libtorch)
2. Replace `Transformer.Tensor` with Hasktorch types
3. Add device management (CPU/CUDA) to `TrainingEnv`

The module interfaces are designed to allow this swap with minimal changes.
