{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE DeriveGeneric #-}
{-# LANGUAGE DeriveAnyClass #-}

{-|
Module      : Transformer.Attention
Description : Multi-head attention mechanisms from "Attention is All You Need"
Copyright   : (c) 2025
License     : MIT
Maintainer  : your-email@example.com
Stability   : experimental

This module implements the attention mechanisms described in
"Attention is All You Need" (Vaswani et al., 2017).

The core innovation of the Transformer architecture is /multi-head attention/,
which allows the model to jointly attend to information from different
representation subspaces at different positions.

= Attention Mechanism Overview

The attention function maps a query and a set of key-value pairs to an output,
where the query, keys, values, and output are all vectors. The output is computed
as a weighted sum of the values, where the weight assigned to each value is
computed by a compatibility function of the query with the corresponding key.

== Scaled Dot-Product Attention

The fundamental attention operation used in the Transformer:

\[
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

Where:

* @Q@: Query matrix of shape @[batch, seq_len, d_k]@
* @K@: Key matrix of shape @[batch, seq_len, d_k]@
* @V@: Value matrix of shape @[batch, seq_len, d_v]@
* @d_k@: Dimension of queries and keys (used for scaling)

The scaling factor @√d_k@ prevents the dot products from growing too large,
which would push the softmax function into regions with extremely small gradients.

== Multi-Head Attention

Instead of performing a single attention function with @d_model@-dimensional
keys, values, and queries, multi-head attention projects the queries, keys, and
values @h@ times with different, learned linear projections to @d_k@, @d_k@,
and @d_v@ dimensions, respectively.

\[
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W^O
\]

where each head is computed as:

\[
\text{head}_i = \text{Attention}(QW^Q_i, KW^K_i, VW^V_i)
\]

The projection matrices are:

* @W^Q_i ∈ ℝ^{d_model × d_k}@: Query projection for head @i@
* @W^K_i ∈ ℝ^{d_model × d_k}@: Key projection for head @i@
* @W^V_i ∈ ℝ^{d_model × d_v}@: Value projection for head @i@
* @W^O ∈ ℝ^{hd_v × d_model}@: Output projection

In practice, we set @d_k = d_v = d_model / h@ (typically @h = 8@, @d_model = 512@,
so @d_k = d_v = 64@).

= Usage Example

@
import Transformer.Attention
import Transformer.Types

-- Initialize multi-head attention
mha <- initMultiHeadAttention 512 8 0.1

-- Forward pass with batch of queries, keys, values
let batch = 32
    seqLen = 100
    dModel = 512

-- In training mode
let env = mkTrainingEnv 0.1
output <- runTrainM env $ do
  multiHeadAttentionForward mha queries keys values (Just mask)
@

= Implementation Notes

__Current Status:__ This module provides a /complete implementation/ using the
hmatrix-based Transformer.Tensor module. All operations are functional:

* Linear layers with proper matrix multiplication and bias addition
* Scaled dot-product attention with correct scaling factor (1/√d_k)
* Proper masking with large negative values (-1e9) before softmax
* Dropout applied only during training (via TrainM monad)
* Multi-head attention with head splitting and concatenation

__Future Enhancement:__ When migrating to Hasktorch:

* Replace tensor operations with efficient GPU-accelerated versions
* Add fused attention kernels for performance
* Support flash attention for O(n) memory complexity
* Enable gradient checkpointing for large models
* Implement autograd for automatic differentiation

= References

* Vaswani, A., et al. (2017). "Attention is All You Need." NeurIPS.
  <https://arxiv.org/abs/1706.03762>
-}

module Transformer.Attention
  ( -- * Linear Layers
    Linear(..)
  , initLinear
  , linearForward

    -- * Scaled Dot-Product Attention
  , scaledDotProductAttention

    -- * Multi-Head Attention
  , MultiHeadAttention(..)
  , initMultiHeadAttention
  , multiHeadAttentionForward
  ) where

import Control.Monad.IO.Class (liftIO)
import GHC.Generics (Generic)
import Control.DeepSeq (NFData)

import Transformer.Types
  ( TrainM
  , isTraining
  , Tensor
  )
import Transformer.Tensor
  ( zeros
  , randn
  , matmul
  , transpose
  , softmax
  , dropout
  , maskedFill
  , scale
  , add
  , shape
  , size
  , view
  )

-- -----------------------------------------------------------------------------
-- Linear Layer
-- -----------------------------------------------------------------------------

-- | A linear (fully-connected) layer with weight matrix and bias vector.
--
-- Implements the transformation: @y = xW^T + b@
--
-- === Parameters
--
-- [@linearWeight@] Weight matrix of shape @[out_features, in_features]@
--
-- [@linearBias@] Bias vector of shape @[out_features]@
--
-- === Mathematical Definition
--
-- For input @x ∈ ℝ^{batch × seq_len × in_features}@:
--
-- \[
-- y = xW^T + b
-- \]
--
-- where:
--
-- * @W ∈ ℝ^{out_features × in_features}@: Weight matrix
-- * @b ∈ ℝ^{out_features}@: Bias vector
-- * @y ∈ ℝ^{batch × seq_len × out_features}@: Output
--
-- === Initialization
--
-- Weights are typically initialized using Xavier/Glorot initialization:
--
-- \[
-- W \sim \mathcal{N}\left(0, \frac{2}{n_{in} + n_{out}}\right)
-- \]
--
-- Biases are initialized to zero.
--
-- === Example
--
-- @
-- -- Create a linear layer: 512 -> 2048
-- linear <- initLinear 512 2048
--
-- -- Forward pass
-- let input = randn [32, 100, 512]  -- [batch, seq_len, in_features]
-- let output = linearForward linear input  -- [32, 100, 2048]
-- @
data Linear = Linear
  { linearWeight :: !Tensor
    -- ^ Weight matrix [out_features, in_features]
  , linearBias   :: !Tensor
    -- ^ Bias vector [out_features]
  } deriving stock (Show, Generic)
    deriving anyclass (NFData)

-- | Initialize a linear layer with random weights.
--
-- Weights are initialized from a normal distribution scaled appropriately
-- for the number of input and output features (Xavier/Glorot initialization).
-- Biases are initialized to zero.
--
-- === Parameters
--
-- [@inFeatures@] Number of input features
--
-- [@outFeatures@] Number of output features
--
-- === Returns
--
-- Initialized linear layer in IO monad
--
-- === Implementation Note
--
-- Weights are initialized from standard normal distribution. For production use,
-- consider scaling by Xavier/Glorot factor:
-- @sqrt (2 / (inFeatures + outFeatures))@
--
-- === Example
--
-- @
-- -- Create projection from 512 to 64 dimensions
-- projection <- initLinear 512 64
-- @
initLinear :: Int -> Int -> IO Linear
initLinear inFeatures outFeatures = do
  -- Xavier/Glorot initialization: weight ~ N(0, sqrt(2/(in+out)))
  rawWeight <- randn [outFeatures, inFeatures]
  let scaleFactor = sqrt (2.0 / fromIntegral (inFeatures + outFeatures))
      weight = scale scaleFactor rawWeight
      -- Bias shape: [1, 1, outFeatures] for broadcasting with 3D inputs [batch, seq, out]
      bias = zeros [1, 1, outFeatures]
  pure $ Linear
    { linearWeight = weight
    , linearBias = bias
    }

-- | Forward pass through a linear layer.
--
-- Computes @y = xW^T + b@ where:
--
-- * @x@: Input tensor of shape @[batch, seq_len, in_features]@
-- * @W@: Weight matrix of shape @[out_features, in_features]@
-- * @b@: Bias vector of shape @[out_features]@
-- * @y@: Output tensor of shape @[batch, seq_len, out_features]@
--
-- === Parameters
--
-- [@layer@] The linear layer (contains @W@ and @b@)
--
-- [@input@] Input tensor @[batch, seq_len, in_features]@
--
-- === Returns
--
-- Output tensor @[batch, seq_len, out_features]@
--
-- === Implementation Note
--
-- Implements the standard linear transformation with weight transpose:
--
-- @
-- -- Transpose weight: [out, in] -> [in, out]
-- -- Matmul: [batch, seq, in] @ [in, out] -> [batch, seq, out]
-- -- Add bias: [batch, seq, out] + [out] -> [batch, seq, out] (broadcasting)
-- @
--
-- === Example
--
-- @
-- layer <- initLinear 512 64
-- let x = randn [32, 100, 512]
-- let y = linearForward layer x  -- Shape: [32, 100, 64]
-- @
linearForward :: Linear -> Tensor -> Tensor
linearForward layer input =
  -- Compute: y = xW^T + b
  -- input: [batch, seq_len, in_features] or [seq_len, in_features]
  -- weight: [out_features, in_features]
  -- bias: [out_features, 1]
  let wT = transpose 0 1 (linearWeight layer)  -- [in_features, out_features]
      xW = matmul input wT                      -- [..., seq_len, out_features]
  in add xW (linearBias layer)                  -- Broadcasting bias addition

-- -----------------------------------------------------------------------------
-- Scaled Dot-Product Attention
-- -----------------------------------------------------------------------------

-- | Compute scaled dot-product attention.
--
-- This is the fundamental attention mechanism used in the Transformer.
-- It computes attention weights based on the compatibility between queries
-- and keys, then uses these weights to compute a weighted sum of values.
--
-- === Mathematical Definition
--
-- \[
-- \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
-- \]
--
-- === Algorithm Steps
--
-- 1. __Compute scores:__ @scores = QK^T@ (dot product between queries and keys)
--
-- 2. __Scale:__ @scores = scores / √d_k@ (prevent vanishing gradients)
--
-- 3. __Mask (optional):__ @scores[mask == 0] = -∞@ (exclude padding/future tokens)
--
-- 4. __Normalize:__ @weights = softmax(scores)@ (convert to probabilities)
--
-- 5. __Dropout (training):__ @weights = dropout(weights)@ (regularization)
--
-- 6. __Weighted sum:__ @output = weights V@ (aggregate values)
--
-- === Parameters
--
-- [@query@] Query tensor of shape @[batch, seq_len, d_k]@
--
-- [@key@] Key tensor of shape @[batch, seq_len, d_k]@
--
-- [@value@] Value tensor of shape @[batch, seq_len, d_v]@
--
-- [@mask@] Optional attention mask of shape @[batch, seq_len, seq_len]@.
--   Positions with value 0 are masked out (set to @-∞@ before softmax).
--   Use this for:
--
--   * __Padding mask:__ Prevent attending to padding tokens
--   * __Causal mask:__ Prevent attending to future positions (for decoder)
--
-- [@dropoutProb@] Dropout probability applied to attention weights (0.0 to 1.0)
--
-- === Returns
--
-- A tuple @(output, weights)@ where:
--
-- * @output@: Attention output of shape @[batch, seq_len, d_v]@
-- * @weights@: Attention weights of shape @[batch, seq_len, seq_len]@
--   (useful for visualization)
--
-- === Complexity
--
-- * __Time:__ O(n² d) where n is sequence length and d is embedding dimension
-- * __Space:__ O(n²) for attention weights matrix
--
-- === Implementation Note
--
-- Implements the complete attention mechanism with:
--
-- * Efficient batched matrix multiplication
-- * Numerically stable softmax (max subtraction)
-- * Proper masking with large negative values before softmax
-- * Dropout applied only during training
--
-- === Example
--
-- @
-- -- Self-attention (Q, K, V from same input)
-- let env = mkTrainingEnv 0.1
-- (output, weights) <- runTrainM env $ do
--   scaledDotProductAttention x x x Nothing 0.1
--
-- -- Cross-attention with mask
-- (output, weights) <- runTrainM env $ do
--   scaledDotProductAttention query key value (Just mask) 0.1
-- @
--
-- === Why Scaling?
--
-- The scaling factor @1/√d_k@ is crucial for stable training. Without scaling,
-- for large @d_k@, the dot products grow large in magnitude, pushing the softmax
-- function into regions with extremely small gradients. The variance of dot
-- products is proportional to @d_k@, so we scale by @√d_k@ to normalize.
scaledDotProductAttention
  :: Tensor        -- ^ Query [batch, seq_len, d_k] or [batch, heads, seq_len, d_k]
  -> Tensor        -- ^ Key [batch, seq_len, d_k] or [batch, heads, seq_len, d_k]
  -> Tensor        -- ^ Value [batch, seq_len, d_v] or [batch, heads, seq_len, d_v]
  -> Maybe Tensor  -- ^ Optional mask [batch, seq_len, seq_len] (0 = masked)
  -> Float         -- ^ Dropout probability
  -> TrainM (Tensor, Tensor)  -- ^ (output [batch, seq_len, d_v], attention weights)
scaledDotProductAttention query key value maybeMask dropoutProb = do
  -- 1. Compute attention scores: scores = query @ key^T
  --    For 3D: [batch, seq_q, d_k] @ [batch, d_k, seq_k] -> [batch, seq_q, seq_k]
  --    For 4D: [batch, heads, seq_q, d_k] @ [batch, heads, d_k, seq_k] -> [batch, heads, seq_q, seq_k]
  let keyT = transpose (-2) (-1) key  -- Transpose last two dimensions
      scores = matmul query keyT

  -- 2. Scale by sqrt(d_k) to prevent vanishing gradients
  let dk = fromIntegral $ size (-1) query  -- d_k dimension
      scaledScores = scale (1.0 / sqrt dk) scores

  -- 3. Apply mask (if provided) by setting masked positions to -1e9
  --    Mask value of 0 means position should be masked out
  --    maskedFill handles broadcasting (3D mask to 4D scores)
  let maskedScores = case maybeMask of
        Nothing -> scaledScores
        Just mask -> maskedFill mask (-1e9) scaledScores

  -- 4. Apply softmax to get attention weights (probabilities)
  --    Softmax over last dimension (keys dimension)
  let weights = softmax (-1) maskedScores

  -- 5. Apply dropout during training
  isTrain <- isTraining
  weights' <- if isTrain
              then liftIO $ dropout dropoutProb weights
              else pure weights

  -- 6. Compute weighted sum of values
  --    [batch, seq_q, seq_k] @ [batch, seq_k, d_v] -> [batch, seq_q, d_v]
  --    or [batch, heads, seq_q, seq_k] @ [batch, heads, seq_k, d_v] -> [batch, heads, seq_q, d_v]
  let output = matmul weights' value

  -- 7. Return both output and attention weights (for visualization)
  pure (output, weights')

-- -----------------------------------------------------------------------------
-- Multi-Head Attention
-- -----------------------------------------------------------------------------

-- | Helper: Split tensor into multiple heads.
--
-- Reshapes [batch, seq_len, d_model] -> [batch, seq_len, num_heads, head_dim]
--          -> [batch, num_heads, seq_len, head_dim]
splitHeads :: Int -> Tensor -> Tensor
splitHeads numHeads t =
  let s = shape t
  in case s of
    [batch, seqLen, dModel] ->
      let headDim = dModel `div` numHeads
          -- First reshape: [batch, seq_len, d_model] -> [batch, seq_len, num_heads, head_dim]
          reshaped = view [batch, seqLen, numHeads, headDim] t
          -- Then transpose: [batch, seq_len, num_heads, head_dim] -> [batch, num_heads, seq_len, head_dim]
      in transpose 1 2 reshaped
    _ -> error $ "splitHeads: expected 3D tensor [batch, seq, d_model], got " ++ show s

-- | Helper: Combine multiple heads back into single tensor.
--
-- Reshapes [batch, num_heads, seq_len, head_dim] -> [batch, seq_len, d_model]
combineHeads :: Tensor -> Tensor
combineHeads t =
  let s = shape t
  in case s of
    [batch, numHeads, seqLen, headDim] ->
      -- First transpose: [batch, num_heads, seq_len, head_dim] -> [batch, seq_len, num_heads, head_dim]
      let transposed = transpose 1 2 t
          dModel = numHeads * headDim
          -- Then reshape: [batch, seq_len, num_heads, head_dim] -> [batch, seq_len, d_model]
      in view [batch, seqLen, dModel] transposed
    _ -> error $ "combineHeads: expected 4D tensor [batch, heads, seq, head_dim], got " ++ show s

-- | Multi-head attention layer.
--
-- Multi-head attention allows the model to jointly attend to information from
-- different representation subspaces at different positions. It does this by
-- learning @h@ different sets of linear projections for queries, keys, and values.
--
-- === Architecture
--
-- @
-- Input (d_model)
--   ├─ Linear(W^Q) -> Q' (d_model) -> Split -> h heads of d_k each
--   ├─ Linear(W^K) -> K' (d_model) -> Split -> h heads of d_k each
--   └─ Linear(W^V) -> V' (d_model) -> Split -> h heads of d_v each
--
-- For each head i:
--   head_i = Attention(Q'_i, K'_i, V'_i)  -- Each head: [batch, seq, d_k]
--
-- Concat(head_1, ..., head_h) -> [batch, seq, h*d_v]
--   └─ Linear(W^O) -> Output (d_model)
-- @
--
-- === Parameters
--
-- [@mhaQueryProj@] Query projection matrix @W^Q ∈ ℝ^{d_model × d_model}@
--
-- [@mhaKeyProj@] Key projection matrix @W^K ∈ ℝ^{d_model × d_model}@
--
-- [@mhaValueProj@] Value projection matrix @W^V ∈ ℝ^{d_model × d_model}@
--
-- [@mhaOutputProj@] Output projection matrix @W^O ∈ ℝ^{d_model × d_model}@
--
-- [@mhaNumHeads@] Number of attention heads @h@ (typically 8)
--
-- [@mhaHeadDim@] Dimension per head @d_k = d_model / h@ (typically 64 for d_model=512)
--
-- [@mhaDropout@] Dropout probability applied to attention weights
--
-- === Mathematical Definition
--
-- \[
-- \text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W^O
-- \]
--
-- where each head is:
--
-- \[
-- \text{head}_i = \text{Attention}(QW^Q_i, KW^K_i, VW^V_i)
-- \]
--
-- === Design Rationale
--
-- Multi-head attention is beneficial because it allows the model to attend to
-- different types of information simultaneously:
--
-- * __Positional patterns:__ Some heads learn to focus on nearby positions
-- * __Syntactic patterns:__ Some heads learn to focus on syntactic relationships
-- * __Semantic patterns:__ Some heads learn to focus on semantic similarity
--
-- By using multiple heads, the model can learn a richer set of attention patterns
-- than single-head attention would allow.
--
-- === Computational Efficiency
--
-- Despite using @h@ heads, multi-head attention is roughly the same cost as
-- single-head attention with full dimensionality because:
--
-- * Single-head: @O(n² d²)@ where @d = d_model@
-- * Multi-head: @h × O(n² (d/h)²) = O(n² d²/h)@
--
-- In practice, we set @d_k = d_v = d_model / h@, making the total computational
-- cost similar to single-head attention.
--
-- === Example
--
-- @
-- -- Initialize 8-head attention for d_model=512
-- mha <- initMultiHeadAttention 512 8 0.1
--
-- -- Self-attention
-- let env = mkTrainingEnv 0.1
-- output <- runTrainM env $ do
--   multiHeadAttentionForward mha x x x Nothing
--
-- -- Cross-attention with mask
-- output <- runTrainM env $ do
--   multiHeadAttentionForward mha query key value (Just mask)
-- @
data MultiHeadAttention = MultiHeadAttention
  { mhaQueryProj  :: !Linear
    -- ^ Query projection @W^Q@: [d_model, d_model]
  , mhaKeyProj    :: !Linear
    -- ^ Key projection @W^K@: [d_model, d_model]
  , mhaValueProj  :: !Linear
    -- ^ Value projection @W^V@: [d_model, d_model]
  , mhaOutputProj :: !Linear
    -- ^ Output projection @W^O@: [d_model, d_model]
  , mhaNumHeads   :: !Int
    -- ^ Number of attention heads @h@ (must divide @d_model@)
  , mhaHeadDim    :: !Int
    -- ^ Dimension per head @d_k = d_model / h@
  , mhaDropout    :: !Float
    -- ^ Dropout probability (0.0 to 1.0)
  } deriving stock (Show, Generic)
    deriving anyclass (NFData)

-- | Initialize multi-head attention with the given dimensions.
--
-- Creates a multi-head attention layer with randomly initialized projection
-- matrices for queries, keys, values, and output.
--
-- === Parameters
--
-- [@dModel@] Model dimension (must be divisible by @numHeads@)
--
-- [@numHeads@] Number of parallel attention heads @h@
--
-- [@dropoutProb@] Dropout probability for attention weights
--
-- === Returns
--
-- Initialized multi-head attention layer in IO monad
--
-- === Invariants
--
-- * @dModel@ must be divisible by @numHeads@
-- * @dropoutProb@ must be in range [0.0, 1.0)
--
-- === Implementation Note
--
-- Initializes all projection matrices with random weights. In production,
-- consider adding validation: @assert (dModel `mod` numHeads == 0)@
--
-- === Example
--
-- @
-- -- Standard configuration from "Attention is All You Need"
-- mha <- initMultiHeadAttention 512 8 0.1
--
-- -- Larger model
-- mha <- initMultiHeadAttention 1024 16 0.1
-- @
initMultiHeadAttention
  :: Int    -- ^ Model dimension @d_model@
  -> Int    -- ^ Number of heads @h@
  -> Float  -- ^ Dropout probability
  -> IO MultiHeadAttention
initMultiHeadAttention dModel numHeads dropoutProb = do
  -- Validate that dModel is divisible by numHeads
  if dModel `mod` numHeads /= 0
    then error $ "initMultiHeadAttention: dModel (" ++ show dModel ++
                 ") must be divisible by numHeads (" ++ show numHeads ++ ")"
    else pure ()

  let headDim = dModel `div` numHeads

  -- Initialize linear projections for Q, K, V, and output
  queryProj  <- initLinear dModel dModel
  keyProj    <- initLinear dModel dModel
  valueProj  <- initLinear dModel dModel
  outputProj <- initLinear dModel dModel

  pure $ MultiHeadAttention
    { mhaQueryProj  = queryProj
    , mhaKeyProj    = keyProj
    , mhaValueProj  = valueProj
    , mhaOutputProj = outputProj
    , mhaNumHeads   = numHeads
    , mhaHeadDim    = headDim
    , mhaDropout    = dropoutProb
    }

-- | Multi-head attention forward pass.
--
-- Implements the complete multi-head attention mechanism:
--
-- 1. Project queries, keys, values through linear layers
-- 2. Split into multiple heads
-- 3. Apply scaled dot-product attention to each head in parallel
-- 4. Concatenate head outputs
-- 5. Project concatenated output through final linear layer
--
-- === Algorithm Steps
--
-- @
-- 1. Linear projections:
--    Q' = Q W^Q  -- [batch, seq_len, d_model]
--    K' = K W^K  -- [batch, seq_len, d_model]
--    V' = V W^V  -- [batch, seq_len, d_model]
--
-- 2. Split into h heads:
--    Q' -> [batch, seq_len, h, d_k] -> [batch, h, seq_len, d_k]
--    K' -> [batch, seq_len, h, d_k] -> [batch, h, seq_len, d_k]
--    V' -> [batch, seq_len, h, d_k] -> [batch, h, seq_len, d_k]
--
-- 3. Parallel attention (for each head):
--    head_i = Attention(Q'_i, K'_i, V'_i)  -- [batch, seq_len, d_k]
--
-- 4. Concatenate heads:
--    concat = [head_1; ...; head_h]  -- [batch, seq_len, h*d_k]
--
-- 5. Output projection:
--    output = concat W^O  -- [batch, seq_len, d_model]
-- @
--
-- === Parameters
--
-- [@mha@] Multi-head attention layer (contains projection weights)
--
-- [@query@] Query tensor of shape @[batch, seq_len_q, d_model]@
--
-- [@key@] Key tensor of shape @[batch, seq_len_k, d_model]@
--
-- [@value@] Value tensor of shape @[batch, seq_len_v, d_model]@
--   (Note: @seq_len_k == seq_len_v@ always)
--
-- [@mask@] Optional attention mask of shape @[batch, seq_len_q, seq_len_k]@
--
-- === Returns
--
-- Output tensor of shape @[batch, seq_len_q, d_model]@ in 'TrainM' monad
--
-- === Use Cases
--
-- * __Self-attention:__ @Q = K = V@ (e.g., encoder layers)
-- * __Cross-attention:__ @Q ≠ K = V@ (e.g., decoder attending to encoder)
-- * __Causal self-attention:__ Self-attention with causal mask (decoder)
--
-- === Implementation Note
--
-- Implements the complete multi-head attention mechanism:
--
-- * Efficient tensor reshaping and transposing for head splitting
-- * Parallel attention computation across heads (via 4D tensors)
-- * Proper head concatenation and output projection
--
-- === Example
--
-- @
-- mha <- initMultiHeadAttention 512 8 0.1
-- let env = mkTrainingEnv 0.1
--
-- -- Self-attention (encoder)
-- encoderOutput <- runTrainM env $ do
--   multiHeadAttentionForward mha x x x (Just srcMask)
--
-- -- Cross-attention (decoder)
-- decoderOutput <- runTrainM env $ do
--   multiHeadAttentionForward mha query encoderOut encoderOut (Just mask)
-- @
multiHeadAttentionForward
  :: MultiHeadAttention
  -> Tensor        -- ^ Query [batch, seq_len_q, d_model]
  -> Tensor        -- ^ Key [batch, seq_len_k, d_model]
  -> Tensor        -- ^ Value [batch, seq_len_v, d_model]
  -> Maybe Tensor  -- ^ Mask [batch, seq_len_q, seq_len_k]
  -> TrainM Tensor -- ^ Output [batch, seq_len_q, d_model]
multiHeadAttentionForward mha query key value maybeMask = do
  -- 1. Linear projections
  --    Project Q, K, V through their respective linear layers
  let q = linearForward (mhaQueryProj mha) query  -- [batch, seq_len_q, d_model]
      k = linearForward (mhaKeyProj mha) key      -- [batch, seq_len_k, d_model]
      v = linearForward (mhaValueProj mha) value  -- [batch, seq_len_v, d_model]

  -- 2. Reshape and split into heads
  --    [batch, seq_len, d_model] -> [batch, seq_len, num_heads, head_dim]
  --                              -> [batch, num_heads, seq_len, head_dim]
  let qHeads = splitHeads (mhaNumHeads mha) q
      kHeads = splitHeads (mhaNumHeads mha) k
      vHeads = splitHeads (mhaNumHeads mha) v

  -- 3. Scaled dot-product attention for each head in parallel
  --    Input: [batch, num_heads, seq_len, head_dim]
  --    Output: [batch, num_heads, seq_len, head_dim]
  (attn, _weights) <- scaledDotProductAttention
                        qHeads kHeads vHeads maybeMask (mhaDropout mha)

  -- 4. Concatenate heads
  --    [batch, num_heads, seq_len, head_dim] -> [batch, seq_len, num_heads, head_dim]
  --                                           -> [batch, seq_len, d_model]
  let concatenated = combineHeads attn

  -- 5. Output projection
  --    [batch, seq_len, d_model] -> [batch, seq_len, d_model]
  let output = linearForward (mhaOutputProj mha) concatenated
  pure output
