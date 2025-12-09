{-# LANGUAGE BangPatterns #-}
{-# LANGUAGE RecordWildCards #-}

{-|
Module      : Transformer.Layers.Positional
Description : Positional Encoding for Transformers
Copyright   : (c) Annotated Transformer Contributors, 2025
License     : MIT
Maintainer  :
Stability   : experimental

Positional encoding implementation from "Attention is All You Need" (Vaswani et al., 2017).

= Motivation

Unlike RNNs which process sequences sequentially, the Transformer architecture has no
inherent notion of token position or order. The self-attention mechanism is permutation
invariant - it treats the input as an unordered set.

To inject positional information, we add /positional encodings/ to the input embeddings.
These encodings have the same dimension as the embeddings so they can be summed directly.

= Sinusoidal Positional Encoding

This implementation uses fixed sinusoidal functions of different frequencies:

@
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
@

Where:

* @pos@ is the position in the sequence (0, 1, 2, ...)
* @i@ is the dimension index (0 to d_model/2)
* @2i@ and @2i+1@ are the even and odd dimensions

= Why Sinusoidal Functions?

The sinusoidal encoding has several desirable properties:

1. __Unique Encoding__: Each position gets a unique encoding vector

2. __Smooth Distance__: Similar positions have similar encodings (continuous function)

3. __Relative Position__: The encoding allows the model to easily learn to attend by
   relative positions. For any fixed offset @k@, @PE(pos+k)@ can be represented as
   a linear function of @PE(pos)@:

   @
   PE(pos + k) = PE(pos) · M_k
   @

   This is because @sin(α + β)@ and @cos(α + β)@ can be expressed as linear
   combinations of @sin(α)@, @cos(α)@, @sin(β)@, @cos(β)@.

4. __Extrapolation__: The model may generalize to sequence lengths longer than
   those seen during training, since the function is defined for all positions.

= Frequency Interpretation

The wavelengths form a geometric progression from @2π@ to @10000 · 2π@:

* Low dimensions (@i@ near 0): High frequency, short wavelength
  - Encode fine-grained positional differences
  - Wavelength ≈ 2π (period of ~6 tokens)

* High dimensions (@i@ near @d_model/2@): Low frequency, long wavelength
  - Encode coarse positional information
  - Wavelength ≈ 10000·2π (period of ~10000 tokens)

This multi-scale encoding allows the model to attend to both nearby and distant
positions effectively.

= Learned vs. Fixed Encodings

The paper notes that learned positional embeddings yield nearly identical results
to the sinusoidal version. However, sinusoidal encodings offer the advantage of
potentially extrapolating to longer sequences than those seen during training.

For most applications, either approach works well. This implementation uses fixed
sinusoidal encodings following the original paper.

= Implementation Details

The positional encodings are pre-computed during initialization up to @max_len@
positions. During the forward pass:

1. Extract the encodings for positions 0 to seq_len
2. Add them to the input embeddings
3. Apply dropout for regularization

The encodings are fixed (not trainable parameters) and thus don't require gradients.

= Usage Example

@
-- Initialize positional encoding
let pe = initPositionalEncoding 512 5000 0.1  -- d_model=512, max_len=5000, dropout=0.1

-- Add to embeddings during forward pass
embeddings <- embed inputTokens  -- [batch_size, seq_len, d_model]
encoded <- positionalEncodingForward pe embeddings
@

= References

* Vaswani et al., "Attention is All You Need", NeurIPS 2017
  <https://arxiv.org/abs/1706.03762>

* For alternative positional encodings:
  - Learned absolute: Standard embedding layer
  - Rotary (RoPE): Su et al., 2021
  - ALiBi: Press et al., 2022
-}

module Transformer.Layers.Positional
  ( -- * Types
    PositionalEncoding(..)

    -- * Construction
  , initPositionalEncoding

    -- * Forward Pass
  , positionalEncodingForward
  ) where

import GHC.Generics (Generic)
import Control.Monad.IO.Class (liftIO)
import Transformer.Types (TrainM, isTraining)
import Transformer.Tensor
  ( Tensor
  , fromList2D
  , fromList3D
  , toList2D
  , add
  , dropout
  , shape
  , size
  )

-- -----------------------------------------------------------------------------
-- Types
-- -----------------------------------------------------------------------------

-- | Positional Encoding layer.
--
-- Pre-computes sinusoidal positional encodings up to a maximum sequence length.
-- During the forward pass, these encodings are added to the input embeddings
-- to inject positional information into the model.
--
-- === Fields
--
-- [@peEncoding@] Pre-computed positional encodings of shape @[max_len, d_model]@.
--   Each row corresponds to a position, and contains the sine/cosine values
--   for that position across all dimensions.
--
-- [@peDropout@] Dropout probability applied after adding positional encodings.
--   Typical values are 0.1 to 0.3 for regularization.
--
-- === Invariants
--
-- * @peEncoding@ has shape @[max_len, d_model]@
-- * @peDropout@ is in range [0.0, 1.0)
-- * @d_model@ must be even (to pair sine/cosine)
--
-- === Memory Considerations
--
-- The positional encodings are pre-computed and stored, requiring:
--
-- @
-- memory = max_len × d_model × sizeof(Float)
--        = 5000 × 512 × 4 bytes
--        ≈ 10 MB (for typical configuration)
-- @
--
-- This is negligible compared to model parameters, and the one-time computation
-- cost is amortized over all forward passes.
data PositionalEncoding = PositionalEncoding
  { peEncoding :: !Tensor
    -- ^ Pre-computed positional encodings [max_len, d_model]
  , peDropout  :: !Float
    -- ^ Dropout probability for regularization
  } deriving stock (Show, Generic)

-- -----------------------------------------------------------------------------
-- Construction
-- -----------------------------------------------------------------------------

-- | Initialize positional encoding layer.
--
-- Pre-computes the sinusoidal positional encodings for all positions up to
-- @max_len@ using the formula:
--
-- @
-- PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
-- PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
-- @
--
-- === Parameters
--
-- [@dModel@] Model dimension (number of features). Must be even to pair
--   sine and cosine for each frequency.
--
-- [@maxLen@] Maximum sequence length to support. Determines the size of
--   the pre-computed encoding table. Typical values: 5000-10000.
--
-- [@dropoutProb@] Dropout probability applied after adding encodings.
--   Range: [0.0, 1.0). Common values: 0.1-0.3.
--
-- === Returns
--
-- A 'PositionalEncoding' with pre-computed sinusoidal encodings ready for use.
--
-- === Computation
--
-- The encoding computation follows these steps:
--
-- 1. Create position indices: @pos ∈ [0, max_len)@
--
-- 2. Compute wavelength divisors for each dimension pair:
--    @
--    div_term = 10000^(2i/d_model) for i ∈ [0, d_model/2)
--    @
--
-- 3. For each position and dimension:
--    @
--    PE[pos, 2i]   = sin(pos / div_term[i])
--    PE[pos, 2i+1] = cos(pos / div_term[i])
--    @
--
-- === Mathematical Derivation
--
-- The wavelength progression is geometric:
--
-- @
-- λ_i = 2π · 10000^(2i/d_model)
-- @
--
-- Rearranging to get the angular frequency (ω = 2π/λ):
--
-- @
-- ω_i = 1 / 10000^(2i/d_model)
-- @
--
-- Thus: @PE(pos, 2i) = sin(pos · ω_i)@
--
-- === Complexity
--
-- * __Time__: O(max_len × d_model) - computed once during initialization
-- * __Space__: O(max_len × d_model) - stored for all forward passes
--
-- === Example
--
-- @
-- -- Standard configuration
-- let pe = initPositionalEncoding 512 5000 0.1
--
-- -- Large model with longer sequences
-- let peLarge = initPositionalEncoding 1024 10000 0.1
--
-- -- Small model for testing
-- let peSmall = initPositionalEncoding 128 100 0.0
-- @
initPositionalEncoding
  :: Int   -- ^ d_model (model dimension)
  -> Int   -- ^ max_len (maximum sequence length)
  -> Float -- ^ dropout probability
  -> PositionalEncoding
initPositionalEncoding dModel maxLen dropoutProb =
  -- Compute sinusoidal positional encodings
  -- PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
  -- PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
  let
    -- Create encoding matrix: [max_len, d_model]
    encodingMatrix = computePositionalEncoding maxLen dModel

    -- Convert to tensor
    encoding = fromList2D encodingMatrix
  in
    PositionalEncoding
      { peEncoding = encoding
      , peDropout = dropoutProb
      }
  where
    -- Compute the full positional encoding matrix
    computePositionalEncoding :: Int -> Int -> [[Double]]
    computePositionalEncoding maxL dM =
      [ [ computeElement pos dim dM | dim <- [0 .. dM - 1] ]
      | pos <- [0 .. maxL - 1]
      ]

    -- Compute a single positional encoding element
    computeElement :: Int -> Int -> Int -> Double
    computeElement pos dim dM =
      let
        -- Position as floating point
        p = fromIntegral pos :: Double

        -- Dimension index for frequency calculation
        i = fromIntegral (dim `div` 2) :: Double

        -- Division term: 10000^(2i/d_model)
        divTerm = 10000 ** (2 * i / fromIntegral dM)

        -- Angle: pos / div_term
        angle = p / divTerm
      in
        -- Even dimensions use sine, odd dimensions use cosine
        if even dim
          then sin angle
          else cos angle

-- -----------------------------------------------------------------------------
-- Forward Pass
-- -----------------------------------------------------------------------------

-- | Add positional encodings to input embeddings.
--
-- Takes input embeddings and adds the pre-computed positional encodings for
-- the corresponding positions. Then applies dropout for regularization.
--
-- === Operation
--
-- @
-- output = dropout(embeddings + positional_encoding[:seq_len, :])
-- @
--
-- Where @seq_len@ is extracted from the input shape.
--
-- === Parameters
--
-- [@pe@] The positional encoding layer with pre-computed encodings
--
-- [@embeddings@] Input embeddings of shape @[batch_size, seq_len, d_model]@
--
-- === Returns
--
-- Embeddings with positional information added, shape @[batch_size, seq_len, d_model]@
--
-- === Process
--
-- 1. Extract sequence length from input: @seq_len = size(embeddings, 1)@
--
-- 2. Slice pre-computed encodings: @pos_enc = peEncoding[:seq_len, :]@
--
-- 3. Add to embeddings (broadcasting over batch dimension):
--    @embedded = embeddings + pos_enc@
--
-- 4. Apply dropout: @output = dropout(embedded, peDropout)@
--
-- === Broadcasting
--
-- The positional encodings have shape @[seq_len, d_model]@ while embeddings
-- have shape @[batch_size, seq_len, d_model]@. The encodings are broadcast
-- (repeated) across the batch dimension - all sequences in the batch get the
-- same positional encodings since positions are consistent across the batch.
--
-- === Dropout
--
-- Dropout is applied to the combined embeddings + positional encodings:
--
-- * __Training mode__: Randomly zero elements with probability @peDropout@,
--   scale remaining elements by @1/(1-peDropout)@
--
-- * __Inference mode__: No dropout, output = input
--
-- The dropout helps prevent overfitting by adding noise to the positional
-- information during training.
--
-- === Complexity
--
-- * __Time__: O(batch_size × seq_len × d_model) for addition and dropout
-- * __Space__: O(batch_size × seq_len × d_model) for output tensor
--
-- === Constraints
--
-- * @seq_len@ must be ≤ @max_len@ (the maximum length specified during initialization)
-- * @d_model@ of embeddings must match @d_model@ of positional encoding
--
-- === Example
--
-- @
-- -- Initialize with d_model=512, max_len=5000
-- let pe = initPositionalEncoding 512 5000 0.1
--
-- -- Forward pass with batch of sequences
-- embeddings <- embed tokens  -- [32, 10, 512] (batch=32, seq_len=10)
-- encoded <- positionalEncodingForward pe embeddings
-- -- encoded has shape [32, 10, 512] with positional info added
-- @
--
-- === Visualization
--
-- The positional encodings create a distinctive pattern when visualized:
--
-- @
-- Position (rows) →
--    0  ▓░▓░▓░▓░▓░▓░▓░▓░
--    1  ░▓░▓░▓░▓░▓░▓░▓░▓
--    2  ▓░▓░▓░▓░▓░▓░▓░▓░
--    3  ░▓░▓░▓░▓░▓░▓░▓░▓
--    4  ▓░▓░▓░▓░▓░▓░▓░▓░
--   ...
--        Dimension (cols) →
-- @
--
-- The pattern alternates between sine and cosine, with frequency increasing
-- from left to right (low dimensions = high frequency).
positionalEncodingForward
  :: PositionalEncoding -- ^ Positional encoding layer
  -> Tensor             -- ^ Input embeddings [batch_size, seq_len, d_model]
  -> TrainM Tensor      -- ^ Output with positional encodings added
positionalEncodingForward PositionalEncoding{..} embeddings = do
  -- Get sequence length from input shape
  -- Shape of embeddings: [batch_size, seq_len, d_model]
  let embShape = shape embeddings
      batchSize = head embShape
      seqLen = embShape !! 1
      dModel = embShape !! 2
      maxLen = size 0 peEncoding

  -- Validate sequence length
  if seqLen > maxLen
    then error $ "Sequence length " ++ show seqLen ++
                 " exceeds maximum " ++ show maxLen
    else do
      -- Slice positional encoding to [seqLen, d_model]
      -- peEncoding has shape [maxLen, d_model], we need [seqLen, d_model]
      let peList = toList2D peEncoding
          peSliced = take seqLen peList  -- Take first seqLen rows

          -- Broadcast across batch: replicate for each batch element
          -- Create 3D tensor [batch, seqLen, d_model]
          pe3D = fromList3D $ replicate batchSize peSliced

      -- Add positional encoding to embeddings
      let combined = add embeddings pe3D

      -- Silence warnings
      _ <- pure dModel

      -- Apply dropout (only during training)
      training <- isTraining
      if training
        then liftIO $ dropout peDropout combined
        else pure combined
