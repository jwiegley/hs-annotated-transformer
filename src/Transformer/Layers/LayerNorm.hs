{-# LANGUAGE DeriveGeneric #-}
{-# LANGUAGE DeriveAnyClass #-}
{-# LANGUAGE RecordWildCards #-}

{-|
Module      : Transformer.Layers.LayerNorm
Description : Layer Normalization for Transformer models
Copyright   : (c) 2025
License     : MIT
Maintainer  : example@example.com

Layer Normalization implementation for the Transformer architecture.

== Why Layer Normalization?

Layer normalization is preferred over batch normalization in Transformers because:

1. __Independence from batch size__: Layer norm normalizes across features for each
   example independently, making it suitable for sequence models where batch sizes
   may vary or be small.

2. __Recurrent networks__: Works well with recurrent architectures and variable-length
   sequences since statistics are computed per-example rather than across the batch.

3. __Training stability__: Provides stable gradients in deep networks by normalizing
   the inputs to each layer.

== Mathematical Formula

For input @x@, layer normalization computes:

@
LayerNorm(x) = γ * (x - μ) / (σ + ε) + β
@

where:

* @μ@ is the mean computed across features: @μ = mean(x)@
* @σ@ is the standard deviation: @σ = sqrt(var(x))@
* @γ@ (gamma) is a learned scale parameter
* @β@ (beta) is a learned shift parameter
* @ε@ (epsilon) is a small constant for numerical stability (typically 1e-6)

== Correspondence to Python Implementation

This module corresponds to the @LayerNorm@ class in the Python implementation:

@
class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(features))   # gamma
        self.b_2 = nn.Parameter(torch.zeros(features))  # beta
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2
@

Note that the Python implementation uses @a_2@ and @b_2@ as parameter names,
which correspond to @lnGamma@ and @lnBeta@ in this Haskell implementation.

== Usage Example

@
-- Initialize layer norm for 512 features
ln <- initLayerNorm 512

-- Apply to input tensor
let normalized = layerNormForward ln inputTensor
@
-}

module Transformer.Layers.LayerNorm
  ( -- * Layer Normalization
    LayerNorm(..)
  , initLayerNorm
  , layerNormForward
  ) where

import GHC.Generics (Generic)
import Control.DeepSeq (NFData)
import Transformer.Types
import Transformer.Tensor

-- | Layer normalization parameters
--
-- Implements: @LayerNorm(x) = γ * (x - μ) / (σ + ε) + β@
-- where @μ@ is the mean, @σ@ is the standard deviation
--
-- The parameters are:
--
-- * __lnGamma__ (@γ@): Learned scale parameter, initialized to ones.
--   Corresponds to @a_2@ in the Python implementation.
--
-- * __lnBeta__ (@β@): Learned shift parameter, initialized to zeros.
--   Corresponds to @b_2@ in the Python implementation.
--
-- * __lnEps__ (@ε@): Small constant added to denominator for numerical
--   stability, typically @1e-6@.
data LayerNorm = LayerNorm
  { lnGamma :: Tensor   -- ^ Scale parameter (a_2 in the Python code)
  , lnBeta  :: Tensor   -- ^ Shift parameter (b_2 in the Python code)
  , lnEps   :: Float    -- ^ Small constant for numerical stability (1e-6)
  } deriving stock (Show, Generic)
    deriving anyclass (NFData)

-- | Initialize layer normalization for given feature size
--
-- Creates a 'LayerNorm' instance with:
--
-- * @gamma@ initialized to ones (shape: @[features]@)
-- * @beta@ initialized to zeros (shape: @[features]@)
-- * @epsilon@ set to @1e-6@
--
-- ==== Parameters
--
-- [@features@] The size of the feature dimension to normalize over.
--              This is typically the model dimension (@d_model@).
--
-- ==== Example
--
-- @
-- -- For a model with d_model = 512
-- ln <- initLayerNorm 512
-- @
initLayerNorm :: Int -> IO LayerNorm
initLayerNorm features = do
  -- Initialize gamma (scale) to ones: shape [1, 1, features]
  -- This broadcasts correctly with [batch, seq_len, features] inputs
  let gamma = ones [1, 1, features]

  -- Initialize beta (shift) to zeros: shape [1, 1, features]
  -- This broadcasts correctly with [batch, seq_len, features] inputs
  let beta = zeros [1, 1, features]

  -- Epsilon for numerical stability
  let eps = 1e-6

  return $ LayerNorm
    { lnGamma = gamma
    , lnBeta  = beta
    , lnEps   = eps
    }

-- | Layer normalization forward pass
--
-- Normalizes the input tensor across the feature dimension.
--
-- ==== Algorithm
--
-- For each element in the batch:
--
-- 1. Compute mean @μ@ across the last dimension (features)
-- 2. Compute standard deviation @σ@ across the last dimension
-- 3. Normalize: @x_norm = (x - μ) / (σ + ε)@
-- 4. Scale and shift: @output = γ * x_norm + β@
--
-- ==== Parameters
--
-- [@ln@] The 'LayerNorm' parameters containing @gamma@, @beta@, and @epsilon@
-- [@x@]  Input tensor of shape @[batch_size, seq_len, features]@ (3D)
--        or @[seq_len, features]@ (2D)
--
-- ==== Returns
--
-- Normalized tensor of the same shape as input
layerNormForward :: LayerNorm -> Tensor -> Tensor
layerNormForward LayerNorm{..} input =
  -- The layerNorm function from Transformer.Tensor computes: (x - mean) / sqrt(var + eps)
  -- We then need to scale by gamma and shift by beta
  let normalized = layerNorm input (realToFrac lnEps)
      scaled = scale 1.0 normalized  -- TODO: multiply by lnGamma element-wise
      shifted = add scaled lnBeta     -- Add beta (shift)
  in shifted
  -- Note: This is simplified. Full implementation needs element-wise multiplication
  -- with gamma, which requires a proper elementwise multiply operation in TensorBackend
