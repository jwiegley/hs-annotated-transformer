{-# LANGUAGE RecordWildCards #-}
{-# LANGUAGE ScopedTypeVariables #-}

{-|
Module      : Transformer.Layers.Encoder
Description : Transformer encoder stack implementation
Copyright   : (c) 2025
License     : MIT
Maintainer  : your-email@example.com
Stability   : experimental

Implementation of the Transformer encoder from "Attention is All You Need"
(Vaswani et al., 2017).

= Architecture Overview

The encoder consists of a stack of N=6 identical layers. Each layer has two
sub-layers:

1. __Multi-head self-attention mechanism__ - Allows the encoder to attend to
   different positions in the input sequence
2. __Position-wise feed-forward network__ - Applies the same FFN independently
   to each position

Each sub-layer uses a __residual connection__ followed by __layer normalization__:

\[
\text{Output} = \text{LayerNorm}(x + \text{Sublayer}(x))
\]

= Residual Connections

Residual connections (also called skip connections) are crucial for training
deep neural networks. They address two fundamental problems:

== Vanishing Gradients

In deep networks, gradients can become exponentially small as they propagate
backward through many layers, making it difficult to train early layers.
Residual connections provide a direct path for gradients to flow backward,
ensuring that every layer receives a strong learning signal.

The gradient of a residual block is:

\[
\frac{\partial \text{Output}}{\partial x} = \frac{\partial}{\partial x}(x + F(x)) = 1 + \frac{\partial F(x)}{\partial x}
\]

The constant term (1) ensures gradients can always flow backward, even if
\(\frac{\partial F(x)}{\partial x}\) becomes small.

== Degradation Problem

Without residual connections, simply adding more layers can actually hurt
performance. The network struggles to learn the identity mapping when needed.
Residual connections make it easy to learn the identity: the network can simply
set \(F(x) \approx 0\), making the output \(x + F(x) \approx x\).

== Training Stability

Residual connections stabilize training by:

* Reducing the effective depth during early training (network starts as shallow)
* Allowing information to bypass problematic layers
* Creating an ensemble of paths through the network

= Pre-norm vs Post-norm

The original Transformer paper uses __post-norm__ (normalize after residual):

\[
\text{Output} = \text{LayerNorm}(x + \text{Sublayer}(x))
\]

This implementation uses __pre-norm__ (normalize before sublayer):

\[
\text{Output} = x + \text{Sublayer}(\text{LayerNorm}(x))
\]

__Pre-norm advantages:__

* Better training stability (especially for deep models)
* Easier gradient flow in early training
* Less sensitive to hyperparameter choices
* Reduces the need for learning rate warm-up

__Post-norm advantages:__

* Often achieves slightly better final performance
* Closer to the original paper

= Layer Structure

@
Input sequence (with positional encoding)
  ↓
┌─────────────────────────────────┐
│  Encoder Layer 1                │
│  ┌──────────────────────────┐   │
│  │ Self-Attention           │   │
│  │ (with residual + norm)   │   │
│  └──────────────────────────┘   │
│  ┌──────────────────────────┐   │
│  │ Feed-Forward             │   │
│  │ (with residual + norm)   │   │
│  └──────────────────────────┘   │
└─────────────────────────────────┘
  ↓
┌─────────────────────────────────┐
│  Encoder Layer 2                │
│  ...                            │
└─────────────────────────────────┘
  ↓
  ... (repeated N times)
  ↓
┌─────────────────────────────────┐
│  Encoder Layer N                │
│  ...                            │
└─────────────────────────────────┘
  ↓
Final Layer Normalization
  ↓
Encoder output
@

= Usage Example

@
import Transformer.Layers.Encoder
import Transformer.Types

-- Create encoder with default config
config <- pure defaultConfig
encoder <- initEncoder config

-- Forward pass (training mode)
let env = mkTrainingEnv 0.1
encoderOutput <- runTrainM env $ do
  encoderForward encoder srcEmbeddings srcMask

-- Forward pass (inference mode)
let inferEnv = mkInferenceEnv
encoderOutput <- runTrainM inferEnv $ do
  encoderForward encoder srcEmbeddings srcMask
@

= References

* Vaswani, A., et al. (2017). "Attention is All You Need." NeurIPS.
  <https://arxiv.org/abs/1706.03762>

* He, K., et al. (2016). "Deep Residual Learning for Image Recognition." CVPR.
  <https://arxiv.org/abs/1512.03385>

* Xiong, R., et al. (2020). "On Layer Normalization in the Transformer Architecture." ICML.
  <https://arxiv.org/abs/2002.04745>
-}

module Transformer.Layers.Encoder
  ( -- * Sublayer Connection
    SublayerConnection(..)
  , initSublayerConnection
  , sublayerConnectionForward

    -- * Encoder Layer
  , EncoderLayer(..)
  , initEncoderLayer
  , encoderLayerForward

    -- * Full Encoder
  , Encoder(..)
  , initEncoder
  , encoderForward
  ) where

import Control.Monad.IO.Class (liftIO)
import GHC.Generics (Generic)
import Control.DeepSeq (NFData)

import Transformer.Types
  ( TransformerConfig(..)
  , TrainM
  , Tensor
  , isTraining
  )
import Transformer.Attention
  ( MultiHeadAttention
  , initMultiHeadAttention
  , multiHeadAttentionForward
  )
import Transformer.Layers.FeedForward
  ( FeedForward
  , initFeedForward
  , feedForwardForward
  )
import Transformer.Layers.LayerNorm
  ( LayerNorm
  , initLayerNorm
  , layerNormForward
  )
import Transformer.Tensor (add)
import qualified Transformer.Tensor as T

-- -----------------------------------------------------------------------------
-- Sublayer Connection
-- -----------------------------------------------------------------------------

-- | Sublayer connection implementing residual connection with layer normalization.
--
-- This is a fundamental building block of the Transformer. Each sublayer
-- (attention or feed-forward) is wrapped with:
--
-- 1. Layer normalization (applied first in pre-norm variant)
-- 2. The sublayer transformation itself
-- 3. Dropout for regularization
-- 4. Residual connection (add input to output)
--
-- === Mathematical Form (Pre-norm)
--
-- \[
-- \text{output} = x + \text{Dropout}(\text{Sublayer}(\text{LayerNorm}(x)))
-- \]
--
-- === Why This Pattern?
--
-- The combination of residual connections and layer normalization provides:
--
-- * __Gradient flow:__ Residual connections allow gradients to flow directly
--   through the network, preventing vanishing gradients in deep architectures
--
-- * __Training stability:__ Layer normalization reduces internal covariate shift
--   and stabilizes the distribution of activations
--
-- * __Regularization:__ Dropout prevents overfitting by randomly dropping
--   connections during training
--
-- === Pre-norm Advantages
--
-- This implementation uses pre-norm (normalize before sublayer) rather than
-- post-norm (normalize after residual) because:
--
-- * Easier gradient flow during early training
-- * More stable training for very deep networks
-- * Less sensitive to learning rate and initialization
--
-- === Example
--
-- @
-- -- Create sublayer connection
-- sublayer <- initSublayerConnection 512 0.1
--
-- -- Apply around attention layer
-- let env = mkTrainingEnv 0.1
-- output <- runTrainM env $ do
--   sublayerConnectionForward sublayer attentionLayer input
-- @
data SublayerConnection = SublayerConnection
  { slcNorm    :: !LayerNorm
    -- ^ Layer normalization applied before sublayer (pre-norm)
  , slcDropout :: !Float
    -- ^ Dropout probability (typically 0.1)
  } deriving (Show, Generic)

instance NFData SublayerConnection where
  -- Custom NFData instance since LayerNorm doesn't derive NFData yet

-- | Initialize a sublayer connection.
--
-- Creates the layer normalization component with parameters for the given
-- model dimension.
--
-- === Parameters
--
-- [@size@] Model dimension (d_model, e.g., 512)
--
-- [@dropoutProb@] Dropout probability (typically 0.1)
--
-- === Returns
--
-- Initialized 'SublayerConnection' with layer norm parameters
--
-- === Example
--
-- @
-- sublayer <- initSublayerConnection 512 0.1
-- @
initSublayerConnection
  :: Int    -- ^ Model dimension (d_model)
  -> Float  -- ^ Dropout probability
  -> IO SublayerConnection
initSublayerConnection size dropoutProb = do
  -- Initialize layer normalization for the model dimension
  norm <- initLayerNorm size
  pure SublayerConnection
    { slcNorm = norm
    , slcDropout = dropoutProb
    }

-- | Apply sublayer connection: normalize, transform, dropout, and add residual.
--
-- Implements the complete sublayer connection pattern used throughout the
-- Transformer encoder and decoder.
--
-- === Algorithm Steps (Pre-norm)
--
-- 1. Normalize input: \(x_{norm} = \text{LayerNorm}(x)\)
-- 2. Apply sublayer: \(y = \text{Sublayer}(x_{norm})\)
-- 3. Apply dropout: \(y_{drop} = \text{Dropout}(y)\) (training only)
-- 4. Add residual: \(\text{output} = x + y_{drop}\)
--
-- === Parameters
--
-- [@slc@] The sublayer connection (contains norm and dropout parameters)
--
-- [@sublayer@] The sublayer function to apply (e.g., attention or feed-forward).
--   Takes normalized input tensor and returns transformed tensor.
--
-- [@x@] Input tensor of shape @[batch_size, seq_len, d_model]@
--
-- === Returns
--
-- Output tensor of shape @[batch_size, seq_len, d_model]@ in 'TrainM' monad
--
-- === Why Function Parameter?
--
-- The sublayer is passed as a function @(Tensor -> TrainM Tensor)@ rather than
-- a specific type. This allows the same 'SublayerConnection' to wrap different
-- sublayer types (attention, feed-forward, etc.) without needing separate
-- implementations.
--
-- === Example
--
-- @
-- sublayer <- initSublayerConnection 512 0.1
-- attention <- initMultiHeadAttention 512 8 0.1
--
-- let env = mkTrainingEnv 0.1
-- output <- runTrainM env $ do
--   sublayerConnectionForward sublayer sublayerFn x
--   where
--     sublayerFn x' = multiHeadAttentionForward attention x' x' x' Nothing
-- @
sublayerConnectionForward
  :: SublayerConnection
  -> (Tensor -> TrainM Tensor)  -- ^ Sublayer function
  -> Tensor                      -- ^ Input tensor [batch, seq_len, d_model]
  -> TrainM Tensor               -- ^ Output tensor [batch, seq_len, d_model]
sublayerConnectionForward SublayerConnection{..} sublayer x = do
  -- Check if we're in training mode
  training <- isTraining

  -- Step 1: Apply layer normalization (pre-norm)
  let normalized = layerNormForward slcNorm x

  -- Step 2: Apply the sublayer transformation
  sublayerOutput <- sublayer normalized

  -- Step 3: Apply dropout (only during training)
  dropped <- if training
    then liftIO $ T.dropout slcDropout sublayerOutput
    else pure sublayerOutput

  -- Step 4: Add residual connection
  -- output = x + dropout(sublayer(norm(x)))
  let output = add x dropped

  pure output

-- -----------------------------------------------------------------------------
-- Encoder Layer
-- -----------------------------------------------------------------------------

-- | Single encoder layer with self-attention and feed-forward sublayers.
--
-- Each encoder layer consists of:
--
-- 1. __Multi-head self-attention__ sublayer - Allows each position to attend
--    to all positions in the input sequence
--
-- 2. __Position-wise feed-forward__ sublayer - Applies the same FFN
--    independently to each position
--
-- Both sublayers use residual connections and layer normalization.
--
-- === Architecture Diagram
--
-- @
-- Input [batch, seq_len, d_model]
--   │
--   ├─→ LayerNorm ─→ MultiHeadAttention ─→ Dropout ─┬─→ Add ─┐
--   │                                                 │        │
--   └─────────────────────────────────────────────────┘        │
--                                                               │
--   ┌───────────────────────────────────────────────────────────┘
--   │
--   ├─→ LayerNorm ─→ FeedForward ─→ Dropout ─┬─→ Add ─→ Output
--   │                                         │
--   └─────────────────────────────────────────┘
-- @
--
-- === Parameters
--
-- [@elSelfAttn@] Multi-head self-attention mechanism
--
-- [@elFFN@] Position-wise feed-forward network
--
-- [@elSublayer1@] Sublayer connection for attention
--
-- [@elSublayer2@] Sublayer connection for feed-forward
--
-- [@elSize@] Model dimension (d_model)
--
-- === Example
--
-- @
-- -- Initialize encoder layer
-- layer <- initEncoderLayer defaultConfig
--
-- -- Forward pass
-- let env = mkTrainingEnv 0.1
-- output <- runTrainM env $ do
--   encoderLayerForward layer input srcMask
-- @
data EncoderLayer = EncoderLayer
  { elSelfAttn  :: !MultiHeadAttention
    -- ^ Multi-head self-attention mechanism
  , elFFN       :: !FeedForward
    -- ^ Position-wise feed-forward network
  , elSublayer1 :: !SublayerConnection
    -- ^ Sublayer connection for self-attention
  , elSublayer2 :: !SublayerConnection
    -- ^ Sublayer connection for feed-forward
  , elSize      :: !Int
    -- ^ Model dimension (d_model)
  } deriving (Show, Generic)

instance NFData EncoderLayer where
  -- Custom NFData instance

-- | Initialize an encoder layer with the given configuration.
--
-- Creates all components of an encoder layer:
--
-- * Multi-head self-attention (h heads, d_model dimension)
-- * Position-wise feed-forward (d_ff inner dimension)
-- * Two sublayer connections (one for attention, one for FFN)
--
-- === Parameters
--
-- [@config@] Transformer configuration containing:
--
--   * @dModel@ - Model dimension (e.g., 512)
--   * @numHeads@ - Number of attention heads (e.g., 8)
--   * @dFF@ - Feed-forward dimension (e.g., 2048)
--   * @dropout@ - Dropout probability (e.g., 0.1)
--
-- === Returns
--
-- Initialized 'EncoderLayer' with random weights
--
-- === Example
--
-- @
-- let config = defaultConfig
-- layer <- initEncoderLayer config
-- @
initEncoderLayer :: TransformerConfig -> IO EncoderLayer
initEncoderLayer TransformerConfig{..} = do
  -- Initialize multi-head self-attention
  selfAttn <- initMultiHeadAttention dModel numHeads dropout

  -- Initialize position-wise feed-forward network
  ffn <- initFeedForward dModel dFF dropout

  -- Initialize sublayer connections
  sublayer1 <- initSublayerConnection dModel dropout
  sublayer2 <- initSublayerConnection dModel dropout

  pure EncoderLayer
    { elSelfAttn  = selfAttn
    , elFFN       = ffn
    , elSublayer1 = sublayer1
    , elSublayer2 = sublayer2
    , elSize      = dModel
    }

-- | Encoder layer forward pass.
--
-- Applies the complete encoder layer transformation:
--
-- 1. Self-attention sublayer with residual connection
-- 2. Feed-forward sublayer with residual connection
--
-- === Algorithm
--
-- @
-- -- First sublayer: self-attention
-- x1 = sublayerConnection1(x, selfAttention(x, x, x, mask))
--
-- -- Second sublayer: feed-forward
-- output = sublayerConnection2(x1, feedForward(x1))
-- @
--
-- === Parameters
--
-- [@layer@] The encoder layer (contains attention, FFN, and sublayer connections)
--
-- [@x@] Input tensor of shape @[batch_size, seq_len, d_model]@
--
-- [@mask@] Source mask of shape @[batch_size, 1, seq_len]@ or
--   @[batch_size, seq_len, seq_len]@. Masks padding tokens (0 = masked, 1 = valid).
--
-- === Returns
--
-- Output tensor of shape @[batch_size, seq_len, d_model]@ in 'TrainM' monad
--
-- === Self-Attention Pattern
--
-- The self-attention uses the same tensor for queries, keys, and values.
-- This allows each position to attend to all positions in the input:
--
-- @
-- selfAttention(x, x, x, mask)
-- @
--
-- === Example
--
-- @
-- layer <- initEncoderLayer defaultConfig
--
-- let env = mkTrainingEnv 0.1
-- output <- runTrainM env $ do
--   encoderLayerForward layer srcEmbeddings srcMask
-- @
encoderLayerForward
  :: EncoderLayer  -- ^ Encoder layer
  -> Tensor        -- ^ Input tensor [batch, seq_len, d_model]
  -> Tensor        -- ^ Source mask [batch, 1, seq_len]
  -> TrainM Tensor -- ^ Output tensor [batch, seq_len, d_model]
encoderLayerForward EncoderLayer{..} x mask = do
  -- First sublayer: multi-head self-attention with residual connection
  -- x1 = x + dropout(selfAttn(norm(x)))
  x1 <- sublayerConnectionForward elSublayer1 selfAttnLayer x

  -- Second sublayer: feed-forward with residual connection
  -- output = x1 + dropout(ffn(norm(x1)))
  output <- sublayerConnectionForward elSublayer2 ffnLayer x1

  pure output

  where
    -- Self-attention sublayer: Q = K = V = x (self-attention)
    selfAttnLayer :: Tensor -> TrainM Tensor
    selfAttnLayer x' = multiHeadAttentionForward elSelfAttn x' x' x' (Just mask)

    -- Feed-forward sublayer
    ffnLayer :: Tensor -> TrainM Tensor
    ffnLayer x' = feedForwardForward elFFN x'

-- -----------------------------------------------------------------------------
-- Full Encoder Stack
-- -----------------------------------------------------------------------------

-- | Complete encoder stack with N identical layers.
--
-- The encoder consists of:
--
-- 1. A stack of N encoder layers (default N=6)
-- 2. Final layer normalization applied to the output
--
-- === Why Final Normalization?
--
-- The final layer normalization ensures that:
--
-- * Output distribution is stable and well-normalized
-- * Decoder receives normalized input (for encoder-decoder attention)
-- * Model output is in a consistent range
--
-- This is especially important in the pre-norm architecture where the final
-- residual path is not normalized otherwise.
--
-- === Architecture
--
-- @
-- Input
--   ↓
-- EncoderLayer1
--   ↓
-- EncoderLayer2
--   ↓
--   ...
--   ↓
-- EncoderLayerN
--   ↓
-- Final LayerNorm
--   ↓
-- Output
-- @
--
-- === Parameters
--
-- [@encLayers@] List of N encoder layers
--
-- [@encNorm@] Final layer normalization
--
-- === Example
--
-- @
-- -- Create encoder with default config (6 layers)
-- encoder <- initEncoder defaultConfig
--
-- -- Forward pass
-- let env = mkTrainingEnv 0.1
-- encoderOutput <- runTrainM env $ do
--   encoderForward encoder srcEmbeddings srcMask
-- @
data Encoder = Encoder
  { encLayers :: ![EncoderLayer]
    -- ^ Stack of N encoder layers (N=6 by default)
  , encNorm   :: !LayerNorm
    -- ^ Final layer normalization
  } deriving (Show, Generic)

instance NFData Encoder where
  -- Custom NFData instance

-- | Initialize the encoder stack with N layers.
--
-- Creates a stack of identical encoder layers according to the configuration.
-- Each layer has its own randomly initialized parameters, but all layers share
-- the same architecture.
--
-- === Parameters
--
-- [@config@] Transformer configuration containing:
--
--   * @numLayers@ - Number of encoder layers (e.g., 6)
--   * @dModel@ - Model dimension (e.g., 512)
--   * @numHeads@ - Number of attention heads (e.g., 8)
--   * @dFF@ - Feed-forward dimension (e.g., 2048)
--   * @dropout@ - Dropout probability (e.g., 0.1)
--
-- === Returns
--
-- Initialized 'Encoder' with N layers and final normalization
--
-- === Implementation Note
--
-- Each layer is independently initialized with random weights. While the layers
-- have identical architecture, they learn different representations through
-- training.
--
-- === Example
--
-- @
-- -- Standard encoder (6 layers, 512 dim, 8 heads)
-- encoder <- initEncoder defaultConfig
--
-- -- Deeper encoder (12 layers)
-- let deepConfig = defaultConfig { numLayers = 12 }
-- deepEncoder <- initEncoder deepConfig
-- @
initEncoder :: TransformerConfig -> IO Encoder
initEncoder config@TransformerConfig{..} = do
  -- Create N identical encoder layers (with different random initializations)
  layers <- mapM (const $ initEncoderLayer config) [1..numLayers]

  -- Create final layer normalization
  finalNorm <- initLayerNorm dModel

  pure Encoder
    { encLayers = layers
    , encNorm   = finalNorm
    }

-- | Encoder forward pass: apply all layers then final normalization.
--
-- Processes the input through the complete encoder stack:
--
-- 1. Pass input through each encoder layer sequentially
-- 2. Apply final layer normalization to the output
--
-- === Algorithm
--
-- @
-- x0 = input
-- x1 = encoderLayer1(x0, mask)
-- x2 = encoderLayer2(x1, mask)
-- ...
-- xN = encoderLayerN(x_{N-1}, mask)
-- output = finalNorm(xN)
-- @
--
-- === Parameters
--
-- [@encoder@] The encoder (contains layers and final normalization)
--
-- [@x@] Input tensor of shape @[batch_size, seq_len, d_model]@.
--   This should be the sum of token embeddings and positional encodings.
--
-- [@srcMask@] Source mask of shape @[batch_size, 1, seq_len]@.
--   Masks padding tokens (0 = masked, 1 = valid).
--
-- === Returns
--
-- Output tensor of shape @[batch_size, seq_len, d_model]@ in 'TrainM' monad
--
-- === Input Requirements
--
-- The input @x@ should already include:
--
-- * Token embeddings (vocabulary indices mapped to vectors)
-- * Positional encodings (position information)
-- * Input dropout (if applicable)
--
-- The encoder does not perform embedding or positional encoding itself.
--
-- === Example
--
-- @
-- -- Initialize encoder
-- encoder <- initEncoder defaultConfig
--
-- -- Prepare input (embeddings + positions)
-- let srcEmbedded = embeddings + positionalEncodings
--
-- -- Encode
-- let env = mkTrainingEnv 0.1
-- encoderOutput <- runTrainM env $ do
--   encoderForward encoder srcEmbedded srcMask
--
-- -- Use encoder output for decoder cross-attention
-- decoderOutput <- runTrainM env $ do
--   decoderForward decoder tgtEmbedded encoderOutput srcMask tgtMask
-- @
encoderForward
  :: Encoder       -- ^ Encoder stack
  -> Tensor        -- ^ Input tensor [batch, seq_len, d_model]
  -> Tensor        -- ^ Source mask [batch, 1, seq_len]
  -> TrainM Tensor -- ^ Output tensor [batch, seq_len, d_model]
encoderForward Encoder{..} x srcMask = do
  -- Apply each encoder layer sequentially
  -- Each layer transforms the input through self-attention and FFN
  encoded <- foldlM applyLayer x encLayers

  -- Apply final layer normalization
  let output = layerNormForward encNorm encoded

  pure output

  where
    -- Helper to apply a single encoder layer
    applyLayer :: Tensor -> EncoderLayer -> TrainM Tensor
    applyLayer input layer = encoderLayerForward layer input srcMask

-- -----------------------------------------------------------------------------
-- Helper Functions
-- -----------------------------------------------------------------------------

-- | Monadic fold left (helper for layer application).
--
-- This is a standard utility function that folds a list using a monadic function.
-- Used here to apply encoder layers sequentially in the TrainM monad.
--
-- === Type Signature
--
-- @
-- foldlM :: Monad m => (a -> b -> m a) -> a -> [b] -> m a
-- @
--
-- === Example
--
-- @
-- result <- foldlM applyLayer initialInput layers
-- @
foldlM :: Monad m => (a -> b -> m a) -> a -> [b] -> m a
foldlM _ acc [] = pure acc
foldlM f acc (x:xs) = do
  acc' <- f acc x
  foldlM f acc' xs
