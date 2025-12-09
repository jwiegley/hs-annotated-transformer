{-# LANGUAGE ScopedTypeVariables #-}

{-|
Module      : Transformer.Layers.FeedForward
Description : Position-wise Feed-Forward Networks
Copyright   : (c) 2025
License     : MIT
Maintainer  : your-email@example.com
Stability   : experimental

Position-wise Feed-Forward Network (FFN) implementation from "Attention is All You Need"
(Vaswani et al., 2017).

= Mathematical Formulation

The feed-forward network applies the same transformation to each position independently:

\[ \text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2 \]

Where:

* \(W_1\) is the first linear transformation: \(d_{model} \rightarrow d_{ff}\)
* \(W_2\) is the second linear transformation: \(d_{ff} \rightarrow d_{model}\)
* \(\max(0, \cdot)\) is the ReLU activation function
* Dropout is applied after the ReLU activation

= Architecture Details

The paper uses:

* \(d_{model} = 512\) for the input/output dimension
* \(d_{ff} = 2048\) for the inner layer (4× expansion)
* Dropout probability of 0.1

This creates a bottleneck architecture where the representation is expanded to a higher
dimension, transformed through ReLU nonlinearity, then projected back to the original
dimension.

= Position-wise Processing

"Position-wise" means the same FFN is applied independently to each position in the
sequence. For a sequence of length \(n\), each of the \(n\) positions passes through
the same FFN with the same parameters, but independently.

This is equivalent to applying two 1×1 convolutions with a ReLU activation in between.

= Usage Example

@
-- Initialize a feed-forward network
ffn <- initFeedForward 512 2048 0.1

-- Apply to a batch of sequences
-- input shape: [batch_size, seq_len, d_model]
let env = mkTrainingEnv 0.1
output <- runTrainM env $ feedForwardForward ffn input
-- output shape: [batch_size, seq_len, d_model]
@
-}

module Transformer.Layers.FeedForward
  ( -- * Linear Layer
    Linear(..)
  , initLinear

    -- * Feed-Forward Network
  , FeedForward(..)
  , initFeedForward
  , feedForwardForward
  ) where

import Transformer.Types (TrainM, isTraining)
import Transformer.Tensor
  ( Tensor
  , randn
  , zeros
  , matmul
  , add
  , relu
  , dropout
  )
import GHC.Generics (Generic)
import Control.DeepSeq (NFData)
import Control.Monad.IO.Class (liftIO)

-- -----------------------------------------------------------------------------
-- Linear Layer
-- -----------------------------------------------------------------------------

-- | Linear transformation layer: y = xW + b
--
-- Implements a fully-connected layer with learnable weight matrix and bias vector.
-- This is the fundamental building block for feed-forward networks.
--
-- === Mathematical Form
--
-- For input \(x \in \mathbb{R}^{d_{in}}\) and parameters:
--
-- * Weight matrix: \(W \in \mathbb{R}^{d_{in} \times d_{out}}\)
-- * Bias vector: \(b \in \mathbb{R}^{d_{out}}\)
--
-- The output is:
-- \[ y = xW + b \]
--
-- === Batched Processing
--
-- For batched inputs with shape @[batch_size, d_in]@, the same weight matrix
-- is applied to each example in the batch independently, producing output
-- with shape @[batch_size, d_out]@.
--
-- === Initialization
--
-- Weights are initialized using Kaiming/He initialization (random normal distribution)
-- to maintain variance through layers. Biases are initialized to zero.
data Linear = Linear
  { linearWeight :: !Tensor
    -- ^ Weight matrix of shape [d_in, d_out]
  , linearBias   :: !Tensor
    -- ^ Bias vector of shape [d_out]
  } deriving stock (Show, Generic)
    deriving anyclass (NFData)

-- | Initialize a linear layer with random weights.
--
-- Uses Kaiming/He initialization for weights (random normal distribution)
-- and zero initialization for biases.
--
-- === Parameters
--
-- [@dIn@] Input dimension
-- [@dOut@] Output dimension
--
-- === Returns
--
-- A 'Linear' layer with randomly initialized weights
--
-- === Example
--
-- @
-- -- Create a linear layer: 512 -> 2048
-- linear <- initLinear 512 2048
-- @
initLinear :: Int -> Int -> IO Linear
initLinear dIn dOut = do
  -- Initialize weights with random normal distribution
  -- Shape: [dIn, dOut]
  weight <- randn [dIn, dOut]

  -- Initialize biases to zero
  -- Shape: [1, 1, dOut] (for broadcasting with 3D inputs [batch, seq, dOut])
  let bias = zeros [1, 1, dOut]

  pure Linear
    { linearWeight = weight
    , linearBias = bias
    }

-- -----------------------------------------------------------------------------
-- Feed-Forward Network
-- -----------------------------------------------------------------------------

-- | Position-wise Feed-Forward Network
--
-- Implements the FFN from "Attention is All You Need":
-- \[ \text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2 \]
--
-- === Architecture
--
-- The network consists of:
--
-- 1. First linear transformation: \(d_{model} \rightarrow d_{ff}\)
-- 2. ReLU activation: \(\max(0, \cdot)\)
-- 3. Dropout (during training)
-- 4. Second linear transformation: \(d_{ff} \rightarrow d_{model}\)
--
-- === Dimensions
--
-- The paper uses:
--
-- * @d_model = 512@: Input and output dimension
-- * @d_ff = 2048@: Inner layer dimension (4× expansion)
--
-- === Position-wise Property
--
-- The same FFN is applied independently to each position in the sequence.
-- No information is shared across positions in the FFN layer.
data FeedForward = FeedForward
  { ffLinear1 :: !Linear
    -- ^ First linear transformation: d_model -> d_ff
  , ffLinear2 :: !Linear
    -- ^ Second linear transformation: d_ff -> d_model
  , ffDropout :: !Float
    -- ^ Dropout probability (typically 0.1)
  } deriving stock (Show, Generic)
    deriving anyclass (NFData)

-- | Initialize a feed-forward network.
--
-- Creates a two-layer network with random weight initialization.
-- The standard configuration uses @d_model = 512@ and @d_ff = 2048@.
--
-- === Parameters
--
-- [@dModel@] Model dimension (input and output dimension)
-- [@dFF@] Feed-forward dimension (inner layer, typically 4× d_model)
-- [@dropoutProb@] Dropout probability (typically 0.1)
--
-- === Returns
--
-- A 'FeedForward' network with randomly initialized weights
--
-- === Example
--
-- @
-- -- Standard configuration from the paper
-- ffn <- initFeedForward 512 2048 0.1
--
-- -- Smaller model
-- smallFFN <- initFeedForward 256 1024 0.1
-- @
initFeedForward
  :: Int    -- ^ d_model (e.g., 512)
  -> Int    -- ^ d_ff (e.g., 2048)
  -> Float  -- ^ Dropout probability
  -> IO FeedForward
initFeedForward dModel dFF dropoutProb = do
  -- First linear: d_model -> d_ff
  linear1 <- initLinear dModel dFF

  -- Second linear: d_ff -> d_model
  linear2 <- initLinear dFF dModel

  pure FeedForward
    { ffLinear1 = linear1
    , ffLinear2 = linear2
    , ffDropout = dropoutProb
    }

-- | Apply the feed-forward network to input tensor.
--
-- Implements the complete FFN forward pass:
--
-- 1. First linear transformation
-- 2. ReLU activation
-- 3. Dropout (only during training)
-- 4. Second linear transformation
--
-- === Mathematical Form
--
-- \[ \text{output} = \text{dropout}(\max(0, xW_1 + b_1))W_2 + b_2 \]
--
-- === Input/Output Shapes
--
-- * __Input__: @[batch_size, seq_len, d_model]@
-- * __Output__: @[batch_size, seq_len, d_model]@
--
-- The sequence length and batch size are preserved.
--
-- === Parameters
--
-- [@ff@] The feed-forward network
-- [@x@] Input tensor of shape @[batch_size, seq_len, d_model]@
--
-- === Returns
--
-- Output tensor of shape @[batch_size, seq_len, d_model]@
--
-- === Example
--
-- @
-- -- Create network
-- ffn <- initFeedForward 512 2048 0.1
--
-- -- Apply to input
-- let env = mkTrainingEnv 0.1
-- output <- runTrainM env $ do
--   feedForwardForward ffn input
-- @
feedForwardForward :: FeedForward -> Tensor -> TrainM Tensor
feedForwardForward ff x = do
  -- Get training mode
  training <- isTraining

  -- First linear transformation: x * W1 + b1
  -- Shape: [batch, seq, d_model] -> [batch, seq, d_ff]
  let hidden = add (matmul x (linearWeight $ ffLinear1 ff))
                   (linearBias $ ffLinear1 ff)

  -- ReLU activation: max(0, hidden)
  let activated = relu hidden

  -- Dropout (only during training)
  dropped <- if training
    then liftIO $ dropout (ffDropout ff) activated
    else pure activated

  -- Second linear transformation: dropped * W2 + b2
  -- Shape: [batch, seq, d_ff] -> [batch, seq, d_model]
  let output = add (matmul dropped (linearWeight $ ffLinear2 ff))
                   (linearBias $ ffLinear2 ff)

  pure output

