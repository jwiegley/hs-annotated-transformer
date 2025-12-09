-- | The Annotated Transformer
--
-- A line-by-line Haskell implementation of "Attention is All You Need"
-- (Vaswani et al., 2017), ported from the Harvard NLP Python version.
--
-- = Quick Start
--
-- @
-- import Transformer
--
-- main :: IO ()
-- main = do
--   -- Create model
--   model <- makeModel 11 11 2 512 2048 8 0.1
--
--   -- Generate synthetic data
--   batches <- dataGen 11 32 20
--
--   -- Train (placeholder)
--   print "Training..."
-- @
--
-- = Architecture Overview
--
-- The Transformer follows an encoder-decoder architecture:
--
-- * 'Encoder' - Stack of N identical layers with self-attention + FFN
-- * 'Decoder' - Stack of N layers with masked self-attention + cross-attention + FFN
-- * 'MultiHeadAttention' - Parallel attention heads
-- * 'PositionalEncoding' - Sinusoidal position embeddings
--
-- = Module Organization
--
-- The library is organized into several logical groups:
--
-- == Core Types and Configuration
--
-- * "Transformer.Types" - Core data types, configurations, and type aliases
--
-- == Tensor Operations
--
-- * "Transformer.Tensor" - Low-level tensor operations and utilities
--
-- == Attention Mechanisms
--
-- * "Transformer.Attention" - Scaled dot-product and multi-head attention
--
-- == Model Layers
--
-- * "Transformer.Layers.Embedding" - Token embeddings
-- * "Transformer.Layers.Positional" - Positional encodings
-- * "Transformer.Layers.LayerNorm" - Layer normalization
-- * "Transformer.Layers.FeedForward" - Position-wise feed-forward networks
-- * "Transformer.Layers.Encoder" - Encoder layer and stack
-- * "Transformer.Layers.Decoder" - Decoder layer and stack
--
-- == Complete Model
--
-- * "Transformer.Model" - Full encoder-decoder model with generator
--
-- == Training Infrastructure
--
-- * "Transformer.Training.Batch" - Batch creation and data generation
-- * "Transformer.Training.Loss" - Label smoothing and loss computation
-- * "Transformer.Training.Optimizer" - Learning rate schedules and optimizers
-- * "Transformer.Training.Loop" - Training loop implementation
--
-- == Inference
--
-- * "Transformer.Inference" - Greedy decoding and beam search
--
-- = Key Concepts
--
-- == Attention Mechanism
--
-- The core innovation of the Transformer is the attention mechanism,
-- which allows the model to focus on different parts of the input
-- when producing each output:
--
-- @
-- Attention(Q, K, V) = softmax(QK^T / √d_k)V
-- @
--
-- Multi-head attention runs multiple attention operations in parallel:
--
-- @
-- MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O
-- where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
-- @
--
-- == Positional Encoding
--
-- Since the Transformer has no recurrence or convolution, positional
-- information is injected using sinusoidal functions:
--
-- @
-- PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
-- PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
-- @
--
-- == Layer Normalization
--
-- Each sub-layer uses residual connections followed by layer normalization:
--
-- @
-- LayerNorm(x + Sublayer(x))
-- @
--
-- = Training
--
-- The model is trained using:
--
-- * Label smoothing for regularization
-- * Adam optimizer with custom learning rate schedule
-- * Dropout for preventing overfitting
--
-- The learning rate schedule follows:
--
-- @
-- lr = d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5))
-- @
--
-- = Example Usage
--
-- == Creating a Model
--
-- @
-- import Transformer
--
-- -- Small model for testing
-- smallModel <- makeModel
--   11      -- source vocab size
--   11      -- target vocab size
--   2       -- number of layers
--   512     -- model dimension
--   2048    -- FFN dimension
--   8       -- number of heads
--   0.1     -- dropout rate
-- @
--
-- == Training Loop
--
-- @
-- import Transformer
--
-- trainModel :: IO ()
-- trainModel = do
--   model <- makeModel 11 11 6 512 2048 8 0.1
--   batches <- dataGen 11 32 20  -- vocab=11, batch=32, nbatches=20
--
--   runTraining model batches TrainConfig
--     { epochs = 10
--     , learningRate = NoamSchedule 512 4000
--     , lossFn = LabelSmoothing 0.1
--     }
-- @
--
-- == Inference
--
-- @
-- import Transformer
--
-- -- Greedy decoding
-- translate :: EncoderDecoder -> Tensor -> IO Tensor
-- translate model src = greedyDecode model src maxLen startSymbol
--   where
--     maxLen = 64
--     startSymbol = 1
-- @
--
-- = Implementation Notes
--
-- This implementation stays true to the original paper while adapting
-- to Haskell's type system and functional programming paradigm:
--
-- * Pure functional core with IO only for initialization and training
-- * Type-safe tensor operations using torch-based backend
-- * Explicit shape tracking where possible
-- * Modular design for easy experimentation
--
-- = Performance Considerations
--
-- * Uses efficient tensor operations from the torch library
-- * Batch processing for parallelization
-- * Attention masking for preventing information leakage
-- * In-place operations where safe for memory efficiency
--
-- = Differences from Original
--
-- While closely following the Python implementation, this version:
--
-- * Uses Haskell's type system for additional safety
-- * Separates pure and effectful computations
-- * Provides more explicit type signatures
-- * Uses functional abstractions (functors, applicatives) where appropriate
--
-- = References
--
-- * Paper: <https://arxiv.org/abs/1706.03762 Attention is All You Need>
-- * Original code: <https://github.com/harvardnlp/annotated-transformer>
-- * Blog post: <https://nlp.seas.harvard.edu/annotated-transformer/>
--
-- = See Also
--
-- * "Transformer.Model" for the main model construction
-- * "Transformer.Attention" for attention mechanism details
-- * "Transformer.Training.Loop" for training procedures
module Transformer
  ( -- * Configuration
    -- | Core types and configuration for the Transformer model
    module Transformer.Types

    -- * Tensor Operations
    -- | Low-level tensor operations and utilities
  , module Transformer.Tensor

    -- * Attention Mechanisms
    -- | Scaled dot-product and multi-head attention implementations
  , module Transformer.Attention

    -- * Model Layers
    -- | Individual components of the Transformer architecture
  , module Transformer.Layers.Embedding
  , module Transformer.Layers.Positional
  , module Transformer.Layers.LayerNorm
  , module Transformer.Layers.FeedForward
  , module Transformer.Layers.Encoder
  , module Transformer.Layers.Decoder

    -- * Full Model
    -- | Complete encoder-decoder model with generator
  , module Transformer.Model

    -- * Training
    -- | Training infrastructure including batches, losses, and optimizers
  , module Transformer.Training.Batch
  , module Transformer.Training.Loss
  , module Transformer.Training.Optimizer
  , module Transformer.Training.Loop

    -- * Inference
    -- | Decoding strategies for text generation
  , module Transformer.Inference
  ) where

import Transformer.Types hiding (dropout)  -- dropout conflicts with Transformer.Tensor
import Transformer.Tensor
import Transformer.Attention
import Transformer.Layers.Embedding
import Transformer.Layers.Positional
import Transformer.Layers.LayerNorm
import Transformer.Layers.FeedForward hiding (Linear, linearWeight, linearBias, initLinear)  -- Conflicts with Attention
import Transformer.Layers.Encoder
import Transformer.Layers.Decoder
import Transformer.Model
import Transformer.Training.Batch hiding (subsequentMask)  -- subsequentMask conflicts with Decoder
import Transformer.Training.Loss
import Transformer.Training.Optimizer
import Transformer.Training.Loop
import Transformer.Inference
