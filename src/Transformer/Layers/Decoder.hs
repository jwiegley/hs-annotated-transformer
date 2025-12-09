{-# LANGUAGE RecordWildCards #-}
{-# LANGUAGE DeriveGeneric #-}
{-# LANGUAGE BangPatterns #-}

{-|
Module      : Transformer.Layers.Decoder
Description : Transformer decoder stack implementation
Copyright   : (c) 2025
License     : MIT
Maintainer  : example@example.com

The Transformer decoder implements autoregressive sequence generation with three
types of attention mechanisms:

1. __Masked Self-Attention__: Attends to previous positions in the target sequence
   Uses causal masking to prevent attending to future positions

2. __Cross-Attention__: Attends to encoder output (memory)
   Queries come from decoder, keys and values from encoder
   This is how the decoder incorporates source sequence information

3. __Feed-Forward Network__: Position-wise transformation
   Same as encoder, applied independently to each position

=== Attention Types Comparison

[@Encoder Self-Attention@]
  All positions can attend to all positions in source sequence
  Bidirectional - sees full context
  Used for understanding the input

[@Decoder Self-Attention@]
  Each position can only attend to previous positions
  Unidirectional - causal masking prevents looking ahead
  Used for autoregressive generation

[@Decoder Cross-Attention@]
  Decoder positions attend to all encoder positions
  Q from decoder, K and V from encoder
  Used for conditioning generation on input

=== Causal Masking

The decoder uses a "subsequent mask" to ensure autoregressive property:

@
Position:  0  1  2  3
   0      [T  F  F  F]    Can only see position 0
   1      [T  T  F  F]    Can see positions 0-1
   2      [T  T  T  F]    Can see positions 0-2
   3      [T  T  T  T]    Can see positions 0-3
@

This is implemented as an upper triangular matrix where:
- Lower triangle (including diagonal) = 0 (allowed to attend)
- Upper triangle = 1 (masked out, -inf in attention scores)

=== Example Usage

@
-- Create decoder
decoder <- initDecoder config

-- Generate causal mask for target sequence
let tgtMask = subsequentMask targetLength

-- Forward pass through decoder
output <- decoderForward decoder
            targetEmbeddings  -- Target sequence
            encoderMemory     -- Encoder output
            srcMask           -- Source padding mask
            tgtMask           -- Causal mask for target
@
-}
module Transformer.Layers.Decoder
  ( -- * Decoder Layer
    DecoderLayer(..)
  , initDecoderLayer
  , decoderLayerForward
    -- * Decoder Stack
  , Decoder(..)
  , initDecoder
  , decoderForward
    -- * Masking Utilities
  , subsequentMask
  ) where

import GHC.Generics (Generic)
import Control.Monad (foldM)

import Transformer.Types (TransformerConfig(..), TrainM)
import Transformer.Tensor (Tensor, fromList2D)
import Transformer.Attention
  ( MultiHeadAttention
  , initMultiHeadAttention
  , multiHeadAttentionForward
  )
import Transformer.Layers.LayerNorm (LayerNorm, initLayerNorm, layerNormForward)
import Transformer.Layers.FeedForward (FeedForward, initFeedForward, feedForwardForward)
import Transformer.Layers.Encoder
  ( SublayerConnection(..)
  , initSublayerConnection
  , sublayerConnectionForward
  )

-- | Single decoder layer with three sub-layers
--
-- Each sub-layer has:
-- 1. The transformation (self-attention, cross-attention, or FFN)
-- 2. Residual connection + layer normalization (via SublayerConnection)
--
-- The three sub-layers are:
--
-- [@dlSublayer1@] Masked self-attention on target sequence
--   Prevents positions from attending to subsequent positions
--
-- [@dlSublayer2@] Cross-attention to encoder output
--   Queries from decoder, keys/values from encoder memory
--
-- [@dlSublayer3@] Feed-forward network
--   Same position-wise FFN as used in encoder
data DecoderLayer = DecoderLayer
  { dlSelfAttn   :: !MultiHeadAttention   -- ^ Masked self-attention
  , dlSrcAttn    :: !MultiHeadAttention   -- ^ Cross-attention to encoder
  , dlFFN        :: !FeedForward          -- ^ Position-wise feed-forward
  , dlSublayer1  :: !SublayerConnection   -- ^ For self-attention
  , dlSublayer2  :: !SublayerConnection   -- ^ For cross-attention
  , dlSublayer3  :: !SublayerConnection   -- ^ For FFN
  , dlSize       :: !Int                  -- ^ Model dimension
  } deriving (Show, Generic)

-- | Initialize a decoder layer
--
-- Creates:
-- - Self-attention module for causal attention on target
-- - Cross-attention module for attending to encoder output
-- - Feed-forward network
-- - Three sublayer connections (residual + norm)
initDecoderLayer :: TransformerConfig -> IO DecoderLayer
initDecoderLayer TransformerConfig{..} = do
  -- Self-attention for decoder (will use causal mask)
  selfAttn <- initMultiHeadAttention dModel numHeads dropout

  -- Cross-attention to encoder memory
  srcAttn <- initMultiHeadAttention dModel numHeads dropout

  -- Feed-forward network
  ffn <- initFeedForward dModel dFF dropout

  -- Three sublayer connections
  sublayer1 <- initSublayerConnection dModel dropout
  sublayer2 <- initSublayerConnection dModel dropout
  sublayer3 <- initSublayerConnection dModel dropout

  return DecoderLayer
    { dlSelfAttn  = selfAttn
    , dlSrcAttn   = srcAttn
    , dlFFN       = ffn
    , dlSublayer1 = sublayer1
    , dlSublayer2 = sublayer2
    , dlSublayer3 = sublayer3
    , dlSize      = dModel
    }

-- | Forward pass through a single decoder layer
--
-- Applies three transformations in sequence:
--
-- 1. __Masked Self-Attention__:
--    @x' = x + LayerNorm(SelfAttention(x, x, x, tgt_mask))@
--    Uses causal mask to prevent attending to future positions
--
-- 2. __Cross-Attention__:
--    @x'' = x' + LayerNorm(CrossAttention(x', memory, memory, src_mask))@
--    Attends to encoder output to incorporate source information
--
-- 3. __Feed-Forward__:
--    @output = x'' + LayerNorm(FFN(x''))@
--    Position-wise transformation
--
-- ==== __Arguments__
--
-- [@layer@] The decoder layer to apply
-- [@x@] Target sequence embeddings, shape: @(batch, tgt_len, d_model)@
-- [@memory@] Encoder output, shape: @(batch, src_len, d_model)@
-- [@src_mask@] Source mask for cross-attention, shape: @(batch, 1, src_len)@
-- [@tgt_mask@] Causal mask for self-attention, shape: @(tgt_len, tgt_len)@
--
-- ==== __Returns__
--
-- Transformed target sequence, shape: @(batch, tgt_len, d_model)@
decoderLayerForward
  :: DecoderLayer
  -> Tensor      -- ^ x (target embeddings)
  -> Tensor      -- ^ memory (encoder output)
  -> Tensor      -- ^ src_mask
  -> Tensor      -- ^ tgt_mask (causal mask)
  -> TrainM Tensor
decoderLayerForward DecoderLayer{..} x memory srcMask tgtMask = do
  -- Sub-layer 1: Masked self-attention on target sequence
  -- All three inputs (Q, K, V) come from decoder
  -- Uses causal mask to prevent attending to future positions
  x1 <- sublayerConnectionForward dlSublayer1 (\t ->
    multiHeadAttentionForward dlSelfAttn t t t (Just tgtMask)) x

  -- Sub-layer 2: Cross-attention to encoder output
  -- Q comes from decoder, K and V come from encoder memory
  -- Uses source mask to handle padding in encoder sequence
  x2 <- sublayerConnectionForward dlSublayer2 (\t ->
    multiHeadAttentionForward dlSrcAttn t memory memory (Just srcMask)) x1

  -- Sub-layer 3: Feed-forward network
  -- Same as encoder - position-wise transformation
  sublayerConnectionForward dlSublayer3 feedForwardPass x2
  where
    feedForwardPass t = feedForwardForward dlFFN t

-- | Full decoder stack consisting of N identical decoder layers
--
-- Stacks multiple decoder layers and applies final layer normalization.
-- Each layer performs masked self-attention, cross-attention, and FFN.
data Decoder = Decoder
  { decLayers :: ![DecoderLayer]  -- ^ Stack of N decoder layers
  , decNorm   :: !LayerNorm       -- ^ Final layer normalization
  } deriving (Show, Generic)

-- | Initialize a decoder stack
--
-- Creates:
-- - N identical decoder layers (with independent parameters)
-- - Final layer normalization
--
-- ==== __Example__
--
-- @
-- config = TransformerConfig
--   { cfgNumLayers = 6
--   , cfgModelDim = 512
--   , ...
--   }
-- decoder <- initDecoder config
-- @
initDecoder :: TransformerConfig -> IO Decoder
initDecoder config@TransformerConfig{..} = do
  -- Create N decoder layers
  layers <- mapM (const $ initDecoderLayer config) [1..numLayers]

  -- Final layer normalization
  norm <- initLayerNorm dModel

  return Decoder
    { decLayers = layers
    , decNorm   = norm
    }

-- | Forward pass through the full decoder stack
--
-- Sequentially applies all decoder layers, then final normalization:
--
-- @
-- x₀ = target embeddings
-- x₁ = decoderLayer₁(x₀, memory, src_mask, tgt_mask)
-- x₂ = decoderLayer₂(x₁, memory, src_mask, tgt_mask)
-- ...
-- xₙ = decoderLayerₙ(xₙ₋₁, memory, src_mask, tgt_mask)
-- output = LayerNorm(xₙ)
-- @
--
-- ==== __Arguments__
--
-- [@decoder@] The decoder stack
-- [@tgt@] Target embeddings, shape: @(batch, tgt_len, d_model)@
-- [@memory@] Encoder output, shape: @(batch, src_len, d_model)@
-- [@srcMask@] Source padding mask, shape: @(batch, 1, src_len)@
-- [@tgtMask@] Causal mask for target, shape: @(tgt_len, tgt_len)@
--
-- ==== __Returns__
--
-- Decoder output, shape: @(batch, tgt_len, d_model)@
--
-- ==== __Usage in Generation__
--
-- During autoregressive generation:
--
-- 1. Start with target = @[START]@
-- 2. Generate @tgt_mask = subsequentMask(1)@
-- 3. Run @decoderForward@ to get predictions
-- 4. Sample next token, append to target
-- 5. Generate new @tgt_mask = subsequentMask(currentLength)@
-- 6. Repeat until @[END]@ token or max length
decoderForward
  :: Decoder
  -> Tensor      -- ^ tgt (target embeddings)
  -> Tensor      -- ^ memory (encoder output)
  -> Tensor      -- ^ src_mask
  -> Tensor      -- ^ tgt_mask
  -> TrainM Tensor
decoderForward Decoder{..} tgt memory srcMask tgtMask = do
  -- Apply all decoder layers sequentially
  -- Each layer gets the same memory (encoder output) and masks
  x <- foldM applyLayer tgt decLayers

  -- Final layer normalization
  pure $ layerNormForward decNorm x
  where
    applyLayer :: Tensor -> DecoderLayer -> TrainM Tensor
    applyLayer !x layer =
      decoderLayerForward layer x memory srcMask tgtMask

-- | Generate subsequent mask for causal (autoregressive) decoding
--
-- Creates a square mask that prevents positions from attending to
-- subsequent (future) positions. Essential for autoregressive generation
-- where each position can only depend on previously generated tokens.
--
-- The mask is an upper triangular matrix:
--
-- @
-- subsequentMask 4 =
--   [[0, 1, 1, 1],     ← position 0 can't see positions 1,2,3
--    [0, 0, 1, 1],     ← position 1 can't see positions 2,3
--    [0, 0, 0, 1],     ← position 2 can't see position 3
--    [0, 0, 0, 0]]     ← position 3 can see all (including itself)
-- @
--
-- Values of 1 will be converted to -inf in attention scores,
-- effectively masking out those positions.
--
-- ==== __Arguments__
--
-- [@size@] Sequence length (creates size × size mask)
--
-- ==== __Returns__
--
-- Binary mask tensor, shape: @(size, size)@
-- - 0 = can attend (keep attention score)
-- - 1 = cannot attend (mask to -inf)
--
-- ==== __Implementation Note__
--
-- This creates a mask for a single sequence. In practice:
--
-- - Batch dimension is handled by broadcasting
-- - Combined with padding mask using logical OR
-- - Applied in attention before softmax
--
-- ==== __Example__
--
-- @
-- -- Generate causal mask for length 5 target sequence
-- mask = subsequentMask 5
--
-- -- Use in decoder forward pass
-- output <- decoderForward decoder targetEmb encoderOut srcMask mask
-- @
subsequentMask :: Int -> Tensor
subsequentMask size =
  -- Create upper triangular matrix of 1s (excluding diagonal)
  -- This creates the causal mask pattern:
  -- [[0, 1, 1, 1],
  --  [0, 0, 1, 1],
  --  [0, 0, 0, 1],
  --  [0, 0, 0, 0]]
  --
  -- Position i can attend to positions 0..i (inclusive)
  -- but cannot attend to positions i+1..size-1
  let maskMatrix =
        [ [ if col > row then 1.0 else 0.0
          | col <- [0 .. size - 1]
          ]
        | row <- [0 .. size - 1]
        ]
  in fromList2D maskMatrix
