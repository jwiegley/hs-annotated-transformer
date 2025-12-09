{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE BangPatterns #-}

{-|
Module      : Transformer.Training.Batch
Description : Batch creation and masking utilities for Transformer training
Copyright   : (c) 2025
License     : MIT
Maintainer  : your-email@example.com
Stability   : experimental

This module provides utilities for creating training batches with appropriate
masks for the Transformer model. It handles both source and target masking,
including padding masks and causal (look-ahead) masks.

= Masking Strategy

The Transformer requires two types of masks during training:

== Source Mask (Padding Mask)

The source mask prevents the model from attending to padding tokens in the
encoder. It has shape @[batch_size, 1, src_len]@:

@
-- Example: src_len = 5, pad_idx = 0
-- Input:  [5, 2, 3, 0, 0]
-- Mask:   [1, 1, 1, 0, 0]  (1 = valid, 0 = padding)
@

Broadcasting rules ensure this mask applies correctly to multi-head attention:

* Batch dimension: matches batch size
* Head dimension: broadcasts across all heads (size 1)
* Sequence dimension: matches source sequence length

== Target Mask (Padding + Causal)

The target mask serves two purposes in the decoder:

1. __Padding Mask__: Prevents attending to padding tokens
2. __Causal Mask__: Prevents attending to future positions (autoregressive property)

The mask has shape @[batch_size, tgt_len, tgt_len]@:

@
-- Example: tgt_len = 4, pad_idx = 0
-- Input:  [5, 2, 0, 0]
--
-- Padding mask (broadcasts):
-- [[1, 1, 0, 0],
--  [1, 1, 0, 0],
--  [1, 1, 0, 0],
--  [1, 1, 0, 0]]
--
-- Causal mask (lower triangular):
-- [[1, 0, 0, 0],
--  [1, 1, 0, 0],
--  [1, 1, 1, 0],
--  [1, 1, 1, 1]]
--
-- Combined (AND operation):
-- [[1, 0, 0, 0],
--  [1, 1, 0, 0],
--  [1, 1, 0, 0],
--  [1, 1, 0, 0]]
@

= Copy Task for Testing

The copy task is a simple synthetic task used to verify the Transformer
implementation. The model learns to copy input sequences to the output:

@
Input:  [3, 5, 2, 7, 4]
Target: [3, 5, 2, 7, 4]
@

This task is useful for:

* Verifying that the model can learn (should reach near-perfect accuracy)
* Testing attention mechanisms (model must learn identity mapping)
* Debugging training loop and data pipeline
* Benchmarking training speed

= Usage Examples

== Creating a Training Batch

@
import Transformer.Training.Batch
import qualified Transformer.Tensor as T

main :: IO ()
main = do
  -- Create sample data (batch_size=2, seq_len=5)
  -- Assuming padding index is 0
  let srcTokens = T.fromList [[3, 5, 2, 7, 4],
                               [8, 1, 6, 0, 0]]  -- Second sequence padded
  let tgtTokens = T.fromList [[3, 5, 2, 7, 4],
                               [8, 1, 6, 0, 0]]

  -- Create batch with appropriate masks
  let batch = createBatch srcTokens tgtTokens 0

  -- Extract components
  print $ batchNTokens batch  -- Prints: 8 (non-padding tokens)
@

== Generating Synthetic Data

@
-- Generate copy task data
batches <- dataGen
  11  -- vocab_size (excluding padding/special tokens)
  30  -- batch_size
  20  -- number of batches

-- Use in training loop
forM_ batches $ \\batch -> do
  loss <- trainStep model batch
  print loss
@

== Understanding Masks

@
-- Create individual masks for inspection
let srcMask = createSrcMask srcTokens 0
let tgtMask = createTgtMask tgtTokens 0

-- Source mask: [batch, 1, src_len]
-- Shows which source positions are valid (not padding)

-- Target mask: [batch, tgt_len, tgt_len]
-- Shows which target positions each position can attend to
-- (combines causal and padding constraints)
@

-}

module Transformer.Training.Batch
  ( -- * Batch Creation
    createBatch
  , createSrcMask
  , createTgtMask
  , makeStdMask
  , countTokens

    -- * Synthetic Data Generation
  , dataGen
  , dataGenFixed

    -- * Masking Utilities
  , subsequentMask
  , expandMask
  ) where

import Transformer.Types (Batch(..), Tensor, mkBatch)
import qualified Transformer.Tensor as T
import System.Random (randomRIO)
import Control.Monad (replicateM)

-- -----------------------------------------------------------------------------
-- Core Batch Creation
-- -----------------------------------------------------------------------------

-- | Create a training batch from source and target sequences.
--
-- This is the main entry point for creating batches. It constructs both
-- source and target masks appropriately and counts non-padding tokens.
--
-- === Parameters
--
-- [@src@] Source token sequences of shape @[batch_size, src_len]@.
--   Each element is a token index in the vocabulary.
--
-- [@tgt@] Target token sequences of shape @[batch_size, tgt_len]@.
--   For teacher forcing during training.
--
-- [@padIdx@] Index of the padding token in the vocabulary (typically 0).
--   Used to identify which positions should be masked.
--
-- === Returns
--
-- A 'Batch' record containing:
--
-- * Source sequences and source mask
-- * Target sequences and target mask (combined padding + causal)
-- * Count of non-padding tokens (for loss normalization)
--
-- === Mask Shapes
--
-- * Source mask: @[batch_size, 1, src_len]@ - padding only
-- * Target mask: @[batch_size, tgt_len, tgt_len]@ - padding + causal
--
-- === Example
--
-- @
-- -- Create a batch with padding index 0
-- let src = fromList [[1, 2, 3, 4, 5],
--                      [6, 7, 8, 0, 0]]  -- Padded
-- let tgt = fromList [[1, 2, 3, 4, 5],
--                      [6, 7, 8, 0, 0]]
--
-- let batch = createBatch src tgt 0
-- batchNTokens batch  -- Returns 8 (5 + 3 non-padding tokens)
-- @
--
-- === Implementation Notes
--
-- The current implementation uses placeholder tensor operations. When migrating
-- to Hasktorch, the masks will be proper boolean/byte tensors that can be
-- efficiently applied during attention computation.
createBatch
  :: Tensor  -- ^ Source tokens [batch_size, src_len]
  -> Tensor  -- ^ Target tokens [batch_size, tgt_len]
  -> Int     -- ^ Padding index
  -> Batch
createBatch src tgtFull padIdx =
  let -- Split target into decoder input (all but last) and labels (all but first)
      -- Python: self.tgt = tgt[:, :-1]  and  self.tgt_y = tgt[:, 1:]
      tgt2D = T.toList2D tgtFull

      -- Decoder input: all but last token of each sequence
      tgtInput2D = map init tgt2D  -- init drops the last element
      tgt = T.fromList2D tgtInput2D

      -- Labels: all but first token of each sequence (shifted by 1)
      tgtY2D = map tail tgt2D  -- tail drops the first element
      tgtY = T.fromList2D tgtY2D

      -- Create masks based on the decoder input (tgt, not tgtFull)
      srcMask = createSrcMask src padIdx
      tgtMask = createTgtMask tgt padIdx

      -- Count tokens in tgtY (the labels)
      nTokens = countTokensTensor tgtY padIdx

  in mkBatch src (Just tgt) (Just tgtY) srcMask (Just tgtMask) nTokens

-- | Create source mask to hide padding tokens.
--
-- The source mask indicates which positions in the source sequence are valid
-- (not padding). This mask is used in the encoder self-attention and the
-- encoder-decoder cross-attention.
--
-- === Masking Logic
--
-- For each token in the source sequence:
--
-- * If token == @padIdx@: mask value = 0 (masked out)
-- * Otherwise: mask value = 1 (valid position)
--
-- === Shape Transformation
--
-- Input shape:  @[batch_size, src_len]@
-- Output shape: @[batch_size, 1, src_len]@
--
-- The middle dimension (size 1) broadcasts across all attention heads during
-- multi-head attention computation.
--
-- === Parameters
--
-- [@src@] Source token sequences @[batch_size, src_len]@
-- [@padIdx@] Padding token index to mask out
--
-- === Returns
--
-- Binary mask tensor @[batch_size, 1, src_len]@ where:
--
-- * 1 indicates a valid position
-- * 0 indicates a padding position
--
-- === Example
--
-- @
-- -- Source: [[1, 2, 3, 0, 0],
-- --          [4, 5, 0, 0, 0]]
-- -- Padding index: 0
-- let mask = createSrcMask src 0
-- -- Result: [[[1, 1, 1, 0, 0]],
-- --          [[1, 1, 0, 0, 0]]]
-- -- Shape: [2, 1, 5]
-- @
--
-- === Future Implementation
--
-- With Hasktorch:
--
-- @
-- createSrcMask src padIdx =
--   let mask = src \`neq\` padIdx  -- Boolean mask [batch, src_len]
--       expanded = unsqueeze 1 mask   -- Add head dim [batch, 1, src_len]
--   in expanded
-- @
createSrcMask :: Tensor -> Int -> Tensor
createSrcMask src padIdx =
  -- Convert tensor to list for processing
  let src2D = T.toList2D src

      -- Create mask: 1 for valid tokens, 0 for padding
      createRowMask :: [Double] -> [Double]
      createRowMask row = map (\val -> if round val == padIdx then 0.0 else 1.0) row

      -- Apply mask to each row in batch
      mask2D = map createRowMask src2D

      -- Expand to [batch, 1, src_len] by wrapping each row in a list
      mask3D = map (\row -> [row]) mask2D

  -- Convert back to Tensor
  in T.fromList3D mask3D

-- | Create target mask combining padding and causal constraints.
--
-- The target mask serves dual purposes in the decoder:
--
-- 1. __Padding Mask__: Prevents attending to padding tokens
-- 2. __Causal Mask__: Prevents attending to future positions
--
-- This ensures the model remains autoregressive - each position can only
-- attend to itself and previous positions.
--
-- === Masking Logic
--
-- The mask is the element-wise AND of:
--
-- * Padding mask: derived from target tokens
-- * Subsequent mask: lower triangular matrix (causal constraint)
--
-- === Shape
--
-- Input:  @[batch_size, tgt_len]@
-- Output: @[batch_size, tgt_len, tgt_len]@
--
-- Each position @i@ has a row indicating which positions it can attend to.
--
-- === Parameters
--
-- [@tgt@] Target token sequences @[batch_size, tgt_len]@
-- [@padIdx@] Padding token index
--
-- === Returns
--
-- Combined mask @[batch_size, tgt_len, tgt_len]@ where:
--
-- * 1 indicates position can be attended to
-- * 0 indicates position is masked (padding or future)
--
-- === Example
--
-- @
-- -- Target: [[1, 2, 3, 0],
-- --          [4, 5, 0, 0]]
-- -- Padding index: 0
-- let mask = createTgtMask tgt 0
-- -- For first sequence:
-- -- [[1, 0, 0, 0],   -- Position 0 attends to itself only
-- --  [1, 1, 0, 0],   -- Position 1 attends to 0, 1
-- --  [1, 1, 1, 0],   -- Position 2 attends to 0, 1, 2
-- --  [0, 0, 0, 0]]   -- Position 3 is padding (all masked)
-- @
--
-- === Implementation Strategy
--
-- 1. Create padding mask from target tokens
-- 2. Create causal (subsequent) mask based on sequence length
-- 3. Combine masks with element-wise AND operation
--
-- === Future Implementation
--
-- @
-- createTgtMask tgt padIdx =
--   let tgtLen = size 1 tgt
--       -- Padding mask: [batch, 1, tgt_len]
--       padMask = (tgt \`neq\` padIdx) \`unsqueeze\` 1
--       -- Causal mask: [1, tgt_len, tgt_len]
--       subsMask = subsequentMask tgtLen \`unsqueeze\` 0
--       -- Combine with broadcasting: [batch, tgt_len, tgt_len]
--   in padMask \`logicalAnd\` subsMask
-- @
createTgtMask :: Tensor -> Int -> Tensor
createTgtMask tgt padIdx =
  -- Convert tensor to list for processing
  let tgt2D = T.toList2D tgt

      -- Get target length from first batch item
      tgtLen = if null tgt2D
                 then 0
                 else length (head tgt2D)

      -- Create causal mask (lower triangular) - shape [tgt_len, tgt_len]
      subMask = subsequentMask tgtLen
      subMask2D = head subMask  -- Extract the 2D matrix from [[[Float]]]

      -- Create padding mask for each sequence in the batch
      createPadMaskRow :: [Double] -> [[Double]]
      createPadMaskRow row =
        let mask1D = map (\val -> if round val == padIdx then 0.0 else 1.0) row
        in replicate tgtLen mask1D  -- Broadcast to [tgt_len, tgt_len]

      -- Combine padding mask with causal mask for each sequence
      combineMasksForSeq :: [Double] -> [[Double]]
      combineMasksForSeq row =
        let padMask = createPadMaskRow row
        in zipWith (zipWith (*)) padMask subMask2D

      -- Apply to all sequences in batch
      mask3D = map combineMasksForSeq tgt2D

  -- Convert back to Tensor
  in T.fromList3D mask3D

-- | Create standard target mask (wrapper around 'createTgtMask').
--
-- This is an alias for 'createTgtMask' that matches the naming convention
-- used in the original Python implementation. It creates the combined
-- padding and causal mask for decoder self-attention.
--
-- === Parameters
--
-- [@tgt@] Target sequences @[batch_size, tgt_len]@
-- [@padIdx@] Padding token index
--
-- === Returns
--
-- Combined target mask @[batch_size, tgt_len, tgt_len]@
--
-- === Example
--
-- @
-- let tgtMask = makeStdMask tgtTokens 0
-- -- Use in decoder attention
-- output <- decoderLayer input tgtMask memoryMask
-- @
makeStdMask :: Tensor -> Int -> Tensor
makeStdMask = createTgtMask

-- | Count the number of non-padding tokens in target sequences.
--
-- This count is essential for:
--
-- * __Loss Normalization__: Dividing total loss by number of tokens
-- * __Metrics__: Computing per-token perplexity
-- * __Throughput__: Measuring tokens processed per second
--
-- === Parameters
--
-- [@tgt@] Target sequences @[batch_size, tgt_len]@
-- [@padIdx@] Padding token index
--
-- === Returns
--
-- Total count of tokens where @token /= padIdx@
--
-- === Example
--
-- @
-- -- Target: [[1, 2, 3, 4, 5],
-- --          [6, 7, 8, 0, 0]]
-- -- Padding index: 0
-- let count = countTokens tgt 0
-- -- Returns: 8 (5 tokens + 3 tokens)
-- @
--
-- === Implementation
--
-- Current implementation traverses the nested list structure and counts
-- non-padding elements. With Hasktorch, this would be:
--
-- @
-- countTokens tgt padIdx = item $ sum $ tgt \`neq\` padIdx
-- @
countTokens :: Tensor -> Int -> Int
countTokens tgt padIdx =
  let tgt2D = T.toList2D tgt

      countRow :: [Double] -> Int
      countRow = length . filter (\val -> round val /= padIdx)

  in sum $ map countRow tgt2D

-- | Count tokens from a tensor (helper for internal use)
countTokensTensor :: Tensor -> Int -> Int
countTokensTensor = countTokens

-- -----------------------------------------------------------------------------
-- Synthetic Data Generation
-- -----------------------------------------------------------------------------

-- | Generate synthetic data for the copy task.
--
-- The copy task is a fundamental sanity check for sequence-to-sequence models.
-- The model must learn to simply copy the input sequence to the output:
--
-- @
-- Input:  [START, 3, 5, 2, 7, 4, END]
-- Target: [START, 3, 5, 2, 7, 4, END]
-- @
--
-- === Task Properties
--
-- * __Vocabulary__: @V@ tokens plus special tokens (typically V=11 including
--   tokens 1-11, with 0 reserved for padding)
-- * __Sequences__: Random sequences of length 10 (adjustable)
-- * __Special Tokens__:
--     * @1@: START token (beginning of sequence)
--     * @2@: END token (end of sequence)
--     * @3-V@: Regular vocabulary tokens
--     * @0@: Padding token (not part of vocabulary)
--
-- === Why This Task?
--
-- The copy task is valuable because:
--
-- 1. __Simplicity__: Easy to understand and verify
-- 2. __Solvability__: Model should reach near-perfect accuracy
-- 3. __Attention Test__: Requires learning to attend to input positions
-- 4. __Debugging__: If model fails, indicates fundamental issues
-- 5. __Benchmark__: Provides baseline training speed measurement
--
-- === Parameters
--
-- [@vocabSize@] Size of vocabulary V (excluding padding). Typical value: 11.
--   Tokens range from 1 to V (with 1=START, 2=END, 3..V=vocab).
--
-- [@batchSize@] Number of sequences per batch. Affects:
--   * GPU memory usage
--   * Training stability (larger = more stable)
--   * Training speed (larger = fewer updates but more computation)
--
-- [@nBatches@] Number of batches to generate. Total sequences = batchSize × nBatches.
--
-- === Returns
--
-- List of training batches, each containing:
--
-- * Source sequences (random tokens)
-- * Target sequences (same as source)
-- * Source mask (all 1s since no padding)
-- * Target mask (causal mask, no padding)
-- * Token count (batchSize × 10)
--
-- === Example
--
-- @
-- -- Generate 20 batches of 30 sequences each
-- -- Vocabulary: tokens 1-11 (1=START, 2=END, 3-11=vocab)
-- batches <- dataGen 11 30 20
--
-- -- Total sequences: 30 × 20 = 600
-- -- Each sequence: length 10
-- -- Total tokens: 600 × 10 = 6000
--
-- -- Use in training
-- forM_ batches $ \\batch -> do
--   loss <- trainStep model batch
--   when (loss < 0.01) $ putStrLn "Model has learned to copy!"
-- @
--
-- === Sequence Format
--
-- Each generated sequence has the structure:
--
-- @
-- [START, tok1, tok2, tok3, tok4, tok5, tok6, tok7, tok8, END]
-- @
--
-- Where:
--
-- * @START = 1@
-- * @END = 2@
-- * @tok1..tok8@ are random tokens from range @[3, vocabSize]@
--
-- === Training Tips
--
-- * Start with small batches (10-20) to verify implementation
-- * Model should reach >99% accuracy within a few hundred steps
-- * Monitor attention patterns - should learn near-diagonal attention
-- * Use this task before moving to real translation tasks
--
-- === Future Enhancements
--
-- Possible extensions to make the task more challenging:
--
-- * Variable sequence lengths
-- * Reverse copy task (reverse the sequence)
-- * Partially corrupted inputs
-- * Copy with transformation (e.g., add 1 to each token)
dataGen
  :: Int   -- ^ Vocabulary size V (excluding padding token 0)
  -> Int   -- ^ Batch size
  -> Int   -- ^ Number of batches
  -> IO [Batch]
dataGen vocabSize batchSize nBatches =
  replicateM nBatches (generateSingleBatch vocabSize batchSize)

-- | Generate a single batch for the copy task.
--
-- Internal helper for 'dataGen'. Creates one batch with random sequences.
--
-- === Sequence Generation
--
-- For each sequence in the batch:
--
-- 1. Generate 8 random tokens from range @[3, vocabSize]@
-- 2. Prepend START token (1)
-- 3. Append END token (2)
-- 4. Result: 10-token sequence
--
-- === Example Output
--
-- For vocabSize=11, one sequence might be:
--
-- @
-- [1, 7, 4, 9, 3, 11, 5, 8, 6, 2]
--  ^  ^^^^^^^^^^^^^^^^^^^^^^^  ^
--  |  8 random tokens (3-11)   |
--  START                       END
-- @
generateSingleBatch :: Int -> Int -> IO Batch
generateSingleBatch vocabSize batchSize = do
  -- Generate random sequences (excluding START and END from random part)
  -- Each sequence: [START, ...random..., END]
  sequences <- replicateM batchSize $ do
    -- Generate 8 random tokens (indices 3 to vocabSize-1, since vocabSize is the count)
    -- With vocabSize=11, valid indices are 0-10 (0=pad, 1=START, 2=END, 3-10=vocab)
    randomTokens <- replicateM 8 $ randomRIO (3, vocabSize - 1)
    -- Add START (1) and END (2)
    pure $ map fromIntegral ([1] ++ randomTokens ++ [2])  -- Convert to Double

  -- Convert to tensors (batch of sequences) - shape [batch_size, seq_len]
  let srcFull = T.fromList2D sequences

  -- Split target into decoder input (all but last) and labels (all but first)
  let tgtInput2D = map init sequences  -- Drop last token [1..9]
      tgt = T.fromList2D tgtInput2D

      tgtY2D = map tail sequences  -- Drop first token [2..10]
      tgtY = T.fromList2D tgtY2D

  -- Create masks
  -- Source mask: all 1s (no padding) - shape [batch_size, 1, src_len]
  let srcMask = T.fromList3D $ replicate batchSize [replicate 10 1.0]

  -- Target mask: causal mask for decoder input (length 9, not 10)
  -- Shape: [batch_size, 9, 9]
  let subMask = head $ subsequentMask 9  -- 9 because we dropped the last token
      tgtMask = T.fromList3D $ replicate batchSize subMask

  -- All sequences have 9 tokens in tgtY (no padding)
  let nTokens = batchSize * 9

  return $ Batch
    { batchSrc = srcFull
    , batchTgt = Just tgt
    , batchTgtY = Just tgtY
    , batchSrcMask = srcMask
    , batchTgtMask = Just tgtMask
    , batchNTokens = nTokens
    }

-- | Generate deterministic synthetic data for the copy task (for testing).
--
-- Similar to 'dataGen' but uses a fixed seed for reproducibility. Useful for:
--
-- * Unit testing (same data every run)
-- * Debugging (reproducible failures)
-- * Benchmarking (fair comparisons)
--
-- === Parameters
--
-- Same as 'dataGen' but sequences are generated deterministically.
--
-- === Example
--
-- @
-- -- Always generates the same batches
-- batches1 <- dataGenFixed 11 30 20
-- batches2 <- dataGenFixed 11 30 20
-- batches1 == batches2  -- True
-- @
dataGenFixed
  :: Int   -- ^ Vocabulary size V
  -> Int   -- ^ Batch size
  -> Int   -- ^ Number of batches
  -> [Batch]
dataGenFixed _vocabSize batchSize nBatches =
  -- For now, create simple deterministic sequences
  -- In full implementation, would use a seeded RNG
  let sequences = replicate batchSize (map fromIntegral ([1, 3, 4, 5, 6, 7, 8, 9, 10, 2] :: [Int]))
      src = T.fromList2D sequences

      -- Split target into decoder input and labels
      tgtInput2D = map init sequences  -- Drop last: [1..9]
      tgt = T.fromList2D tgtInput2D

      tgtY2D = map tail sequences  -- Drop first: [2..10]
      tgtY = T.fromList2D tgtY2D

      srcMask = T.fromList3D $ replicate batchSize [replicate 10 1.0]
      subMask = head $ subsequentMask 9  -- 9 because we dropped last token
      tgtMask = T.fromList3D $ replicate batchSize subMask
      nTokens = batchSize * 9

      singleBatch = Batch
        { batchSrc = src
        , batchTgt = Just tgt
        , batchTgtY = Just tgtY
        , batchSrcMask = srcMask
        , batchTgtMask = Just tgtMask
        , batchNTokens = nTokens
        }

  in replicate nBatches singleBatch

-- -----------------------------------------------------------------------------
-- Masking Utilities
-- -----------------------------------------------------------------------------

-- | Create a lower triangular mask for causal (autoregressive) attention.
--
-- The subsequent mask ensures that position @i@ can only attend to positions
-- @<= i@. This maintains the autoregressive property essential for language
-- modeling and machine translation.
--
-- === Mathematical Definition
--
-- For a mask M of size @[size, size]@:
--
-- @
-- M[i,j] = 1  if j <= i
--        = 0  if j > i
-- @
--
-- === Visualization
--
-- For size=5:
--
-- @
-- [[1, 0, 0, 0, 0],
--  [1, 1, 0, 0, 0],
--  [1, 1, 1, 0, 0],
--  [1, 1, 1, 1, 0],
--  [1, 1, 1, 1, 1]]
-- @
--
-- Row @i@ shows which positions token @i@ can attend to.
--
-- === Parameters
--
-- [@size@] Sequence length (creates square matrix)
--
-- === Returns
--
-- Lower triangular mask @[size, size]@
--
-- === Usage in Attention
--
-- During scaled dot-product attention:
--
-- @
-- scores = Q × K^T / sqrt(d_k)
-- masked_scores = scores.masked_fill(mask == 0, -inf)
-- attention = softmax(masked_scores)
-- @
--
-- Positions where mask=0 get filled with -infinity, making their softmax
-- output effectively 0.
--
-- === Example
--
-- @
-- let mask = subsequentMask 4
-- -- Result:
-- -- [[1, 0, 0, 0],
-- --  [1, 1, 0, 0],
-- --  [1, 1, 1, 0],
-- --  [1, 1, 1, 1]]
--
-- -- Position 2 can attend to positions 0, 1, 2 (not 3)
-- @
--
-- === Implementation Notes
--
-- Current implementation creates a nested list. With Hasktorch:
--
-- @
-- subsequentMask size =
--   let ones = Torch.ones [size, size]
--   in Torch.tril ones 0  -- Lower triangular, diagonal offset 0
-- @
subsequentMask :: Int -> [[[Double]]]
subsequentMask size =
  let -- Create a single row for position i
      makeRow :: Int -> [Double]
      makeRow i = replicate (i + 1) 1.0 ++ replicate (size - i - 1) 0.0

      -- Create the full matrix
      matrix = map makeRow [0 .. size - 1]

  -- Wrap in extra dimension for consistency with 3D tensor format
  in [matrix]

-- | Expand a mask by adding dimensions for broadcasting.
--
-- Utility function to reshape masks for proper broadcasting during attention.
-- Adds singleton dimensions that will broadcast across heads and batches.
--
-- === Parameters
--
-- [@mask@] Input mask tensor
-- [@targetShape@] Desired output shape
--
-- === Returns
--
-- Mask reshaped with singleton dimensions for broadcasting
--
-- === Example
--
-- @
-- -- Expand [tgt_len, tgt_len] to [1, 1, tgt_len, tgt_len]
-- -- for broadcasting across batch and heads
-- let expanded = expandMask mask [1, 1, tgtLen, tgtLen]
-- @
--
-- === Future Implementation
--
-- @
-- expandMask mask targetShape = Torch.broadcast_to mask targetShape
-- @
expandMask :: Tensor -> [Int] -> Tensor
expandMask mask _targetShape =
  -- Placeholder: return mask as-is
  -- Real implementation would add/reshape dimensions
  mask

-- -----------------------------------------------------------------------------
-- Documentation Examples
-- -----------------------------------------------------------------------------

{- $examples

= Complete Training Example

@
import Transformer.Training.Batch
import Transformer.Model (makeModel)
import Transformer.Types (defaultConfig)

main :: IO ()
main = do
  -- Setup
  let config = defaultConfig
  let vocabSize = 11
  let batchSize = 30
  let nBatches = 20

  -- Generate copy task data
  trainData <- dataGen vocabSize batchSize nBatches

  -- Create model
  model <- makeModel config vocabSize vocabSize

  -- Training loop
  forM_ (zip [1..] trainData) $ \\(step, batch) -> do
    -- Forward pass
    loss <- trainStep model batch

    -- Log progress
    when (step \`mod\` 10 == 0) $
      putStrLn $ "Step " ++ show step ++ ", Loss: " ++ show loss

    -- Check convergence
    when (loss < 0.01) $
      putStrLn "Model has learned to copy!"
@

= Custom Batch Creation

@
-- Create batch with variable-length sequences
createCustomBatch :: [[Int]] -> [[Int]] -> Batch
createCustomBatch srcSeqs tgtSeqs =
  let -- Pad sequences to max length
      maxSrcLen = maximum $ map length srcSeqs
      maxTgtLen = maximum $ map length tgtSeqs

      padSeq len seq = seq ++ replicate (len - length seq) 0

      srcPadded = map (padSeq maxSrcLen) srcSeqs
      tgtPadded = map (padSeq maxTgtLen) tgtSeqs

      -- Convert to tensors
      srcTensor = map (\\s -> [map fromIntegral s]) srcPadded
      tgtTensor = map (\\s -> [map fromIntegral s]) tgtPadded

  -- Create batch with padding index 0
  in createBatch srcTensor tgtTensor 0
@

-}
