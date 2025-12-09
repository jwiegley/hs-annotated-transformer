{-# LANGUAGE RecordWildCards #-}
{-# LANGUAGE ScopedTypeVariables #-}

{-|
Module      : Transformer.Inference
Description : Inference utilities for sequence generation with Transformers
Copyright   : (c) 2025
License     : MIT
Maintainer  : your-email@example.com
Stability   : experimental

This module provides inference utilities for generating sequences with the
Transformer model, including greedy decoding and placeholder for beam search.

= Sequence Generation Overview

Sequence generation (also called autoregressive generation) is the process of
producing output sequences one token at a time. At each step, the model
predicts the next token based on:

1. The complete source sequence (encoder output)
2. All previously generated target tokens (decoder history)

The generation continues until a stop condition is met (e.g., generating an
end-of-sequence token or reaching maximum length).

= Decoding Strategies

Different decoding strategies make different trade-offs between speed, quality,
and diversity:

== Greedy Decoding

__Strategy:__ At each step, select the token with highest probability.

__Advantages:__

* Simple and fast
* Deterministic output
* No hyperparameters to tune

__Disadvantages:__

* Locally optimal but globally suboptimal
* Cannot recover from early mistakes
* No diversity in outputs
* Tends to produce shorter, safer sequences

__When to Use:__

* Quick prototyping and debugging
* When speed is critical
* Deterministic behavior is required

== Beam Search (Not Yet Implemented)

__Strategy:__ Maintain top-k hypotheses at each step, exploring multiple paths
simultaneously.

__Advantages:__

* Better quality than greedy (explores alternatives)
* Adjustable quality/speed trade-off via beam size
* Can find globally better solutions

__Disadvantages:__

* Slower than greedy (k times more computation)
* Still deterministic for fixed beam size
* Can still miss optimal solution
* Requires memory for k beams

__When to Use:__

* Production translation systems
* When quality is important
* Reasonable computational budget

== Other Strategies (Future Work)

* __Sampling:__ Randomly sample from probability distribution (diverse but less
  consistent)
* __Top-k sampling:__ Sample from top-k most likely tokens (balanced diversity)
* __Nucleus sampling:__ Sample from smallest set with cumulative probability > p
* __Temperature scaling:__ Adjust probability sharpness

= Decoding Process

The autoregressive generation process:

@
1. Encode source sequence
   encoder_output = encoder(src, src_mask)

2. Initialize target with start symbol
   tgt = [START]

3. While not done:
   a. Create target mask (causal mask for generated tokens)
   b. Decode: logits = decoder(tgt, encoder_output, src_mask, tgt_mask)
   c. Get next token prediction (greedy: argmax, beam: top-k)
   d. Append to target: tgt = tgt ++ [next_token]
   e. Check stopping condition (END token or max length)

4. Return generated sequence
@

= Masking During Inference

Two types of masks are used during generation:

1. __Source mask:__ Prevents attending to padding in source sequence.
   Shape: @[batch, 1, src_len]@

2. __Target mask:__ Causal mask preventing attending to future positions.
   Shape: @[batch, tgt_len, tgt_len]@ where mask[i,j] = 1 if j <= i else 0

The target mask grows with each generation step as the sequence lengthens.

= Usage Example

@
import Transformer.Inference
import Transformer.Types

-- Initialize model (encoder-decoder)
model <- initEncoderDecoder config srcVocabSize tgtVocabSize

-- Prepare source sequence and mask
let src = ...        -- [batch, src_len]
let srcMask = ...    -- [batch, 1, src_len]

-- Greedy decoding
let env = mkInferenceEnv
generated <- runTrainM env $ do
  greedyDecode model src srcMask maxLen startSymbol

-- generated: [batch, output_len] tensor of token IDs
@

= Implementation Notes

__Current Status:__ This module defines the type signatures and documentation
for inference functions. The actual implementations are placeholders that will
be completed when the full model components are integrated.

__Future Implementation:__

* Complete 'greedyDecode' with actual tensor operations
* Implement beam search following OpenNMT-py design
* Add length normalization options
* Support batch inference (currently single sequence)
* Add temperature and sampling strategies

= References

* Vaswani, A., et al. (2017). "Attention is All You Need." NeurIPS.
  <https://arxiv.org/abs/1706.03762>

* OpenNMT-py - Production beam search implementation
  <https://github.com/OpenNMT/OpenNMT-py>

* Holtzman, A., et al. (2020). "The Curious Case of Neural Text Degeneration." ICLR.
  <https://arxiv.org/abs/1904.09751>
-}

module Transformer.Inference
  ( -- * Greedy Decoding
    greedyDecode
  , decodeStep

    -- * Beam Search (Placeholder)
  , beamSearch
  ) where

import Control.Monad.IO.Class (liftIO)
import Control.Monad (foldM)

import Transformer.Types (TrainM, Tensor)
import Transformer.Model
  ( EncoderDecoder(..)
  , encode
  , decode
  , generatorForward
  )
import Transformer.Layers.Decoder (subsequentMask)
import Transformer.Tensor
  ( ones
  , scale
  , size
  , cat
  , argmax
  , select
  , item
  )

-- -----------------------------------------------------------------------------
-- Greedy Decoding
-- -----------------------------------------------------------------------------

-- | Greedy decoding for sequence generation.
--
-- Generates an output sequence one token at a time by always selecting the
-- token with the highest probability at each step. This is the simplest
-- decoding strategy but can be suboptimal because it makes locally optimal
-- choices without considering global sequence quality.
--
-- === Algorithm
--
-- @
-- 1. Encode source sequence once:
--    memory = encoder(src, src_mask)
--
-- 2. Initialize output with start symbol:
--    ys = [start_symbol]
--
-- 3. For each position until max_length:
--    a. Create causal mask for current output
--    b. Decode: logits = decoder(ys, memory, src_mask, tgt_mask)
--    c. Get next token: next = argmax(logits[-1])
--    d. Append to output: ys = ys ++ [next]
--    e. If next == EOS: break
--
-- 4. Return ys
-- @
--
-- === Parameters
--
-- [@model@] The encoder-decoder Transformer model
--
-- [@src@] Source sequence tensor of shape @[batch, src_len]@
--   containing source token indices
--
-- [@srcMask@] Source mask of shape @[batch, 1, src_len]@
--   masking padding tokens (0 = pad, 1 = valid)
--
-- [@maxLen@] Maximum length of generated sequence (stop after this many tokens
--   even if EOS not generated)
--
-- [@startSymbol@] Integer index of the start-of-sequence token (e.g., 1)
--
-- === Returns
--
-- Generated sequence tensor of shape @[batch, output_len]@ in 'TrainM' monad,
-- where @output_len <= maxLen@. The sequence starts with @startSymbol@ and
-- ends with EOS token (if generated before maxLen).
--
-- === Computational Complexity
--
-- * __Time:__ O(L × T) where L is generated length and T is model forward pass time
-- * __Space:__ O(L × d_model) for storing decoder states
--
-- Each step requires a full decoder forward pass on the growing sequence,
-- making this quadratic in sequence length without caching.
--
-- === Limitations
--
-- 1. __No backtracking:__ Once a token is generated, it cannot be changed
-- 2. __Local optimality:__ May miss better sequences that require temporarily
--    selecting lower-probability tokens
-- 3. __No diversity:__ Deterministic output for given input
-- 4. __Length bias:__ Tends to generate shorter sequences (probability
--    multiplies, so shorter = higher product)
--
-- === Implementation Note
--
-- __Current:__ Placeholder implementation that returns a dummy tensor.
-- Does not perform actual encoding or decoding.
--
-- __Future:__ Full implementation with:
--
-- @
-- greedyDecode model src srcMask maxLen startSymbol = do
--   -- Step 1: Encode source sequence (done once)
--   memory <- encoderForward (edEncoder model) src srcMask
--
--   -- Step 2: Initialize target with start symbol
--   let batchSize = size 0 src
--   ys <- liftIO $ ones [batchSize, 1] * fromIntegral startSymbol
--
--   -- Step 3: Generate tokens one by one
--   foldM_ (generateStep model memory srcMask) ys [1..maxLen]
--
--   where
--     generateStep model memory srcMask ys i = do
--       -- Create target mask (causal)
--       let tgtMask = subsequentMask (size 1 ys)
--
--       -- Decode current sequence
--       out <- decoderForward (edDecoder model) ys memory srcMask tgtMask
--
--       -- Get logits for next token (last position)
--       let logits = select 1 (-1) out  -- [batch, d_model]
--       let nextWord = argmax 1 logits  -- [batch, 1]
--
--       -- Append to sequence
--       let ys' = cat 1 [ys, nextWord]
--
--       pure ys'
-- @
--
-- === Example
--
-- @
-- -- Initialize model
-- model <- initEncoderDecoder config 10000 10000
--
-- -- Prepare input
-- let src = ...      -- [1, 20] - batch_size=1, src_len=20
-- let srcMask = ...  -- [1, 1, 20]
--
-- -- Generate up to 50 tokens
-- let env = mkInferenceEnv
-- output <- runTrainM env $ do
--   greedyDecode model src srcMask 50 1  -- start_symbol = 1
--
-- -- output: [1, generated_len] tensor
-- @
greedyDecode
  :: EncoderDecoder  -- ^ Encoder-decoder model
  -> Tensor          -- ^ Source sequence [batch, src_len]
  -> Tensor          -- ^ Source mask [batch, 1, src_len]
  -> Int             -- ^ Maximum output length
  -> Int             -- ^ Start symbol index
  -> TrainM Tensor   -- ^ Generated sequence [batch, output_len]
greedyDecode model src srcMask maxLen startSymbol = do
  -- 1. Encode source sequence once (encoder output serves as memory)
  memory <- encode model src srcMask

  -- 2. Initialize output with start symbol
  let batchSize = size 0 src
  ys <- liftIO $ pure $ scale (fromIntegral startSymbol) (ones [batchSize, 1])

  -- 3. Generate tokens autoregressively (loop maxLen times)
  let generateStep :: Tensor -> Int -> TrainM Tensor
      generateStep currentYs _i = do
        -- a. Create causal mask for current sequence length
        let currentLen = size 1 currentYs
            tgtMask = subsequentMask currentLen

        -- b. Decode current sequence
        decoderOut <- decode model currentYs memory srcMask tgtMask

        -- c. Get next token prediction from last position
        let lastOut = select 1 (currentLen - 1) decoderOut  -- Select last position
            probs = generatorForward (edGenerator model) lastOut
            nextTokenIdx = argmax (-1) probs  -- Greedy: select max probability token

        -- d. Append to sequence
        -- nextTokenIdx shape: [batch, 1] (already has right shape from argmax)
        let newYs = cat 1 [currentYs, nextTokenIdx]

        pure newYs

  -- Run generation loop
  finalYs <- foldM generateStep ys [1..maxLen-1]

  pure finalYs

-- | Single decoding step for greedy generation.
--
-- Performs one step of autoregressive generation:
--
-- 1. Decode current sequence with cross-attention to encoder memory
-- 2. Extract logits for next position (last timestep)
-- 3. Select token with highest probability (argmax)
-- 4. Return updated sequence with new token appended
--
-- === Algorithm
--
-- @
-- decodeStep(model, memory, srcMask, ys):
--   1. Create target mask for current sequence
--      tgtMask = subsequentMask(len(ys))
--
--   2. Decode with cross-attention to memory
--      out = decoder(ys, memory, srcMask, tgtMask)
--
--   3. Get logits for next token (last position)
--      logits = out[:, -1, :]  -- [batch, d_model]
--
--   4. Project to vocabulary and get probabilities
--      logits = generator(logits)  -- [batch, vocab_size]
--      probs = softmax(logits)
--
--   5. Select most likely token
--      nextToken = argmax(probs, dim=-1)  -- [batch]
--
--   6. Append to sequence
--      ys = cat([ys, nextToken.unsqueeze(1)], dim=1)
--
--   return (ys, nextToken)
-- @
--
-- === Parameters
--
-- [@model@] The encoder-decoder model
--
-- [@memory@] Encoder output (memory) of shape @[batch, src_len, d_model]@.
--   This is the result of encoding the source sequence and remains constant
--   throughout generation.
--
-- [@srcMask@] Source mask of shape @[batch, 1, src_len]@
--
-- [@ys@] Current output sequence of shape @[batch, current_len]@ containing
--   token indices generated so far (including start symbol)
--
-- === Returns
--
-- A tuple @(updated_sequence, next_token)@ where:
--
-- * @updated_sequence@: Tensor of shape @[batch, current_len + 1]@ with new token appended
-- * @next_token@: Integer index of the generated token
--
-- === Usage
--
-- This function is called internally by 'greedyDecode' in a loop to generate
-- tokens one by one. It can also be used for custom generation loops.
--
-- === Implementation Note
--
-- __Current:__ Placeholder implementation returning dummy values.
--
-- __Future:__ Full implementation:
--
-- @
-- decodeStep model memory srcMask ys = do
--   -- Create causal mask for current sequence
--   let currentLen = size 1 ys
--   let tgtMask = subsequentMask currentLen
--
--   -- Decode with cross-attention to encoder memory
--   out <- decoderForward (edDecoder model) ys memory srcMask (Just tgtMask)
--
--   -- Get logits for last position
--   let lastOut = select 1 (-1) out  -- [batch, d_model]
--
--   -- Project to vocabulary
--   let logits = linearForward (edGenerator model) lastOut  -- [batch, vocab_size]
--
--   -- Get probabilities and select token
--   let probs = softmax (-1) logits
--   let nextTokenTensor = argmax (-1) probs  -- [batch]
--   let nextToken = scalarValue nextTokenTensor  -- Extract integer
--
--   -- Append to sequence
--   let nextTokenColumn = view [batchSize, 1] nextTokenTensor
--   let ys' = cat 1 [ys, nextTokenColumn]
--
--   pure (ys', nextToken)
-- @
--
-- === Example
--
-- @
-- -- Manual generation loop
-- let env = mkInferenceEnv
-- runTrainM env $ do
--   -- Encode source
--   memory <- encoderForward (edEncoder model) src srcMask
--
--   -- Initialize with start symbol
--   ys <- liftIO $ pure $ scale (fromIntegral startSymbol) (ones [1, 1])
--
--   -- Generate 10 tokens
--   replicateM_ 10 $ do
--     (ys', token) <- decodeStep model memory srcMask ys
--     liftIO $ putStrLn $ "Generated token: " ++ show token
--     ys <- pure ys'
--
--   pure ys
-- @
decodeStep
  :: EncoderDecoder   -- ^ Encoder-decoder model
  -> Tensor           -- ^ Encoder memory [batch, src_len, d_model]
  -> Tensor           -- ^ Source mask [batch, 1, src_len]
  -> Tensor           -- ^ Current output sequence [batch, current_len]
  -> TrainM (Tensor, Int)  -- ^ (updated sequence, next token)
decodeStep model memory srcMask ys = do
  -- 1. Create causal mask for current sequence length
  let currentLen = size 1 ys
      tgtMask = subsequentMask currentLen

  -- 2. Decode with cross-attention to encoder memory
  decoderOut <- decode model ys memory srcMask tgtMask

  -- 3. Get output for last position (next token prediction)
  let lastOut = select 1 (currentLen - 1) decoderOut  -- [batch, d_model]

  -- 4. Project to vocabulary space and get probabilities
  let probs = generatorForward (edGenerator model) lastOut  -- [batch, vocab_size]
      nextTokenTensor = argmax (-1) probs  -- [batch, 1] - greedy selection

  -- 5. Extract scalar token value (for first item in batch)
  let nextToken = round $ item nextTokenTensor  -- Convert R to Int

  -- 6. Append to sequence
  let ys' = cat 1 [ys, nextTokenTensor]  -- [batch, current_len + 1]

  -- 7. Return updated sequence and token
  pure (ys', nextToken)

-- -----------------------------------------------------------------------------
-- Beam Search (Placeholder)
-- -----------------------------------------------------------------------------

-- | Beam search decoding (placeholder).
--
-- Beam search is a more sophisticated decoding strategy that maintains multiple
-- hypotheses (beams) at each step, selecting the top-k most likely sequences
-- overall rather than just the most likely next token.
--
-- === Algorithm Overview
--
-- @
-- 1. Initialize beam with start symbol:
--    beams = [([START], 0.0)]  -- (sequence, log_probability)
--
-- 2. Encode source sequence:
--    memory = encoder(src, src_mask)
--
-- 3. For each position until max_length:
--    a. Expand each beam:
--       For each beam (seq, score):
--         - Decode: logits = decoder(seq, memory, src_mask, tgt_mask)
--         - Get top-k tokens and their log probs
--         - Create k new hypotheses: (seq + [token], score + log_prob)
--
--    b. Keep top-k hypotheses overall:
--       candidates = all new hypotheses from all beams
--       beams = top_k(candidates, by=score)
--
--    c. Check for complete sequences (ones ending with EOS):
--       Move complete sequences to finished list
--
-- 4. Return top-k finished sequences (or best incomplete if needed)
-- @
--
-- === Parameters
--
-- [@model@] The encoder-decoder Transformer model
--
-- [@src@] Source sequence tensor of shape @[batch, src_len]@
--
-- [@srcMask@] Source mask of shape @[batch, 1, src_len]@
--
-- [@beamSize@] Number of hypotheses to maintain (k). Typical values: 4-12.
--   Larger = better quality but slower.
--
-- [@maxLen@] Maximum length of generated sequences
--
-- [@startSymbol@] Start-of-sequence token index
--
-- === Returns
--
-- List of top-k generated sequences as tensors, ordered by probability
-- (highest first). Each tensor has shape @[1, output_len]@.
--
-- === Improvements Over Greedy
--
-- Beam search often produces better translations because:
--
-- * __Explores alternatives:__ Considers multiple paths simultaneously
-- * __Recovers from mistakes:__ Low-probability tokens can be part of
--   high-probability sequences
-- * __Length normalization:__ Can normalize scores by length to avoid bias
--
-- === Hyperparameters
--
-- Key tuning parameters:
--
-- * __Beam size (k):__ Trade-off between quality and speed. Typical: 4-8
-- * __Length penalty (α):__ Normalize scores by @length^α@ to control length bias
-- * __Coverage penalty:__ Encourage attention to cover all source tokens
-- * __N-best output:__ Return top-n sequences instead of just best
--
-- === Computational Complexity
--
-- * __Time:__ O(k × L × T) where k is beam size, L is length, T is model time
-- * __Space:__ O(k × L × d_model) for storing k beams
--
-- === Implementation Note
--
-- __Current:__ This function is not implemented. It raises an error directing
-- users to the OpenNMT-py implementation for reference.
--
-- __Future Implementation:__ Will include:
--
-- @
-- beamSearch model src srcMask beamSize maxLen startSymbol = do
--   -- 1. Encode source
--   memory <- encoderForward (edEncoder model) src srcMask
--
--   -- 2. Initialize beams
--   let initialBeam = Beam
--         { beamSequence = [startSymbol]
--         , beamScore = 0.0
--         , beamAttention = []
--         }
--   beams <- newIORef [initialBeam]
--   finished <- newIORef []
--
--   -- 3. Generate tokens
--   forM_ [1..maxLen] $ \step -> do
--     currentBeams <- readIORef beams
--
--     -- Expand each beam
--     candidates <- forM currentBeams $ \beam -> do
--       -- Decode current sequence
--       let ys = tensorFromList (beamSequence beam)
--       (_, logits) <- decodeStep model memory srcMask ys
--
--       -- Get top-k tokens for this beam
--       let (topKScores, topKIndices) = topk beamSize logits
--
--       -- Create new beam candidates
--       forM (zip topKScores topKIndices) $ \(score, idx) ->
--         pure $ Beam
--           { beamSequence = beamSequence beam ++ [idx]
--           , beamScore = beamScore beam + score
--           , beamAttention = ...
--           }
--
--     -- Select top-k beams overall
--     let allCandidates = concat candidates
--     let (complete, incomplete) = partition isComplete allCandidates
--     modifyIORef finished (++ complete)
--
--     -- Keep top-k incomplete beams
--     let topK = take beamSize $ sortBy (comparing beamScore) incomplete
--     writeIORef beams topK
--
--   -- 4. Return top-k finished sequences
--   finalFinished <- readIORef finished
--   let topFinished = take beamSize $ sortBy (flip $ comparing beamScore) finalFinished
--   pure $ map (tensorFromList . beamSequence) topFinished
-- @
--
-- === Reference Implementation
--
-- For a production-quality beam search implementation, see:
--
-- * OpenNMT-py: <https://github.com/OpenNMT/OpenNMT-py/blob/master/onmt/translate/beam_search.py>
-- * Fairseq: <https://github.com/facebookresearch/fairseq/blob/main/fairseq/search.py>
--
-- === Example (Future)
--
-- @
-- -- Generate 5 best translations with beam size 10
-- model <- initEncoderDecoder config 10000 10000
--
-- let env = mkInferenceEnv
-- hypotheses <- runTrainM env $ do
--   beamSearch model src srcMask 10 50 1
--
-- -- hypotheses: list of 5 tensors (top-5 hypotheses)
-- forM_ (zip [1..] hypotheses) $ \(i, hyp) -> do
--   putStrLn $ "Hypothesis " ++ show i ++ ": " ++ show hyp
-- @
beamSearch
  :: EncoderDecoder  -- ^ Encoder-decoder model
  -> Tensor          -- ^ Source sequence [batch, src_len]
  -> Tensor          -- ^ Source mask [batch, 1, src_len]
  -> Int             -- ^ Beam size (number of hypotheses to maintain)
  -> Int             -- ^ Maximum output length
  -> Int             -- ^ Start symbol index
  -> TrainM [Tensor] -- ^ Top-k generated sequences
beamSearch _model _src _srcMask _beamSize _maxLen _startSymbol =
  error $ unlines
    [ "Beam search is not yet implemented."
    , ""
    , "For a reference implementation, see:"
    , "  - OpenNMT-py: https://github.com/OpenNMT/OpenNMT-py"
    , "  - Fairseq: https://github.com/facebookresearch/fairseq"
    , ""
    , "A proper beam search implementation requires:"
    , "  1. Beam state management (sequences + scores)"
    , "  2. Length normalization options"
    , "  3. Coverage penalty mechanisms"
    , "  4. N-best hypothesis tracking"
    , "  5. Early stopping when all beams finish"
    , ""
    , "Use greedyDecode for now, or implement beam search following"
    , "the algorithm described in the module documentation."
    ]
