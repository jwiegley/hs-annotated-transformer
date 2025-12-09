{-# LANGUAGE DeriveGeneric #-}
{-# LANGUAGE RecordWildCards #-}

{-|
Module      : Transformer.Training.Loss
Description : Loss computation with label smoothing for Transformer training
Copyright   : (c) 2025
License     : MIT
Maintainer  : your.email@example.com

This module implements the loss computation for training Transformers,
including label smoothing as described in the "Attention is All You Need" paper.

= Label Smoothing

Instead of using a hard one-hot target distribution, label smoothing creates
a "soft" target distribution that assigns:

  * @1 - ε@ (confidence) to the correct word
  * @ε / (V - 2)@ to all other words except padding

where @ε@ is the smoothing parameter and @V@ is the vocabulary size.

== Benefits of Label Smoothing

1. __Prevents Overconfidence__: The model doesn't learn to be 100% certain
   about predictions, which often leads to overfitting.

2. __Improves Generalization__: By encouraging the model to distribute some
   probability mass to other words, it learns more robust representations.

3. __Better BLEU Scores__: While label smoothing may hurt perplexity (the
   model appears "less certain"), it improves actual translation quality
   and accuracy on real tasks.

4. __Regularization Effect__: Acts as a form of regularization by preventing
   the model from becoming too confident in its predictions.

== From the Paper

"During training, we employed label smoothing of value ε_ls=0.1. This hurts
perplexity, as the model learns to be more unsure, but improves accuracy
and BLEU score."

== Mathematical Formulation

Given a true target distribution @q(k|x)@ and model distribution @p(k|x)@:

Without smoothing:
@
q(k|x) = δ_{k,y}  (one-hot, 1 if k=y else 0)
@

With smoothing:
@
q(k|x) = (1 - ε) * δ_{k,y} + ε / (V - 2)  for k ≠ padding
@

The loss is computed using KL divergence:
@
L = KL(q || p) = - Σ q(k) log p(k)
@

-}

module Transformer.Training.Loss
  ( -- * Label Smoothing
    LabelSmoothing(..)
  , initLabelSmoothing
  , labelSmoothingForward

    -- * Loss Computation
  , SimpleLossCompute(..)
  , simpleLossCompute
  , initSimpleLossCompute
  ) where

import GHC.Generics (Generic)
import Transformer.Types (Tensor)
import Transformer.Model (Generator, generatorForward)
import qualified Transformer.Tensor as T

-------------------------------------------------------------------------------
-- Label Smoothing
-------------------------------------------------------------------------------

-- | Label Smoothing Loss
--
-- Implements label smoothing by creating a soft target distribution instead
-- of a hard one-hot distribution. This regularization technique helps prevent
-- the model from becoming overconfident in its predictions.
--
-- ==== __Example__
--
-- @
-- let smoothing = initLabelSmoothing vocabSize paddingIdx 0.1
-- loss <- labelSmoothingForward smoothing predictions targets
-- @
--
-- where:
--
-- * @vocabSize@ is the size of the vocabulary
-- * @paddingIdx@ is the index of the padding token (excluded from smoothing)
-- * @0.1@ is the smoothing parameter (10% of probability mass redistributed)
data LabelSmoothing = LabelSmoothing
  { lsSize       :: Int     -- ^ Vocabulary size
  , lsPaddingIdx :: Int     -- ^ Padding token index (excluded from smoothing)
  , lsSmoothing  :: Float   -- ^ Smoothing value ε (typically 0.1)
  , lsConfidence :: Float   -- ^ Confidence value (1 - ε)
  } deriving (Show, Generic)

-- | Initialize label smoothing with given parameters
--
-- The confidence is automatically computed as @1 - smoothing@.
--
-- ==== __Arguments__
--
-- [@size@] Vocabulary size
-- [@paddingIdx@] Index of the padding token
-- [@smoothing@] Smoothing parameter ε (e.g., 0.1 for 10% smoothing)
--
-- ==== __Example__
--
-- @
-- -- Create label smoothing with 10% smoothing for a vocabulary of 10000
-- let ls = initLabelSmoothing 10000 0 0.1
-- @
initLabelSmoothing
  :: Int    -- ^ Vocabulary size
  -> Int    -- ^ Padding token index
  -> Float  -- ^ Smoothing value (typically 0.1)
  -> LabelSmoothing
initLabelSmoothing size paddingIdx smoothing = LabelSmoothing
  { lsSize       = size
  , lsPaddingIdx = paddingIdx
  , lsSmoothing  = smoothing
  , lsConfidence = 1.0 - smoothing
  }

-- | Compute label smoothing loss using KL divergence
--
-- This function:
--
-- 1. Creates a smoothed target distribution
-- 2. Fills it with uniform smoothing mass @ε / (V - 2)@
-- 3. Sets the correct class to confidence @(1 - ε)@
-- 4. Sets padding position to 0 (no loss)
-- 5. Computes KL divergence between smoothed targets and predictions
--
-- ==== __Shape Information__
--
-- [@predictions@] Shape: @[batch * seq_len, vocab_size]@ - Log probabilities from model
-- [@targets@] Shape: @[batch * seq_len]@ - True token indices
-- [@returns@] Scalar tensor containing the average KL divergence loss
--
-- ==== __Implementation Details__
--
-- The smoothed distribution is:
--
-- * For the correct class: @1 - ε@
-- * For other classes (except padding): @ε / (V - 2)@
-- * For padding: @0@
--
-- where @V@ is the vocabulary size and @ε@ is the smoothing parameter.
--
-- ==== __Example__
--
-- @
-- let smoothing = initLabelSmoothing 10000 0 0.1
-- predictions <- generatorForward generator decoderOutput  -- log probs
-- let targets = ... -- target token indices
-- loss <- labelSmoothingForward smoothing predictions targets
-- @
labelSmoothingForward
  :: LabelSmoothing
  -> Tensor  -- ^ Predictions (log probabilities) [batch_size, vocab]
  -> Tensor  -- ^ Targets [batch_size] (as 2D [1, batch_size] or [batch_size, 1])
  -> IO Tensor  -- ^ KL divergence loss (scalar)
labelSmoothingForward LabelSmoothing{..} logProbs targets = do
  -- Get shape of predictions: [batch_size, vocab_size]
  let predShape = T.shape logProbs
      batchSize = head predShape
      vocabSize = predShape !! 1

  -- Extract target indices from tensor
  let targetList = concat $ T.toList2D targets
      targetIndices = map round targetList :: [Int]

  -- Compute cross-entropy loss with label smoothing
  -- For each sample: loss = -sum(smooth_dist * log_probs)
  --
  -- smooth_dist[target] = confidence = 1 - smoothing
  -- smooth_dist[other] = smoothing / (vocab_size - 2)  (excluding padding and target)
  -- smooth_dist[padding] = 0
  --
  -- Simplified: loss = -confidence * log_prob[target] - smoothing_mass * sum(log_probs) / vocab

  let smoothingVal = realToFrac lsSmoothing :: T.R
      confidenceVal = realToFrac lsConfidence :: T.R
      paddingIdx = lsPaddingIdx

      -- Get log probabilities as list for easier manipulation
      logProbsList = T.toList2D logProbs

      -- Compute loss for each sample
      sampleLosses = zipWith (computeSampleLoss vocabSize paddingIdx smoothingVal confidenceVal) targetIndices logProbsList

      -- Filter out padding targets (loss = 0 for padding)
      nonPaddingLosses = [ l | (idx, l) <- zip targetIndices sampleLosses, idx /= paddingIdx ]

      -- Average loss
      totalLoss = if null nonPaddingLosses then 0.0 else sum nonPaddingLosses / fromIntegral (length nonPaddingLosses)

  -- Return as scalar tensor
  _ <- pure batchSize  -- silence warning
  return $ T.fromList2D [[totalLoss]]

-- | Compute loss for a single sample with label smoothing
computeSampleLoss :: Int -> Int -> T.R -> T.R -> Int -> [T.R] -> T.R
computeSampleLoss vocabSize paddingIdx smoothingVal confidenceVal targetIdx logProbs
  | targetIdx == paddingIdx = 0.0  -- No loss for padding tokens
  | targetIdx < 0 || targetIdx >= length logProbs = 0.0  -- Out of bounds, skip
  | otherwise =
      let -- Log probability at target position (bounds-checked)
          clampedIdx = max 0 (min (length logProbs - 1) targetIdx)
          targetLogProb = logProbs !! clampedIdx

          -- Sum of all log probabilities (for smoothing term)
          -- Exclude padding index from smoothing
          logProbSum = sum [ lp | (i, lp) <- zip [0..] logProbs, i /= paddingIdx ]

          -- Number of non-padding classes for smoothing
          numSmoothClasses = vocabSize - 2  -- Exclude padding and target

          -- Smoothing mass per class
          smoothMassPerClass = if numSmoothClasses > 0
                               then smoothingVal / fromIntegral numSmoothClasses
                               else 0.0

          -- Loss = -confidence * log_prob[target] - smooth_mass * sum(other log_probs)
          -- Simplified: loss = -confidence * log_prob[target] - smoothing * mean(log_probs)
          --
          -- Full label smoothing loss:
          -- L = -sum(q(k) * log p(k))
          -- where q(target) = confidence, q(other) = smooth_mass_per_class
          --
          -- = -confidence * log_p[target] - sum_{k != target, k != pad} smooth_mass * log_p[k]

          -- For efficiency, use: L = -confidence * log_p[target] - smooth * (sum_all - log_p[target] - log_p[pad]) / (V-2)
          logProbAtPad = if paddingIdx >= 0 && paddingIdx < length logProbs
                         then logProbs !! paddingIdx
                         else 0.0
          otherLogProbSum = logProbSum - targetLogProb - logProbAtPad
          smoothLoss = smoothMassPerClass * otherLogProbSum

          -- Total loss (negated because we want to minimize)
          loss = -(confidenceVal * targetLogProb + smoothLoss)

      in loss

-------------------------------------------------------------------------------
-- Simple Loss Computation
-------------------------------------------------------------------------------

-- | Simple loss computation wrapper
--
-- Combines the generator (final linear + softmax layer) with the loss
-- criterion (label smoothing) to compute the total loss for a batch.
--
-- This is a convenience wrapper that:
--
-- 1. Applies the generator to get log probabilities
-- 2. Computes the loss using label smoothing
-- 3. Normalizes by the number of tokens
--
-- ==== __Example__
--
-- @
-- let generator = initGenerator dModel vocabSize
--     criterion = initLabelSmoothing vocabSize paddingIdx 0.1
--     lossCompute = initSimpleLossCompute generator criterion
-- @
data SimpleLossCompute = SimpleLossCompute
  { slcGenerator :: Generator       -- ^ Generator (final projection layer)
  , slcCriterion :: LabelSmoothing  -- ^ Loss criterion with label smoothing
  } deriving (Show, Generic)

-- | Initialize simple loss computation
--
-- ==== __Arguments__
--
-- [@generator@] The generator module (final linear projection + log_softmax)
-- [@criterion@] Label smoothing criterion
--
-- ==== __Example__
--
-- @
-- let lossCompute = initSimpleLossCompute generator labelSmoothing
-- @
initSimpleLossCompute
  :: Generator
  -> LabelSmoothing
  -> SimpleLossCompute
initSimpleLossCompute = SimpleLossCompute

-- | Compute loss for a batch
--
-- This function:
--
-- 1. Applies the generator to decoder output to get log probabilities
-- 2. Reshapes tensors to [batch * seq_len, vocab] and [batch * seq_len]
-- 3. Computes label smoothing loss
-- 4. Normalizes by the number of tokens
-- 5. Returns both the detached loss value (for logging) and the loss tensor (for backprop)
--
-- ==== __Shape Information__
--
-- [@decoderOut@] Shape: @[batch, seq_len, d_model]@ - Output from decoder
-- [@targets@] Shape: @[batch, seq_len]@ - Target token indices
-- [@normalization@] Number of tokens to normalize by (usually non-padding tokens)
-- [@returns@] @(lossValue, lossTensor)@ where:
--
--     * @lossValue@ is a Float (detached, for logging)
--     * @lossTensor@ is a Tensor (with gradient, for backprop)
--
-- ==== __Normalization__
--
-- The loss is divided by @normalization@, which is typically the number of
-- non-padding tokens in the batch. This ensures that batches with different
-- amounts of padding are comparable.
--
-- ==== __Example__
--
-- @
-- (lossValue, lossTensor) <- simpleLossCompute lossCompute decoderOutput targets nTokens
--
-- -- Log the loss value
-- putStrLn $ "Loss: " ++ show lossValue
--
-- -- Backpropagate through the loss tensor
-- backward lossTensor
-- @
simpleLossCompute
  :: SimpleLossCompute
  -> Tensor  -- ^ Decoder output [batch, seq_len, d_model]
  -> Tensor  -- ^ Target tokens [batch, seq_len]
  -> Int     -- ^ Normalization factor (number of non-padding tokens)
  -> IO (Float, Tensor)  -- ^ (loss value for logging, loss tensor for backprop)
simpleLossCompute SimpleLossCompute{..} decoderOut targets normalization = do
  -- Apply generator to get log probabilities
  -- Shape: [batch, seq_len, vocab_size]
  let logProbs3D = generatorForward slcGenerator decoderOut

  -- Get shapes
  let logProbsShape = T.shape logProbs3D
      batchSize = head logProbsShape
      seqLen = logProbsShape !! 1
      vocabSize = logProbsShape !! 2

  -- Flatten to 2D: [batch * seq_len, vocab_size]
  let logProbs2D = flatten3Dto2D logProbs3D

  -- Flatten targets to 2D: [1, batch * seq_len] or similar
  let targets2D = flattenTargets targets

  -- Compute label smoothing loss
  lossTensor <- labelSmoothingForward slcCriterion logProbs2D targets2D

  -- Extract scalar loss value
  let lossValue = realToFrac (T.item lossTensor) :: Float

  -- Apply normalization
  let normalizedLoss = if normalization > 0
                       then lossValue * fromIntegral (batchSize * seqLen) / fromIntegral normalization
                       else lossValue
      normalizedTensor = T.scale (fromIntegral (batchSize * seqLen) / fromIntegral (max 1 normalization)) lossTensor

  -- Silence unused warning
  _ <- pure vocabSize

  return (normalizedLoss, normalizedTensor)

-- | Flatten 3D tensor [batch, seq, vocab] to 2D [batch*seq, vocab]
flatten3Dto2D :: Tensor -> Tensor
flatten3Dto2D tensor3D =
  let lists3D = T.toList3D tensor3D
      -- Concatenate all sequences: [[vocab]] for each position
      flattened = concatMap id lists3D
  in T.fromList2D flattened

-- | Flatten targets [batch, seq] to [batch*seq, 1] for indexing
flattenTargets :: Tensor -> Tensor
flattenTargets tensor =
  let shape = T.shape tensor
  in case length shape of
       2 -> -- Already 2D [batch, seq], flatten to [batch*seq]
            let lists2D = T.toList2D tensor
                flattened = concat lists2D
            in T.fromList2D [flattened]  -- [1, batch*seq]
       3 -> -- 3D [batch, seq, 1], flatten
            let lists3D = T.toList3D tensor
                flattened = concatMap (concatMap id) lists3D
            in T.fromList2D [flattened]
       _ -> tensor  -- Return as-is

-------------------------------------------------------------------------------
-- Helper Functions
-------------------------------------------------------------------------------

-- NOTE: The following helper functions are needed for a complete implementation
-- of label smoothing with KL divergence loss. They are currently not implemented
-- in the hmatrix backend but would be needed when migrating to hasktorch:
--
-- - scatterValue: Scatter values into tensor at specified indices
-- - maskedFill: Fill masked positions with a value
-- - shape: Get tensor shape
-- - full: Create tensor filled with a value
-- - reshape: Reshape tensor to new dimensions
-- - kl_div: Compute KL divergence between distributions
-- - mean: Compute mean of tensor
-- - asTensor: Convert value to tensor
-- - asValue: Extract scalar value from tensor
--
-- For now, we use placeholder implementations in labelSmoothingForward and
-- simpleLossCompute that return dummy values, allowing the code to compile
-- and the training loop structure to be tested.

-------------------------------------------------------------------------------
-- Notes
-------------------------------------------------------------------------------

{- $notes

= Understanding Label Smoothing

Label smoothing is a regularization technique that prevents the model from
becoming too confident in its predictions. Here's why it matters:

== The Overconfidence Problem

Without label smoothing, the model is trained to output probability 1.0 for
the correct word and 0.0 for all others. This can lead to:

1. __Overfitting__: The model memorizes training data rather than learning
   general patterns.

2. __Poor Calibration__: The model's confidence doesn't match its actual
   accuracy.

3. __Brittle Predictions__: Small changes in input can cause large changes
   in output.

== How Label Smoothing Helps

By using soft targets instead of hard one-hot vectors:

1. __Smooths the Optimization Landscape__: The loss function has gentler
   gradients, making optimization easier.

2. __Encourages Similar Representations__: Related words get similar
   representations because they share probability mass.

3. __Reduces Overfitting__: The model can't perfectly fit the training
   data, forcing it to generalize.

== Trade-offs

* __Perplexity__: Goes up because the model is less "certain"
* __Accuracy__: Improves on test data
* __BLEU Score__: Improves for translation tasks

The paper uses ε = 0.1, meaning:

* 90% confidence on the correct word
* 10% distributed among other words

== Implementation Details

The smoothed distribution avoids:

1. __The padding token__: Loss should be zero for padding
2. __The correct token__: Gets the confidence (1 - ε)
3. __All other tokens__: Share the smoothing mass ε / (V - 2)

where V is the vocabulary size and we subtract 2 for padding and the
correct token.

-}
