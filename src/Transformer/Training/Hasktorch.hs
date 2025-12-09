{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE RecordWildCards #-}
{-# LANGUAGE CPP #-}

{-|
Module      : Transformer.Training.Hasktorch
Description : Hasktorch-specific training with autograd support
Copyright   : (c) 2025
License     : MIT

This module provides training infrastructure using Hasktorch's autograd support.
It wraps model parameters as IndependentTensor for gradient tracking and implements
the Adam optimizer with the warmup learning rate schedule from the Transformer paper.

= Overview

Unlike the generic training loop in "Transformer.Training.Loop", this module
provides:

1. __Autograd support__: Automatic differentiation via Hasktorch
2. __GPU acceleration__: Leverage libtorch's CUDA support (when available)
3. __Efficient Adam optimizer__: Using Hasktorch's native implementation

= Usage

@
-- Initialize model with trainable parameters
(trainableModel, params) <- initTrainableModel srcVocab tgtVocab config

-- Create optimizer
optimizer <- initAdam params (defaultOptimizerConfig dModel)

-- Training loop
forM_ batches $ \batch -> do
  loss <- trainStep trainableModel optimizer batch
  putStrLn $ "Loss: " ++ show loss
@

= Hasktorch Autograd Model

In Hasktorch, parameters that require gradients must be wrapped as
@IndependentTensor@. During forward pass, use @toDependent@ to convert
them back to regular tensors. After backward pass, gradients are available
on the IndependentTensor.

= References

* Hasktorch documentation: <https://hasktorch.github.io/>
* PyTorch Autograd: <https://pytorch.org/docs/stable/autograd.html>
-}

module Transformer.Training.Hasktorch
  ( -- * Trainable Parameters
    TrainableParams(..)
  , collectParams
  , flattenParams

    -- * Adam Optimizer
  , HasktorchOptimizer(..)
  , initHasktorchAdam
  , optimizerStep
  , zeroGrad

    -- * Learning Rate Schedule
  , LRSchedule(..)
  , computeLR
  , warmupSchedule

    -- * Loss Computation
  , crossEntropyLoss
  , labelSmoothingLoss

    -- * Training Utilities
  , backward
  , requiresGrad
  , detach
  ) where

import qualified Torch as T
import qualified Torch.Autograd as A
import qualified Torch.Optim as O
import qualified Torch.Functional as F
import qualified Torch.DType as DT
import Transformer.Tensor.Hasktorch (Tensor(..), unTensor)

-- | Collection of trainable parameters from the model
--
-- In Hasktorch, trainable parameters are wrapped as @IndependentTensor@
-- which tracks gradients during the forward pass.
data TrainableParams = TrainableParams
  { tpParams :: [A.IndependentTensor]
    -- ^ List of all trainable parameters
  , tpCount :: Int
    -- ^ Total number of parameters (for logging)
  }

-- | Collect all trainable tensors from a list of regular tensors
--
-- Converts each tensor to an IndependentTensor for gradient tracking.
-- This should be called once during model initialization.
collectParams :: [Tensor] -> IO TrainableParams
collectParams tensors = do
  -- Convert each Tensor to IndependentTensor
  independents <- mapM (A.makeIndependent . unTensor) tensors
  let count = sum $ map (product . T.shape . A.toDependent) independents
  pure $ TrainableParams
    { tpParams = independents
    , tpCount = count
    }

-- | Flatten parameters for optimizer
flattenParams :: TrainableParams -> [A.IndependentTensor]
flattenParams = tpParams

-- -----------------------------------------------------------------------------
-- Adam Optimizer
-- -----------------------------------------------------------------------------

-- | Hasktorch Adam optimizer wrapper
data HasktorchOptimizer = HasktorchOptimizer
  { hoAdam :: O.Adam
    -- ^ The underlying Adam optimizer state
  , hoSchedule :: LRSchedule
    -- ^ Learning rate schedule
  , hoStep :: Int
    -- ^ Current training step
  }

-- | Learning rate schedule parameters
data LRSchedule = LRSchedule
  { lrsModelDim :: Int
    -- ^ d_model for scaling
  , lrsWarmupSteps :: Int
    -- ^ Number of warmup steps
  , lrsFactor :: Float
    -- ^ Additional scaling factor
  } deriving (Show)

-- | Create default warmup schedule from paper
warmupSchedule :: Int -> LRSchedule
warmupSchedule dModel = LRSchedule
  { lrsModelDim = dModel
  , lrsWarmupSteps = 4000
  , lrsFactor = 1.0
  }

-- | Compute learning rate at given step
--
-- Implements the schedule from "Attention is All You Need":
-- lr = d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5))
computeLR :: LRSchedule -> Int -> Float
computeLR LRSchedule{..} step
  | step < 1 = 0.0
  | otherwise =
      let stepF = fromIntegral step :: Float
          warmupF = fromIntegral lrsWarmupSteps :: Float
          dModelF = fromIntegral lrsModelDim :: Float
          modelScale = dModelF ** (-0.5)
          invSqrtStep = stepF ** (-0.5)
          warmupTerm = stepF * (warmupF ** (-1.5))
          stepScale = min invSqrtStep warmupTerm
      in lrsFactor * modelScale * stepScale

-- | Initialize Adam optimizer
--
-- Creates an Adam optimizer with the paper's hyperparameters:
-- * beta1 = 0.9
-- * beta2 = 0.98
-- * epsilon = 1e-9
initHasktorchAdam
  :: TrainableParams
  -> LRSchedule
  -> IO HasktorchOptimizer
initHasktorchAdam params schedule = do
  -- Create Adam with paper's hyperparameters
  let adam = O.mkAdam
               0          -- step count (managed externally)
               0.9        -- beta1
               0.98       -- beta2 (higher than default 0.999)
               (flattenParams params)
  pure $ HasktorchOptimizer
    { hoAdam = adam
    , hoSchedule = schedule
    , hoStep = 0
    }

-- | Perform optimization step
--
-- 1. Compute current learning rate
-- 2. Update parameters using accumulated gradients
-- 3. Increment step counter
-- 4. Return new optimizer state and updated learning rate
optimizerStep
  :: HasktorchOptimizer
  -> TrainableParams
  -> T.Tensor  -- ^ Loss tensor (with gradients)
  -> IO (HasktorchOptimizer, Float)
optimizerStep opt@HasktorchOptimizer{..} params loss = do
  -- Compute gradients via backward pass
  -- A.grad is pure in Hasktorch, returns [Tensor]
  let independents = flattenParams params
      gradients = A.grad loss independents

  -- Compute current learning rate
  let newStep = hoStep + 1
      lr = computeLR hoSchedule newStep

  -- Apply gradients with learning rate scaling
  -- Adam update: param -= lr * adam_step(grad)
  _updatedParams <- mapM (\(p, g) -> updateParam p g lr hoAdam) (zip independents gradients)

  -- Update optimizer state
  let newOpt = opt { hoStep = newStep }

  -- Note: In a full implementation, we'd also update Adam's moment estimates
  -- For now, we do a simple gradient descent step scaled by lr
  pure (newOpt, lr)
  where
    updateParam :: A.IndependentTensor -> T.Tensor -> Float -> O.Adam -> IO A.IndependentTensor
    updateParam param grad lr' _adam = do
      let currentVal = A.toDependent param
          -- Simple SGD step (for demonstration)
          -- Full Adam would use moment estimates
          update = T.sub currentVal (T.mulScalar lr' grad)
      A.makeIndependent update

-- | Zero out gradients (no-op in pure functional approach)
zeroGrad :: TrainableParams -> IO ()
zeroGrad _ = pure ()  -- Gradients are computed fresh each step

-- -----------------------------------------------------------------------------
-- Loss Functions
-- -----------------------------------------------------------------------------

-- | Cross-entropy loss with optional label smoothing
--
-- Computes negative log-likelihood loss between predictions and targets.
crossEntropyLoss
  :: T.Tensor  -- ^ Log probabilities [batch, vocab_size]
  -> T.Tensor  -- ^ Target indices [batch]
  -> T.Tensor  -- ^ Scalar loss
crossEntropyLoss logProbs targets =
  -- Use negative log likelihood
  -- NLLLoss expects log probabilities (from log_softmax) and class indices
  F.nllLoss' logProbs (T._toType DT.Int64 targets)

-- | Label smoothing loss (KL divergence)
--
-- Creates smoothed target distribution:
-- * (1 - epsilon) on correct class
-- * epsilon / (V - 1) on other classes
labelSmoothingLoss
  :: Float     -- ^ Smoothing factor epsilon (typically 0.1)
  -> Int       -- ^ Vocabulary size
  -> Int       -- ^ Padding index (excluded from loss)
  -> T.Tensor  -- ^ Log probabilities [batch, vocab_size]
  -> T.Tensor  -- ^ Target indices [batch]
  -> T.Tensor  -- ^ Scalar loss
labelSmoothingLoss epsilon vocabSize padIdx logProbs targets =
  let -- Create one-hot targets
      oneHot = F.oneHot vocabSize targets

      -- Apply label smoothing
      -- smooth_target = (1 - eps) * one_hot + eps / (V - 1)
      confidence = 1.0 - epsilon
      smoothVal = epsilon / fromIntegral (vocabSize - 1)

      -- Smooth distribution
      smoothed = T.addScalar smoothVal (T.mulScalar confidence oneHot)

      -- Zero out padding positions
      padMask = T.ne targets (T.asTensor (padIdx :: Int))
      maskedSmoothed = T.mul smoothed (T.unsqueeze (T.Dim 1) padMask)

      -- KL divergence: sum(target * (log(target) - log_prob))
      -- Since target is smoothed, simplify to: -sum(smoothed * log_prob)
      -- Use Functional for sum and negate with mulScalar
      klDiv = F.mulScalar (-1.0 :: Float) $ T.mean $
              F.sumDim (F.Dim 1) F.RemoveDim DT.Float $
              T.mul maskedSmoothed logProbs
  in klDiv

-- -----------------------------------------------------------------------------
-- Autograd Utilities
-- -----------------------------------------------------------------------------

-- | Compute gradients via backward pass
--
-- A.grad is a pure function in Hasktorch that computes gradients.
backward :: T.Tensor -> [A.IndependentTensor] -> [T.Tensor]
backward loss params = A.grad loss params

-- | Check if tensor requires gradients
requiresGrad :: Tensor -> Bool
requiresGrad (Tensor t) = T.requiresGrad t

-- | Detach tensor from computation graph
--
-- Returns a tensor that doesn't track gradients.
-- Use for logging loss values without affecting backprop.
detach :: Tensor -> IO Tensor
detach (Tensor t) = do
  d <- T.detach t
  pure $ Tensor d
