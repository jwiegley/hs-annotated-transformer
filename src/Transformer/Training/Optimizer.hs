{-|
Module      : Transformer.Training.Optimizer
Description : Adam optimizer with learning rate warmup schedule
Copyright   : (c) 2025
License     : MIT
Maintainer  : your-email@example.com

Implementation of the Adam optimizer with the learning rate schedule from
"Attention is All You Need" (Vaswani et al., 2017).

The paper uses a learning rate warmup schedule that is critical for training
stability. The learning rate:

1. Increases linearly during warmup (first 4000 steps)
2. Decreases proportionally to the inverse square root of step number thereafter

This schedule helps stabilize training in several ways:

* __Warmup prevents early instability__: Starting with a low learning rate and
  gradually increasing it allows the model parameters to settle into a good
  region before taking large optimization steps.

* __Adaptive to model size__: The @d_model^(-0.5)@ factor scales the learning
  rate inversely with model dimension, which helps maintain similar effective
  learning rates across different model sizes.

* __Long-term decay__: The inverse square root decay provides a gentle decrease
  in learning rate as training progresses, allowing continued refinement without
  overshooting optima.

== Mathematical Formulation

The learning rate at step \(t\) is computed as:

\[
\text{lr}(t) = \text{factor} \cdot d_{\text{model}}^(-0.5) \cdot \min(t^(-0.5), t \cdot \text{warmup}^(-1.5))
\]

Where:

* \(d_{\text{model}}\) is the model dimension
* \(\text{factor}\) is an optional scaling factor (typically 1.0)
* \(\text{warmup}\) is the number of warmup steps (4000 in the paper)
* \(t\) is the current training step

== Adam Hyperparameters

The paper uses specific Adam hyperparameters that differ from typical defaults:

* \(\beta_1 = 0.9\) (typical default)
* \(\beta_2 = 0.98\) (higher than typical 0.999, for faster adaptation)
* \(\epsilon = 10^(-9)\) (smaller than typical \(10^(-8)\))

The higher \(\beta_2\) value means the optimizer adapts more quickly to changes
in the gradient variance, which is beneficial for the attention mechanism.

== Example Usage

@
-- Create optimizer configuration for a model with d_model=512
let config = defaultOptimizerConfig 512

-- Compute learning rate at different steps
let lr1    = computeLearningRate (optSchedule config) 1      -- Low (start of warmup)
let lr4000 = computeLearningRate (optSchedule config) 4000   -- Peak (end of warmup)
let lr8000 = computeLearningRate (optSchedule config) 8000   -- Decaying

-- Initialize optimizer state
let state0 = initOptimizerState

-- Perform optimization step (placeholder implementation)
let (state1, params1) = optimizerStep config state0 params grads
@

== References

* Vaswani et al., "Attention is All You Need", NeurIPS 2017
* Kingma & Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015
-}

{-# LANGUAGE DeriveGeneric #-}
{-# LANGUAGE RecordWildCards #-}

module Transformer.Training.Optimizer
  ( -- * Learning Rate Schedule
    LRSchedule(..)
  , computeLearningRate
  , defaultLRSchedule

    -- * Optimizer Configuration
  , OptimizerConfig(..)
  , defaultOptimizerConfig

    -- * Optimizer State
  , OptimizerState(..)
  , initOptimizerState
  , optimizerStep

    -- * Utilities
  , learningRateSchedule
  , warmupSteps
  ) where

import GHC.Generics (Generic)
import Transformer.Types (Tensor)

-------------------------------------------------------------------------------
-- Learning Rate Schedule
-------------------------------------------------------------------------------

-- | Learning rate schedule parameters.
--
-- The learning rate schedule from the Transformer paper uses a warmup phase
-- followed by inverse square root decay.
data LRSchedule = LRSchedule
  { lrsModelSize :: Int   -- ^ Model dimension (@d_model@). The learning rate
                          --   is scaled by @d_model^(-0.5)@ to adapt to model size.
  , lrsFactor    :: Float -- ^ Additional scaling factor. Set to 1.0 to use the
                          --   exact schedule from the paper.
  , lrsWarmup    :: Int   -- ^ Number of warmup steps. The paper uses 4000.
                          --   During warmup, learning rate increases linearly.
  } deriving (Show, Eq, Generic)

-- | Default learning rate schedule parameters.
--
-- Uses the exact configuration from the paper:
--
-- * Warmup steps: 4000
-- * Scaling factor: 1.0
defaultLRSchedule
  :: Int       -- ^ Model dimension (@d_model@)
  -> LRSchedule
defaultLRSchedule dModel = LRSchedule
  { lrsModelSize = dModel
  , lrsFactor    = 1.0
  , lrsWarmup    = 4000
  }

-- | Compute learning rate for a given training step.
--
-- Implements the formula from the paper:
--
-- @
-- lr(step) = factor * d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5))
-- @
--
-- The learning rate has two phases:
--
-- 1. __Warmup phase__ (@step < warmup@): Learning rate increases linearly
--    from 0 to the peak value. The peak occurs at @step = warmup@.
--
-- 2. __Decay phase__ (@step >= warmup@): Learning rate decreases proportionally
--    to @step^(-0.5)@, which is a gentler decay than exponential or inverse decay.
--
-- === __Examples__
--
-- @
-- let schedule = defaultLRSchedule 512
--
-- -- At step 1 (early warmup): very small learning rate
-- computeLearningRate schedule 1
-- -- ≈ 6.25e-7
--
-- -- At step 4000 (end of warmup): peak learning rate
-- computeLearningRate schedule 4000
-- -- ≈ 7.07e-4
--
-- -- At step 8000 (decay phase): reduced by factor of √2
-- computeLearningRate schedule 8000
-- -- ≈ 5.0e-4
-- @
--
-- === __Mathematical Derivation__
--
-- During warmup (@step ≤ warmup@):
--
-- @
-- step^(-0.5) > step * warmup^(-1.5)
-- ⟹ lr = factor * d_model^(-0.5) * step * warmup^(-1.5)
-- @
--
-- This creates a linear increase from 0 to the peak at @step = warmup@.
--
-- After warmup (@step > warmup@):
--
-- @
-- step^(-0.5) < step * warmup^(-1.5)
-- ⟹ lr = factor * d_model^(-0.5) * step^(-0.5)
-- @
--
-- This creates an inverse square root decay.
computeLearningRate
  :: LRSchedule  -- ^ Learning rate schedule configuration
  -> Int         -- ^ Current training step (should be ≥ 1)
  -> Float       -- ^ Computed learning rate
computeLearningRate LRSchedule{..} step
  | step < 1 = error "Step must be >= 1"
  | otherwise =
      let stepFloat   = fromIntegral step :: Float
          warmupFloat = fromIntegral lrsWarmup :: Float
          dModelFloat = fromIntegral lrsModelSize :: Float

          -- Base scaling by model dimension
          modelScale = dModelFloat ** (-0.5)

          -- Compute the min(step^(-0.5), step * warmup^(-1.5))
          invSqrtStep = stepFloat ** (-0.5)
          warmupTerm  = stepFloat * (warmupFloat ** (-1.5))
          stepScale   = min invSqrtStep warmupTerm

      in lrsFactor * modelScale * stepScale

-- | Generate a sequence of learning rates for visualization or analysis.
--
-- === __Example__
--
-- @
-- -- Get learning rates for first 10000 steps
-- let schedule = defaultLRSchedule 512
-- let rates = learningRateSchedule schedule 10000
-- @
learningRateSchedule
  :: LRSchedule  -- ^ Schedule configuration
  -> Int         -- ^ Number of steps to generate
  -> [Float]     -- ^ List of learning rates
learningRateSchedule schedule numSteps =
  map (computeLearningRate schedule) [1..numSteps]

-- | Extract warmup steps from a schedule.
warmupSteps :: LRSchedule -> Int
warmupSteps = lrsWarmup

-------------------------------------------------------------------------------
-- Optimizer Configuration
-------------------------------------------------------------------------------

-- | Adam optimizer configuration.
--
-- Contains the hyperparameters for the Adam optimizer along with the learning
-- rate schedule. The paper uses specific values that differ from typical
-- Adam defaults.
data OptimizerConfig = OptimizerConfig
  { optBeta1    :: Float  -- ^ Exponential decay rate for first moment estimates.
                          --   Paper uses 0.9 (standard default).
  , optBeta2    :: Float  -- ^ Exponential decay rate for second moment estimates.
                          --   Paper uses 0.98 (higher than typical 0.999).
  , optEpsilon  :: Float  -- ^ Small constant for numerical stability.
                          --   Paper uses 1e-9 (smaller than typical 1e-8).
  , optSchedule :: LRSchedule -- ^ Learning rate schedule configuration.
  } deriving (Show, Eq, Generic)

-- | Default optimizer configuration using paper hyperparameters.
--
-- Creates an optimizer with:
--
-- * \(\beta_1 = 0.9\)
-- * \(\beta_2 = 0.98\)
-- * \(\epsilon = 10^(-9)\)
-- * Warmup steps = 4000
-- * Scaling factor = 1.0
--
-- === __Example__
--
-- @
-- -- For a model with d_model=512
-- let config = defaultOptimizerConfig 512
-- @
defaultOptimizerConfig
  :: Int               -- ^ Model dimension (@d_model@)
  -> OptimizerConfig
defaultOptimizerConfig dModel = OptimizerConfig
  { optBeta1    = 0.9
  , optBeta2    = 0.98
  , optEpsilon  = 1e-9
  , optSchedule = defaultLRSchedule dModel
  }

-------------------------------------------------------------------------------
-- Optimizer State
-------------------------------------------------------------------------------

-- | Optimizer state tracking.
--
-- In a full implementation, this would contain:
--
-- * First moment estimates (moving average of gradients)
-- * Second moment estimates (moving average of squared gradients)
-- * Per-parameter state
--
-- This is a placeholder implementation for the annotated version.
-- A real implementation would integrate with a tensor library's
-- optimizer interface (e.g., hasktorch's Adam optimizer).
data OptimizerState = OptimizerState
  { osStep    :: Int   -- ^ Current training step number
  , osLR      :: Float -- ^ Current learning rate
  , osMoments :: ()    -- ^ Placeholder for Adam moment estimates.
                       --   In practice, this would be:
                       --   @(Map ParameterId (Tensor, Tensor))@
                       --   storing (m, v) for each parameter.
  } deriving (Show, Generic)

-- | Initialize optimizer state.
--
-- Starts at step 0 with zero learning rate. The learning rate will be
-- computed on the first step.
initOptimizerState :: OptimizerState
initOptimizerState = OptimizerState
  { osStep    = 0
  , osLR      = 0.0
  , osMoments = ()
  }

-- | Perform a single optimizer step (placeholder implementation).
--
-- In a full implementation, this would:
--
-- 1. Increment step counter
-- 2. Compute current learning rate using the schedule
-- 3. Update first moment estimates: @m_t = β₁ * m_{t-1} + (1 - β₁) * g_t@
-- 4. Update second moment estimates: @v_t = β₂ * v_{t-1} + (1 - β₂) * g_t²@
-- 5. Compute bias-corrected moments: @m̂_t = m_t / (1 - β₁^t)@
-- 6. Compute bias-corrected moments: @v̂_t = v_t / (1 - β₂^t)@
-- 7. Update parameters: @θ_t = θ_{t-1} - lr * m̂_t / (√v̂_t + ε)@
--
-- === __Mathematical Formulation__
--
-- The Adam update rule is:
--
-- \[
-- \begin{align}
-- m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t \\
-- v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \\
-- \hat{m}_t &= \frac{m_t}{1 - \beta_1^t} \\
-- \hat{v}_t &= \frac{v_t}{1 - \beta_2^t} \\
-- \theta_t &= \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
-- \end{align}
-- \]
--
-- Where \(\alpha\) is the learning rate from 'computeLearningRate'.
--
-- === __Example Usage__
--
-- @
-- let config = defaultOptimizerConfig 512
-- let state0 = initOptimizerState
--
-- -- Training loop (conceptual)
-- let loop state params = do
--       grads <- computeGradients params
--       let (state', params') = optimizerStep config state params grads
--       if shouldContinue state'
--         then loop state' params'
--         else return params'
-- @
--
-- === __Note__
--
-- This is a placeholder that doesn't perform actual optimization.
-- Integrate with your tensor library's optimizer (e.g., hasktorch's
-- @Adam@ optimizer) for real training.
optimizerStep
  :: OptimizerConfig   -- ^ Optimizer configuration
  -> OptimizerState    -- ^ Current optimizer state
  -> Tensor            -- ^ Model parameters
  -> Tensor            -- ^ Gradients
  -> (OptimizerState, Tensor)  -- ^ Updated state and parameters
optimizerStep config state _params _grads =
  let newStep = osStep state + 1
      newLR   = computeLearningRate (optSchedule config) newStep
      newState = state
        { osStep = newStep
        , osLR   = newLR
        }
  in (newState, undefined)  -- Placeholder: actual param update would go here

{-
=== Implementation Notes for Production Use

To implement this optimizer for actual training:

1. __Use a tensor library's built-in Adam__:

   @
   import Torch.Optim (Adam, makeIndependent, runStep)
   import qualified Torch.Optim as Optim

   createAdam :: OptimizerConfig -> Parameters -> IO Adam
   createAdam config params = Optim.mkAdam 0 (optBeta1 config) (optBeta2 config) params
   @

2. __Implement custom learning rate scheduling__:

   @
   setLearningRate :: Adam -> Float -> IO ()
   setLearningRate optimizer lr =
     -- Set learning rate on the optimizer
     -- (API depends on tensor library)
   @

3. __Training step with LR schedule__:

   @
   trainStep :: OptimizerConfig -> OptimizerState -> Adam -> Tensor -> IO OptimizerState
   trainStep config state optimizer loss = do
     -- Compute gradients
     loss.backward()

     -- Update learning rate
     let newStep = osStep state + 1
     let newLR = computeLearningRate (optSchedule config) newStep
     setLearningRate optimizer newLR

     -- Perform Adam update
     runStep optimizer

     -- Zero gradients
     zeroGrad optimizer

     return $ state { osStep = newStep, osLR = newLR }
   @

4. __Gradient clipping__ (often used with Transformers):

   @
   clipGradNorm :: Float -> Parameters -> IO ()
   clipGradNorm maxNorm params =
     -- Clip gradients to max norm
     -- Helps prevent gradient explosion
   @
-}
