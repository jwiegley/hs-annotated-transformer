{-# LANGUAGE RecordWildCards #-}
{-# LANGUAGE DeriveGeneric #-}

{-|
Module      : Transformer.Training.Loop
Description : Training loop implementation for the Transformer model
Copyright   : (c) 2025
License     : MIT
Maintainer  : your.email@example.com

This module implements the main training loop for the Transformer model,
corresponding to the @run_epoch@ function in the Python implementation.

= Overview

The training loop orchestrates:

1. __Batch Processing__: Iterates over batches of data
2. __Forward Pass__: Computes model outputs and loss
3. __Backward Pass__: Computes gradients (training mode only)
4. __Gradient Accumulation__: Accumulates gradients over multiple batches
5. __Optimizer Updates__: Updates model parameters periodically
6. __Learning Rate Scheduling__: Adjusts learning rate over time
7. __Logging__: Reports training progress and metrics

= Training vs Evaluation Modes

The loop supports three modes:

[@"train"@] Standard training mode:
  - Computes gradients via backpropagation
  - Updates model parameters
  - Applies dropout for regularization
  - No detailed logging

[@"train+log"@] Training with detailed logging:
  - Same as "train" but with progress reporting
  - Logs loss, tokens/sec, learning rate every N batches

[@"eval"@] Evaluation mode:
  - No gradient computation
  - No parameter updates
  - Dropout disabled
  - Used for validation/testing

= Gradient Accumulation

Gradient accumulation allows simulating larger batch sizes than fit in memory:

@
-- Effective batch size = physical_batch_size * accum_iter
let config = TrainConfig
      { tcAccumIter = 4   -- Accumulate over 4 batches
      , tcLogEvery = 40   -- Log every 40 batches
      }
@

__How it works__:

1. Process mini-batch and compute gradients
2. Accumulate gradients without updating parameters
3. After N batches, update parameters with accumulated gradients
4. Zero gradients and repeat

__Benefits__:

* Trains with large effective batch sizes on limited memory
* More stable gradients from larger batches
* Better generalization in many cases

= Logging Pattern

The loop logs training progress periodically:

@
Epoch Step: 41 | Accumulation Step: 10 | Loss: 3.45 | Tokens/Sec: 12500 | LR: 5.2e-4
@

Metrics tracked:

* __Step__: Current batch index in epoch
* __Accumulation Step__: Number of optimizer updates
* __Loss__: Normalized loss per token
* __Tokens/Sec__: Training throughput
* __Learning Rate__: Current learning rate from scheduler

= Usage Example

@
-- Configure training
let trainConfig = TrainConfig
      { tcAccumIter = 4
      , tcLogEvery = 40
      }

let optimConfig = OptimizerConfig
      { ocLearningRate = 1e-3
      , ocBetas = (0.9, 0.98)
      , ocEpsilon = 1e-9
      }

-- Create loss computation
lossCompute <- initSimpleLossCompute model criterion

-- Run a single epoch
(avgLoss, state') <- runEpoch
  model
  trainBatches
  lossCompute
  optimConfig
  trainConfig
  initialState
  "train+log"

-- Train for multiple epochs
trainedModel <- trainModel
  model
  [trainBatches1, trainBatches2, ...]  -- Training data per epoch
  [validBatches1, validBatches2, ...]  -- Validation data per epoch
  lossCompute
  optimConfig
  trainConfig
  10  -- Number of epochs
@

= Mathematical Formulation

For each batch \(B_i\) in an epoch:

\[
\\begin{align}
\\text{Output}_i &= \\text{Model}(B_i) \\\\
\\mathcal{L}_i &= \\text{LossCompute}(\\text{Output}_i, B_i.\\text{target}) \\\\
\\nabla \\mathcal{L}_i &= \\frac{\\partial \\mathcal{L}_i}{\\partial \\theta} \\\\
\\text{if } i \\bmod \\text{accumIter} = 0&: \\\\
\\theta &\\leftarrow \\theta - \\alpha_i \\sum_{j=i-k}^i \\nabla \\mathcal{L}_j
\\end{align}
\]

Where:
- \(\\theta\): Model parameters
- \(\\alpha_i\): Learning rate at step i (from scheduler)
- \(k\): Gradient accumulation steps
- \(\\mathcal{L}\): Loss function

Average epoch loss:

\[
\\bar{\\mathcal{L}} = \\frac{\\sum_i \\mathcal{L}_i}{\\sum_i |B_i.\\text{tokens}|}
\]

= Implementation Notes

__Performance Considerations__:

* Use strict evaluation to avoid space leaks in long training runs
* Release tensors promptly to manage GPU memory
* Track tokens (not samples) for proper loss normalization

__Memory Management__:

* Clear optimizer gradients after each update
* Release intermediate tensors explicitly
* Monitor memory usage during long runs

__Numerical Stability__:

* Normalize loss by number of tokens
* Clip gradients if needed (in optimizer)
* Use label smoothing in loss function

= References

This implementation follows the training procedure from:

* "Attention is All You Need" (Vaswani et al., 2017)
* The Annotated Transformer (Rush, 2018)
-}

module Transformer.Training.Loop
  ( -- * Training Configuration
    TrainConfig(..)
  , defaultTrainConfig

    -- * Training Loop
  , runEpoch
  , trainStep

    -- * Multi-Epoch Training
  , trainModel

    -- * Learning Rate Scheduler
  , LRScheduler(..)
  ) where

import GHC.Generics (Generic)
import Control.Monad (when, forM_)
import Control.Monad.IO.Class (liftIO)
import Data.IORef (IORef, newIORef, readIORef, writeIORef, modifyIORef')
import System.CPUTime (getCPUTime)
import Text.Printf (printf)

import Transformer.Model (EncoderDecoder, encoderDecoderForward)
import Transformer.Types
  ( TrainM, runTrainM, mkTrainingEnv, mkInferenceEnv
  , Batch(..)
  , TrainState(..)
  , initialState
  , Tensor
  , updateStep
  , updateTokens
  )
import Transformer.Training.Loss (SimpleLossCompute(..), simpleLossCompute)
import Transformer.Training.Optimizer (OptimizerConfig(..))

--------------------------------------------------------------------------------
-- Learning Rate Scheduler
--------------------------------------------------------------------------------
-- NOTE: SimpleLossCompute and OptimizerConfig are now imported from
-- Transformer.Training.Loss and Transformer.Training.Optimizer respectively

{-| Learning rate scheduler.

Modulates the learning rate over training steps according to the formula:

\[
\\text{lr} = d_{\\text{model}}^{\-0.5} \\cdot \\min(\\text{step}^{\-0.5}, \\text{step} \\cdot \\text{warmup}^{\-1.5})
\]

= Schedule Phases

1. __Warmup__: Linear increase from 0 to peak
   - Steps 1 to @lrsWarmupSteps@
   - \(\\text{lr} \\propto \\text{step}\)

2. __Decay__: Inverse square root decrease
   - Steps after warmup
   - \(\\text{lr} \\propto \\text{step}^{\-0.5}\)

= Field Descriptions

[@lrsDModel@] Model dimension (scales base learning rate)

[@lrsWarmupSteps@] Number of warmup steps (typically 4000)

[@lrsCurrentStep@] Current training step (mutable state)

= Example

@
scheduler <- initScheduler 512 4000
lr1 <- getLR scheduler  -- Step 1: low LR
stepScheduler scheduler
lr2 <- getLR scheduler  -- Step 2: higher LR
@
-}
data LRScheduler = LRScheduler
  { lrsDModel :: Int
    -- ^ Model dimension for scaling
  , lrsWarmupSteps :: Int
    -- ^ Number of warmup steps
  , lrsCurrentStep :: IORef Int
    -- ^ Current step (mutable)
  } deriving (Generic)

--------------------------------------------------------------------------------
-- Training Configuration
--------------------------------------------------------------------------------

{-| Training loop configuration.

Controls behavior of the training loop including gradient accumulation
and logging frequency.

= Field Descriptions

[@tcAccumIter@] Gradient accumulation steps.

  Number of batches to accumulate gradients over before updating parameters.
  Effective batch size = physical_batch_size × accum_iter

  __Examples__:
  - 1: Update after every batch (no accumulation)
  - 4: Accumulate over 4 batches, then update
  - 8: Simulate 8× larger batch size

[@tcLogEvery@] Logging frequency in batches.

  How often to print training progress during "train+log" mode.
  Logs include: loss, tokens/sec, learning rate, step counters.

  __Examples__:
  - 10: Log every 10 batches (frequent, verbose)
  - 40: Log every 40 batches (default, balanced)
  - 100: Log every 100 batches (infrequent, less noise)

= Usage

@
-- Aggressive accumulation, frequent logging
let devConfig = TrainConfig
      { tcAccumIter = 8
      , tcLogEvery = 10
      }

-- Standard training
let trainConfig = TrainConfig
      { tcAccumIter = 4
      , tcLogEvery = 40
      }

-- Large-scale training
let productionConfig = TrainConfig
      { tcAccumIter = 16
      , tcLogEvery = 100
      }
@

= Design Rationale

__Gradient Accumulation__:

Separating physical batch size from effective batch size allows:

* Training large models on limited GPU memory
* Matching batch sizes from papers with different hardware
* Trading compute time for memory efficiency

__Logging Frequency__:

Configurable logging balances:

* Monitoring training progress (more frequent = better visibility)
* Training speed (less frequent = less overhead)
* Log file size (less frequent = smaller logs)
-}
data TrainConfig = TrainConfig
  { tcAccumIter  :: !Int
    -- ^ Gradient accumulation steps
  , tcLogEvery   :: !Int
    -- ^ Log every N batches
  } deriving (Show, Eq, Generic)

{-| Default training configuration.

Provides reasonable defaults for most training scenarios:

* Gradient accumulation: 4 batches
* Logging frequency: Every 40 batches

These values balance memory efficiency, training speed, and monitoring.

= Example

@
-- Use defaults
config <- pure defaultTrainConfig

-- Or customize
let config = defaultTrainConfig { tcAccumIter = 8 }
@
-}
defaultTrainConfig :: TrainConfig
defaultTrainConfig = TrainConfig
  { tcAccumIter = 4
  , tcLogEvery = 40
  }

--------------------------------------------------------------------------------
-- Training Step
--------------------------------------------------------------------------------

{-| Single training step for one batch.

Performs a forward pass through the model and computes the loss.
This function does NOT perform backpropagation or parameter updates -
those are handled by the caller based on training mode.

= Process

1. Extract batch components (src, tgt, masks)
2. Run model forward pass
3. Compute loss using loss computation function
4. Return both scalar loss (for logging) and loss tensor (for backprop)

= Parameters

[@model@] The Transformer model to train

[@batch@] Input batch with source, target, and masks

[@lossCompute@] Loss computation function (generator + criterion)

= Returns

A tuple @(lossValue, lossTensor)@:

* @lossValue@: Scalar loss value for logging/averaging
* @lossTensor@: Loss tensor for gradient computation

= Usage

@
-- Training mode
(loss, lossTensor) <- runTrain $ trainStep model batch lossCompute
liftIO $ backward lossTensor  -- Compute gradients

-- Evaluation mode
(loss, _) <- runTrain $ trainStep model batch lossCompute
-- No backward pass in evaluation
@

= Implementation Note

The function runs in 'TrainM' to access the training environment
(mode, dropout settings). The actual backpropagation happens outside
this function to allow flexible gradient accumulation strategies.
-}
trainStep
  :: EncoderDecoder     -- ^ Model
  -> Batch              -- ^ Input batch
  -> SimpleLossCompute  -- ^ Loss computation
  -> TrainM (Float, Tensor)  -- ^ (loss value, loss tensor)
trainStep model Batch{..} lossCompute = do
  -- Forward pass through model
  -- Requires: src, tgt (decoder input), src_mask, tgt_mask
  case (batchTgt, batchTgtY, batchTgtMask) of
    (Just tgt, Just tgtY, Just tgtMask) -> do
      -- Full forward pass through encoder-decoder
      -- tgt is the decoder input (all but last token)
      output <- encoderDecoderForward model batchSrc tgt batchSrcMask tgtMask

      -- Compute loss using tgtY (the shifted targets for loss labels)
      -- and batchNTokens for normalization
      (lossValue, lossTensor) <- liftIO $
        simpleLossCompute lossCompute output tgtY batchNTokens

      return (lossValue, lossTensor)

    _ -> error "trainStep: batch missing target, target labels, or target mask"

--------------------------------------------------------------------------------
-- Training Epoch
--------------------------------------------------------------------------------

{-| Run a single training epoch.

Processes all batches in the dataset, computing loss and optionally updating
parameters based on the training mode.

= Process Flow

For each batch:

1. __Forward Pass__: Compute model output and loss
2. __Backward Pass__ (train modes only):
   - Compute gradients via backpropagation
   - Accumulate gradients
3. __Optimizer Step__ (every N batches):
   - Update parameters with accumulated gradients
   - Zero gradients for next accumulation cycle
   - Step learning rate scheduler
4. __Logging__ (train+log mode):
   - Report progress every @tcLogEvery@ batches
   - Show loss, throughput, learning rate
5. __State Update__:
   - Increment step counters
   - Track tokens processed

= Parameters

[@model@] The Transformer model to train

[@batches@] List of training/validation batches

[@lossCompute@] Loss computation function

[@optimConfig@] Optimizer hyperparameters

[@trainConfig@] Training loop configuration

[@state@] Current training state (steps, tokens, etc.)

[@mode@] Training mode: "train", "train+log", or "eval"

= Returns

A tuple @(avgLoss, finalState)@:

* @avgLoss@: Average loss per token over the epoch
* @finalState@: Updated training state

= Modes

[@"train"@] Training without detailed logging:
  - Gradient computation and parameter updates
  - Minimal console output

[@"train+log"@] Training with progress logging:
  - Same as "train" plus periodic progress reports
  - Logs every @tcLogEvery@ batches

[@"eval"@] Evaluation mode:
  - Forward pass only, no gradients
  - Dropout disabled
  - Used for validation sets

= Example

@
-- Training epoch with logging
(trainLoss, state') <- runEpoch
  model
  trainBatches
  lossCompute
  optimConfig
  trainConfig
  state
  "train+log"

-- Validation epoch
(validLoss, _) <- runEpoch
  model
  validBatches
  lossCompute
  optimConfig
  trainConfig
  state'
  "eval"

printf "Train Loss: %.2f, Valid Loss: %.2f\\n" trainLoss validLoss
@

= Gradient Accumulation

With @tcAccumIter = 4@:

@
Batch 1: Forward → Backward → Accumulate
Batch 2: Forward → Backward → Accumulate
Batch 3: Forward → Backward → Accumulate
Batch 4: Forward → Backward → Accumulate → Update Parameters → Zero Gradients
Batch 5: Forward → Backward → Accumulate
...
@

= Performance Monitoring

During "train+log", prints:

@
Epoch Step: 41 | Accumulation Step: 10 | Loss: 3.45 | Tokens/Sec: 12500.3 | Learning Rate: 5.2e-4
@

Where:

* __Epoch Step__: Batch index in current epoch
* __Accumulation Step__: Number of optimizer updates
* __Loss__: Normalized loss per token
* __Tokens/Sec__: Training throughput
* __Learning Rate__: Current LR from scheduler
-}
runEpoch
  :: EncoderDecoder      -- ^ Model
  -> [Batch]             -- ^ Data iterator (list of batches)
  -> SimpleLossCompute   -- ^ Loss computation
  -> OptimizerConfig     -- ^ Optimizer config
  -> TrainConfig         -- ^ Training config
  -> TrainState          -- ^ Current state
  -> String              -- ^ Mode: "train", "train+log", "eval"
  -> IO (Float, TrainState)  -- ^ (average loss, updated state)
runEpoch model batches lossCompute _optimConfig _trainConfig@TrainConfig{..} initState mode = do
  -- Determine if we're in training mode
  let isTrainMode = mode == "train" || mode == "train+log"
  let shouldLog = mode == "train+log"

  -- Set up environment based on mode
  let env = if isTrainMode
            then mkTrainingEnv 0.1  -- TODO: Get dropout from config
            else mkInferenceEnv

  -- TODO: Create optimizer and scheduler
  -- For now using placeholders

  -- Accumulator state
  totalLossRef <- newIORef (0.0 :: Float)
  totalTokensRef <- newIORef (0 :: Int)
  stateRef <- newIORef initState
  nAccumRef <- newIORef (0 :: Int)

  -- Timing for throughput calculation
  startTimeRef <- newIORef =<< getCPUTime
  tokensRef <- newIORef (0 :: Int)

  -- Process each batch
  forM_ (zip [0..] batches) $ \(i :: Int, batch) -> do
    -- Forward pass
    (loss, _lossTensor) <- runTrainM env $ trainStep model batch lossCompute

    -- Update statistics
    modifyIORef' totalLossRef (+ (loss * fromIntegral (batchNTokens batch)))
    modifyIORef' totalTokensRef (+ batchNTokens batch)
    modifyIORef' tokensRef (+ batchNTokens batch)

    -- Training mode: backward pass and parameter updates
    when isTrainMode $ do
      -- TODO: Backward pass
      -- lossTensor.backward()

      -- Update training state
      currentState <- readIORef stateRef
      let newState = updateTokens currentState (batchNTokens batch)
      writeIORef stateRef newState

      -- Check if it's time to update parameters
      when (i `mod` tcAccumIter == 0) $ do
        -- TODO: Optimizer step
        -- optimizer.step()
        -- optimizer.zero_grad()

        -- Update accumulation counter
        modifyIORef' nAccumRef (+ 1)

        -- Update global step
        currentState' <- readIORef stateRef
        let newState' = updateStep currentState'
        writeIORef stateRef newState'

        -- TODO: Scheduler step
        -- scheduler.step()

        pure ()

    -- Logging
    when (shouldLog && i `mod` tcLogEvery == 1 && i > 0) $ do
      nAccum <- readIORef nAccumRef
      tokens <- readIORef tokensRef
      startTime <- readIORef startTimeRef
      endTime <- getCPUTime

      let elapsed = fromIntegral (endTime - startTime) / (10 ^ (12 :: Int)) :: Double  -- Convert to seconds
      let tokensPerSec = fromIntegral tokens / elapsed :: Double

      -- TODO: Get learning rate from scheduler
      let lr = 0.001 :: Float  -- Placeholder

      -- Print progress
      printf "Epoch Step: %6d | Accumulation Step: %3d | Loss: %6.2f | Tokens/Sec: %7.1f | Learning Rate: %6.1e\n"
        i
        nAccum
        loss
        tokensPerSec
        lr

      -- Reset timing counters
      newStartTime <- getCPUTime
      writeIORef startTimeRef newStartTime
      writeIORef tokensRef 0

  -- Calculate average loss
  totalLoss <- readIORef totalLossRef
  totalTokens <- readIORef totalTokensRef
  finalState <- readIORef stateRef

  let avgLoss = if totalTokens > 0
                then totalLoss / fromIntegral totalTokens
                else 0.0

  pure (avgLoss, finalState)

--------------------------------------------------------------------------------
-- Multi-Epoch Training
--------------------------------------------------------------------------------

{-| Train the model for multiple epochs.

Orchestrates the complete training loop including training and validation
across multiple epochs.

= Process

For each epoch:

1. __Training Phase__:
   - Run @runEpoch@ in "train+log" mode
   - Update model parameters
   - Track training loss

2. __Validation Phase__:
   - Run @runEpoch@ in "eval" mode
   - No parameter updates
   - Track validation loss

3. __Checkpointing__ (TODO):
   - Save model state
   - Log metrics

= Parameters

[@model@] Initial model to train

[@trainData@] List of training batches per epoch
  - Outer list: epochs
  - Inner list: batches

[@validData@] List of validation batches per epoch
  - Same structure as @trainData@

[@lossCompute@] Loss computation function

[@optimConfig@] Optimizer hyperparameters

[@trainConfig@] Training loop configuration

[@numEpochs@] Number of epochs to train

= Returns

The trained model after all epochs

= Example

@
-- Prepare data for 3 epochs
let trainData = [epoch1Batches, epoch2Batches, epoch3Batches]
let validData = [epoch1Valid, epoch2Valid, epoch3Valid]

-- Train
trainedModel <- trainModel
  model
  trainData
  validData
  lossCompute
  optimConfig
  trainConfig
  3

-- Use trained model
predictions <- runInference trainedModel testData
@

= Data Organization

The training data is organized as a list of epochs to support:

* Different data orderings per epoch (shuffling)
* Dynamic batch sizes or sampling strategies
* Curriculum learning or progressive training

Each epoch can have different batches, but typically they're generated
from the same dataset with different random shuffling.

= State Management

The training state persists across epochs:

* Step counter continues incrementing
* Token counter accumulates
* Learning rate schedule spans all epochs

= Future Enhancements

TODO:

* Model checkpointing after each epoch
* Early stopping based on validation loss
* Best model tracking
* Metrics logging (TensorBoard, Weights & Biases)
* Gradient clipping
* Mixed precision training
-}
trainModel
  :: EncoderDecoder      -- ^ Model to train
  -> [[Batch]]           -- ^ Training data (list of epochs, each epoch is list of batches)
  -> [[Batch]]           -- ^ Validation data
  -> SimpleLossCompute   -- ^ Loss computation
  -> OptimizerConfig     -- ^ Optimizer config
  -> TrainConfig         -- ^ Training config
  -> Int                 -- ^ Number of epochs
  -> IO EncoderDecoder   -- ^ Trained model
trainModel model trainData validData lossCompute optimConfig trainConfig numEpochs = do
  -- Initialize training state
  stateRef <- newIORef initialState

  -- Process each epoch
  forM_ (zip3 [1..numEpochs] trainData validData) $ \(epoch, trainBatches, validBatches) -> do
    putStrLn $ "===== Epoch " ++ show epoch ++ " Training ====="

    -- Training phase
    currentState <- readIORef stateRef
    (trainLoss, newState) <- runEpoch
      model
      trainBatches
      lossCompute
      optimConfig
      trainConfig
      currentState
      "train+log"

    writeIORef stateRef newState

    putStrLn $ "===== Epoch " ++ show epoch ++ " Validation ====="

    -- Validation phase
    (validLoss, _) <- runEpoch
      model
      validBatches
      lossCompute
      optimConfig
      trainConfig
      newState
      "eval"

    -- Report epoch results
    printf "Epoch %d Complete - Train Loss: %.4f, Valid Loss: %.4f\n"
      epoch
      trainLoss
      validLoss

    -- TODO: Checkpointing
    -- saveModel model ("checkpoint_epoch_" ++ show epoch ++ ".pt")

  -- Return trained model
  -- NOTE: In Haskell with hasktorch, we would update the model in-place
  -- via IORefs or similar. For now, returning the input model.
  pure model

--------------------------------------------------------------------------------
-- Implementation Notes
--------------------------------------------------------------------------------

{- $notes

= Differences from Python Implementation

1. __Immutable Model__: Python modifies model in-place; Haskell version
   would use IORefs or StateT for parameter updates.

2. __Explicit Environment__: Training/eval mode passed via 'TrainM' environment
   rather than model state.

3. __Strict Evaluation__: Use strict fields and strict IORef operations
   to avoid space leaks during long training runs.

4. __Type Safety__: Batch structure ensures masks are present when needed.

= Performance Considerations

__Memory Management__:

* Release tensors promptly after each batch
* Use strict evaluation for accumulator variables
* Clear gradients explicitly after optimizer step

__Throughput Optimization__:

* Minimize IO in inner loop (batch processing)
* Use vectorized operations (provided by hasktorch)
* Consider using DataLoader for parallel data loading

__Numerical Stability__:

* Normalize loss by token count (not batch count)
* Use gradient clipping in optimizer if needed
* Monitor for NaN/Inf in losses

= TODOs

Current placeholders that need implementation:

1. __Optimizer Integration__:
   - Create Adam optimizer from config
   - Implement parameter updates
   - Add gradient clipping

2. __Scheduler Integration__:
   - Implement learning rate schedule
   - Update LR after each batch/step
   - Support warmup and decay phases

3. __Backward Pass__:
   - Call tensor.backward() for gradient computation
   - Handle gradient accumulation properly

4. __Checkpointing__:
   - Save model state after each epoch
   - Track best model based on validation loss
   - Support resuming from checkpoint

5. __Batch Structure__:
   - Properly extract tgt_y (shifted targets)
   - Handle padding in loss computation
   - Support different batch formats

6. __Metrics Tracking__:
   - Log to file or tensorboard
   - Track additional metrics (perplexity, BLEU)
   - Visualize learning curves

= References

Algorithm adapted from:

* The Annotated Transformer (Rush, 2018)
* PyTorch implementation: run_epoch function
* "Attention is All You Need" (Vaswani et al., 2017)

-}
