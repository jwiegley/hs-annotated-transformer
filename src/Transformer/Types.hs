{-|
Module      : Transformer.Types
Description : Core types for the Annotated Transformer
Copyright   : (c) Annotated Transformer Contributors, 2025
License     : MIT
Maintainer  :
Stability   : experimental

This module provides the core type definitions for the Haskell implementation
of "The Annotated Transformer" (Vaswani et al., 2017).

The types are designed to be:

* Type-safe: Leverage Haskell's type system to prevent invalid configurations
* Composable: Enable building complex models from simple components
* Pure: Separate pure computation from effects using 'TrainM'
* Well-documented: Each type includes comprehensive documentation

= Typical Usage

@
-- Create a configuration with default values
let config = defaultConfig

-- Or customize specific fields
let customConfig = defaultConfig
    { dModel = 768
    , numHeads = 12
    , numLayers = 12
    }

-- Run training computations in TrainM
runTraining :: TrainM ()
runTraining = do
  env <- ask
  when (training env) $ do
    liftIO $ putStrLn \"Training mode enabled\"
@

-}

module Transformer.Types
  ( -- * Configuration
    TransformerConfig (..)
  , defaultConfig

    -- * Training Environment
  , TrainingEnv (..)
  , mkTrainingEnv
  , mkInferenceEnv

    -- * Training Monad
  , TrainM
  , runTrainM
  , askTrainingEnv
  , isTraining
  , getDropoutProb

    -- * Batch Data
  , Batch (..)
  , mkBatch
  , mkInferenceBatch

    -- * Training State
  , TrainState (..)
  , initialState
  , updateStep
  , updateTokens

    -- * Re-exported from Transformer.Tensor
  , Tensor
  ) where

import Control.Monad.Reader (ReaderT, ask, runReaderT)
import GHC.Generics (Generic)
import Control.DeepSeq (NFData)
import Transformer.Tensor (Tensor)

-- -----------------------------------------------------------------------------
-- Transformer Configuration
-- -----------------------------------------------------------------------------

-- | Configuration parameters for the Transformer model.
--
-- These hyperparameters control the architecture and capacity of the model.
-- The defaults match the base configuration from "Attention is All You Need"
-- (Vaswani et al., 2017).
--
-- === Field Descriptions
--
-- [@dModel@] Dimensionality of the model's hidden representations. All
--   sub-layers (attention, feed-forward) produce outputs of this dimension.
--
-- [@dFF@] Dimensionality of the inner layer in the position-wise feed-forward
--   networks. Typically 4x the model dimension.
--
-- [@numHeads@] Number of parallel attention heads in multi-head attention.
--   Must evenly divide @dModel@ to ensure each head has integer dimension.
--
-- [@numLayers@] Number of encoder and decoder layers to stack. The original
--   paper uses 6 layers for both encoder and decoder.
--
-- [@dropout@] Dropout probability applied to various sub-layers for
--   regularization. Should be in range [0.0, 1.0).
--
-- [@maxLen@] Maximum sequence length the model can handle. Used for
--   pre-computing positional encodings.
--
-- === Invariants
--
-- * @dModel@ must be divisible by @numHeads@
-- * @dropout@ must be in range [0.0, 1.0)
-- * All integer fields must be positive
--
-- === Examples
--
-- @
-- -- Base model configuration (default)
-- baseConfig = defaultConfig
--
-- -- Large model configuration
-- largeConfig = defaultConfig
--   { dModel = 1024
--   , dFF = 4096
--   , numHeads = 16
--   }
--
-- -- Small model for faster training
-- smallConfig = defaultConfig
--   { dModel = 256
--   , dFF = 1024
--   , numHeads = 4
--   , numLayers = 4
--   }
-- @
data TransformerConfig = TransformerConfig
  { dModel     :: !Int
    -- ^ Model dimension (default: 512)
  , dFF        :: !Int
    -- ^ Feed-forward dimension (default: 2048)
  , numHeads   :: !Int
    -- ^ Number of attention heads (default: 8)
  , numLayers  :: !Int
    -- ^ Number of encoder/decoder layers (default: 6)
  , dropout    :: !Float
    -- ^ Dropout probability (default: 0.1)
  , maxLen     :: !Int
    -- ^ Maximum sequence length (default: 5000)
  } deriving stock (Eq, Show, Generic)
    deriving anyclass (NFData)

-- | Default configuration matching the base model from "Attention is All You Need".
--
-- This provides sensible defaults for most translation tasks:
--
-- * Model dimension: 512
-- * Feed-forward dimension: 2048 (4x model dimension)
-- * Attention heads: 8
-- * Layers: 6 (both encoder and decoder)
-- * Dropout: 0.1
-- * Max sequence length: 5000
--
-- === Example
--
-- @
-- config <- pure defaultConfig
-- -- Use as-is or customize specific fields
-- @
defaultConfig :: TransformerConfig
defaultConfig = TransformerConfig
  { dModel    = 512
  , dFF       = 2048
  , numHeads  = 8
  , numLayers = 6
  , dropout   = 0.1
  , maxLen    = 5000
  }

-- -----------------------------------------------------------------------------
-- Training Environment
-- -----------------------------------------------------------------------------

-- | Environment for training and inference computations.
--
-- This environment is accessed via the 'TrainM' monad and provides:
--
-- * Mode flag to distinguish training from inference
-- * Dropout probability for regularization during training
--
-- The environment allows the same model code to behave differently during
-- training (with dropout, gradient computation) vs. inference (deterministic,
-- no dropout).
--
-- === Design Rationale
--
-- Using a Reader environment rather than passing flags explicitly:
--
-- * Reduces boilerplate in function signatures
-- * Makes training mode implicit in the monad context
-- * Allows deep layers to access training state without threading parameters
--
-- === Examples
--
-- @
-- -- Training mode with 10% dropout
-- trainEnv = mkTrainingEnv 0.1
--
-- -- Inference mode (no dropout)
-- inferEnv = mkInferenceEnv
-- @
data TrainingEnv = TrainingEnv
  { training    :: !Bool
    -- ^ Whether we are in training mode (True) or inference mode (False)
  , dropoutProb :: !Float
    -- ^ Dropout probability to apply during training
  } deriving stock (Eq, Show, Generic)
    deriving anyclass (NFData)

-- | Create a training environment with the specified dropout probability.
--
-- Use this when training the model. Dropout will be applied to regularize
-- the network and prevent overfitting.
--
-- === Parameters
--
-- [@prob@] Dropout probability in range [0.0, 1.0). Typical values are 0.1-0.3.
--
-- === Example
--
-- @
-- let env = mkTrainingEnv 0.1
-- result <- runTrainM env trainingComputation
-- @
mkTrainingEnv :: Float -> TrainingEnv
mkTrainingEnv prob = TrainingEnv
  { training = True
  , dropoutProb = prob
  }

-- | Create an inference environment with dropout disabled.
--
-- Use this when evaluating the model or generating predictions. The model
-- will behave deterministically without dropout.
--
-- === Example
--
-- @
-- let env = mkInferenceEnv
-- predictions <- runTrainM env inferenceComputation
-- @
mkInferenceEnv :: TrainingEnv
mkInferenceEnv = TrainingEnv
  { training = False
  , dropoutProb = 0.0
  }

-- -----------------------------------------------------------------------------
-- Training Monad
-- -----------------------------------------------------------------------------

-- | Monad for training and inference computations.
--
-- This is a 'ReaderT' over 'IO' that provides access to the 'TrainingEnv'.
-- It allows pure tensor operations to be interleaved with IO effects
-- (logging, checkpointing, etc.) while maintaining access to training context.
--
-- === Design Rationale
--
-- Using 'ReaderT' over 'IO' rather than a custom monad:
--
-- * Leverages standard mtl type classes (MonadReader, MonadIO)
-- * Composes easily with other monad transformers
-- * Simple and well-understood semantics
--
-- === Type Class Instances
--
-- 'TrainM' is an instance of:
--
-- * 'Functor', 'Applicative', 'Monad' - standard monad operations
-- * 'MonadReader' 'TrainingEnv' - access to training environment
-- * 'MonadIO' - lift IO actions into TrainM
--
-- === Examples
--
-- @
-- -- Access training environment
-- checkMode :: TrainM ()
-- checkMode = do
--   isTrain <- isTraining
--   liftIO $ putStrLn $ "Training mode: " ++ show isTrain
--
-- -- Compose with IO
-- loadData :: TrainM [Example]
-- loadData = liftIO $ readFile "data.txt" >>= parseExamples
-- @
type TrainM = ReaderT TrainingEnv IO

-- | Run a training computation in the given environment.
--
-- This is the primary way to execute 'TrainM' computations. It unwraps
-- the 'ReaderT' and runs the underlying 'IO' action.
--
-- === Parameters
--
-- [@env@] The training environment (created with 'mkTrainingEnv' or 'mkInferenceEnv')
-- [@action@] The computation to run
--
-- === Returns
--
-- The result of the computation in IO
--
-- === Example
--
-- @
-- main :: IO ()
-- main = do
--   let env = mkTrainingEnv 0.1
--   result <- runTrainM env $ do
--     liftIO $ putStrLn \"Starting training...\"
--     trainModel
--   print result
-- @
runTrainM :: TrainingEnv -> TrainM a -> IO a
runTrainM = flip runReaderT

-- | Get the current training environment.
--
-- This provides access to the full environment, including both the training
-- mode flag and dropout probability.
--
-- === Example
--
-- @
-- configureModel :: TrainM Model
-- configureModel = do
--   env <- askTrainingEnv
--   if training env
--     then createTrainingModel (dropoutProb env)
--     else createInferenceModel
-- @
askTrainingEnv :: TrainM TrainingEnv
askTrainingEnv = ask

-- | Check whether we are currently in training mode.
--
-- This is a convenience function for the common pattern of checking
-- the training flag in the environment.
--
-- === Returns
--
-- 'True' if in training mode, 'False' if in inference mode
--
-- === Example
--
-- @
-- applyDropout :: Tensor -> TrainM Tensor
-- applyDropout x = do
--   isTrain <- isTraining
--   if isTrain
--     then dropoutLayer x
--     else pure x
-- @
isTraining :: TrainM Bool
isTraining = training <$> ask

-- | Get the current dropout probability.
--
-- Returns the dropout probability from the environment. This will be 0.0
-- during inference mode.
--
-- === Returns
--
-- Dropout probability in range [0.0, 1.0)
--
-- === Example
--
-- @
-- applyRegularization :: Tensor -> TrainM Tensor
-- applyRegularization x = do
--   prob <- getDropoutProb
--   liftIO $ applyDropoutIO x prob
-- @
getDropoutProb :: TrainM Float
getDropoutProb = dropoutProb <$> ask

-- -----------------------------------------------------------------------------
-- Batch Data
-- -----------------------------------------------------------------------------

-- | A batch of training or inference data.
--
-- Represents a single batch of sequences with associated masks for the
-- Transformer model. Supports both training (with target sequences) and
-- inference (source-only) scenarios.
--
-- === Field Descriptions
--
-- [@batchSrc@] Source sequences tensor of shape [batch_size, src_len]
--
-- [@batchTgt@] Target sequences tensor of shape [batch_size, tgt_len].
--   'Nothing' for inference when targets are not available.
--
-- [@batchSrcMask@] Source padding mask of shape [batch_size, 1, src_len].
--   Masks out padding tokens in the source sequences.
--
-- [@batchTgtMask@] Target mask of shape [batch_size, tgt_len, tgt_len].
--   Combines padding mask and causal (look-ahead) mask. 'Nothing' for
--   inference batches.
--
-- [@batchNTokens@] Total number of non-padding tokens in the batch.
--   Used for loss normalization and throughput calculation.
--
-- === Masking Strategy
--
-- * Source mask: Binary mask where 1 = valid token, 0 = padding
-- * Target mask: Combines padding mask with causal mask to prevent
--   attending to future positions
--
-- === Examples
--
-- @
-- -- Training batch with both source and target
-- trainBatch = mkBatch srcTensor (Just tgtTensor) srcMask (Just tgtMask) 450
--
-- -- Inference batch (source only)
-- inferBatch = mkInferenceBatch srcTensor srcMask
-- @
data Batch = Batch
  { batchSrc      :: !Tensor
    -- ^ Source sequences [batch_size, src_len]
  , batchTgt      :: !(Maybe Tensor)
    -- ^ Target sequences for decoder input [batch_size, tgt_len-1] (all but last token)
  , batchTgtY     :: !(Maybe Tensor)
    -- ^ Target sequences for loss computation [batch_size, tgt_len-1] (all but first token, shifted)
  , batchSrcMask  :: !Tensor
    -- ^ Source padding mask [batch_size, 1, src_len]
  , batchTgtMask  :: !(Maybe Tensor)
    -- ^ Target mask [batch_size, tgt_len-1, tgt_len-1] (Nothing for inference)
  , batchNTokens  :: !Int
    -- ^ Number of non-padding tokens in batch
  } deriving stock (Eq, Show, Generic)
    deriving anyclass (NFData)

-- | Create a training batch with both source and target sequences.
--
-- Use this constructor when you have ground-truth target sequences for
-- training or evaluation.
--
-- === Parameters
--
-- [@src@] Source sequences tensor
-- [@tgt@] Target sequences tensor (Just value)
-- [@srcMask@] Source padding mask
-- [@tgtMask@] Target mask (Just value, combines padding and causal masks)
-- [@nTokens@] Number of non-padding tokens
--
-- === Example
--
-- @
-- batch = mkBatch sourceSeqs (Just targetSeqs) sourceMask (Just targetMask) 512
-- @
mkBatch
  :: Tensor       -- ^ Source sequences
  -> Maybe Tensor -- ^ Target sequences (decoder input, all but last)
  -> Maybe Tensor -- ^ Target Y sequences (loss labels, all but first)
  -> Tensor       -- ^ Source mask
  -> Maybe Tensor -- ^ Target mask
  -> Int          -- ^ Number of tokens
  -> Batch
mkBatch = Batch

-- | Create an inference batch with only source sequences.
--
-- Use this constructor when generating translations or predictions where
-- target sequences are not available.
--
-- === Parameters
--
-- [@src@] Source sequences tensor
-- [@srcMask@] Source padding mask
--
-- === Returns
--
-- A 'Batch' with 'Nothing' for target fields and 0 for token count
--
-- === Example
--
-- @
-- batch = mkInferenceBatch sourceSeqs sourceMask
-- predictions <- model batch
-- @
mkInferenceBatch
  :: Tensor  -- ^ Source sequences
  -> Tensor  -- ^ Source mask
  -> Batch
mkInferenceBatch src srcMask = Batch
  { batchSrc = src
  , batchTgt = Nothing
  , batchTgtY = Nothing
  , batchSrcMask = srcMask
  , batchTgtMask = Nothing
  , batchNTokens = 0
  }

-- -----------------------------------------------------------------------------
-- Training State
-- -----------------------------------------------------------------------------

-- | Training state tracking progress through the training loop.
--
-- Maintains counters for steps, gradient accumulation, samples processed,
-- and tokens seen. Used for logging, learning rate scheduling, and
-- checkpointing.
--
-- === Field Descriptions
--
-- [@step@] Global training step counter. Incremented after each optimizer
--   update (after gradient accumulation).
--
-- [@accumStep@] Gradient accumulation step within current global step.
--   Resets to 0 after optimizer update.
--
-- [@samples@] Total number of training samples (sequences) processed.
--
-- [@tokens@] Total number of tokens processed (excluding padding).
--   Important metric for Transformer training throughput.
--
-- === Usage Pattern
--
-- @
-- -- Start with initial state
-- state = initialState
--
-- -- Update as training progresses
-- state' = updateStep state
-- state'' = updateTokens state' numTokensInBatch
-- @
--
-- === Design Rationale
--
-- Separating @step@ and @accumStep@ allows:
--
-- * Gradient accumulation over multiple batches
-- * Simulating larger batch sizes on limited memory
-- * Accurate learning rate scheduling based on optimizer steps
data TrainState = TrainState
  { step      :: !Int
    -- ^ Global optimizer step count
  , accumStep :: !Int
    -- ^ Current gradient accumulation step
  , samples   :: !Int
    -- ^ Total training samples processed
  , tokens    :: !Int
    -- ^ Total tokens processed (excluding padding)
  } deriving stock (Eq, Show, Generic)
    deriving anyclass (NFData)

-- | Initial training state with all counters at zero.
--
-- Use this to start a fresh training run.
--
-- === Example
--
-- @
-- runTraining :: IO ()
-- runTraining = do
--   let state = initialState
--   finalState <- trainingLoop state
--   print finalState
-- @
initialState :: TrainState
initialState = TrainState
  { step = 0
  , accumStep = 0
  , samples = 0
  , tokens = 0
  }

-- | Increment the global step counter and reset accumulation step.
--
-- Call this after performing an optimizer update (after accumulating
-- gradients over several batches).
--
-- === Parameters
--
-- [@state@] Current training state
--
-- === Returns
--
-- Updated state with incremented @step@ and reset @accumStep@
--
-- === Example
--
-- @
-- -- After gradient accumulation
-- when (accumStep state >= gradAccumSteps) $ do
--   optimizerStep
--   state <- pure $ updateStep state
-- @
updateStep :: TrainState -> TrainState
updateStep state = state
  { step = step state + 1
  , accumStep = 0
  }

-- | Update token and sample counters after processing a batch.
--
-- Call this after each batch forward/backward pass to track training
-- progress and throughput.
--
-- === Parameters
--
-- [@state@] Current training state
-- [@nTokens@] Number of tokens in the current batch
--
-- === Returns
--
-- Updated state with incremented @tokens@, @samples@, and @accumStep@
--
-- === Example
--
-- @
-- processBatch :: TrainState -> Batch -> IO TrainState
-- processBatch state batch = do
--   forwardBackward batch
--   pure $ updateTokens state (batchNTokens batch)
-- @
updateTokens :: TrainState -> Int -> TrainState
updateTokens state nTokens = state
  { accumStep = accumStep state + 1
  , samples = samples state + 1
  , tokens = tokens state + nTokens
  }
