{-# LANGUAGE DeriveGeneric #-}
{-# LANGUAGE RecordWildCards #-}

{-|
Module      : Transformer.Layers.Embedding
Description : Token embedding layer for the Transformer
Copyright   : (c) 2025
License     : MIT
Maintainer  : maintainer@example.com

Token embeddings convert discrete token indices to continuous vector representations.

From the paper (Section 3.4):
"Similarly to other sequence transduction models, we use learned embeddings to
convert the input tokens and output tokens to vectors of dimension d_model.
We also use the usual learned linear transformation and softmax function to
convert the decoder output to predicted next-token probabilities. In our model,
we share the same weight matrix between the two embedding layers and the
pre-softmax linear transformation."

The key innovation is scaling the embeddings by √d_model:

@
  output = embedding_lookup(input) * √d_model
@

== Why Scale by √d_model?

The scaling factor √d_model balances the magnitude of embeddings with positional
encodings. Without this scaling:

* Positional encodings (sine/cosine with values in [-1, 1]) would be dominated
  by randomly initialized embeddings
* The sum of embeddings + positional encodings would be imbalanced
* Gradient flow during training would be unstable

By scaling embeddings by √d_model:

* Embedding magnitudes are increased to match the scale of positional encodings
* The model dimension d_model typically ≈ 512, so √512 ≈ 22.6
* This brings embedding values to a similar range as positional encodings
* The combined input (embeddings + positions) is well-balanced

== Weight Tying

The same weight matrix can be shared between:

1. Input embeddings (encoder/decoder)
2. Output embeddings (decoder)
3. Pre-softmax linear transformation

This reduces parameters and can improve performance, as noted in the paper
and further explored in "Using the Output Embedding to Improve Language Models"
(Press & Wolf, 2017).

== Mathematical Details

Given:

* Vocabulary size V
* Model dimension d_model
* Input token indices x ∈ [0, V)
* Embedding weight matrix W ∈ ℝ^(V × d_model)

The forward pass computes:

@
  lookup = W[x]                    -- Shape: [batch, seq_len, d_model]
  output = lookup * √d_model       -- Scaled embeddings
@

The weight matrix W is learned during training via backpropagation.
-}

module Transformer.Layers.Embedding
  ( -- * Embedding Layer
    Embeddings(..)
  , initEmbeddings
  , embeddingsForward
  ) where

import GHC.Generics (Generic)
import Transformer.Types (Tensor)
import Transformer.Tensor (randn, scale, embeddingLookup)

-- | Token embedding layer
--
-- Converts token indices to dense vectors of dimension d_model.
-- The embeddings are scaled by √d_model as per the paper.
--
-- == Fields
--
-- [@embWeight@] Embedding lookup table with shape [vocab_size, d_model].
--               Each row is the d_model-dimensional embedding for a token.
--
-- [@embDModel@] Model dimension d_model, stored for computing the scaling
--               factor √d_model during the forward pass.
--
-- == Usage
--
-- @
-- -- Initialize embeddings for vocabulary size 1000, model dim 512
-- emb <- initEmbeddings 1000 512
--
-- -- Lookup embeddings for a batch of token sequences
-- let tokenIds = ... -- Tensor of shape [batch, seq_len]
-- let embedded = embeddingsForward emb tokenIds
-- -- Result shape: [batch, seq_len, d_model]
-- @
data Embeddings = Embeddings
  { embWeight :: Tensor   -- ^ Embedding lookup table [vocab_size, d_model]
  , embDModel :: Int      -- ^ Model dimension for scaling
  } deriving (Show, Generic)

-- | Initialize embeddings for vocabulary
--
-- Creates a new embedding layer with random initialization.
--
-- == Parameters
--
-- [@vocabSize@] Size of the vocabulary (number of unique tokens)
--
-- [@dModel@] Model dimension (embedding vector size)
--
-- == Returns
--
-- An 'Embeddings' layer with randomly initialized weights.
--
-- == Implementation Notes
--
-- The embedding matrix is typically initialized from a normal distribution
-- with mean 0 and standard deviation 1/√d_model, or using Xavier/Kaiming
-- initialization. The specific initialization scheme can affect training
-- dynamics.
--
-- == Example
--
-- @
-- -- Create embeddings for 10,000 word vocabulary with 512-dim vectors
-- emb <- initEmbeddings 10000 512
-- @
initEmbeddings :: Int    -- ^ Vocabulary size
               -> Int    -- ^ Model dimension d_model
               -> IO Embeddings
initEmbeddings vocabSize dModel = do
  -- Initialize embedding weight matrix [vocabSize, dModel]
  -- Using standard normal scaled by 1/sqrt(d_model) for stability
  rawWeight <- randn [vocabSize, dModel]
  let scaleFactor = 1.0 / sqrt (fromIntegral dModel)
      weight = scale scaleFactor rawWeight

  return $ Embeddings
    { embWeight = weight
    , embDModel = dModel
    }

-- | Lookup embeddings for token indices and scale by √d_model
--
-- This is the forward pass of the embedding layer.
--
-- == Process
--
-- 1. Look up embedding vectors for each token index
-- 2. Scale the embeddings by √d_model
--
-- == Parameters
--
-- [@emb@] The embedding layer containing weights and model dimension
--
-- [@input@] Tensor of token indices with shape [batch_size, seq_len]
--           Each element is an integer in [0, vocab_size)
--
-- == Returns
--
-- Scaled embedding tensor with shape [batch_size, seq_len, d_model]
--
-- == Mathematical Formula
--
-- @
-- output[i,j,:] = embWeight[input[i,j],:] * √d_model
-- @
--
-- where:
--
-- * i indexes the batch dimension
-- * j indexes the sequence position
-- * The colon : represents all d_model dimensions
--
-- == Example
--
-- @
-- emb <- initEmbeddings 1000 512
-- let tokens = tensorFromList [[1, 42, 7], [99, 3, 15]]  -- [2, 3]
-- let embedded = embeddingsForward emb tokens             -- [2, 3, 512]
-- -- Each token is now a 512-dim vector, scaled by √512 ≈ 22.6
-- @
--
-- == Why This Scaling Matters
--
-- Without √d_model scaling, positional encodings (range [-1, 1]) would be
-- overwhelmed by embedding magnitudes. The scaling ensures:
--
-- * Embeddings and positional encodings have comparable magnitudes
-- * Stable gradient flow during training
-- * Better convergence properties
embeddingsForward :: Embeddings -> Tensor -> Tensor
embeddingsForward Embeddings{..} input =
  -- Embedding lookup and scaling
  -- 1. Use embWeight[input] to lookup embeddings for each token
  -- 2. Scale by sqrt(d_model) as per the paper
  let looked_up = embeddingLookup embWeight input  -- [batch, seq_len, d_model]
      scaleFactor = sqrt (fromIntegral embDModel)
  in scale scaleFactor looked_up
