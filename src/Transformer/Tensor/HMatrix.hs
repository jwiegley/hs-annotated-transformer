{-# LANGUAGE BangPatterns #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE ViewPatterns #-}

{-|
Module      : Transformer.Tensor.HMatrix
Description : HMatrix backend for tensor operations
Copyright   : (c) 2025
License     : MIT
Maintainer  : your-email@example.com
Stability   : experimental

HMatrix backend for tensor operations using BLAS/LAPACK.

This module provides multi-dimensional tensor abstractions backed by hmatrix
for efficient linear algebra operations. It supports 2D, 3D, and 4D tensors
needed for Transformer models with batching and multi-head attention.

= Architecture

The module uses a GADT-style data type to represent tensors of different ranks:

* 'Tensor2D': Standard matrices @[rows, cols]@
* 'Tensor3D': Batched matrices @[batch, rows, cols]@
* 'Tensor4D': Multi-head batched matrices @[batch, heads, rows, cols]@

All operations maintain numerical stability and handle batching correctly.

= Numerical Stability

Key operations use numerically stable algorithms:

* Softmax uses max subtraction: @exp(x - max(x)) / sum(exp(x - max(x)))@
* Layer norm uses Welford's method for variance computation
* All operations avoid unnecessary intermediate allocations

= Performance Characteristics

This backend uses hmatrix, which provides:

* BLAS/LAPACK acceleration for CPU operations
* Cache-friendly dense matrix storage
* Efficient batched operations via explicit loops
* Memory locality for sequential operations

For GPU acceleration, consider the Hasktorch backend instead.

= Usage Example

@
import Transformer.Tensor.HMatrix
import Transformer.Tensor.Class

-- Create random embeddings
embeddings <- randn [512, 768]  -- [seq_len, d_model]

-- Create query, key, value projections
q <- randn [512, 768]
k <- randn [512, 768]
v <- randn [512, 768]

-- Compute attention scores
let scores = matmul q (transpose 0 1 k)  -- [512, 512]

-- Apply softmax
let attnWeights = softmax 1 scores

-- Apply attention to values
let output = matmul attnWeights v
@
-}

module Transformer.Tensor.HMatrix
  ( -- * Tensor Type
    Tensor(..)

    -- * Re-exports from Class
  , TensorBackend(..)
  , Device(..)
  , R
  ) where

import Transformer.Tensor.Class

import Numeric.LinearAlgebra (Matrix, Vector)
import qualified Numeric.LinearAlgebra as LA
import qualified Data.Vector.Storable as VS
import Control.DeepSeq (NFData(..), deepseq)
import GHC.Generics (Generic)
import System.Random (randomRIO)
import Control.Monad (replicateM)

-- -----------------------------------------------------------------------------
-- Tensor Type
-- -----------------------------------------------------------------------------

-- | Multi-dimensional tensor using hmatrix as backend.
--
-- This type represents tensors of rank 2-4, which covers all needs for
-- Transformer architectures:
--
-- * 'Tensor2D': Embeddings, linear layer weights @[rows, cols]@
-- * 'Tensor3D': Batched sequences @[batch, seq_len, d_model]@
-- * 'Tensor4D': Multi-head attention @[batch, heads, seq_len, d_k]@
--
-- All matrices are stored in row-major order and use strict evaluation
-- to avoid space leaks.
data Tensor
  = Tensor2D !(Matrix R)           -- ^ [rows, cols]
  | Tensor3D ![Matrix R]           -- ^ [batch, rows, cols]
  | Tensor4D ![[Matrix R]]         -- ^ [batch, heads, rows, cols]
  deriving (Show, Eq, Generic)

instance NFData Tensor where
  rnf (Tensor2D m) = m `deepseq` ()
  rnf (Tensor3D ms) = ms `deepseq` ()
  rnf (Tensor4D mss) = mss `deepseq` ()

-- -----------------------------------------------------------------------------
-- TensorBackend Instance
-- -----------------------------------------------------------------------------

instance TensorBackend Tensor where
  shape = tensorShape
  size = tensorSize
  zeros = tensorZeros
  ones = tensorOnes
  randn = tensorRandn
  matmul = tensorMatmul
  transpose = tensorTranspose
  softmax = tensorSoftmax
  add = tensorAdd
  scale = tensorScale
  relu = tensorRelu
  layerNorm = tensorLayerNorm
  maskedFill = tensorMaskedFill
  dropout = tensorDropout
  view = tensorView
  cat = tensorCat
  argmax = tensorArgmax
  select = tensorSelect
  item = tensorItem
  fromList2D = tensorFromList2D
  fromList3D = tensorFromList3D
  toList2D = tensorToList2D
  toList3D = tensorToList3D
  -- Additional operations for training
  logSoftmax = tensorLogSoftmax
  sumDim = tensorSumDim
  sumAll = tensorSumAll
  meanAll = tensorMeanAll
  sub = tensorSub
  mul = tensorMul
  tensorLog = tensorLogOp
  tensorExp = tensorExpOp
  neg = tensorNeg
  gather = tensorGather
  oneHot = tensorOneHot
  clamp = tensorClamp
  embeddingLookup = tensorEmbeddingLookup

-- -----------------------------------------------------------------------------
-- Shape Operations
-- -----------------------------------------------------------------------------

-- | Get the shape of a tensor.
--
-- Returns the dimensions as a list of integers.
--
-- >>> tensorShape (tensorZeros [32, 512, 768])
-- [32, 512, 768]
tensorShape :: Tensor -> [Int]
tensorShape (Tensor2D m) = let (r, c) = LA.size m in [r, c]
tensorShape (Tensor3D ms) =
  case ms of
    [] -> [0, 0, 0]
    (m:_) -> let (r, c) = LA.size m in [length ms, r, c]
tensorShape (Tensor4D mss) =
  case mss of
    [] -> [0, 0, 0, 0]
    (ms:_) -> case ms of
      [] -> [length mss, 0, 0, 0]
      (m:_) -> let (r, c) = LA.size m in [length mss, length ms, r, c]

-- | Get the size of a specific dimension.
--
-- Supports negative indexing (e.g., -1 for last dimension).
--
-- >>> tensorSize 0 (tensorZeros [32, 512, 768])
-- 32
-- >>> tensorSize (-1) (tensorZeros [32, 512, 768])
-- 768
tensorSize :: Int -> Tensor -> Int
tensorSize dim t =
  let s = tensorShape t
      normDim = if dim < 0 then length s + dim else dim
  in if normDim >= 0 && normDim < length s
     then s !! normDim
     else error $ "tensorSize: dimension " ++ show dim ++ " out of range for shape " ++ show s

-- | Get the rank (number of dimensions) of a tensor.
rankOf :: Tensor -> Int
rankOf (Tensor2D _) = 2
rankOf (Tensor3D _) = 3
rankOf (Tensor4D _) = 4

-- -----------------------------------------------------------------------------
-- Tensor Creation
-- -----------------------------------------------------------------------------

-- | Create a tensor filled with zeros.
--
-- Supports 2D, 3D, and 4D tensors. The shape determines the tensor rank:
--
-- * @[m, n]@ → 'Tensor2D' of size m×n
-- * @[b, m, n]@ → 'Tensor3D' with b matrices of size m×n
-- * @[b, h, m, n]@ → 'Tensor4D' with b×h matrices of size m×n
--
-- ==== __Examples__
--
-- >>> tensorShape $ tensorZeros [10, 20]
-- [10, 20]
--
-- >>> tensorShape $ tensorZeros [32, 8, 64, 64]
-- [32, 8, 64, 64]
tensorZeros :: [Int] -> Tensor
tensorZeros [m, n] = Tensor2D $ LA.konst 0 (m, n)
tensorZeros [b, m, n] = Tensor3D $ replicate b $ LA.konst 0 (m, n)
tensorZeros [b, h, m, n] = Tensor4D $ replicate b $ replicate h $ LA.konst 0 (m, n)
tensorZeros dims = error $ "tensorZeros: unsupported dimensions " ++ show dims

-- | Create a tensor filled with ones.
--
-- >>> tensorShape $ tensorOnes [5, 5]
-- [5, 5]
tensorOnes :: [Int] -> Tensor
tensorOnes [m, n] = Tensor2D $ LA.konst 1 (m, n)
tensorOnes [b, m, n] = Tensor3D $ replicate b $ LA.konst 1 (m, n)
tensorOnes [b, h, m, n] = Tensor4D $ replicate b $ replicate h $ LA.konst 1 (m, n)
tensorOnes dims = error $ "tensorOnes: unsupported dimensions " ++ show dims

-- | Create a tensor with random values from standard normal distribution.
--
-- Uses Box-Muller transform for generating normal random values with
-- mean 0 and standard deviation 1.
--
-- ==== __Examples__
--
-- @
-- -- Create random embeddings
-- embeddings <- tensorRandn [10000, 512]
--
-- -- Create random weight matrix for linear layer
-- weights <- tensorRandn [512, 2048]
-- @
tensorRandn :: [Int] -> IO Tensor
tensorRandn [m, n] = Tensor2D <$> randnMatrix m n
tensorRandn [b, m, n] = Tensor3D <$> replicateM b (randnMatrix m n)
tensorRandn [b, h, m, n] = Tensor4D <$> replicateM b (replicateM h (randnMatrix m n))
tensorRandn dims = error $ "tensorRandn: unsupported dimensions " ++ show dims

-- | Helper to create a matrix with random normal values.
--
-- Uses Box-Muller transform for normal distribution.
randnMatrix :: Int -> Int -> IO (Matrix R)
randnMatrix m n = do
  -- Box-Muller transform for normal distribution
  values <- replicateM (m * n) $ do
    u1 <- randomRIO (0.0, 1.0)
    u2 <- randomRIO (0.0, 1.0)
    let r = sqrt (-2.0 * log u1)
        theta = 2.0 * pi * u2
    return $ r * cos theta
  return $ LA.reshape n $ LA.fromList values

-- -----------------------------------------------------------------------------
-- Matrix Operations
-- -----------------------------------------------------------------------------

-- | Matrix multiplication with proper batching support.
--
-- Handles different tensor ranks appropriately:
--
-- * 2D × 2D: Standard matrix multiplication
-- * 3D × 3D: Batched matrix multiplication (batch dims must match)
-- * 4D × 4D: Multi-head batched multiplication (batch and head dims must match)
-- * 2D × 3D: Broadcasts 2D across batch dimension
--
-- For matrices A (m×k) and B (k×n), computes C (m×n):
--
-- \[ C_{ij} = \sum_{p=1}^{k} A_{ip} B_{pj} \]
--
-- ==== __Examples__
--
-- @
-- -- Standard matrix multiplication
-- a <- tensorRandn [100, 64]
-- b <- tensorRandn [64, 128]
-- let c = tensorMatmul a b  -- [100, 128]
--
-- -- Batched multiplication
-- qa <- tensorRandn [32, 512, 64]  -- [batch, seq, d_k]
-- kb <- tensorRandn [32, 64, 512]  -- [batch, d_k, seq] (transposed)
-- let scores = tensorMatmul qa kb  -- [32, 512, 512]
-- @
tensorMatmul :: Tensor -> Tensor -> Tensor
tensorMatmul (Tensor2D a) (Tensor2D b) = Tensor2D $ a LA.<> b

-- 3D × 3D: batched matrix multiplication
tensorMatmul (Tensor3D as) (Tensor3D bs)
  | length as == length bs = Tensor3D $ zipWith (LA.<>) as bs
  | otherwise = error $ "tensorMatmul: batch dimension mismatch: "
                     ++ show (length as) ++ " vs " ++ show (length bs)

-- 4D × 4D: multi-head batched matrix multiplication
tensorMatmul (Tensor4D ass) (Tensor4D bss)
  | length ass == length bss &&
    (not (null ass) && not (null bss) && length (head ass) == length (head bss)) =
      Tensor4D $ zipWith (zipWith (LA.<>)) ass bss
  | otherwise = error "tensorMatmul: batch or head dimension mismatch"

-- 2D × 3D: broadcast 2D across batch
tensorMatmul (Tensor2D a) (Tensor3D bs) = Tensor3D $ map (a LA.<>) bs

-- 3D × 2D: each batch element multiplied by 2D
tensorMatmul (Tensor3D as) (Tensor2D b) = Tensor3D $ map (LA.<> b) as

tensorMatmul t1 t2 = error $ "tensorMatmul: unsupported tensor combination: "
                    ++ show (rankOf t1) ++ "D × " ++ show (rankOf t2) ++ "D"

-- | Transpose operation for different tensor ranks.
--
-- For 2D tensors (matrices), performs standard matrix transpose:
--
-- * @tensorTranspose 0 1 mat@ swaps rows and columns
--
-- For 3D tensors:
--
-- * @tensorTranspose 0 1@ swaps batch and rows
-- * @tensorTranspose 1 2@ transposes each matrix in the batch
-- * @tensorTranspose 0 2@ swaps batch and columns
--
-- For 4D tensors, swaps the specified dimensions.
--
-- Supports negative indexing (e.g., -1 for last dimension, -2 for second-to-last).
--
-- ==== __Examples__
--
-- @
-- -- Transpose a matrix
-- m <- tensorRandn [100, 64]
-- let mt = tensorTranspose 0 1 m  -- [64, 100]
-- let mt = tensorTranspose (-2) (-1) m  -- Same as above
--
-- -- Transpose batched matrices
-- batch <- tensorRandn [32, 512, 64]
-- let batchT = tensorTranspose 1 2 batch  -- [32, 64, 512]
-- let batchT = tensorTranspose (-2) (-1) batch  -- Same as above
-- @
tensorTranspose :: Int -> Int -> Tensor -> Tensor
tensorTranspose dim0 dim1 t =
  let rank = rankOf t
      -- Normalize negative indices
      normDim d = if d < 0 then rank + d else d
      d0 = normDim dim0
      d1 = normDim dim1
  in transpose' d0 d1 t

-- | Internal transpose with normalized dimensions
transpose' :: Int -> Int -> Tensor -> Tensor
-- 2D tensor
transpose' 0 1 (Tensor2D m) = Tensor2D $ LA.tr m
transpose' 1 0 t@(Tensor2D _) = transpose' 0 1 t

-- 3D tensor
transpose' 1 2 (Tensor3D ms) = Tensor3D $ map LA.tr ms
transpose' 2 1 t@(Tensor3D _) = transpose' 1 2 t

transpose' 0 1 (Tensor3D _ms) =
  -- Swap batch and row dimensions: [B, M, N] -> [M, B, N]
  -- TODO: Implement proper 3D transpose
  error "transpose dimensions 0 1 for 3D tensors: not yet implemented"
transpose' 1 0 t@(Tensor3D _) = transpose' 0 1 t

-- 4D tensor
transpose' 2 3 (Tensor4D mss) = Tensor4D $ map (map LA.tr) mss
transpose' 3 2 t@(Tensor4D _) = transpose' 2 3 t

transpose' 0 1 (Tensor4D mss) =
  -- Swap batch and heads: [B, H, M, N] -> [H, B, M, N]
  if null mss then Tensor4D []
  else Tensor4D $ map (\h -> map (!! h) mss) [0 .. length (head mss) - 1]
transpose' 1 0 t@(Tensor4D _) = transpose' 0 1 t

transpose' 1 2 (Tensor4D mss) =
  -- Swap heads and rows: [B, H, M, N] -> [B, M, H, N]
  -- This requires restructuring the nested lists
  Tensor4D $ map transposeHeadsRows mss
  where
    transposeHeadsRows :: [Matrix R] -> [Matrix R]
    transposeHeadsRows heads =
      if null heads then []
      else
        let h = length heads
            (m, _n) = LA.size (head heads)
        in [ LA.fromRows [LA.toRows (heads !! hi) !! ri | hi <- [0..h-1]]
           | ri <- [0..m-1]
           ]
transpose' 2 1 t@(Tensor4D _) = transpose' 1 2 t

transpose' dim0 dim1 t =
  error $ "tensorTranspose: unsupported dimensions " ++ show (dim0, dim1)
       ++ " for rank " ++ show (rankOf t)

-- -----------------------------------------------------------------------------
-- Activation Functions
-- -----------------------------------------------------------------------------

-- | Softmax function with numerical stability.
--
-- Applies softmax along the specified dimension. Uses the numerically stable
-- formulation:
--
-- \[ \text{softmax}(x_i) = \frac{e^{x_i - \max(x)}}{\sum_j e^{x_j - \max(x)}} \]
--
-- Subtracting the maximum prevents overflow in the exponential.
--
-- Supports negative indexing (e.g., -1 for last dimension).
--
-- ==== __Examples__
--
-- @
-- -- Apply softmax to attention scores
-- scores <- tensorRandn [32, 512, 512]  -- [batch, query, key]
-- let attnWeights = tensorSoftmax 2 scores    -- Softmax over keys
-- let attnWeights = tensorSoftmax (-1) scores -- Same as above
-- @
tensorSoftmax :: Int -> Tensor -> Tensor
tensorSoftmax dim t =
  let rank = rankOf t
      normDim = if dim < 0 then rank + dim else dim
  in softmax' normDim t

-- | Internal softmax with normalized dimension
softmax' :: Int -> Tensor -> Tensor
softmax' dim (Tensor2D m) =
  Tensor2D $ case dim of
    0 -> LA.fromColumns $ map softmaxVector $ LA.toColumns m
    1 -> LA.fromRows $ map softmaxVector $ LA.toRows m
    _ -> error $ "tensorSoftmax: invalid dimension " ++ show dim ++ " for 2D tensor"

softmax' 2 (Tensor3D ms) = Tensor3D $ map applySoftmaxRows ms
  where
    applySoftmaxRows mat = LA.fromRows $ map softmaxVector $ LA.toRows mat

softmax' 1 (Tensor3D ms) = Tensor3D $ map applySoftmaxCols ms
  where
    applySoftmaxCols mat = LA.fromColumns $ map softmaxVector $ LA.toColumns mat

softmax' dim (Tensor4D mss) = Tensor4D $ map (map applySoftmax) mss
  where
    applySoftmax mat = case dim of
      2 -> LA.fromColumns $ map softmaxVector $ LA.toColumns mat
      3 -> LA.fromRows $ map softmaxVector $ LA.toRows mat
      _ -> error $ "tensorSoftmax: invalid dimension " ++ show dim ++ " for 4D tensor"

softmax' dim t = error $ "tensorSoftmax: unsupported dimension " ++ show dim
                     ++ " for rank " ++ show (rankOf t)

-- | Numerically stable softmax for a single vector.
--
-- Uses max subtraction to prevent overflow:
-- softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
softmaxVector :: Vector R -> Vector R
softmaxVector v =
  let maxVal = VS.maximum v
      shifted = VS.map (\x -> x - maxVal) v
      exps = VS.map exp shifted
      sumExp = VS.sum exps
  in VS.map (/ sumExp) exps

-- | Rectified Linear Unit activation function.
--
-- Applies ReLU element-wise: @relu(x) = max(0, x)@
--
-- ==== __Examples__
--
-- @
-- x <- tensorRandn [512, 2048]
-- let activated = tensorRelu x
-- @
tensorRelu :: Tensor -> Tensor
tensorRelu (Tensor2D m) = Tensor2D $ LA.cmap (max 0) m
tensorRelu (Tensor3D ms) = Tensor3D $ map (LA.cmap (max 0)) ms
tensorRelu (Tensor4D mss) = Tensor4D $ map (map (LA.cmap (max 0))) mss

-- -----------------------------------------------------------------------------
-- Element-wise Operations
-- -----------------------------------------------------------------------------

-- | Element-wise addition with broadcasting.
--
-- Supports adding tensors of different ranks where trailing dimensions match.
-- This enables bias addition in linear layers: [batch, seq, d] + [d, 1] -> [batch, seq, d]
--
-- Used for residual connections:
--
-- @
-- let output = tensorAdd input (attentionBlock input)
-- @
tensorAdd :: Tensor -> Tensor -> Tensor
tensorAdd (Tensor2D a) (Tensor2D b)
  -- Handle bias broadcasting: [seq, d] + [d, 1] -> [seq, d]
  | LA.cols b == 1 && LA.rows a == LA.cols a && LA.rows b == LA.cols a =
      -- b is a column vector [d, 1], a is [seq, d]
      -- Broadcast b as a row vector across each row of a
      let bRow = LA.flatten b  -- [d]
          aRows = LA.toRows a
          added = map (VS.zipWith (+) bRow) aRows
      in Tensor2D $ LA.fromRows added
  | LA.cols b == 1 && LA.rows b == LA.cols a =
      -- More general case: a is [seq, d], b is [d, 1]
      let bRow = LA.flatten b  -- [d]
          aRows = LA.toRows a
          added = map (VS.zipWith (+) bRow) aRows
      in Tensor2D $ LA.fromRows added
  | otherwise = Tensor2D $ a + b
tensorAdd (Tensor3D as) (Tensor3D bs) = Tensor3D $ zipWith (+) as bs
tensorAdd (Tensor4D ass) (Tensor4D bss) = Tensor4D $ zipWith (zipWith (+)) ass bss
-- Broadcasting: 3D + 2D -> 3D (broadcast 2D across first dimension)
tensorAdd (Tensor3D as) (Tensor2D b)
  -- Handle column vector bias [d, 1] added to each [seq, d] matrix in 3D tensor
  | LA.cols b == 1 =
      let bRow = LA.flatten b  -- [d]
          addBias m = LA.fromRows $ map (VS.zipWith (+) bRow) (LA.toRows m)
      in Tensor3D $ map addBias as
  | otherwise =
      -- Normal case: b is [seq, d] or similar, broadcast across batch
      Tensor3D $ map (+ b) as
tensorAdd (Tensor2D a) (Tensor3D bs) = tensorAdd (Tensor3D bs) (Tensor2D a)
-- Broadcasting: 4D + 2D -> 4D (broadcast 2D across first two dimensions)
tensorAdd (Tensor4D ass) (Tensor2D b)
  | LA.cols b == 1 =
      let bRow = LA.flatten b
          addBias m = LA.fromRows $ map (VS.zipWith (+) bRow) (LA.toRows m)
      in Tensor4D $ map (map addBias) ass
  | otherwise =
      Tensor4D $ map (map (+ b)) ass
tensorAdd (Tensor2D a) (Tensor4D bss) = tensorAdd (Tensor4D bss) (Tensor2D a)
tensorAdd t1 t2 = error $ "tensorAdd: shape mismatch " ++ show (tensorShape t1) ++ " vs " ++ show (tensorShape t2)

-- | Scalar multiplication.
--
-- Multiplies every element by the scalar.
--
-- @
-- let scaled = tensorScale 2.0 x  -- x * 2.0
-- @
--
-- Used for attention scaling:
--
-- @
-- let scaled_scores = tensorScale (1.0 / sqrt d_k) scores
-- @
tensorScale :: R -> Tensor -> Tensor
tensorScale s (Tensor2D m) = Tensor2D $ LA.cmap (* s) m
tensorScale s (Tensor3D ms) = Tensor3D $ map (LA.cmap (* s)) ms
tensorScale s (Tensor4D mss) = Tensor4D $ map (map (LA.cmap (* s))) mss

-- -----------------------------------------------------------------------------
-- Normalization
-- -----------------------------------------------------------------------------

-- | Layer normalization.
--
-- Normalizes activations across the feature dimension for each example:
--
-- \[ \text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \]
--
-- where μ is the mean and σ² is the variance.
--
-- Uses Welford's online algorithm for numerical stability when computing
-- variance.
--
-- ==== __Examples__
--
-- @
-- x <- tensorRandn [512, 768]
-- let normalized = tensorLayerNorm x 1e-5
-- @
--
-- Note: This is the core normalization. Full LayerNorm includes learnable
-- scale and bias parameters applied after this operation.
tensorLayerNorm :: Tensor -> R -> Tensor
tensorLayerNorm (Tensor2D x) eps =
  Tensor2D $ LA.fromRows $ map normalizeRow (LA.toRows x)
  where
    normalizeRow row =
      let (mean, var) = welfordVariance row
          std = sqrt (var + eps)
      in VS.map (\xi -> (xi - mean) / std) row

tensorLayerNorm (Tensor3D xs) eps =
  Tensor3D $ map (\x -> extractMatrix2D $ tensorLayerNorm (Tensor2D x) eps) xs
  where
    extractMatrix2D (Tensor2D m) = m
    extractMatrix2D _ = error "tensorLayerNorm: internal error"

tensorLayerNorm t _ = error $ "tensorLayerNorm: unsupported tensor rank " ++ show (rankOf t)

-- | Welford's online algorithm for mean and variance.
--
-- Numerically stable computation of variance in a single pass.
-- This method avoids catastrophic cancellation that can occur with
-- the naive two-pass algorithm.
welfordVariance :: Vector R -> (R, R)
welfordVariance v =
  let n = VS.length v
      (_, mean, m2) = VS.foldl' update (0 :: Int, 0, 0) v
      variance = if n < 2 then 0 else m2 / fromIntegral n
  in (mean, variance)
  where
    update (!count, !mean, !m2) x =
      let count' = count + 1
          delta = x - mean
          mean' = mean + delta / fromIntegral count'
          delta2 = x - mean'
          m2' = m2 + delta * delta2
      in (count', mean', m2')

-- -----------------------------------------------------------------------------
-- Masking Operations
-- -----------------------------------------------------------------------------

-- | Fill tensor values where mask is True (non-zero).
--
-- Sets elements to the fill value where the mask is non-zero.
-- Essential for attention masking in transformers.
--
-- ==== __Examples__
--
-- @
-- -- Create causal attention mask
-- let mask = subsequentMask 512
--
-- -- Fill masked positions with large negative value
-- scores <- tensorRandn [32, 512, 512]
-- let maskedScores = tensorMaskedFill mask (-1e9) scores
-- @
tensorMaskedFill :: Tensor -> R -> Tensor -> Tensor
tensorMaskedFill (Tensor2D mask) val (Tensor2D t) =
  let (rows, cols) = LA.size mask
      result = [[ if mask `LA.atIndex` (i, j) /= 0 then val else t `LA.atIndex` (i, j)
                 | j <- [0..cols-1] ]
               | i <- [0..rows-1] ]
  in Tensor2D $ LA.fromLists result

tensorMaskedFill (Tensor3D masks) val (Tensor3D ts) =
  Tensor3D $ zipWith fillOne masks ts
  where
    fillOne mask t =
      let (rows, cols) = LA.size mask
          result = [[ if mask `LA.atIndex` (i, j) /= 0 then val else t `LA.atIndex` (i, j)
                     | j <- [0..cols-1] ]
                   | i <- [0..rows-1] ]
      in LA.fromLists result

tensorMaskedFill (Tensor4D maskss) val (Tensor4D tss) =
  Tensor4D $ zipWith (zipWith fillOne) maskss tss
  where
    fillOne mask t =
      let (rows, cols) = LA.size mask
          result = [[ if mask `LA.atIndex` (i, j) /= 0 then val else t `LA.atIndex` (i, j)
                     | j <- [0..cols-1] ]
                   | i <- [0..rows-1] ]
      in LA.fromLists result

-- Broadcasting: 3D mask [batch, 1, seq] -> 4D tensor [batch, heads, seq, seq]
-- The mask is broadcast over the heads dimension
tensorMaskedFill (Tensor3D masks) val (Tensor4D tss) =
  Tensor4D $ zipWith applyMaskToHeads masks tss
  where
    applyMaskToHeads :: Matrix R -> [Matrix R] -> [Matrix R]
    applyMaskToHeads mask heads =
      -- mask is [1, seq] or [seq, seq], tensor head is [seq, seq]
      -- Broadcast mask over all heads
      map (applyMask mask) heads

    applyMask :: Matrix R -> Matrix R -> Matrix R
    applyMask mask t =
      let (maskRows, maskCols) = LA.size mask
          (tRows, tCols) = LA.size t
      in if maskRows == 1
         -- mask is [1, seq], broadcast to each row
         then let maskRow = LA.flatten mask
                  result = [[ if maskRow `VS.unsafeIndex` j /= 0
                              then val
                              else t `LA.atIndex` (i, j)
                            | j <- [0..tCols-1] ]
                           | i <- [0..tRows-1] ]
              in LA.fromLists result
         -- mask is [seq, seq]
         else let result = [[ if mask `LA.atIndex` (i, j) /= 0
                              then val
                              else t `LA.atIndex` (i, j)
                            | j <- [0..tCols-1] ]
                           | i <- [0..maskRows-1] ]
              in LA.fromLists result

tensorMaskedFill mask _ t =
  error $ "tensorMaskedFill: shape mismatch between mask " ++ show (tensorShape mask)
       ++ " and tensor " ++ show (tensorShape t)

-- -----------------------------------------------------------------------------
-- Regularization
-- -----------------------------------------------------------------------------

-- | Dropout regularization.
--
-- During training, randomly zeros elements with probability @p@ and scales
-- the remaining elements by @1/(1-p)@ to maintain the expected value.
--
-- __Note:__ This implementation always applies dropout (training mode).
-- For production use, add a training flag.
--
-- ==== __Examples__
--
-- @
-- x <- tensorRandn [512, 768]
-- xDropped <- tensorDropout 0.1 x  -- 10% dropout rate
-- @
tensorDropout :: Float -> Tensor -> IO Tensor
tensorDropout p t | p <= 0 = pure t
                  | p >= 1 = pure $ tensorScale 0 t
                  | otherwise = do
  let scaleFactor = 1 / (1 - realToFrac p)
  mask <- randomMask p (tensorShape t)
  pure $ tensorScale scaleFactor $ tensorMul t mask

-- | Element-wise multiplication (for dropout mask).
tensorMul :: Tensor -> Tensor -> Tensor
tensorMul (Tensor2D a) (Tensor2D b) = Tensor2D $ a * b
tensorMul (Tensor3D as) (Tensor3D bs) = Tensor3D $ zipWith (*) as bs
tensorMul (Tensor4D ass) (Tensor4D bss) = Tensor4D $ zipWith (zipWith (*)) ass bss
tensorMul t1 t2 = error $ "tensorMul: shape mismatch " ++ show (tensorShape t1) ++ " vs " ++ show (tensorShape t2)

-- | Create a random binary mask for dropout.
randomMask :: Float -> [Int] -> IO Tensor
randomMask p dims = do
  let genBinary = do
        r <- randomRIO (0.0, 1.0) :: IO Float
        return $ if r > p then 1.0 else 0.0

  case dims of
    [m, n] -> do
      values <- replicateM (m * n) genBinary
      return $ Tensor2D $ LA.reshape n $ LA.fromList values

    [b, m, n] -> do
      matrices <- replicateM b $ do
        values <- replicateM (m * n) genBinary
        return $ LA.reshape n $ LA.fromList values
      return $ Tensor3D matrices

    [b, h, m, n] -> do
      batch <- replicateM b $ replicateM h $ do
        values <- replicateM (m * n) genBinary
        return $ LA.reshape n $ LA.fromList values
      return $ Tensor4D batch

    _ -> error $ "randomMask: unsupported dimensions " ++ show dims

-- -----------------------------------------------------------------------------
-- Shape Manipulation
-- -----------------------------------------------------------------------------

-- | Reshape tensor to new dimensions.
--
-- The total number of elements must remain constant.
--
-- ==== __Examples__
--
-- >>> tensorShape $ tensorView [40, 30] (tensorZeros [10, 120])
-- [40, 30]
tensorView :: [Int] -> Tensor -> Tensor
tensorView [m', n'] (Tensor2D m) =
  let (rows, cols) = LA.size m
      flat = LA.flatten m
  in if rows * cols == m' * n'
     then Tensor2D $ LA.reshape n' flat
     else error $ "tensorView: incompatible shapes " ++ show [rows, cols]
               ++ " -> " ++ show [m', n']

-- Reshape 3D to 4D: [batch, seq, d_model] -> [batch, seq, heads, head_dim]
tensorView [b', s', h', d'] (Tensor3D ms)
  | length ms == b' =
      let (s, dModel) = if null ms then (0, 0) else LA.size (head ms)
      in if s == s' && dModel == h' * d'
         then Tensor4D $ map (\m -> reshapeMatrixTo4D h' d' m) ms
         else error $ "tensorView: incompatible shapes for 3D->4D"
  | otherwise = error $ "tensorView: batch size mismatch"
  where
    reshapeMatrixTo4D :: Int -> Int -> Matrix R -> [Matrix R]
    reshapeMatrixTo4D heads headDim mat =
      let rows = LA.toRows mat
      in [ LA.fromRows $ map (chunkRow hi) rows | hi <- [0..heads-1] ]
      where
        chunkRow headIdx row =
          let chunks = chunksOfVector headDim row
          in chunks !! headIdx
        chunksOfVector :: Int -> Vector R -> [Vector R]
        chunksOfVector n vec =
          let len = VS.length vec
              numChunks = len `div` n
          in [ VS.slice (i * n) n vec | i <- [0..numChunks-1] ]

-- Reshape 4D to 3D: [batch, heads, seq, head_dim] -> [batch, seq, d_model]
tensorView [b', s', d'] (Tensor4D mss)
  | length mss == b' =
      Tensor3D $ map combineHeadMatrices mss
  | otherwise = error $ "tensorView: batch size mismatch"
  where
    combineHeadMatrices :: [Matrix R] -> Matrix R
    combineHeadMatrices heads =
      if null heads then LA.konst 0 (0, 0)
      else
        let (seqLen, headDim) = LA.size (head heads)
            numHeads = length heads
        in if seqLen /= s' || numHeads * headDim /= d'
           then error $ "tensorView: incompatible shapes for 4D->3D"
           else LA.fromRows
                  [ VS.concat [LA.toRows h !! r | h <- heads]
                  | r <- [0..seqLen-1]
                  ]

tensorView dims t = error $ "tensorView: not yet implemented for target shape " ++ show dims
                         ++ " from rank " ++ show (rankOf t)

-- | Concatenate tensors along a dimension.
--
-- All tensors must have the same shape except in the concatenation dimension.
tensorCat :: Int -> [Tensor] -> Tensor
tensorCat 0 ts@(Tensor2D _ : _) =
  Tensor2D $ LA.fromRows $ concatMap (LA.toRows . extract2D) ts
  where extract2D (Tensor2D m) = m
        extract2D _ = error "tensorCat: mixed tensor ranks"

tensorCat 1 ts@(Tensor2D _ : _) =
  Tensor2D $ LA.fromColumns $ concatMap (LA.toColumns . extract2D) ts
  where extract2D (Tensor2D m) = m
        extract2D _ = error "tensorCat: mixed tensor ranks"

tensorCat 0 ts@(Tensor3D _ : _) =
  Tensor3D $ concatMap extract3D ts
  where extract3D (Tensor3D ms) = ms
        extract3D _ = error "tensorCat: mixed tensor ranks"

tensorCat dim ts = error $ "tensorCat: unsupported dimension " ++ show dim
                  ++ " for tensor rank " ++ show (rankOf (head ts))

-- -----------------------------------------------------------------------------
-- Reduction Operations
-- -----------------------------------------------------------------------------

-- | Find the index of the maximum value along a dimension.
--
-- Returns a tensor of indices where the maximum values occur.
--
-- >>> tensorArgmax (-1) (tensorFromList2D [[1, 3, 2], [5, 4, 6]])
-- Tensor2D with values [1, 2]  -- max is at index 1 in first row, index 2 in second row
tensorArgmax :: Int -> Tensor -> Tensor
tensorArgmax dim t =
  let rank = rankOf t
      normDim = if dim < 0 then rank + dim else dim
  in argmax' normDim t

-- | Internal argmax with normalized dimension
argmax' :: Int -> Tensor -> Tensor
argmax' 1 (Tensor2D m) =
  -- Find argmax along each row (dim 1)
  let indices = map (fromIntegral . VS.maxIndex) (LA.toRows m)
  in tensorFromList2D [indices]

argmax' 2 (Tensor3D ms) =
  -- Find argmax along last dimension for each matrix in batch
  Tensor3D $ map (\m -> LA.fromRows [VS.fromList $ map (fromIntegral . VS.maxIndex) (LA.toRows m)]) ms

argmax' dim t = error $ "tensorArgmax: unsupported dimension " ++ show dim
                     ++ " for rank " ++ show (rankOf t)

-- | Extract a scalar value from a single-element tensor.
--
-- Useful for getting scalar results from operations.
tensorItem :: Tensor -> R
tensorItem (Tensor2D m)
  | LA.size m == (1, 1) = m LA.! 0 LA.! 0
  | otherwise = error $ "tensorItem: tensor must have exactly one element, got shape " ++ show (LA.size m)
tensorItem t = error $ "tensorItem: expected 2D tensor with one element, got " ++ show (rankOf t) ++ "D"

-- | Select elements along a dimension at a specific index.
--
-- >>> tensorSelect 1 0 (tensorFromList2D [[1, 2, 3], [4, 5, 6]])
-- tensorFromList2D [[1, 4]]  -- First column
tensorSelect :: Int -> Int -> Tensor -> Tensor
tensorSelect dim idx t =
  let rank = rankOf t
      normDim = if dim < 0 then rank + dim else dim
      normIdx = if idx < 0 then tensorSize normDim t + idx else idx
  in select' normDim normIdx t

-- | Internal select with normalized dimension and index
select' :: Int -> Int -> Tensor -> Tensor
select' 1 idx (Tensor2D m) =
  -- Select a specific row
  if idx >= 0 && idx < fst (LA.size m)
  then tensorFromList2D [VS.toList $ LA.toRows m !! idx]
  else error $ "tensorSelect: index " ++ show idx ++ " out of bounds"

select' 2 idx (Tensor3D ms) =
  -- Select last element from each batch (for getting last position in sequence)
  Tensor3D $ map (\m -> LA.fromRows [LA.toRows m !! idx]) ms

select' dim idx t = error $ "tensorSelect: unsupported dimension " ++ show dim
                         ++ " at index " ++ show idx
                         ++ " for rank " ++ show (rankOf t)

-- -----------------------------------------------------------------------------
-- Conversion Functions
-- -----------------------------------------------------------------------------

-- | Create a 2D tensor from a nested list.
--
-- ==== __Examples__
--
-- >>> tensorFromList2D [[1, 2, 3], [4, 5, 6]]
-- Tensor2D (2><3)
--  [ 1.0, 2.0, 3.0
--  , 4.0, 5.0, 6.0 ]
tensorFromList2D :: [[R]] -> Tensor
tensorFromList2D [] = error "tensorFromList2D: empty list"
tensorFromList2D rows@(firstRow:_) =
  let n = length firstRow
      values = concat rows
  in Tensor2D $ LA.reshape n $ LA.fromList values

-- | Create a 3D tensor from a nested list.
--
-- >>> tensorFromList3D [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
-- Tensor3D with shape [2, 2, 2]
tensorFromList3D :: [[[R]]] -> Tensor
tensorFromList3D [] = error "tensorFromList3D: empty list"
tensorFromList3D batch = Tensor3D $ map fromList2DHelper batch
  where
    fromList2DHelper [] = error "tensorFromList3D: empty matrix"
    fromList2DHelper rows@(firstRow:_) =
      let n = length firstRow
          values = concat rows
      in LA.reshape n $ LA.fromList values

-- | Convert 2D tensor to list.
tensorToList2D :: Tensor -> [[R]]
tensorToList2D (Tensor2D m) = LA.toLists m
tensorToList2D t = error $ "tensorToList2D: expected 2D tensor, got " ++ show (rankOf t) ++ "D"

-- | Convert 3D tensor to list.
tensorToList3D :: Tensor -> [[[R]]]
tensorToList3D (Tensor3D ms) = map LA.toLists ms
tensorToList3D t = error $ "tensorToList3D: expected 3D tensor, got " ++ show (rankOf t) ++ "D"

-- -----------------------------------------------------------------------------
-- Additional Operations for Training
-- -----------------------------------------------------------------------------

-- | Log softmax with numerical stability
--
-- Uses log-sum-exp trick: log(softmax(x)) = x - max(x) - log(sum(exp(x - max(x))))
tensorLogSoftmax :: Int -> Tensor -> Tensor
tensorLogSoftmax dim t =
  let rank = rankOf t
      normDim = if dim < 0 then rank + dim else dim
  in logSoftmax' normDim t

logSoftmax' :: Int -> Tensor -> Tensor
logSoftmax' dim (Tensor2D m) =
  Tensor2D $ case dim of
    0 -> LA.fromColumns $ map logSoftmaxVector $ LA.toColumns m
    1 -> LA.fromRows $ map logSoftmaxVector $ LA.toRows m
    _ -> error $ "tensorLogSoftmax: invalid dimension " ++ show dim ++ " for 2D tensor"

logSoftmax' 2 (Tensor3D ms) = Tensor3D $ map applyLogSoftmaxRows ms
  where
    applyLogSoftmaxRows mat = LA.fromRows $ map logSoftmaxVector $ LA.toRows mat

logSoftmax' 1 (Tensor3D ms) = Tensor3D $ map applyLogSoftmaxCols ms
  where
    applyLogSoftmaxCols mat = LA.fromColumns $ map logSoftmaxVector $ LA.toColumns mat

logSoftmax' dim t = error $ "tensorLogSoftmax: unsupported dimension " ++ show dim
                        ++ " for rank " ++ show (rankOf t)

-- | Numerically stable log softmax for a single vector
logSoftmaxVector :: Vector R -> Vector R
logSoftmaxVector v =
  let maxVal = VS.maximum v
      shifted = VS.map (\x -> x - maxVal) v
      logSumExp = log $ VS.sum $ VS.map exp shifted
  in VS.map (\x -> x - logSumExp) shifted

-- | Sum along a dimension
tensorSumDim :: Int -> Tensor -> Tensor
tensorSumDim dim t =
  let rank = rankOf t
      normDim = if dim < 0 then rank + dim else dim
  in sumDim' normDim t

sumDim' :: Int -> Tensor -> Tensor
sumDim' 1 (Tensor2D m) =
  -- Sum along rows (columns), result is [rows, 1] -> we return as [rows]
  let sums = map VS.sum (LA.toRows m)
  in tensorFromList2D [sums]

sumDim' 0 (Tensor2D m) =
  -- Sum along columns (rows), result is [1, cols] -> we return as [cols]
  let sums = map VS.sum (LA.toColumns m)
  in tensorFromList2D [sums]

sumDim' 2 (Tensor3D ms) =
  -- Sum along last dimension of each matrix
  Tensor3D $ map (\mat -> LA.fromRows [VS.fromList $ map VS.sum $ LA.toRows mat]) ms

sumDim' dim t = error $ "tensorSumDim: unsupported dimension " ++ show dim
                     ++ " for rank " ++ show (rankOf t)

-- | Sum all elements
tensorSumAll :: Tensor -> R
tensorSumAll (Tensor2D m) = LA.sumElements m
tensorSumAll (Tensor3D ms) = sum $ map LA.sumElements ms
tensorSumAll (Tensor4D mss) = sum $ map (sum . map LA.sumElements) mss

-- | Mean of all elements
tensorMeanAll :: Tensor -> R
tensorMeanAll t =
  let s = tensorShape t
      n = product s
  in tensorSumAll t / fromIntegral n

-- | Element-wise subtraction
tensorSub :: Tensor -> Tensor -> Tensor
tensorSub (Tensor2D a) (Tensor2D b) = Tensor2D $ a - b
tensorSub (Tensor3D as) (Tensor3D bs) = Tensor3D $ zipWith (-) as bs
tensorSub (Tensor4D ass) (Tensor4D bss) = Tensor4D $ zipWith (zipWith (-)) ass bss
tensorSub t1 t2 = error $ "tensorSub: shape mismatch " ++ show (tensorShape t1)
                       ++ " vs " ++ show (tensorShape t2)

-- | Element-wise log
tensorLogOp :: Tensor -> Tensor
tensorLogOp (Tensor2D m) = Tensor2D $ LA.cmap log m
tensorLogOp (Tensor3D ms) = Tensor3D $ map (LA.cmap log) ms
tensorLogOp (Tensor4D mss) = Tensor4D $ map (map (LA.cmap log)) mss

-- | Element-wise exp
tensorExpOp :: Tensor -> Tensor
tensorExpOp (Tensor2D m) = Tensor2D $ LA.cmap exp m
tensorExpOp (Tensor3D ms) = Tensor3D $ map (LA.cmap exp) ms
tensorExpOp (Tensor4D mss) = Tensor4D $ map (map (LA.cmap exp)) mss

-- | Negate tensor
tensorNeg :: Tensor -> Tensor
tensorNeg (Tensor2D m) = Tensor2D $ LA.cmap negate m
tensorNeg (Tensor3D ms) = Tensor3D $ map (LA.cmap negate) ms
tensorNeg (Tensor4D mss) = Tensor4D $ map (map (LA.cmap negate)) mss

-- | Gather values from last dimension using indices
--
-- For a 2D tensor [batch, vocab] and 1D indices [batch] (stored as 2D [1, batch]),
-- returns values at those indices
tensorGather :: Tensor -> Tensor -> Tensor
tensorGather (Tensor2D vals) (Tensor2D indices) =
  -- vals: [batch, vocab_size], indices: [1, batch] or [batch, 1]
  let indexList = map round $ concat $ LA.toLists indices
      valRows = LA.toRows vals
      gathered = zipWith (\row idx -> row `LA.atIndex` idx) valRows indexList
  in tensorFromList2D [gathered]

tensorGather (Tensor3D vals) (Tensor3D indices) =
  -- vals: [batch, seq_len, vocab], indices: [batch, seq_len, 1] or similar
  -- Gather from last dimension
  let gatherOne valMat idxMat =
        let valRows = LA.toRows valMat
            idxRows = LA.toRows idxMat
            gathered = zipWith (\vRow iRow ->
              let idx = round $ iRow `LA.atIndex` 0
              in vRow `LA.atIndex` idx) valRows idxRows
        in LA.fromRows [VS.fromList gathered]
  in Tensor3D $ zipWith gatherOne vals indices

tensorGather t1 t2 = error $ "tensorGather: unsupported shapes "
                          ++ show (tensorShape t1) ++ " and " ++ show (tensorShape t2)

-- | Create one-hot encoding
--
-- indices should be a 2D tensor with integer values
tensorOneHot :: Int -> Tensor -> Tensor
tensorOneHot numClasses (Tensor2D indices) =
  let indexList = map (map round) $ LA.toLists indices
      rows = concat indexList
      oneHotRows = map (makeOneHot numClasses) rows
  in tensorFromList2D oneHotRows
  where
    makeOneHot :: Int -> Int -> [R]
    makeOneHot n idx =
      [ if i == idx then 1.0 else 0.0 | i <- [0..n-1] ]

tensorOneHot numClasses (Tensor3D ms) =
  -- For 3D: [batch, seq_len] indices -> [batch, seq_len, numClasses]
  Tensor3D $ map (oneHotMatrix numClasses) ms
  where
    oneHotMatrix :: Int -> Matrix R -> Matrix R
    oneHotMatrix n mat =
      let rows = LA.toRows mat
          oneHotRows = map (\row ->
            let indices = map round $ VS.toList row
                hotRows = map (makeOneHotRow n) indices
            in LA.fromLists hotRows) [head rows]  -- Assuming single row of indices
      in head oneHotRows

    makeOneHotRow :: Int -> Int -> [R]
    makeOneHotRow n idx =
      [ if i == idx then 1.0 else 0.0 | i <- [0..n-1] ]

tensorOneHot _ t = error $ "tensorOneHot: unsupported tensor rank " ++ show (rankOf t)

-- | Clamp values to range
tensorClamp :: R -> R -> Tensor -> Tensor
tensorClamp minVal maxVal (Tensor2D m) =
  Tensor2D $ LA.cmap (max minVal . min maxVal) m
tensorClamp minVal maxVal (Tensor3D ms) =
  Tensor3D $ map (LA.cmap (max minVal . min maxVal)) ms
tensorClamp minVal maxVal (Tensor4D mss) =
  Tensor4D $ map (map (LA.cmap (max minVal . min maxVal))) mss

-- | Embedding lookup: weights [vocab_size, d_model] x indices [batch, seq_len] -> [batch, seq_len, d_model]
--
-- Looks up embedding vectors for token indices. Each index in the input
-- tensor is replaced by the corresponding row from the weight matrix.
tensorEmbeddingLookup :: Tensor -> Tensor -> Tensor
tensorEmbeddingLookup (Tensor2D weights) (Tensor2D indices) =
  -- weights: [vocab_size, d_model]
  -- indices: [batch_size, seq_len] (token indices as floats)
  -- output: [batch_size, seq_len, d_model]
  let weightsRows = LA.toRows weights
      vocabSize = LA.rows weights
      indexList = LA.toLists indices  -- [[Double]] batch of sequences
      -- For each batch element (row of indices), look up embeddings
      batchEmbeddings = map (lookupSequence weightsRows vocabSize) indexList
  in Tensor3D batchEmbeddings
  where
    lookupSequence :: [Vector R] -> Int -> [R] -> Matrix R
    lookupSequence embRows vocab idxs =
      let indices' = map (clampIdx vocab . round) idxs
          rows = map (embRows !!) indices'
      in LA.fromRows rows

    clampIdx :: Int -> Int -> Int
    clampIdx vocab idx = max 0 (min (vocab - 1) idx)

tensorEmbeddingLookup weights indices =
  error $ "tensorEmbeddingLookup: expected 2D weights and 2D indices, got "
    ++ show (rankOf weights) ++ "D and " ++ show (rankOf indices) ++ "D"
