{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE ScopedTypeVariables #-}

-- | Hasktorch backend for tensor operations
--
-- This module implements the 'TensorBackend' class using Hasktorch,
-- which provides Haskell bindings to PyTorch's libtorch C++ library.
-- This enables GPU-accelerated tensor operations and automatic differentiation.
--
-- = Setup and Installation
--
-- == Prerequisites
--
-- 1. __Install libtorch__: Download from <https://pytorch.org/>
--
--    For CPU only:
--    @
--    wget https://download.pytorch.org/libtorch/cpu/libtorch-macos-latest.zip
--    unzip libtorch-macos-latest.zip
--    @
--
--    For CUDA support (Linux):
--    @
--    wget https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.0.0%2Bcu118.zip
--    unzip libtorch-*.zip
--    @
--
-- 2. __Set environment variable__:
--    @
--    export LIBTORCH=\/path\/to\/libtorch
--    export LD_LIBRARY_PATH=\$LIBTORCH\/lib:\$LD_LIBRARY_PATH  # Linux
--    export DYLD_LIBRARY_PATH=\$LIBTORCH\/lib:\$DYLD_LIBRARY_PATH  # macOS
--    @
--
-- 3. __Configure Cabal build__:
--    @
--    cabal configure -f hasktorch
--    cabal build
--    @
--
-- == Hasktorch Dependencies
--
-- Add to your @.cabal@ file:
--
-- @
-- flag hasktorch
--   description: Use Hasktorch backend with GPU support
--   default: False
--   manual: True
--
-- library
--   if flag(hasktorch)
--     exposed-modules: Transformer.Tensor.Hasktorch
--     build-depends:
--       , hasktorch >= 0.2
--       , libtorch-ffi >= 0.2
--   ghc-options: -Wall -Wcompat
-- @
--
-- = GPU Support
--
-- == Device Management
--
-- Tensors can be moved between CPU and CUDA devices:
--
-- @
-- -- Create tensor on CPU
-- t <- randn [10, 20] :: IO Tensor
--
-- -- Move to GPU
-- let tGPU = toDevice (CUDA 0) t
--
-- -- Or use convenience functions
-- let tGPU' = toCUDA t
-- let tCPU = toCPU tGPU
-- @
--
-- == Multi-GPU Support
--
-- For multi-GPU setups, specify the device index:
--
-- @
-- let t0 = toDevice (CUDA 0) tensor  -- First GPU
-- let t1 = toDevice (CUDA 1) tensor  -- Second GPU
-- @
--
-- = Differences from HMatrix Backend
--
-- == Autograd Support
--
-- Unlike HMatrix, Hasktorch supports automatic differentiation:
--
-- @
-- import qualified Torch.Autograd as A
--
-- -- Tensors can track gradients
-- x = A.makeIndependent tensor
-- y = matmul x weights
-- loss = sum y
-- A.grad loss [x]  -- Compute gradients
-- @
--
-- Note: This backend currently wraps tensors without exposing autograd
-- directly. For training, use Hasktorch's native @Torch.NN@ modules.
--
-- == GPU Acceleration
--
-- Operations are automatically GPU-accelerated when tensors are on CUDA:
--
-- @
-- -- CPU computation
-- result <- matmul a b  -- Uses CPU
--
-- -- GPU computation
-- let aGPU = toCUDA a
-- let bGPU = toCUDA b
-- resultGPU <- matmul aGPU bGPU  -- Uses GPU
-- @
--
-- == Memory Management
--
-- Hasktorch uses reference counting for memory management. Large tensors
-- are automatically freed when no longer referenced. For explicit control:
--
-- @
-- import qualified Torch.GC as GC
--
-- -- Force garbage collection of unused tensors
-- GC.freeCache
-- @
--
-- == Lazy vs Eager Execution
--
-- Unlike HMatrix (lazy), Hasktorch operations are eager and execute immediately.
-- This is more similar to PyTorch's default behavior.
--
-- = Performance Considerations
--
-- 1. __Device Transfers__: Moving data between CPU and GPU is expensive.
--    Keep tensors on GPU when possible.
--
-- 2. __Batching__: GPU operations are most efficient with large batch sizes.
--    Prefer batch size ≥ 32 for transformer models.
--
-- 3. __Mixed Precision__: For faster training on modern GPUs, consider using
--    FP16 tensors (requires manual configuration in current Hasktorch).
--
-- 4. __Memory__: GPU memory is limited. Monitor usage with:
--    @
--    nvidia-smi  # NVIDIA GPUs
--    @
--
-- = API Version Compatibility
--
-- This module is tested with:
--
-- * Hasktorch >= 0.2.0.0
-- * libtorch 2.0.0+
--
-- __Note__: Hasktorch's API is still evolving. Some breaking changes may occur:
--
-- * Function names may change (e.g., @Torch.zeros'@ vs @Torch.zeros@)
-- * Device API may be unified
-- * Dtype handling may change
--
-- For the latest API, consult: <https://hasktorch.github.io/>
--
-- = Example Usage
--
-- @
-- {-# LANGUAGE TypeApplications #-}
--
-- import Transformer.Tensor.Hasktorch
-- import Transformer.Tensor.Class
--
-- main :: IO ()
-- main = do
--   -- Create tensors
--   x <- randn @Tensor [2, 3]
--   y <- randn @Tensor [3, 4]
--
--   -- Perform operations
--   let z = matmul x y
--   print z
--
--   -- GPU computation
--   let xGPU = toCUDA x
--   let yGPU = toCUDA y
--   let zGPU = matmul xGPU yGPU
--
--   -- Move result back to CPU
--   let zCPU = toCPU zGPU
--   print zCPU
-- @
module Transformer.Tensor.Hasktorch
  ( -- * Tensor Type
    Tensor(..)

    -- * Re-exports from Class
  , TensorBackend(..)
  , Device(..)
  , R

    -- * Device Management
  , toDevice
  , toCPU
  , toCUDA
  ) where

import Transformer.Tensor.Class

import qualified Torch as T
import qualified Torch.Functional as F
import qualified Torch.Functional.Internal as FI
import qualified Torch.Device as D
import qualified Torch.DType as DT

import Control.DeepSeq (NFData(..))
import GHC.Generics (Generic)

-- | Tensor wrapper around Hasktorch tensor
--
-- This newtype wraps @Torch.Tensor@ to provide a clean interface
-- that implements the 'TensorBackend' class.
--
-- The underlying tensor can be on CPU or CUDA devices and may
-- track gradients for automatic differentiation (though gradient
-- tracking is not exposed through this interface).
newtype Tensor = Tensor { unTensor :: T.Tensor }
  deriving (Generic)

instance Show Tensor where
  show (Tensor t) = "Tensor " ++ show (T.shape t) ++ " " ++ show (T.dtype t)

instance Eq Tensor where
  (Tensor a) == (Tensor b) = a == b

instance NFData Tensor where
  rnf (Tensor t) = t `seq` ()

-- | TensorBackend implementation using Hasktorch
--
-- All operations use Float32 (single precision) tensors by default.
-- For other dtypes, use Hasktorch's native API directly.
instance TensorBackend Tensor where
  shape (Tensor t) = T.shape t

  size dim (Tensor t) =
    let dims = T.shape t
        d = if dim < 0 then length dims + dim else dim
    in if d >= 0 && d < length dims
       then dims !! d
       else error $ "Dimension " ++ show dim ++ " out of range for shape " ++ show dims

  zeros dims = Tensor $ T.zeros' dims

  ones dims = Tensor $ T.ones' dims

  randn dims = Tensor <$> T.randnIO' dims

  matmul (Tensor a) (Tensor b) = Tensor $ T.matmul a b

  transpose dim1 dim2 (Tensor t) = Tensor $ T.transpose (F.Dim dim1) (F.Dim dim2) t

  softmax dim (Tensor t) = Tensor $ F.softmax (F.Dim dim) t

  add (Tensor a) (Tensor b) = Tensor $ F.add a b

  scale s (Tensor t) = Tensor $ F.mulScalar s t

  relu (Tensor t) = Tensor $ F.relu t

  -- Layer normalization: (x - mean) / sqrt(var + eps)
  -- Normalize over the last dimension
  layerNorm (Tensor t) eps =
    let lastDim = length (T.shape t) - 1
        -- Compute mean over last dimension, keeping dims for broadcasting
        meanT = F.meanDim (F.Dim lastDim) F.KeepDim DT.Float t
        -- Compute variance: mean((x - mean)^2)
        centered = F.sub t meanT
        variance = F.meanDim (F.Dim lastDim) F.KeepDim DT.Float (F.mul centered centered)
        -- Normalize: (x - mean) / sqrt(var + eps)
        normalized = F.div centered (F.sqrt (F.addScalar eps variance))
    in Tensor normalized

  -- maskedFill fills where mask == 0 (to match HMatrix backend semantics)
  -- mask value 0 means "masked out" (fill with val), 1 means "valid" (keep original)
  -- PyTorch's maskedFill fills where mask is True, so we need to invert
  maskedFill (Tensor mask) val (Tensor t) =
    -- Create inverted mask: True where mask == 0 (positions to fill)
    let zeroTensor = T.zerosLike mask
        invertedMask = T.eq mask zeroTensor  -- True where mask == 0
        tShape = T.shape t
        mShape = T.shape mask
        -- Handle dimension mismatch for broadcasting:
        -- If tensor is 4D [batch, heads, seq_q, seq_k] and mask is 3D [batch, seq_q, seq_k]
        -- we need to unsqueeze mask at dim 1 to get [batch, 1, seq_q, seq_k]
        -- then expand to [batch, heads, seq_q, seq_k]
        expandedMask = case (length tShape, length mShape) of
          (4, 3) ->
            -- Add dimension at position 1: [batch, seq_q, seq_k] -> [batch, 1, seq_q, seq_k]
            let unsqueezed = F.unsqueeze (F.Dim 1) invertedMask
            -- Then expand to match tensor shape
            in T.expand unsqueezed False tShape
          (_, _) | tShape == mShape -> invertedMask
          _ -> T.expand invertedMask False tShape
    in Tensor $ T.maskedFill t expandedMask val

  dropout p (Tensor t) = do
    result <- F.dropout (realToFrac p) True t
    return $ Tensor result

  view dims (Tensor t) = Tensor $ T.reshape dims t

  cat dim ts = Tensor $ T.cat (F.Dim dim) (map unTensor ts)

  argmax dim (Tensor t) = Tensor $ F.argmax (F.Dim dim) F.RemoveDim t

  select dim idx (Tensor t) = Tensor $ T.select dim idx t

  item (Tensor t) = T.asValue (T._toType DT.Double t)

  fromList2D xss = Tensor $ T._toType DT.Float $ T.asTensor xss

  fromList3D xsss = Tensor $ T._toType DT.Float $ T.asTensor xsss

  toList2D (Tensor t) = T.asValue (T._toType DT.Double t)

  toList3D (Tensor t) = T.asValue (T._toType DT.Double t)

  -- Additional operations for training
  logSoftmax dim (Tensor t) = Tensor $ F.logSoftmax (F.Dim dim) t

  sumDim dim (Tensor t) = Tensor $ F.sumDim (F.Dim dim) F.RemoveDim DT.Float t

  sumAll (Tensor t) = T.asValue $ T._toType DT.Double $ T.sumAll t

  meanAll (Tensor t) = T.asValue $ T._toType DT.Double $ T.mean t

  sub (Tensor a) (Tensor b) = Tensor $ F.sub a b

  mul (Tensor a) (Tensor b) = Tensor $ F.mul a b

  tensorLog (Tensor t) = Tensor $ T.log t

  tensorExp (Tensor t) = Tensor $ T.exp t

  neg (Tensor t) = Tensor $ F.mulScalar (-1 :: Float) t

  gather (Tensor t) (Tensor indices) =
    -- Use PyTorch's gather along last dimension
    -- FI.gather :: Tensor -> Int -> Tensor -> Bool -> Tensor
    -- Args: input, dim, index, sparse_grad
    let lastDim = length (T.shape t) - 1
        longIndices = T._toType DT.Int64 indices
    in Tensor $ FI.gather t lastDim longIndices False

  oneHot numClasses (Tensor t) =
    Tensor $ F.oneHot numClasses t

  clamp minVal maxVal (Tensor t) =
    Tensor $ F.clamp (realToFrac minVal) (realToFrac maxVal) t

  embeddingLookup (Tensor weights) (Tensor indices) =
    -- Use simpler F.embedding' which takes (weights, indices)
    -- Convert indices to Long (Int64) type as required by PyTorch embedding
    let longIndices = T._toType DT.Int64 indices
    in Tensor $ F.embedding' weights longIndices

-- | Move tensor to specified device
--
-- This is the primary way to transfer tensors between CPU and GPU.
-- The operation copies the tensor data to the target device.
--
-- Examples:
--
-- @
-- tensor <- randn [10, 10] :: IO Tensor
-- let tensorGPU = toDevice (CUDA 0) tensor  -- Move to GPU 0
-- let tensorCPU = toDevice CPU tensorGPU    -- Move back to CPU
-- @
--
-- Note: If the tensor is already on the target device, this is a no-op.
toDevice :: Device -> Tensor -> Tensor
toDevice CPU (Tensor t) = Tensor $ T.toDevice (D.Device D.CPU 0) t
toDevice (CUDA n) (Tensor t) = Tensor $ T.toDevice (D.Device D.CUDA (fromIntegral n)) t

-- | Move tensor to CPU
--
-- Convenience function equivalent to @toDevice CPU@.
--
-- Use this to retrieve results from GPU for inspection or I/O:
--
-- @
-- resultGPU <- computeOnGPU input
-- let result = toCPU resultGPU
-- print result
-- @
toCPU :: Tensor -> Tensor
toCPU = toDevice CPU

-- | Move tensor to CUDA device 0
--
-- Convenience function equivalent to @toDevice (CUDA 0)@.
--
-- This is the most common way to move tensors to GPU for computation:
--
-- @
-- input <- loadData
-- let inputGPU = toCUDA input
-- output <- model inputGPU
-- @
--
-- Requires CUDA to be available. Check availability with:
--
-- @
-- import qualified Torch.Device as D
-- D.hasCUDA  -- Returns True if CUDA is available
-- @
toCUDA :: Tensor -> Tensor
toCUDA = toDevice (CUDA 0)

-- $setup
-- >>> :set -XTypeApplications
-- >>> import Transformer.Tensor.Class
