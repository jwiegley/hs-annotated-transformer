{-# LANGUAGE CPP #-}

{-|
Module      : Transformer.Tensor
Description : Backend-agnostic tensor operations
Copyright   : (c) 2025
License     : MIT
Maintainer  : your-email@example.com
Stability   : experimental

This module provides multi-dimensional tensor operations for Transformer models.
It re-exports from either the HMatrix backend (CPU, BLAS/LAPACK) or the
Hasktorch backend (GPU, libtorch) depending on the @hasktorch@ cabal flag.

= Building with Different Backends

__Default (hmatrix, CPU):__

@
cabal build
@

__Hasktorch (GPU):__

@
cabal configure -f hasktorch
cabal build
@

= Backend Selection

The backend is selected at compile time via CPP:

* @HASKTORCH@ defined: Uses "Transformer.Tensor.Hasktorch"
* @HASKTORCH@ not defined: Uses "Transformer.Tensor.HMatrix" (default)

= Tensor Ranks Supported

Both backends support tensors of rank 2-4:

* 'Tensor2D': Standard matrices @[rows, cols]@
* 'Tensor3D': Batched matrices @[batch, rows, cols]@
* 'Tensor4D': Multi-head batched matrices @[batch, heads, rows, cols]@

= Usage Example

@
import Transformer.Tensor

-- Works with either backend
example :: IO ()
example = do
  putStrLn $ "Using backend: " ++ backendName
  x <- randn [32, 512, 768]   -- [batch, seq_len, d_model]
  let y = softmax (-1) x       -- Normalize over features
  print $ shape y              -- [32, 512, 768]
@

= Performance Characteristics

__HMatrix (default):__

* Uses BLAS/LAPACK for CPU-optimized linear algebra
* Good for development and small models
* No GPU dependencies

__Hasktorch:__

* Uses libtorch (PyTorch C++ backend)
* GPU acceleration via CUDA
* Better for large models and production training
-}

module Transformer.Tensor
  ( -- * Tensor Type
    Tensor

    -- * Type Class and Types
  , TensorBackend(..)
  , Device(..)
  , R

    -- * Backend Identification
  , backendName

#ifdef HASKTORCH
    -- * GPU Device Management (Hasktorch only)
  , toDevice
  , toCPU
  , toCUDA
#endif
  ) where

import Transformer.Tensor.Class (TensorBackend(..), Device(..), R)

#ifdef HASKTORCH
import Transformer.Tensor.Hasktorch (Tensor, toDevice, toCPU, toCUDA)

-- | Identify the active tensor backend
--
-- Returns @"hasktorch"@ when compiled with @-f hasktorch@.
backendName :: String
backendName = "hasktorch"

#else
import Transformer.Tensor.HMatrix (Tensor)

-- | Identify the active tensor backend
--
-- Returns @"hmatrix"@ for the default CPU backend.
backendName :: String
backendName = "hmatrix"

#endif
