{-# LANGUAGE FunctionalDependencies #-}
{-# LANGUAGE TypeFamilies #-}

-- | Common tensor interface for different backends
--
-- This module defines the 'TensorBackend' type class that provides a unified
-- interface for tensor operations across different implementations. The design
-- allows the same Transformer code to run on both CPU (via hmatrix) and GPU
-- (via hasktorch) backends without modification.
--
-- = Design Philosophy
--
-- The interface is designed around these principles:
--
-- 1. __Backend Agnostic__: Higher-level modules depend only on this interface,
--    not on specific tensor libraries.
--
-- 2. __Shape Polymorphic__: Operations work on tensors of arbitrary rank (scalars,
--    vectors, matrices, higher-dimensional tensors).
--
-- 3. __Pure Where Possible__: Most operations are pure; only inherently
--    non-deterministic operations (random initialization, dropout) are in IO.
--
-- 4. __PyTorch-Inspired__: API mirrors PyTorch conventions where appropriate,
--    making it easier to translate reference implementations.
--
-- = Implementation Requirements
--
-- Backend implementations must satisfy these invariants:
--
-- * __Shape Consistency__: @shape (matmul a b)@ must match broadcasting rules
-- * __Identity Elements__: @add x (zeros (shape x)) == x@
-- * __Transposition__: @transpose i j (transpose i j x) == x@
-- * __Normalization__: @sum (softmax dim x)@ along @dim@ must equal 1.0
--
-- = Example Usage
--
-- @
-- -- Generic function that works with any backend
-- computeAttention :: TensorBackend t => t -> t -> t -> t
-- computeAttention query key value =
--   let scores = matmul query (transpose (-1) (-2) key)
--       weights = softmax (-1) scores
--   in matmul weights value
--
-- -- Use with HMatrix backend
-- result1 :: HMatrixTensor
-- result1 = computeAttention q k v
--
-- -- Use with Hasktorch backend
-- result2 :: HasktorchTensor
-- result2 = computeAttention q k v
-- @
module Transformer.Tensor.Class
  ( -- * Backend Type Class
    TensorBackend(..)
    -- * Device Specification
  , Device(..)
    -- * Type Aliases
  , R
  ) where

import Control.DeepSeq (NFData)
import GHC.Generics (Generic)

-- | Scalar type for tensor elements
--
-- We use Double precision throughout for numerical stability. Transformer
-- models with attention mechanisms can suffer from precision issues with
-- Float32, particularly in softmax and layer normalization.
type R = Double

-- | Computation device specification
--
-- Determines where tensor operations are executed. CPU operations use
-- optimized BLAS/LAPACK routines, while CUDA operations leverage GPU
-- parallelism for large-scale matrix operations.
data Device
  = CPU        -- ^ Execute on CPU using optimized linear algebra libraries
  | CUDA Int   -- ^ Execute on specified CUDA device (0-indexed GPU ID)
  deriving (Show, Eq, Ord, Generic)

instance NFData Device

-- | Type class for tensor backend implementations
--
-- This class abstracts over different tensor libraries, allowing the same
-- neural network code to run on different backends. Each backend must
-- implement all methods to ensure full compatibility.
--
-- = Implementing a New Backend
--
-- To add a new backend:
--
-- 1. Create a tensor type that wraps your library's tensor representation
-- 2. Implement all methods of this class
-- 3. Ensure 'Show' and 'NFData' instances for debugging and performance
-- 4. Add tests comparing your backend to reference implementations
--
-- = Method Categories
--
-- Methods are organized into these categories:
--
-- * __Shape Operations__: 'shape', 'size', 'view', 'transpose', 'select'
-- * __Creation__: 'zeros', 'ones', 'randn', 'fromList2D', 'fromList3D'
-- * __Arithmetic__: 'add', 'scale', 'matmul'
-- * __Activations__: 'relu', 'softmax'
-- * __Normalization__: 'layerNorm'
-- * __Masking__: 'maskedFill'
-- * __Regularization__: 'dropout'
-- * __Combining__: 'cat'
-- * __Reduction__: 'argmax', 'item'
-- * __Conversion__: 'toList2D', 'toList3D'
class (Show t, NFData t) => TensorBackend t where

  -- * Shape Introspection

  -- | Get the shape of a tensor as a list of dimensions
  --
  -- The length of the returned list is the tensor's rank:
  --
  -- * Scalar: @[]@
  -- * Vector: @[n]@
  -- * Matrix: @[m, n]@
  -- * 3D Tensor: @[b, m, n]@ (batch of matrices)
  -- * etc.
  --
  -- ==== __Examples__
  --
  -- @
  -- shape (zeros [2, 3, 4]) == [2, 3, 4]
  -- shape (zeros [10])      == [10]
  -- @
  shape :: t -> [Int]

  -- | Get the size of a specific dimension
  --
  -- Supports negative indexing following Python/PyTorch conventions:
  --
  -- * @size 0 x@: First dimension
  -- * @size (-1) x@: Last dimension
  -- * @size (-2) x@: Second-to-last dimension
  --
  -- For a tensor with shape @[2, 3, 4]@:
  --
  -- @
  -- size 0 x    == 2  -- first dim
  -- size 1 x    == 3  -- second dim
  -- size (-1) x == 4  -- last dim
  -- size (-2) x == 3  -- second-to-last
  -- @
  --
  -- Implementations should throw an error for out-of-bounds indices.
  size :: Int -> t -> Int

  -- * Tensor Creation

  -- | Create a tensor filled with zeros
  --
  -- The shape parameter specifies dimensions in standard order.
  --
  -- ==== __Examples__
  --
  -- @
  -- zeros [3]       -- 3-element zero vector
  -- zeros [2, 3]    -- 2x3 zero matrix
  -- zeros [2, 3, 4] -- 2x3x4 zero tensor
  -- @
  zeros :: [Int] -> t

  -- | Create a tensor filled with ones
  --
  -- Useful for creating masks and initialization.
  --
  -- @
  -- ones [3, 3]  -- 3x3 identity-like structure (before masking)
  -- @
  ones :: [Int] -> t

  -- | Create a tensor with random values from standard normal distribution
  --
  -- Values are sampled from N(0, 1). This is in IO because different calls
  -- with the same shape should produce different random values.
  --
  -- Used for parameter initialization. For Xavier/He initialization, scale
  -- the result appropriately:
  --
  -- @
  -- -- Xavier initialization for layer with fan_in inputs
  -- initWeights fanIn fanOut = do
  --   w <- randn [fanOut, fanIn]
  --   return $ scale (sqrt (2.0 / fromIntegral fanIn)) w
  -- @
  randn :: [Int] -> IO t

  -- * Tensor Operations

  -- | Matrix multiplication with broadcasting
  --
  -- Performs batched matrix multiplication following PyTorch semantics:
  --
  -- * For 2D tensors: Standard matrix multiplication
  -- * For 3D+ tensors: Batch matrix multiplication on last two dimensions
  --
  -- ==== __Shape Rules__
  --
  -- For tensors @a@ and @b@:
  --
  -- @
  -- a: [m, k]    b: [k, n]    -> result: [m, n]
  -- a: [b, m, k] b: [b, k, n] -> result: [b, m, n]
  -- a: [b, m, k] b: [k, n]    -> result: [b, m, n]  (broadcasting)
  -- @
  --
  -- The last dimension of @a@ must match the second-to-last dimension of @b@.
  --
  -- ==== __Transformer Usage__
  --
  -- @
  -- -- Attention: Q @ K^T
  -- scores = matmul query (transpose (-1) (-2) key)
  --
  -- -- Weighted sum: attention_weights @ V
  -- output = matmul weights value
  -- @
  matmul :: t -> t -> t

  -- | Transpose two dimensions
  --
  -- Swaps the specified dimensions. Supports negative indexing.
  --
  -- @
  -- -- Swap last two dimensions (matrix transpose in batch)
  -- transpose (-1) (-2) x
  --
  -- -- Swap first and second dimensions
  -- transpose 0 1 x
  -- @
  --
  -- For a tensor with shape @[2, 3, 4]@:
  --
  -- @
  -- transpose 0 1 x  -- shape becomes [3, 2, 4]
  -- transpose 1 2 x  -- shape becomes [2, 4, 3]
  -- @
  transpose :: Int -> Int -> t -> t

  -- | Apply softmax activation along a dimension
  --
  -- Computes: @softmax(x_i) = exp(x_i) / sum(exp(x_j))@
  --
  -- Implementations should use the numerically stable version:
  --
  -- @
  -- shifted = x - max(x)  -- prevent overflow
  -- exp(shifted) / sum(exp(shifted))
  -- @
  --
  -- The dimension parameter specifies which axis to normalize over.
  --
  -- ==== __Properties__
  --
  -- * Output values are in (0, 1)
  -- * Sum along the specified dimension equals 1.0
  -- * Preserves relative ordering (monotonic)
  --
  -- ==== __Attention Usage__
  --
  -- @
  -- -- Normalize attention scores over key positions (last dim)
  -- attention_weights = softmax (-1) (scale (1.0 / sqrt d_k) scores)
  -- @
  softmax :: Int -> t -> t

  -- | Element-wise addition
  --
  -- Tensors must have compatible shapes (same shape or broadcastable).
  --
  -- @
  -- add x y  -- x + y element-wise
  -- @
  --
  -- Used for residual connections:
  --
  -- @
  -- output = add input (attentionBlock input)
  -- @
  add :: t -> t -> t

  -- | Scalar multiplication
  --
  -- Multiplies every element by the scalar.
  --
  -- @
  -- scale 2.0 x  -- x * 2.0
  -- scale 0.5 x  -- x / 2.0
  -- @
  --
  -- Used for attention scaling:
  --
  -- @
  -- scaled_scores = scale (1.0 / sqrt d_k) scores
  -- @
  scale :: R -> t -> t

  -- * Activation Functions

  -- | Rectified Linear Unit activation
  --
  -- Computes: @relu(x) = max(0, x)@
  --
  -- Element-wise operation that zeros out negative values.
  --
  -- @
  -- relu (fromList2D [[-1, 2], [3, -4]]) == fromList2D [[0, 2], [3, 0]]
  -- @
  relu :: t -> t

  -- * Normalization

  -- | Layer normalization
  --
  -- Normalizes inputs across features to have mean 0 and variance 1, then
  -- scales by the provided epsilon for numerical stability.
  --
  -- Computes: @(x - mean(x)) / sqrt(var(x) + eps)@
  --
  -- The normalization is performed over the last dimension (features).
  --
  -- ==== __Parameters__
  --
  -- [@x@] Input tensor
  -- [@eps@] Small constant (typically 1e-5) added to variance for stability
  --
  -- ==== __Transformer Usage__
  --
  -- @
  -- -- Normalize before/after sublayers
  -- normalized = layerNorm input 1e-5
  -- @
  --
  -- Note: Full layer normalization includes learnable scale and bias
  -- parameters, which are applied after this operation in the main
  -- implementation.
  layerNorm :: t -> R -> t

  -- * Masking Operations

  -- | Fill masked positions with a value
  --
  -- Where the mask is True (non-zero), replaces values in the input tensor
  -- with the specified fill value.
  --
  -- ==== __Parameters__
  --
  -- [@mask@] Boolean tensor (same shape as input or broadcastable)
  -- [@fillValue@] Value to use for masked positions
  -- [@input@] Tensor to mask
  --
  -- ==== __Attention Masking__
  --
  -- @
  -- -- Prevent attending to future positions
  -- let mask = causalMask seqLen  -- upper triangular of -inf
  --     scores = add rawScores mask
  --     weights = softmax (-1) scores  -- masked positions -> 0 after softmax
  -- @
  --
  -- Commonly used with @fillValue = -1e9@ before softmax to zero out
  -- attention weights for masked positions.
  maskedFill :: t -> R -> t -> t

  -- * Regularization

  -- | Apply dropout regularization
  --
  -- Randomly zeros out elements with probability @p@, and scales remaining
  -- elements by @1/(1-p)@ to maintain expected value.
  --
  -- ==== __Parameters__
  --
  -- [@p@] Dropout probability (0.0 to 1.0)
  -- [@x@] Input tensor
  --
  -- Returns: Tensor with random elements zeroed
  --
  -- ==== __Training vs Inference__
  --
  -- @
  -- -- Training: randomly drop activations
  -- trainOutput <- dropout 0.1 x
  --
  -- -- Inference: use identity (or call with p=0.0)
  -- testOutput <- dropout 0.0 x  -- no dropout
  -- @
  --
  -- This is in IO because each call should produce different random masks.
  dropout :: Float -> t -> IO t

  -- * Shape Manipulation

  -- | Reshape tensor to new dimensions
  --
  -- Total number of elements must remain the same. One dimension can be -1
  -- to infer size automatically.
  --
  -- ==== __Examples__
  --
  -- @
  -- -- Flatten 2D to 1D
  -- view [6] (zeros [2, 3])  -- [2,3] -> [6]
  --
  -- -- Reshape with inferred dimension
  -- view [2, -1] (zeros [2, 3, 4])  -- [2,3,4] -> [2,12]
  --
  -- -- Split heads in multi-head attention
  -- view [batch, seqLen, nHeads, headDim] qkv
  -- @
  view :: [Int] -> t -> t

  -- | Concatenate tensors along a dimension
  --
  -- All tensors must have the same shape except in the concatenation dimension.
  --
  -- ==== __Parameters__
  --
  -- [@dim@] Dimension along which to concatenate (supports negative indexing)
  -- [@tensors@] List of tensors to concatenate
  --
  -- ==== __Examples__
  --
  -- @
  -- -- Concatenate matrices vertically (dim 0)
  -- cat 0 [zeros [2, 3], ones [2, 3]]  -- shape: [4, 3]
  --
  -- -- Concatenate horizontally (dim 1)
  -- cat 1 [zeros [2, 3], ones [2, 4]]  -- shape: [2, 7]
  -- @
  cat :: Int -> [t] -> t

  -- * Reduction Operations

  -- | Get indices of maximum values along a dimension
  --
  -- Returns a tensor of indices where the maximum value occurs.
  --
  -- @
  -- -- Find predicted class (last dimension)
  -- predictions = argmax (-1) logits
  -- @
  argmax :: Int -> t -> t

  -- | Extract scalar value from single-element tensor
  --
  -- Tensor must contain exactly one element, otherwise behavior is undefined
  -- (implementation may throw an error).
  --
  -- @
  -- item (zeros [1, 1, 1]) == 0.0
  -- @
  --
  -- Used to extract loss values for printing:
  --
  -- @
  -- let lossScalar = item (computeLoss predictions targets)
  -- putStrLn $ "Loss: " ++ show lossScalar
  -- @
  item :: t -> R

  -- | Select a slice along a dimension
  --
  -- Extracts a single index from the specified dimension, reducing rank by 1.
  --
  -- ==== __Parameters__
  --
  -- [@dim@] Dimension to index into (supports negative indexing)
  -- [@index@] Index to select (supports negative indexing)
  -- [@tensor@] Input tensor
  --
  -- ==== __Examples__
  --
  -- @
  -- -- Select first row of matrix
  -- select 0 0 (zeros [3, 4])  -- shape: [4]
  --
  -- -- Select last element along dimension
  -- select 1 (-1) (zeros [2, 3, 4])  -- shape: [2, 4]
  -- @
  select :: Int -> Int -> t -> t

  -- * Conversion Functions

  -- | Create tensor from 2D list (matrix)
  --
  -- All inner lists must have the same length.
  --
  -- @
  -- fromList2D [[1, 2, 3],
  --             [4, 5, 6]]  -- 2x3 matrix
  -- @
  fromList2D :: [[R]] -> t

  -- | Create tensor from 3D list (batch of matrices)
  --
  -- All dimensions must be regular (same sizes at each level).
  --
  -- @
  -- fromList3D [[[1, 2], [3, 4]],
  --             [[5, 6], [7, 8]]]  -- shape [2, 2, 2]
  -- @
  fromList3D :: [[[R]]] -> t

  -- | Convert tensor to 2D list
  --
  -- Tensor must be 2-dimensional, otherwise behavior is undefined.
  --
  -- @
  -- toList2D (zeros [2, 3]) == [[0,0,0], [0,0,0]]
  -- @
  --
  -- Useful for inspection and testing:
  --
  -- @
  -- print $ toList2D weights
  -- @
  toList2D :: t -> [[R]]

  -- | Convert tensor to 3D list
  --
  -- Tensor must be 3-dimensional, otherwise behavior is undefined.
  --
  -- @
  -- toList3D (zeros [2, 2, 2]) == [[[0,0],[0,0]], [[0,0],[0,0]]]
  -- @
  toList3D :: t -> [[[R]]]

  -- * Additional Operations for Training

  -- | Log softmax with numerical stability
  --
  -- Computes log(softmax(x)) more accurately than log(softmax(x))
  -- by using the log-sum-exp trick.
  --
  -- @logSoftmax dim x = log(softmax(dim, x))@
  logSoftmax :: Int -> t -> t

  -- | Sum reduction along a dimension
  --
  -- Sums all elements along the specified dimension.
  -- The dimension is removed (not kept as size 1).
  sumDim :: Int -> t -> t

  -- | Sum all elements to a scalar
  --
  -- Returns a single-element tensor containing the sum.
  sumAll :: t -> R

  -- | Mean of all elements
  --
  -- Returns the average of all tensor elements.
  meanAll :: t -> R

  -- | Element-wise subtraction
  --
  -- @sub a b = a - b@
  sub :: t -> t -> t

  -- | Element-wise multiplication (Hadamard product)
  --
  -- @mul a b = a * b@ element-wise
  mul :: t -> t -> t

  -- | Element-wise natural logarithm
  --
  -- Computes log(x) for each element. Values should be > 0.
  tensorLog :: t -> t

  -- | Element-wise exponential
  --
  -- Computes exp(x) for each element.
  tensorExp :: t -> t

  -- | Negate all elements
  --
  -- @neg x = -x@
  neg :: t -> t

  -- | Index into last dimension with indices
  --
  -- For a 2D tensor [batch, vocab] and indices [batch],
  -- returns [batch] tensor with values at the specified indices.
  --
  -- Used for gathering log-probabilities at target indices.
  gather :: t -> t -> t

  -- | Create one-hot encoding
  --
  -- @oneHot numClasses indices@ creates a tensor where each row
  -- is a one-hot vector with 1.0 at the index position.
  oneHot :: Int -> t -> t

  -- | Clamp values to a range
  --
  -- @clamp minVal maxVal x@ clamps all values to [minVal, maxVal]
  clamp :: R -> R -> t -> t

  -- | Embedding lookup operation
  --
  -- @embeddingLookup weights indices@ looks up embedding vectors from a weight
  -- matrix for the given token indices.
  --
  -- [@weights@] Embedding weight matrix of shape [vocab_size, d_model]
  -- [@indices@] Tensor of token indices of shape [batch_size, seq_len]
  --
  -- Returns tensor of shape [batch_size, seq_len, d_model] where each token
  -- index is replaced by its corresponding embedding vector from the weight matrix.
  --
  -- This is equivalent to PyTorch's @torch.nn.functional.embedding@ or
  -- @torch.embedding@.
  embeddingLookup :: t -> t -> t
