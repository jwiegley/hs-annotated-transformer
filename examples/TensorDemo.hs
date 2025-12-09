{-# LANGUAGE ScopedTypeVariables #-}

{-|
Module      : TensorDemo
Description : Demonstration of the hmatrix-based Tensor module
Copyright   : (c) 2025
License     : MIT

This module demonstrates the key features of the Transformer.Tensor module
with practical examples from Transformer architecture.
-}

module Main where

import Transformer.Tensor
import qualified Numeric.LinearAlgebra as LA
import Text.Printf

main :: IO ()
main = do
  putStrLn "=== Transformer.Tensor Demo with hmatrix Backend ==="
  putStrLn ""

  -- Example 1: Basic Tensor Creation
  putStrLn "1. Creating Tensors"
  putStrLn "-------------------"
  let zeros2d = zeros [3, 4]
  putStrLn $ "zeros [3, 4]: shape = " ++ show (shape zeros2d)

  let ones3d = ones [2, 3, 4]
  putStrLn $ "ones [2, 3, 4]: shape = " ++ show (shape ones3d)

  embeddings <- randn [5, 8]  -- 5 tokens, 8-dim embeddings
  putStrLn $ "Random embeddings [5, 8]: shape = " ++ show (shape embeddings)
  putStrLn ""

  -- Example 2: Matrix Multiplication
  putStrLn "2. Matrix Multiplication"
  putStrLn "------------------------"
  let a = fromList2D [[1, 2, 3],
                      [4, 5, 6]]
  let b = fromList2D [[7, 8],
                      [9, 10],
                      [11, 12]]
  let c = matmul a b
  putStrLn "A (2x3):"
  print $ toList2D a
  putStrLn "B (3x2):"
  print $ toList2D b
  putStrLn "A @ B (2x2):"
  print $ toList2D c
  putStrLn ""

  -- Example 3: Batched Matrix Multiplication
  putStrLn "3. Batched Matrix Multiplication (for Attention)"
  putStrLn "------------------------------------------------"
  -- Simulate: [batch, seq_len, d_model] @ [batch, d_model, seq_len]
  q <- randn [2, 4, 6]  -- 2 batches, 4 tokens, 6 dims
  k <- randn [2, 4, 6]
  let kT = transpose 1 2 k  -- Transpose last two dims
  let scores = matmul q kT  -- [2, 4, 4] attention scores
  putStrLn $ "Query: " ++ show (shape q)
  putStrLn $ "Key transposed: " ++ show (shape kT)
  putStrLn $ "Attention scores (Q @ K^T): " ++ show (shape scores)
  putStrLn ""

  -- Example 4: Softmax (Attention Weights)
  putStrLn "4. Softmax (Converting Scores to Probabilities)"
  putStrLn "-----------------------------------------------"
  let rawScores = fromList2D [[1, 2, 3, 4],
                              [5, 6, 7, 8],
                              [0, 0, 0, 0]]
  let attnWeights = softmax 1 rawScores  -- Softmax over columns (keys)
  putStrLn "Raw attention scores:"
  print $ toList2D rawScores
  putStrLn "\nAfter softmax (each row sums to 1):"
  mapM_ (\row -> putStrLn $ "  " ++ show row ++ " -> sum = " ++
                 printf "%.6f" (sum row)) (toList2D attnWeights)
  putStrLn ""

  -- Example 5: Numerical Stability of Softmax
  putStrLn "5. Numerical Stability (Large Values)"
  putStrLn "-------------------------------------"
  let largeValues = fromList2D [[1000, 1001, 1002]]
  let stableSoftmax = softmax 1 largeValues
  putStrLn "Input: [1000, 1001, 1002]"
  putStrLn $ "Output (should sum to 1): " ++ show (head $ toList2D stableSoftmax)
  putStrLn $ "Sum: " ++ printf "%.10f" (sum $ head $ toList2D stableSoftmax)
  putStrLn ""

  -- Example 6: Activation Functions
  putStrLn "6. Activation Functions (ReLU and GELU)"
  putStrLn "---------------------------------------"
  let x = fromList2D [[-2, -1, 0, 1, 2],
                      [-0.5, 0.5, 1.5, 2.5, 3.5]]
  let reluOut = relu x
  let geluOut = gelu x
  putStrLn "Input:"
  mapM_ (putStrLn . ("  " ++) . show) (toList2D x)
  putStrLn "\nReLU(x):"
  mapM_ (putStrLn . ("  " ++) . show) (toList2D reluOut)
  putStrLn "\nGELU(x):"
  mapM_ (putStrLn . ("  " ++) . show) (toList2D geluOut)
  putStrLn ""

  -- Example 7: Masked Fill (Attention Masking)
  putStrLn "7. Masked Fill (Causal Attention Mask)"
  putStrLn "---------------------------------------"
  -- Create upper triangular mask (causal mask)
  let causalMask = fromList2D [[0, 1, 1, 1],
                               [0, 0, 1, 1],
                               [0, 0, 0, 1],
                               [0, 0, 0, 0]]
  let scores' = fromList2D [[1, 2, 3, 4],
                            [5, 6, 7, 8],
                            [9, 10, 11, 12],
                            [13, 14, 15, 16]]
  let masked = maskedFill causalMask (-1e9) scores'
  putStrLn "Original scores:"
  mapM_ (putStrLn . ("  " ++) . show) (toList2D scores')
  putStrLn "\nCausal mask (1 = mask out):"
  mapM_ (putStrLn . ("  " ++) . show) (toList2D causalMask)
  putStrLn "\nMasked scores (-1e9 for future tokens):"
  mapM_ (putStrLn . ("  " ++) . show . map formatLarge) (toList2D masked)
  putStrLn ""

  -- Example 8: Layer Normalization
  putStrLn "8. Layer Normalization"
  putStrLn "---------------------"
  input <- randn [3, 4]  -- 3 samples, 4 features each
  let gamma = ones [1, 4]   -- Scale parameter
      beta = zeros [1, 4]   -- Shift parameter
      normalized = layerNorm input gamma beta 1e-5
  putStrLn "Input (3 samples, 4 features):"
  mapM_ (\row -> putStrLn $ "  " ++ show row ++ " | mean=" ++
         printf "%.3f" (sum row / 4) ++ " std=" ++
         printf "%.3f" (stdDev row)) (toList2D input)
  putStrLn "\nAfter LayerNorm (each row: mean≈0, std≈1):"
  mapM_ (\row -> putStrLn $ "  " ++ show row ++ " | mean=" ++
         printf "%.3f" (sum row / 4) ++ " std=" ++
         printf "%.3f" (stdDev row)) (toList2D normalized)
  putStrLn ""

  -- Example 9: Dropout
  putStrLn "9. Dropout (50% dropout rate)"
  putStrLn "-----------------------------"
  let original = ones [5, 5]
  dropped <- dropout 0.5 original
  putStrLn "Original (all ones):"
  putStrLn "  [1, 1, 1, 1, 1]  (x5 rows)"
  putStrLn "\nAfter 50% dropout (zeros + scaled values):"
  mapM_ (putStrLn . ("  " ++) . show) (take 3 $ toList2D dropped)
  putStrLn "  ... (showing first 3 rows)"
  let droppedValues = concat $ toList2D dropped
  let zeroCount = length $ filter (== 0) droppedValues
  let nonZeroCount = length droppedValues - zeroCount
  putStrLn $ "\nStatistics: " ++ show zeroCount ++ " zeros, " ++
             show nonZeroCount ++ " non-zeros (out of 25)"
  putStrLn $ "Mean value: " ++ printf "%.3f"
             (sum droppedValues / fromIntegral (length droppedValues))
  putStrLn ""

  -- Example 10: Shape Manipulation
  putStrLn "10. Shape Manipulation"
  putStrLn "---------------------"
  let t1 = zeros [10, 20]
  let unsqueezed = unsqueeze 0 t1
  let squeezed = squeeze unsqueezed
  putStrLn $ "Original: " ++ show (shape t1)
  putStrLn $ "After unsqueeze 0: " ++ show (shape unsqueezed)
  putStrLn $ "After squeeze: " ++ show (shape squeezed)

  let t2 = zeros [5, 10]
      t3 = zeros [3, 10]
      concatenated = cat 0 [t2, t3]
  putStrLn $ "\nConcatenate [5,10] and [3,10] along dim 0: " ++
             show (shape concatenated)
  putStrLn ""

  -- Example 11: Complete Attention Example
  putStrLn "11. Complete Self-Attention Computation"
  putStrLn "---------------------------------------"
  -- Parameters
  let batchSize = 2
      seqLen = 4
      dModel = 8
      dK = dModel  -- For simplicity

  -- Create Q, K, V (normally from linear projections)
  qMat <- randn [batchSize, seqLen, dModel]
  kMat <- randn [batchSize, seqLen, dModel]
  vMat <- randn [batchSize, seqLen, dModel]

  putStrLn $ "Query shape: " ++ show (shape qMat)
  putStrLn $ "Key shape: " ++ show (shape kMat)
  putStrLn $ "Value shape: " ++ show (shape vMat)

  -- Compute attention: scores = Q @ K^T / sqrt(d_k)
  let kTransposed = transpose 1 2 kMat
      rawScores' = matmul qMat kTransposed
      scaledScores = scale (1.0 / sqrt (fromIntegral dK)) rawScores'

  putStrLn $ "\nAttention scores shape: " ++ show (shape scaledScores)

  -- Apply softmax to get attention weights
  let weights = softmax 2 scaledScores  -- Softmax over keys (dim 2)

  putStrLn $ "Attention weights shape: " ++ show (shape weights)

  -- Apply attention to values
  let output = matmul weights vMat

  putStrLn $ "Output shape: " ++ show (shape output)
  putStrLn "\n✓ Self-attention computed successfully!"
  putStrLn ""

  putStrLn "=== Demo Complete ==="
  putStrLn "\nAll operations using real hmatrix backend with:"
  putStrLn "  ✓ BLAS-optimized matrix multiplication"
  putStrLn "  ✓ Numerically stable softmax and layer norm"
  putStrLn "  ✓ Proper batching support"
  putStrLn "  ✓ Box-Muller random normal distribution"

-- Helper function to format large negative numbers
formatLarge :: R -> String
formatLarge x
  | x < -1e8 = "-∞"
  | otherwise = printf "%.1f" x

-- Helper function to compute standard deviation
stdDev :: [R] -> R
stdDev xs =
  let n = fromIntegral (length xs)
      mean = sum xs / n
      variance = sum (map (\x -> (x - mean) ^ 2) xs) / n
  in sqrt variance
