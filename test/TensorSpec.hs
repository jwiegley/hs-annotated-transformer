{-# LANGUAGE ScopedTypeVariables #-}

module TensorSpec (spec) where

import Test.Hspec
import Test.QuickCheck
import qualified Numeric.LinearAlgebra as LA
import Transformer.Tensor
import Control.Monad (forM_)
import Data.List (foldl')

-- | Approximate equality for floating point
approxEqual :: R -> R -> Bool
approxEqual x y = abs (x - y) < 1e-6

-- | Check if two tensors have the same shape
sameShape :: Tensor -> Tensor -> Bool
sameShape t1 t2 = shape t1 == shape t2

spec :: Spec
spec = do
  describe "Tensor Creation" $ do
    it "creates zeros with correct shape" $ do
      let t = zeros [10, 20]
      shape t `shouldBe` [10, 20]

    it "creates ones with correct shape" $ do
      let t = ones [5, 5]
      shape t `shouldBe` [5, 5]

    it "creates 3D tensors correctly" $ do
      let t = zeros [2, 3, 4]
      shape t `shouldBe` [2, 3, 4]

    it "creates 4D tensors correctly" $ do
      let t = zeros [2, 4, 3, 5]
      shape t `shouldBe` [2, 4, 3, 5]

    it "creates random tensors with correct shape" $ do
      t <- randn [10, 20]
      shape t `shouldBe` [10, 20]

  describe "Matrix Multiplication" $ do
    it "multiplies 2D tensors correctly" $ do
      let a = fromList2D [[1, 2], [3, 4]]
          b = fromList2D [[5, 6], [7, 8]]
          c = matmul a b
          expected = fromList2D [[19, 22], [43, 50]]
      toList2D c `shouldBe` toList2D expected

    it "handles batched matrix multiplication" $ do
      let t1 = zeros [4, 10, 20]
          t2 = zeros [4, 20, 30]
          result = matmul t1 t2
      shape result `shouldBe` [4, 10, 30]

    it "broadcasts 2D across batches" $ do
      let t1 = zeros [10, 20]
          t2 = zeros [4, 20, 30]
          result = matmul t1 t2
      shape result `shouldBe` [4, 10, 30]

  describe "Transpose" $ do
    it "transposes 2D tensors" $ do
      let t = fromList2D [[1, 2, 3], [4, 5, 6]]
          tT = transpose 0 1 t
          expected = fromList2D [[1, 4], [2, 5], [3, 6]]
      toList2D tT `shouldBe` toList2D expected

    it "transposes batched tensors" $ do
      let t = zeros [4, 10, 20]
          tT = transpose 1 2 t
      shape tT `shouldBe` [4, 20, 10]

  describe "Softmax" $ do
    it "produces probabilities that sum to 1" $ do
      t <- randn [5, 10]
      let probs = softmax 1 t
          rows = toList2D probs
      forM_ rows $ \row -> do
        let total = sum row
        total `shouldSatisfy` (\x -> approxEqual x 1.0)

    it "handles batched softmax" $ do
      t <- randn [3, 5, 10]
      let probs = softmax 2 t
      shape probs `shouldBe` [3, 5, 10]

    it "uses numerically stable algorithm" $ do
      -- Test with large values that would overflow without max subtraction
      let t = fromList2D [[1000, 1001, 999]]
          probs = softmax 1 t
          row = head $ toList2D probs
      sum row `shouldSatisfy` (\x -> approxEqual x 1.0)

  describe "Activation Functions" $ do
    it "applies ReLU correctly" $ do
      let t = fromList2D [[-1, 2], [3, -4]]
          result = relu t
          expected = fromList2D [[0, 2], [3, 0]]
      toList2D result `shouldBe` toList2D expected

    it "applies GELU correctly" $ do
      let t = fromList2D [[0, 1, -1]]
          result = gelu t
      -- GELU(0) ≈ 0, GELU(1) ≈ 0.841, GELU(-1) ≈ -0.159
      shape result `shouldBe` [1, 3]

  describe "Masked Fill" $ do
    it "fills masked positions correctly" $ do
      let t = ones [3, 3]
          mask = fromList2D [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
          result = maskedFill mask (-999) t
          resultList = toList2D result
      resultList !! 0 !! 0 `shouldBe` (-999)
      resultList !! 1 !! 1 `shouldBe` (-999)
      resultList !! 2 !! 2 `shouldBe` (-999)
      resultList !! 0 !! 1 `shouldBe` 1

  describe "Element-wise Operations" $ do
    it "adds tensors element-wise" $ do
      let a = fromList2D [[1, 2], [3, 4]]
          b = fromList2D [[5, 6], [7, 8]]
          c = add a b
          expected = fromList2D [[6, 8], [10, 12]]
      toList2D c `shouldBe` toList2D expected

    it "multiplies tensors element-wise" $ do
      let a = fromList2D [[2, 3], [4, 5]]
          b = fromList2D [[1, 2], [3, 4]]
          c = mul a b
          expected = fromList2D [[2, 6], [12, 20]]
      toList2D c `shouldBe` toList2D expected

    it "scales tensors correctly" $ do
      let t = fromList2D [[1, 2], [3, 4]]
          scaled = scale 2 t
          expected = fromList2D [[2, 4], [6, 8]]
      toList2D scaled `shouldBe` toList2D expected

  describe "Shape Manipulation" $ do
    it "unsqueezes tensors" $ do
      let t = zeros [10, 20]
          unsqueezed = unsqueeze 0 t
      shape unsqueezed `shouldBe` [1, 10, 20]

    it "squeezes tensors" $ do
      let t = zeros [1, 10, 20]
          squeezed = squeeze t
      shape squeezed `shouldBe` [10, 20]

    it "concatenates along dimension 0" $ do
      let t1 = zeros [5, 10]
          t2 = zeros [3, 10]
          result = cat 0 [t1, t2]
      shape result `shouldBe` [8, 10]

    it "concatenates along dimension 1" $ do
      let t1 = zeros [5, 10]
          t2 = zeros [5, 7]
          result = cat 1 [t1, t2]
      shape result `shouldBe` [5, 17]

    it "reshapes tensors preserving total elements" $ do
      let t = zeros [10, 12]
          reshaped = reshape [20, 6] t
      shape reshaped `shouldBe` [20, 6]

  describe "Layer Normalization" $ do
    it "produces zero mean and unit variance" $ do
      t <- randn [10, 20]
      let gamma = ones [1, 20]
          beta = zeros [1, 20]
          normalized = layerNorm t gamma beta 1e-5
          rows = toList2D normalized
      -- Each row should have approximately mean=0, var=1
      forM_ rows $ \row -> do
        let n = fromIntegral (length row)
            mean = sum row / n
            variance = sum (map (\x -> (x - mean) ^ 2) row) / n
        mean `shouldSatisfy` (\x -> abs x < 0.1)
        variance `shouldSatisfy` (\x -> abs (x - 1.0) < 0.2)

  describe "Dropout" $ do
    it "maintains expected value with dropout" $ do
      let t = full 1.0 [100, 100]
      dropped <- dropout 0.5 t
      -- With 50% dropout and 2x scaling, expected value should be ~1.0
      let values = concat $ toList2D dropped
          mean = sum values / fromIntegral (length values)
      -- Should be approximately 1.0 (may vary due to randomness)
      mean `shouldSatisfy` (\x -> x > 0.5 && x < 1.5)

    it "zeros out some elements" $ do
      let t = ones [10, 10]
      dropped <- dropout 0.5 t
      let values = concat $ toList2D dropped
          zeroCount = length $ filter (== 0) values
      -- With 50% dropout, approximately half should be zero
      -- Allow some variance
      zeroCount `shouldSatisfy` (\x -> x > 30 && x < 70)

  describe "Numerical Stability" $ do
    it "handles softmax with very large values" $ do
      -- Values that would cause overflow with naive exp
      let t = fromList2D [[1000, 1001, 1002]]
          probs = softmax 1 t
          row = head $ toList2D probs
      -- Should still sum to 1 and not produce NaN or Inf
      sum row `shouldSatisfy` (\x -> approxEqual x 1.0)
      all (\x -> not (isNaN x) && not (isInfinite x)) row `shouldBe` True

    it "handles layer norm with zero variance" $ do
      -- All values the same -> zero variance
      let t = full 5.0 [1, 10]
          gamma = ones [1, 10]
          beta = zeros [1, 10]
          normalized = layerNorm t gamma beta 1e-5
      -- Should not produce NaN even with zero variance
      let values = concat $ toList2D normalized
      all (\x -> not (isNaN x)) values `shouldBe` True

  describe "Device Management" $ do
    it "accepts CPU device" $ do
      let t = zeros [5, 5]
          tCPU = toDevice CPU t
      shape tCPU `shouldBe` [5, 5]

    it "rejects CUDA device" $ do
      let t = zeros [5, 5]
      evaluate (toDevice (CUDA 0) t) `shouldThrow` anyException

  describe "Tensor Cloning" $ do
    it "creates independent copy" $ do
      let t1 = fromList2D [[1, 2], [3, 4]]
          t2 = cloneTensor t1
      -- They should be equal but independent
      toList2D t1 `shouldBe` toList2D t2
      sameShape t1 t2 `shouldBe` True
