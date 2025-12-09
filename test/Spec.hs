{-# LANGUAGE OverloadedStrings #-}

-- | Test suite for the Annotated Transformer
module Main (main) where

import Test.Hspec
import Test.QuickCheck

import Transformer.Types
import Transformer.Tensor hiding (dropout)

main :: IO ()
main = hspec $ do
  describe "TransformerConfig" $ do
    it "has correct default values" $ do
      dModel defaultConfig `shouldBe` 512
      dFF defaultConfig `shouldBe` 2048
      numHeads defaultConfig `shouldBe` 8
      numLayers defaultConfig `shouldBe` 6
      dropout defaultConfig `shouldBe` 0.1
      maxLen defaultConfig `shouldBe` 5000

    it "d_model is divisible by num_heads" $ do
      dModel defaultConfig `mod` numHeads defaultConfig `shouldBe` 0

  describe "TrainState" $ do
    it "initialState starts at zero" $ do
      step initialState `shouldBe` 0
      accumStep initialState `shouldBe` 0
      samples initialState `shouldBe` 0
      tokens initialState `shouldBe` 0

  describe "Tensor utilities" $ do
    it "zeros creates correct shape" $ do
      shape (zeros [2, 3, 4] :: Tensor) `shouldBe` [2, 3, 4]

    it "ones creates correct shape" $ do
      shape (ones [5, 5] :: Tensor) `shouldBe` [5, 5]

    it "size returns correct dimension" $ do
      size 0 (zeros [2, 3, 4] :: Tensor) `shouldBe` 2
      size 1 (zeros [2, 3, 4] :: Tensor) `shouldBe` 3
      size 2 (zeros [2, 3, 4] :: Tensor) `shouldBe` 4

  describe "Learning rate schedule" $ do
    it "increases during warmup" $ property $ \step ->
      step > 0 && step < 4000 ==>
        let lr1 = computeLRPlaceholder step
            lr2 = computeLRPlaceholder (step + 1)
        in lr2 >= lr1

    it "decreases after warmup" $ property $ \step ->
      let actualStep = (abs step `mod` 95000) + 4001  -- Generate steps in range [4001, 99001]
          lr1 = computeLRPlaceholder actualStep
          lr2 = computeLRPlaceholder (actualStep + 100)
      in lr2 <= lr1

-- | Placeholder LR computation for testing
computeLRPlaceholder :: Int -> Float
computeLRPlaceholder step
  | step <= 0 = 0
  | otherwise =
      let dModel = 512 :: Float
          warmup = 4000 :: Float
          s = fromIntegral step
      in (dModel ** (-0.5)) * min (s ** (-0.5)) (s * warmup ** (-1.5))
