use burn::{module::Module, nn::{conv::{Conv2d, Conv2dConfig}, BatchNorm, BatchNormConfig, LeakyRelu, LeakyReluConfig, Linear, LinearConfig}, prelude::Backend, tensor::{activation::softmax, Tensor}};

#[derive(Module, Debug)]
pub struct PolicyHead<B: Backend> {
    c1: Conv2d<B>,
    b1: BatchNorm<B, 2>,
    a1: LeakyRelu,
    l1: Linear<B>,
}

impl<B: Backend> PolicyHead<B> {
    pub fn new(device: &B::Device, feature_num: usize, output_size: usize) -> Self {
        Self {
            c1: Conv2dConfig::new([feature_num, 2], [1, 1]).init(device),
            b1: BatchNormConfig::new(2).init(device),
            a1: LeakyReluConfig::new().init(),
            l1: LinearConfig::new(2 * 8 * 8, output_size).init(device), //2 * 8 * 8 is for 2 channels across an 8x8 board
        }
    }

    pub fn forward(&self, input: Tensor<B, 4>, policy_mask: Tensor<B, 2, burn::tensor::Bool>) -> Tensor<B, 2> {
        let batch_size = input.shape().dims[0];

        let x = self.c1.forward(input);
        let x = self.b1.forward(x);
        let x = self.a1.forward(x);
        let x = x.reshape([batch_size, 2 * 8 * 8]); // Flatten to [batch_size, channels * height * width]
        let x = self.l1.forward(x);
        x.mask_fill(policy_mask, -999999.0)
        
    }
}