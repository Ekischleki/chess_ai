use burn::{module::Module, nn::{conv::{Conv2d, Conv2dConfig}, BatchNorm, BatchNormConfig, LeakyRelu, LeakyReluConfig, Linear, LinearConfig, Tanh}, prelude::Backend, tensor::Tensor};

#[derive(Module, Debug)]
pub struct ValueHead<B: Backend> {
    c1: Conv2d<B>,
    
    l1: Linear<B>,
    l2: Linear<B>,

    b1: BatchNorm<B, 2>,

    a1: LeakyRelu,
    a2: Tanh, 
}

impl<B: Backend> ValueHead<B> {
    pub fn new(device: &B::Device, feature_num: usize) -> Self {
        Self {
            c1: Conv2dConfig::new([feature_num, 1], [1, 1]).with_padding(burn::nn::PaddingConfig2d::Same).init(device),

            l1: LinearConfig::new(8 * 8, 256).init(device), // 8 * 8 is for the board size times 1 feature
            l2: LinearConfig::new(256, 1).init(device),

            b1: BatchNormConfig::new(1).init(device),

            a1: LeakyReluConfig::new().init(),
            a2: Tanh::new(),
        }
    }

    pub fn forward(&self, input: Tensor<B, 4>) -> Tensor<B, 2> {
        let batch_size = input.shape().dims[0];

        let x = self.c1.forward(input);
        let x = self.b1.forward(x);
        let x = self.a1.forward(x);
        let x = x.reshape([batch_size, 8 * 8]); // Flatten to [batch_size, height * width]
        let x = self.l1.forward(x);
        let x = self.a1.forward(x);
        let x = self.l2.forward(x);
        self.a2.forward(x)
    }
}