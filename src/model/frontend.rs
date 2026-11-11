use burn::{module::Module, nn::{conv::{Conv2d, Conv2dConfig}, BatchNorm, BatchNormConfig, LeakyRelu, LeakyReluConfig}, prelude::Backend, tensor::Tensor};

#[derive(Module, Debug)]
pub struct Frontend<B: Backend> {
    c1: Conv2d<B>,
    b1: BatchNorm<B, 2>,
    a1: LeakyRelu,
}
impl<B: Backend> Frontend<B> {
    pub fn new(device: &B::Device, input_channels: usize, feature_num: usize) -> Self {
        Self { 
            c1: Conv2dConfig::new([input_channels, feature_num], [1, 1]).with_padding(burn::nn::PaddingConfig2d::Same).init(device),
            b1: BatchNormConfig::new(feature_num).init(device),
            a1: LeakyReluConfig::new().init(),
        }
    }
    pub fn forward(&self, input: Tensor<B, 4>) -> Tensor<B, 4> {
        let x = self.c1.forward(input);
        let x = self.b1.forward(x);
        self.a1.forward(x)
        
    }
}