use burn::{module::Module, nn::{conv::{Conv2d, Conv2dConfig}, BatchNorm, BatchNormConfig, LeakyRelu, LeakyReluConfig, Linear}, prelude::Backend, tensor::Tensor};

#[derive(Module, Debug)]
pub struct SeLayer<B: Backend> {
    l1: Linear<B>,
    l2: Linear<B>,
}

impl<B: Backend> SeLayer<B> {
    pub fn new(device: &B::Device, feature_num: usize, bottleneck_feature_num: usize) -> Self {
        
        todo!()
    }
    pub fn forward(&self, input: Tensor<B, 4>) -> Tensor<B, 4> {
        //Pooling
        //input.mean_dim(dim);
        todo!()
    }
}