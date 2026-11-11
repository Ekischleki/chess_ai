use std::iter::from_fn;
use burn::{module::Module, prelude::Backend, tensor::Tensor};
use crate::model::res_block::ResLayer;

#[derive(Module, Debug)]
pub struct FeatureExtractor<B: Backend> {
    res: Vec<ResLayer<B>>,
}

impl<B: Backend> FeatureExtractor<B> {
    pub fn new(device: &B::Device, feature_num: usize, bottleneck_feature_num: usize, blocks: usize) -> Self {
        let res = from_fn(|| Some(ResLayer::new(device, feature_num, bottleneck_feature_num, 3))).cycle().take(blocks).collect::<Vec<_>>();
        Self { res }
    }
    pub fn forward(&self, input: Tensor<B, 4>) -> Tensor<B, 4> {
        let mut x = input;
        for layer in &self.res {
            x = layer.forward(x);
        }
        x
    }
}
