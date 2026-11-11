use burn::{module::Module, nn::{conv::{Conv2d, Conv2dConfig}, BatchNorm, BatchNormConfig, LeakyRelu, LeakyReluConfig}, prelude::Backend, tensor::Tensor};

#[derive(Module, Debug)]
pub struct ResLayer<B: Backend> {
    c1: Conv2d<B>,
    c2: Conv2d<B>,
    c3: Conv2d<B>,

    b1: BatchNorm<B, 2>,
    b2: BatchNorm<B, 2>,
    b3: BatchNorm<B, 2>,

    a1: LeakyRelu,
}

impl<B: Backend> ResLayer<B> {
    pub fn new(device: &B::Device, feature_num: usize, bottleneck_feature_num: usize, kernel_size: usize) -> Self {
        assert_eq!(kernel_size % 2, 1, "Kernel size must be odd");
        Self { 
            c1: Conv2dConfig::new([feature_num, bottleneck_feature_num], [1, 1]).init(device),
            c2: Conv2dConfig::new([bottleneck_feature_num, bottleneck_feature_num], [kernel_size, kernel_size]).with_padding(burn::nn::PaddingConfig2d::Same).init(device),
            c3: Conv2dConfig::new([bottleneck_feature_num, feature_num], [1, 1]).init(device),

            b1: BatchNormConfig::new(bottleneck_feature_num).init(device),
            b2: BatchNormConfig::new(bottleneck_feature_num).init(device),
            b3: BatchNormConfig::new(feature_num).init(device),

            a1: LeakyReluConfig::new().init(),
        }
    }
    pub fn forward(&self, input: Tensor<B, 4>) -> Tensor<B, 4> {
        let x = self.c1.forward(input.clone());
        let x = self.b1.forward(x);
        let x = self.a1.forward(x);
        let x = self.c2.forward(x);
        let x = self.b2.forward(x);
        let x = self.a1.forward(x);
        let x = self.c3.forward(x);
        let x = self.b3.forward(x);
        let x = x + input;
        self.a1.forward(x)
    }
}