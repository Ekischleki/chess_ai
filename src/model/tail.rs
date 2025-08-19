use burn::{module::Module, prelude::Backend, tensor::Tensor};

use crate::model::{policy_head::PolicyHead, value_head::ValueHead};

#[derive(Module, Debug)]
pub struct Tail<B: Backend> {
    value_head: ValueHead<B>,
    policy_head: PolicyHead<B>,
}

impl<B: Backend> Tail<B> {
    pub fn new(device: &B::Device, feature_num: usize) -> Self {
        let value_head = ValueHead::new(device, feature_num);
        let policy_head = PolicyHead::new(device, feature_num, 4352); //64*64 moves + 4 * 8 * 8 promotions
        Self { value_head, policy_head }
    }
    ///Returns value, policy
    pub fn forward(&self, input: burn::tensor::Tensor<B, 4>, policy_mask: Tensor<B, 2, burn::tensor::Bool>) -> (burn::tensor::Tensor<B, 2>, burn::tensor::Tensor<B, 2>) {
        let value = self.value_head.forward(input.clone());
        let policy = self.policy_head.forward(input, policy_mask);
        (value, policy)
    }
}