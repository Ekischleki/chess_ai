use burn::{
    module::Module,
    nn::loss::{CrossEntropyLoss, CrossEntropyLossConfig, MseLoss},
    prelude::Backend,
    tensor::{
        Tensor,
        activation::{log_softmax, softmax},
        backend::AutodiffBackend,
        cast::ToElement,
    },
    train::TrainOutput,
};

use crate::model::{feature_extractor::FeatureExtractor, frontend::Frontend, tail::Tail};

const FEATURE_NUM: usize = 128;
const RES_BLOCKS: usize = 12;

const BOTTLENECK_FEATURE_NUM: usize = FEATURE_NUM / 4;
//16;
const SINGLE_STATE_INPUT_FEATURES: usize = 12 + 4 + 1 + 1 + 1; // 12 for 6 different piece types * 2 colors, 4 for castling rights, 1 for en passant, 1 for how often the position has repeated, 1 for 50 move rule
pub const TEMPORAL_BOARDS: usize = 8; // 8 for the last 4 moves.
const INPUT_CHANNELS: usize = SINGLE_STATE_INPUT_FEATURES * TEMPORAL_BOARDS;
const _FIELD_WIDTH: usize = 8;
const _FIELD_HEIGHT: usize = 8;

#[derive(Module, Debug)]
pub struct Model<B: Backend> {
    frontend: Frontend<B>,
    feature_extractor: FeatureExtractor<B>,
    tail: Tail<B>,
    cross_entropy_loss: CrossEntropyLoss<B>,
}

impl<B: Backend> Model<B> {
    pub fn new(device: &B::Device) -> Self {
        let frontend = Frontend::new(device, INPUT_CHANNELS, FEATURE_NUM);
        let feature_extractor =
            FeatureExtractor::new(device, FEATURE_NUM, BOTTLENECK_FEATURE_NUM, RES_BLOCKS);
        let tail = Tail::new(device, FEATURE_NUM);
        Self {
            frontend,
            feature_extractor,
            tail,
            cross_entropy_loss: CrossEntropyLossConfig::new().init(device),
        }
    }
    /// Returns value, policy
    pub fn forward(
        &self,
        input: Tensor<B, 4>,
        policy_mask: Tensor<B, 2, burn::tensor::Bool>,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let x = self.frontend.forward(input);
        let x = self.feature_extractor.forward(x);
        self.tail.forward(x, policy_mask)
    }
}

impl<B: AutodiffBackend> Model<B> {
    ///Returns value, policy loss
    pub fn step(
        &self,
        input_state: Tensor<B, 4>,
        policy_mask: Tensor<B, 2, burn::tensor::Bool>,
        value_target: Tensor<B, 2>,
        policy_target: Tensor<B, 2>,
    ) -> TrainOutput<(f32, f32)> {
        let batches = input_state.shape().dims[0];
        let (value_logits, policy_logits) = self.forward(input_state, policy_mask);
        let mse_loss = MseLoss::new();
        let value_loss =
            mse_loss.forward(value_logits, value_target, burn::nn::loss::Reduction::Mean);
        let value_loss_item = value_loss.clone().into_scalar().to_f32();
        let policy_logits = softmax(policy_logits, 1);
        //let policy_loss = mse_loss.forward(policy_logits, policy_target, burn::nn::loss::Reduction::Sum) / batches as f32;
        let policy_loss = soft_cross_entropy(policy_logits, policy_target);
        let policy_loss_item = policy_loss.clone().into_scalar().to_f32();
        let total_loss = value_loss + policy_loss;
        let grads = total_loss.backward();
        TrainOutput::new(self, grads, (value_loss_item, policy_loss_item))
    }
}

pub fn soft_cross_entropy<B: Backend>(logits: Tensor<B, 2>, target: Tensor<B, 2>) -> Tensor<B, 1> {
    //println!("{:#?}", &logits.clone().to_data().to_vec::<f32>().unwrap().into_iter().filter(|i| i > &-9999.0).collect::<Vec<_>>());
    let log_probs = log_softmax(logits, 1);
    //println!("{:#?}", &log_probs.clone().to_data().to_vec::<f32>().unwrap()[0..POLICY_SIZE]);
    let loss = -(target * log_probs).sum_dim(1);
    //println!("{:#?}", &loss.clone().to_data().to_vec::<f32>().unwrap());

    loss.mean()
}

pub fn soft_cross_entropy_per_batch<B: Backend>(
    logits: Tensor<B, 2>,
    target: Tensor<B, 2>,
) -> Tensor<B, 1> {
    //println!("{:#?}", &logits.clone().to_data().to_vec::<f32>().unwrap().into_iter().filter(|i| i > &-9999.0).collect::<Vec<_>>());
    let log_probs = log_softmax(logits, 1);
    //println!("{:#?}", &log_probs.clone().to_data().to_vec::<f32>().unwrap()[0..POLICY_SIZE]);
    let loss = -(target * log_probs).sum_dim(1);
    //println!("{:#?}", &loss.clone().to_data().to_vec::<f32>().unwrap());
    loss.squeeze(1)
}
