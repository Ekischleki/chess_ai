use burn::{
    nn::InstanceNorm,
    prelude::Backend,
    tensor::{Bool, Tensor, activation::softmax},
};
use itertools::MultiUnzip;
use std::{mem, sync::Arc, time::Duration};
use tokio::{
    sync::{Mutex, Notify},
    time::Instant,
};

use crate::model::model::Model;

pub struct EvaluationAgent<B: Backend> {
    pub api: Arc<tokio::sync::Mutex<EvalAgentAPI<B>>>,
    pub model: Model<B>,
}

impl<B: Backend> EvaluationAgent<B> {
    pub fn new(model: Model<B>) -> (Self, Arc<Mutex<EvalAgentAPI<B>>>) {
        let api = Arc::new(Mutex::new(EvalAgentAPI {
            schedule_evaluations: vec![],
            shutdown: false,
        }));
        (
            Self {
                model,
                api: api.clone(),
            },
            api,
        )
    }
    pub async fn run(self) {
        let start_time = Instant::now();
        let mut evaluations_counter = 0;
        let mut iteration_counter = 0;
        loop {
            tokio::time::sleep(Duration::from_millis(1)).await; //Allow for greater pooling

            let mut handles = Vec::new();
            let mut inputs = Vec::new();

            let mut api = self.api.lock().await;
            //Lets hope this doesnt create any deadlocks. You shouldnt have your scheduled handle locked while not having the api locked

            if api.shutdown {
                println!("Shutting down eval agent");
                return;
            }

            if api.schedule_evaluations.is_empty() {
                continue;
            }

            let evaluation_length = api.schedule_evaluations.len();
            evaluations_counter += evaluation_length;

            for (handle, notify) in api.schedule_evaluations.drain(..) {
                let mut eval_handle = handle.lock().await;
                if let Some(input) = eval_handle.get_scheduled() {
                    handles.push((handle.clone(), notify.clone()));
                    inputs.push(input);
                }
            }

            drop(api);

            let (boards, policy_masks, expected_values, expected_policies): (
                Vec<_>,
                Vec<_>,
                Vec<_>,
                Vec<_>,
            ) = inputs
                .into_iter()
                .map(|input| {
                    (
                        input.board,
                        input.policy_mask,
                        input.expected_value,
                        input.expected_policy,
                    )
                })
                .multiunzip();

            let boards: Tensor<B, 4> = Tensor::stack(boards, 0);
            let policy_masks: Tensor<B, 2, Bool> = Tensor::stack(policy_masks, 0);
            let expected_values: Tensor<B, 2> = Tensor::stack(expected_values, 0);
            let expected_policies: Tensor<B, 2> = Tensor::stack(expected_policies, 0);

            let (value, policy) = self.model.forward(boards, policy_masks);
            let policy_length = policy.dims()[1];
            let policy = softmax(policy, 1);
            let values = value
                .to_data_async()
                .await
                .to_vec::<f32>()
                .expect("Expected values")
                .into_iter();
            let policies = policy.to_data_async().await.to_vec::<f32>().unwrap();
            let policies = policies.chunks_exact(policy_length);

            for ((v, p), (h, n)) in values.zip(policies).zip(handles) {
                let mut h = h.lock().await;
                *h = EvalHandle::Output(v, p.to_vec());
                drop(h); //we dont wanna be holding the lock to h anymore once our thread notifies the waiters
                n.notify_waiters();
            }
            iteration_counter += 1;
            if iteration_counter % 100 == 0 {
                println!(
                    "Current speed {:.2} eval/sec",
                    evaluations_counter as f32 / start_time.elapsed().as_secs_f32()
                )
            }
        }
    }
}

pub struct EvalAgentAPI<B: Backend> {
    pub schedule_evaluations: Vec<(Arc<tokio::sync::Mutex<EvalHandle<B>>>, Arc<Notify>)>,
    pub shutdown: bool,
}

pub enum EvalHandle<B: Backend> {
    Scheduled(Scheduled<B>),
    Processing,
    Output(Output),
    Empty,
}

pub struct Scheduled<B: Backend> {
    board: Tensor<B, 3>,
    policy_mask: Tensor<B, 1, Bool>,
    expected_value: Tensor<B, 1>,
    expected_policy: Tensor<B, 1>,
}

impl<B: Backend> Scheduled<B> {
    pub fn new(
        board: Tensor<B, 3>,
        policy_mask: Tensor<B, 1, Bool>,
        expected_value: Tensor<B, 1>,
        expected_policy: Tensor<B, 1>,
    ) -> Self {
        Self {
            board,
            policy_mask,
            expected_value,
            expected_policy,
        }
    }
}

pub struct Output {
    value: f32,
    policy: Vec<f32>,
    loss: f32,
}

impl Output {
    pub fn new(value: f32, policy: Vec<f32>, loss: f32) -> Self {
        Self {
            value,
            policy,
            loss,
        }
    }
}

impl<B: Backend> EvalHandle<B> {
    pub fn get_scheduled(&mut self) -> Option<Scheduled<B>> {
        if let Self::Scheduled(_) = &self {
            let m = mem::replace(self, Self::Processing);
            match m {
                Self::Scheduled(scheduled) => Some(scheduled),
                _ => {
                    println!("Expected self to be EvalHandle::Scheduled, but it wasn't");
                    *self = m;
                    None
                }
            }
        } else {
            None
        }
    }
    pub fn get_output(&mut self) -> Option<Output> {
        if let Self::Output(_) = &self {
            let m = mem::replace(self, Self::Processing);
            match m {
                Self::Output(output) => Some(output),
                _ => {
                    println!("Expected self to be EvalHandle::Output, but it wasn't");
                    *self = m;
                    None
                }
            }
        } else {
            None
        }
    }
}
